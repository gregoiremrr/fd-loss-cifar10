"""FD-loss: Fréchet Distance as a post-training objective (EMA variant).

We post-train a *pre-trained* base generator (loaded via --pretrained-pkl)
as a 1-NFE generator by minimizing the
Fréchet Distance, in one or more frozen representation spaces, between the
generated distribution and pre-computed real reference statistics.

EMA estimator (Algorithm 1, EMA branch):
  1. x = one_step(G(z))                          # differentiable 1-step gen
  2. feat = phi(x); feat = all_gather(feat)      # global-batch features
  3. mu_b, M_b = batch_moments(feat)
     mu_g = beta * mu_ema + (1 - beta) * mu_b
     M_g  = beta *  M_ema + (1 - beta) *  M_b    # EMA terms detached
     Sigma_g = M_g - mu_g mu_g^T
  4. loss = sum_i FD_phi_i / (sg(FD_phi_i) + c)  # Eq. 6, equal weights
  5. mu_ema, M_ema <- mu_g.detach(), M_g.detach()

Only the current batch carries gradients; the EMA moments are detached.
"""

import pickle
import numpy as np
import torch
import dnnlib
from torch_utils import persistence
from torch_utils import distributed as dist
from training import feature_extractors as fe
from training import fd_stats
from training.model import one_step

#----------------------------------------------------------------------------

@persistence.persistent_class
class FDLoss:
    def __init__(
        self,
        ref_path,                       # Path to reference statistics pkl (per feature space).
        feature_extractors=('inception',),  # Which representation spaces to optimize.
        beta=0.999,                     # EMA decay for the feature moments.
        c=0.01,                         # Normalization constant in Eq. 6.
        weights=None,                   # Per-representation weights w_i (default: all 1).
        warmup_nimg=50_000,             # # base-model samples to initialize the EMA moments.
    ):
        self.ref_path = ref_path
        self.feature_extractor_names = list(feature_extractors)
        self.beta = float(beta)
        self.c = float(c)
        if weights is None:
            weights = [1.0] * len(self.feature_extractor_names)
        assert len(weights) == len(self.feature_extractor_names)
        self.weights = [float(w) for w in weights]
        self.warmup_nimg = int(warmup_nimg)

        # Runtime state (not pickled; rebuilt by setup()).
        self._is_setup = False
        self.extractors = None          # {name: nn.Module}
        self.ref = None                 # {name: dict(mu, sigma_sqrt, sigma_trace)}
        self.mu_ema = {}                # {name: tensor (d,)}
        self.M_ema = {}                 # {name: tensor (d, d)}
        self.initialized = {name: False for name in self.feature_extractor_names}

    #------------------------------------------------------------------
    # Build the frozen extractors and load + precompute reference stats.

    def setup(self, device):
        if self._is_setup:
            return
        self.extractors = {}
        self.ref = {}
        for name in self.feature_extractor_names:
            dist.print0(f'Setting up FD-loss feature extractor: {name}...')
            self.extractors[name] = fe.build_feature_extractor(name).to(device)

        dist.print0(f'Loading FD-loss reference statistics from {self.ref_path}...')
        with dnnlib.util.open_url(self.ref_path, verbose=(dist.get_rank() == 0)) as f:
            ref_stats = pickle.load(f)
        for name in self.feature_extractor_names:
            if name not in ref_stats:
                raise KeyError(f'Reference stats {self.ref_path} has no entry for "{name}"')
            mu = torch.as_tensor(ref_stats[name]['mu'], dtype=torch.float32, device=device)
            sigma = torch.as_tensor(ref_stats[name]['sigma'], dtype=torch.float32, device=device)
            self.ref[name] = dict(
                mu=mu,
                sigma_sqrt=fd_stats.matrix_sqrt_psd(sigma),
                sigma_trace=torch.trace(sigma),
            )

        # Allocate / move EMA moments. If they were restored via load_state_dict
        # they are cpu tensors here; otherwise allocate zeros.
        for name in self.feature_extractor_names:
            d = self.extractors[name].feature_dim
            if name in self.mu_ema and self.mu_ema[name] is not None:
                self.mu_ema[name] = self.mu_ema[name].to(device)
                self.M_ema[name] = self.M_ema[name].to(device)
            else:
                self.mu_ema[name] = torch.zeros([d], dtype=torch.float32, device=device)
                self.M_ema[name] = torch.zeros([d, d], dtype=torch.float32, device=device)
        self._is_setup = True

    #------------------------------------------------------------------
    # Generated latents -> pixels in [0, 1] for the feature extractors.
    # NOTE: assumes a pixel-space RGB generator whose outputs live in [-1, 1]
    # (StandardRGBEncoder). Latent-space generators would need a differentiable
    # decode here, which is out of scope.

    @staticmethod
    def _to_pixels(x0):
        return ((x0 + 1.0) / 2.0).clamp(0.0, 1.0)

    #------------------------------------------------------------------
    # Initialize the EMA moments from base-model samples (warm start).

    @torch.no_grad()
    def warmup(self, model, label_dim, gen_batch, device):
        assert self._is_setup
        pending = [n for n in self.feature_extractor_names if not self.initialized[n]]
        if not pending:
            return  # already initialized (e.g. resumed from checkpoint)

        world_size = dist.get_world_size()
        per_rank = (self.warmup_nimg + world_size - 1) // world_size
        sums_mu = {n: torch.zeros([self.extractors[n].feature_dim], dtype=torch.float64, device=device) for n in pending}
        sums_M = {n: torch.zeros([self.extractors[n].feature_dim] * 2, dtype=torch.float64, device=device) for n in pending}
        count = 0
        was_training = model.training
        model.eval()
        dist.print0(f'Warm-starting FD-loss EMA moments from {self.warmup_nimg} base-model samples...')
        generated = 0
        while generated < per_rank:
            b = min(gen_batch, per_rank - generated)
            noise = torch.randn([b, model.img_channels, model.img_resolution, model.img_resolution], device=device)
            labels = None
            if label_dim > 0:
                idx = torch.randint(0, label_dim, (b,), device=device)
                labels = torch.nn.functional.one_hot(idx, num_classes=label_dim).float()
            x0 = one_step(model, noise, labels)
            images01 = self._to_pixels(x0)
            for n in pending:
                feat = self.extractors[n](images01).to(torch.float64)
                sums_mu[n] += feat.sum(0)
                sums_M[n] += feat.transpose(0, 1) @ feat
            generated += b
            count += b
        if was_training:
            model.train()

        total = torch.tensor(float(count), device=device)
        if world_size > 1:
            torch.distributed.all_reduce(total)
        for n in pending:
            mu_sum = sums_mu[n]
            M_sum = sums_M[n]
            if world_size > 1:
                torch.distributed.all_reduce(mu_sum)
                torch.distributed.all_reduce(M_sum)
            self.mu_ema[n] = (mu_sum / total).to(torch.float32)
            self.M_ema[n] = (M_sum / total).to(torch.float32)
            self.initialized[n] = True
        dist.print0('FD-loss EMA warm start done.')

    #------------------------------------------------------------------

    def __call__(self, model, images, labels=None):
        # `images` (real data) is unused: FD-loss matches generated statistics
        # against precomputed reference stats. We reuse the batch size and the
        # (real) label distribution for class-conditional generation.
        assert self._is_setup, 'FDLoss.setup() must be called before use'
        device = images.device
        b = images.shape[0]

        gen_model = model.module if hasattr(model, 'module') else model
        noise = torch.randn([b, gen_model.img_channels, gen_model.img_resolution, gen_model.img_resolution], device=device)
        x0 = one_step(model, noise, labels)
        images01 = self._to_pixels(x0)

        total_loss = 0.0
        stats = {}
        for name, w in zip(self.feature_extractor_names, self.weights):
            feat = self.extractors[name](images01)
            feat = fd_stats.gather_features(feat)
            mu_b, M_b = fd_stats.batch_moments(feat)

            mu_ema = self.mu_ema[name]
            M_ema = self.M_ema[name]
            mu_g = self.beta * mu_ema + (1.0 - self.beta) * mu_b
            M_g = self.beta * M_ema + (1.0 - self.beta) * M_b
            sigma_g = M_g - torch.outer(mu_g, mu_g)

            r = self.ref[name]
            fd = fd_stats.frechet_distance(mu_g, sigma_g, r['mu'], r['sigma_sqrt'], r['sigma_trace'])

            # Eq. 6: unit-scale each term via stop-gradient normalization.
            term = fd / (fd.detach() + self.c)
            total_loss = total_loss + w * term

            # Update EMA (detached) for the next step.
            self.mu_ema[name] = mu_g.detach()
            self.M_ema[name] = M_g.detach()
            self.initialized[name] = True

            stats[f'fd/{name}'] = fd.detach()
            stats[f'fd_term/{name}'] = term.detach()

        stats['loss'] = total_loss.detach()
        return total_loss, stats

    #------------------------------------------------------------------
    # Checkpointing of EMA moments (training-state .pt via CheckpointIO).

    def state_dict(self):
        return dict(
            beta=self.beta,
            c=self.c,
            feature_extractor_names=self.feature_extractor_names,
            weights=self.weights,
            warmup_nimg=self.warmup_nimg,
            ref_path=self.ref_path,
            initialized=dict(self.initialized),
            mu_ema={n: t.detach().cpu() for n, t in self.mu_ema.items() if t is not None},
            M_ema={n: t.detach().cpu() for n, t in self.M_ema.items() if t is not None},
        )

    def load_state_dict(self, state):
        self.beta = state['beta']
        self.c = state['c']
        self.feature_extractor_names = list(state['feature_extractor_names'])
        self.weights = list(state['weights'])
        self.warmup_nimg = state['warmup_nimg']
        self.ref_path = state['ref_path']
        self.initialized = dict(state['initialized'])
        self.mu_ema = {n: t.clone() for n, t in state['mu_ema'].items()}
        self.M_ema = {n: t.clone() for n, t in state['M_ema'].items()}
        # Force setup() to re-move the restored moments onto the device.
        self._is_setup = False

    #------------------------------------------------------------------
    # Keep snapshots light and picklable: drop the big frozen models, the
    # reference tensors, and the EMA buffers (all rebuilt by setup()).

    def __getstate__(self):
        return dict(
            ref_path=self.ref_path,
            feature_extractor_names=self.feature_extractor_names,
            beta=self.beta,
            c=self.c,
            weights=self.weights,
            warmup_nimg=self.warmup_nimg,
            _is_setup=False,
            extractors=None,
            ref=None,
            mu_ema={},
            M_ema={},
            initialized={name: False for name in self.feature_extractor_names},
        )

#----------------------------------------------------------------------------
