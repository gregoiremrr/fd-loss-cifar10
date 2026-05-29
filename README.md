# FD-loss Post-Training

A multi-GPU pipeline that post-trains a **pre-trained base generator** into a
1-NFE generator by minimizing the Fréchet Distance in one or more frozen
representation spaces (FD-loss, "Representation Fréchet Loss for Visual
Generation", arXiv:2604.28190). The base generator is loaded via
`--pretrained-pkl`; this repo no longer trains the base model itself.

We implement the **EMA variant** of FD-loss: the first/second feature moments
are tracked with an exponential moving average (decay `beta`, default 0.999),
while gradients flow only through the current batch. Each FD-loss term is
normalized as in Eq. 6 (`FD / (sg(FD) + c)`, equal weights). Feature spaces are
selectable via `--feature-extractors` (`inception`, `dinov2`, or both;
Inception is the default and lives in the `fd-cifar10` preset).

The infrastructure (`dnnlib`, `torch_utils`, the U-Net architectures in
`training/networks.py`, post-hoc EMA, `dataset_tool.py`, FID/FD-DINOv2
metrics, and persistence-based pickling) is borrowed from NVIDIA's
[EDM2](https://github.com/NVlabs/edm2). The base generator model/sampler and
the FD-loss objective sit on top.

## Layout

```
.
├── train.py                   # Build a config and launch training.
├── generate_images.py         # Sample from a saved snapshot pickle.
├── calculate_metrics.py       # FID and FD-DINOv2 against a reference dataset.
├── reconstruct_phema.py       # Post-hoc EMA reconstruction (EDM2).
├── dataset_tool.py            # Pack a folder of images into a zip dataset.
├── compute_fd_ref.py          # Precompute FD-loss reference stats (mu_r, Sigma_r).
├── training/
│   ├── training_loop.py       # The actual training loop.
│   ├── model.py               # Generation helpers: sample() + differentiable one_step().
│   ├── loss.py                # FDLoss (EMA Fréchet Distance objective).
│   ├── feature_extractors.py  # Differentiable Inception / DINOv2 extractors.
│   ├── fd_stats.py            # FD math + differentiable cross-device gather.
│   ├── networks.py            # SongUNet / DhariwalUNet (from EDM).
│   ├── encoders.py            # StandardRGB and Stability VAE encoders.
│   ├── schedulers.py          # LR schedules.
│   ├── phema.py               # Power-function and traditional EMA.
│   ├── monitoring.py          # W&B logging helpers.
│   └── dataset.py             # Streaming image dataset (zip or folder).
├── torch_utils/               # Distributed, persistence, training stats (EDM).
├── dnnlib/                    # EasyDict, class/func construction by name (EDM).
├── scripts/                   # Shell scripts: env setup, training, metrics.
├── datasets/                  # Place your packed datasets here.
├── training-runs/             # Output runs (one timestamped subdir per launch).
├── fid-refs/                  # Reference statistics for FID/FD-DINOv2.
└── out/                       # Generated images.
```

## Setup

```bash
# Install the Python environment (CUDA 12.4 wheel; adjust as needed).
bash scripts/module.sh
```

A `Dockerfile` is also provided.

## End-to-end workflow

### 1. Pack the dataset

```bash
python dataset_tool.py convert \
    --source=raw_cifar/ \
    --dest=datasets/cifar10.zip \
    --resolution=32x32
```

FD-loss currently targets **pixel-space** generators (e.g. CIFAR-10 in pixels).

### 2. Precompute FD-loss reference statistics

Compute `(mu_r, Sigma_r)` for the training set in each representation space you
plan to optimize (these use the same differentiable extractors as training):

```bash
bash scripts/metrics/fd_ref.sh
# -> fid-refs/cifar10-fdloss.pkl
```

### 3. Post-train with FD-loss

```bash
bash scripts/training/script-cifar10.sh
```

Or directly (a pretrained base checkpoint is required):

```bash
torchrun --standalone --nproc_per_node=2 train.py \
    --outdir=training-runs/cifar10-fdloss \
    --data=datasets/cifar10.zip \
    --preset=fd-cifar10 \
    --pretrained-pkl=/path/to/base-model-snapshot.pkl \
    --fd-ref=fid-refs/cifar10-fdloss.pkl \
    --feature-extractors=inception \
    --lr=1e-5 \
    --batch-size=256 --max-batch-gpu=128
```

`--batch-size` is the global batch; `--max-batch-gpu` caps the per-GPU batch
(the loop gradient-accumulates across the difference). `--lr` selects the
learning rate (1e-6 for one-step bases, 1e-5 for a repurposed multi-step base).

Each launch creates a timestamped subdirectory inside `--outdir` (e.g.
`training-runs/cifar10-fdloss/260423_160712_fd-cifar10`). Pointing `--outdir`
at an existing run that contains a `training-state-*.pt` resumes from the
latest checkpoint (the EMA feature moments are restored too, so the warm start
is skipped). Do not pass `--pretrained-pkl` when resuming.

### 4. Reconstruct post-hoc EMA snapshots (optional)

```bash
python reconstruct_phema.py \
    --indir=training-runs/cifar10-fdloss/<run-dir> \
    --outdir=training-runs/cifar10-fdloss/<run-dir> \
    --outstd=0.100
```

### 5. Generate 1-NFE images

```bash
torchrun --standalone --nproc_per_node=2 generate_images.py \
    --preset=fdloss-cifar-10-1step \
    --model=training-runs/cifar10-fdloss/<run-dir>/model-snapshot-XXXXXXX-0.100.pkl \
    --outdir=out --subdirs --seeds=0-49999
```

### 6. Compute FID / FD-DINOv2

```bash
bash scripts/metrics/fid50k.sh
```

## Adding a new training run

The configuration is split into two preset dictionaries at the top of
`train.py`:

- `**dataset_presets**` holds everything intrinsic to the data: the EMA
profile (`phema_stds`), the sampler used during monitoring / eval
(`sampler_kwargs`), and the LR scheduler family (`lr_scheduler_kwargs`). The
network architecture is *not* configured here -- it is carried by the
pretrained snapshot loaded via `--pretrained-pkl`.
- `**config_presets**` describes a particular FD-loss post-training run on
top of a dataset: which dataset to use, conditional vs unconditional, total
`nimg`, batch size, base LR, and the FD-loss knobs (`feature_extractors`,
`fd_beta`, `fd_c`, `fd_warmup_nimg`).
Adding a new run is mostly a matter of editing those two dictionaries and
pointing `--preset` / `--data` at the new entry. Per-run overrides are
exposed as CLI flags on `train.py`. The two dictionaries are required to
have disjoint keys (asserted at startup) so it's always clear which preset
a knob lives in.

## Monitoring

At every `--status` interval, the following are pushed to W&B alongside a grid
of 1-NFE samples from the EMA model:

- `main_metrics`: the FD-loss, learning rate, gradient norm, and the raw
  Fréchet Distance `FD_<phi>` for each representation space `phi` used. (The
  normalized ratio `FDr_<phi>` and the multi-representation `FDr^K` are slated
  for `main_metrics` too, once a validation-set normalizer `FD_phi(V, T)` is
  available.)
- `metrics`: the per-representation normalized loss terms (`FD_term_<phi>`),
  gradient-clip coefficient, and timing counters.

Scalar metrics are duplicated against three x-axes (training step, images
seen, wall-clock time); plots are tied to the training step axis.

## Credits

Built on top of NVIDIA's [EDM](https://github.com/NVlabs/edm) and
[EDM2](https://github.com/NVlabs/edm2).