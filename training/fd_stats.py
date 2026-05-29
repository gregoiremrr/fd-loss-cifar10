"""Fréchet Distance math and the differentiable cross-device feature gather
used by FD-loss.

The FD between two Gaussians (Eq. 2 of the paper) is

    FD = ||mu_r - mu_g||^2 + Tr(Sigma_r + Sigma_g - 2 (Sigma_r Sigma_g)^{1/2}).

Following Appendix B.3, we precompute Sigma_r^{1/2} once (eigendecomposition)
and obtain the trace term from eigvalsh of the symmetric product
Sigma_r^{1/2} Sigma_g Sigma_r^{1/2}, avoiding a matrix square root at every
step. The computation is differentiable w.r.t. (mu_g, Sigma_g).
"""

import torch
from torch_utils import distributed as dist

#----------------------------------------------------------------------------
# Differentiable all-gather of a (b, d) feature tensor across ranks.
#
# Forward concatenates every rank's features into a (b * world_size, d) tensor
# present on all ranks. Backward all-reduces (sum) the gathered gradients and
# returns each rank its own slice. Combined with DDP's mean gradient averaging
# across ranks, this reproduces the exact full-batch gradient
#   dL/dtheta = sum_r dL/df_r * df_r/dtheta
# i.e. the moments are computed over the global batch (Algorithm 1's
# `feat = all_gather(feat)`) while each rank only back-props its own samples.

class _GatherFeatures(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        world_size = dist.get_world_size()
        out = [torch.empty_like(x) for _ in range(world_size)]
        torch.distributed.all_gather(out, x.contiguous())
        ctx.rank = dist.get_rank()
        ctx.local_n = x.shape[0]
        return torch.cat(out, dim=0)

    @staticmethod
    def backward(ctx, grad_output):
        grad = grad_output.contiguous().clone()
        torch.distributed.all_reduce(grad)
        start = ctx.rank * ctx.local_n
        return grad[start:start + ctx.local_n]


def gather_features(feat):
    if dist.get_world_size() == 1:
        return feat
    return _GatherFeatures.apply(feat)

#----------------------------------------------------------------------------
# Batch first and second moments of features f: (B, d).
#   mu = mean_i f_i,   M = (1/B) sum_i f_i f_i^T

def batch_moments(feat):
    b = feat.shape[0]
    mu = feat.mean(dim=0)
    M = (feat.transpose(0, 1) @ feat) / b
    return mu, M

#----------------------------------------------------------------------------
# Symmetric matrix square root via eigendecomposition (used once, offline, to
# precompute Sigma_r^{1/2}).

def matrix_sqrt_psd(sigma):
    eigvals, eigvecs = torch.linalg.eigh(sigma)
    sqrt_eig = eigvals.clamp(min=0).sqrt()
    return (eigvecs * sqrt_eig.unsqueeze(0)) @ eigvecs.transpose(-2, -1)

#----------------------------------------------------------------------------
# FD between (mu_g, Sigma_g) and a reference whose mu_r, Sigma_r^{1/2} and
# Tr(Sigma_r) are precomputed. Differentiable w.r.t. mu_g and Sigma_g.

def frechet_distance(mu_g, sigma_g, mu_r, sigma_r_sqrt, sigma_r_trace):
    diff = mu_r - mu_g
    mean_term = diff.dot(diff)

    prod = sigma_r_sqrt @ sigma_g @ sigma_r_sqrt
    prod = 0.5 * (prod + prod.transpose(-2, -1))   # symmetrize for stability
    eigvals = torch.linalg.eigvalsh(prod)
    sqrt_trace = eigvals.clamp(min=0).sqrt().sum()

    trace_term = sigma_r_trace + torch.trace(sigma_g) - 2.0 * sqrt_trace
    return mean_term + trace_term

#----------------------------------------------------------------------------
