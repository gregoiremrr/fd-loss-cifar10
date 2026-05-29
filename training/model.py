"""Module-level generation helpers for the base generator.

The generator itself is *not* defined here: it is loaded from a pretrained
snapshot whose class was saved with `@persistence.persistent_class`, so its
source (forward pass, interpolant, etc.) travels with the pickle. This file
only holds the standalone functions that are *not* part of that class and
therefore are not restored from the snapshot:

  * `sample`     - multi-step sCM sampler used for generation / monitoring / eval.
  * `one_step`   - differentiable 1-NFE generation used by the FD-loss.

Both assume the trigonometric / v-prediction parameterization of the base
model, i.e. x_t = cos(t) x0 + sin(t) eps with t in [0, pi/2], and rely only on
`model(x, t, class_labels=...)`, `model.sigma_data`, `model.img_channels`,
`model.img_resolution`.
"""

import numpy as np
import torch

#----------------------------------------------------------------------------

def sample(model, labels, n_samples, n_steps=2, noise=None, guidance=1.0):
    device = next(model.parameters()).device
    sigma_data = model.sigma_data
    t_max = float(np.pi / 2)

    if noise is None:
        x = torch.randn(
            n_samples, model.img_channels, model.img_resolution, model.img_resolution,
            device=device,
        ) * sigma_data
    else:
        x = noise * sigma_data

    # Equally-spaced grid in t from t_max (pure noise) down to 0 (clean data).
    schedule = torch.linspace(t_max, 0.0, n_steps + 1, device=device)

    with torch.no_grad():
        for i in range(n_steps):
            t_cur = schedule[i].expand(n_samples)
            t_b = t_cur.view(-1, *([1] * (x.ndim - 1)))

            v_pred = model(x, t_cur, class_labels=labels)
            x0_pred = torch.cos(t_b) * x - torch.sin(t_b) * v_pred

            t_next = schedule[i + 1]
            if t_next.item() > 0:
                # Re-noise to the next intermediate noise level.
                eps = torch.randn_like(x)
                x = torch.cos(t_next) * x0_pred + torch.sin(t_next) * sigma_data * eps
            else:
                x = x0_pred
    return x

#----------------------------------------------------------------------------

def one_step(model, noise, labels=None):
    """Differentiable 1-NFE generation used by the FD-loss. Evaluate the
    velocity model once at the terminal (pure-noise) timestep t = pi/2 and map
    its output to the clean-image prediction via the trig interpolant relation

        x_t = cos(t) x0 + sin(t) eps,  v = -sin(t) x0 + cos(t) eps
        =>  x0 = cos(t) x_t - sin(t) v.

    This matches `sample(..., n_steps=1)` but keeps gradients flowing through
    the single model evaluation (and goes through the possibly DDP-wrapped
    `model` so they sync correctly).
    """
    core = model.module if hasattr(model, 'module') else model
    sigma_data = core.sigma_data
    t_max = float(np.pi / 2)
    n = noise.shape[0]
    x = noise * sigma_data
    t = torch.full((n,), t_max, device=noise.device, dtype=torch.float32)
    t_b = t.view(-1, *([1] * (x.ndim - 1)))
    v = model(x, t, class_labels=labels)
    return torch.cos(t_b) * x - torch.sin(t_b) * v

#----------------------------------------------------------------------------
