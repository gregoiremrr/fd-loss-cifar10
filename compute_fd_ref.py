"""Compute FD-loss reference statistics (mu_r, Sigma_r) per representation space.

These are the *training-set* statistics that FD-loss matches against. They are
computed with the exact same differentiable feature extractors used during
training (training/feature_extractors.py), so the FD_phi values logged during
post-training are self-consistent.

Output is a pickle keyed by extractor name:
    {'inception': {'mu': (d,), 'sigma': (d, d), 'num_images': N}, 'dinov2': {...}}

Example (2 GPUs):
    torchrun --standalone --nproc_per_node=2 compute_fd_ref.py \\
        --data=datasets/cifar10.zip \\
        --dest=fid-refs/cifar10-fdloss.pkl \\
        --feature-extractors=inception,dinov2 \\
        --max-batch-size=256
"""

import os
import pickle
import click
import numpy as np
import torch
import tqdm
from torch_utils import distributed as dist
from training import dataset as dataset_module
from training import feature_extractors as fe

#----------------------------------------------------------------------------

@click.command()
@click.option('--data', 'image_path',      help='Path to the dataset (zip or dir)', metavar='PATH|ZIP', type=str, required=True)
@click.option('--dest', 'dest_path',       help='Destination pkl', metavar='PKL',                       type=str, required=True)
@click.option('--feature-extractors',      help='Comma-separated list (inception, dinov2)', metavar='LIST', type=str, default='inception', show_default=True)
@click.option('--num-images', 'num_images',help='Number of images to use (None = all)', metavar='INT',  type=click.IntRange(min=2), default=None)
@click.option('--max-batch-size',          help='Maximum batch size per rank', metavar='INT',           type=click.IntRange(min=1), default=256, show_default=True)
@click.option('--workers', 'num_workers',  help='Dataloader workers', metavar='INT',                    type=click.IntRange(min=0), default=2, show_default=True)
def main(image_path, dest_path, feature_extractors, num_images, max_batch_size, num_workers):
    torch.multiprocessing.set_start_method('spawn')
    dist.init()
    device = torch.device('cuda')

    names = [s.strip() for s in feature_extractors.split(',') if s.strip()]

    # Rank 0 lists images first.
    if dist.get_rank() != 0:
        torch.distributed.barrier()
    dataset_obj = dataset_module.ImageFolderDataset(path=image_path, max_size=num_images, random_seed=0)
    if dist.get_rank() == 0:
        torch.distributed.barrier()

    n = len(dataset_obj)
    if n < 2:
        raise click.ClickException(f'Found {n} images, need at least 2.')

    # Partition into per-rank batches (same scheme as calculate_metrics).
    world_size = dist.get_world_size()
    num_batches = max((n - 1) // (max_batch_size * world_size) + 1, 1) * world_size
    rank_batches = np.array_split(np.arange(n), num_batches)[dist.get_rank()::world_size]
    data_loader = torch.utils.data.DataLoader(
        dataset_obj, batch_sampler=rank_batches,
        num_workers=num_workers, prefetch_factor=(2 if num_workers > 0 else None))

    extractors = {name: fe.build_feature_extractor(name).to(device) for name in names}
    sums_mu = {name: torch.zeros([extractors[name].feature_dim], dtype=torch.float64, device=device) for name in names}
    sums_sig = {name: torch.zeros([extractors[name].feature_dim] * 2, dtype=torch.float64, device=device) for name in names}
    count = 0

    dist.print0(f'Computing FD-loss reference stats for {names} over {n} images...')
    with torch.no_grad():
        for images, _labels in tqdm.tqdm(data_loader, disable=(dist.get_rank() != 0)):
            images01 = images.to(device).to(torch.float32) / 255.0   # NCHW, [0, 1]
            for name in names:
                feat = extractors[name](images01).to(torch.float64)
                sums_mu[name] += feat.sum(0)
                sums_sig[name] += feat.transpose(0, 1) @ feat
            count += images.shape[0]

    total = torch.tensor(float(count), device=device)
    if world_size > 1:
        torch.distributed.all_reduce(total)
    n_eff = int(total.item())

    stats = {}
    for name in names:
        mu_sum = sums_mu[name]
        sig_sum = sums_sig[name]
        if world_size > 1:
            torch.distributed.all_reduce(mu_sum)
            torch.distributed.all_reduce(sig_sum)
        mu = mu_sum / n_eff
        sigma = (sig_sum - torch.outer(mu, mu) * n_eff) / (n_eff - 1)
        stats[name] = dict(
            mu=mu.cpu().numpy(),
            sigma=sigma.cpu().numpy(),
            num_images=n_eff,
        )

    if dist.get_rank() == 0:
        if os.path.dirname(dest_path):
            os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        with open(dest_path, 'wb') as f:
            pickle.dump(stats, f)
        print(f'Saved FD-loss reference statistics to {dest_path} ({n_eff} images).')

    if world_size > 1:
        torch.distributed.barrier()

#----------------------------------------------------------------------------

if __name__ == '__main__':
    main()

#----------------------------------------------------------------------------
