import os
import re
import time
import copy
import glob
import pickle
import psutil
import numpy as np
import torch
import dnnlib
from torch_utils import distributed as dist
from torch_utils import training_stats
from torch_utils import misc
import wandb
from training import monitoring
from training import evaluation

#----------------------------------------------------------------------------

def _latest_model_snapshot(run_dir):
    """Return the path to the most recent model-snapshot-*.pkl in run_dir, or
    None. Used to re-instantiate the (persisted) base generator on resume."""
    cands = glob.glob(os.path.join(run_dir, 'model-snapshot-*.pkl'))
    if not cands:
        return None
    def _nimg(path):
        m = re.search(r'model-snapshot-(\d+)', os.path.basename(path))
        return int(m.group(1)) if m else -1
    return max(cands, key=_nimg)

#----------------------------------------------------------------------------
# Main training loop.

def training_loop(
    dataset_kwargs,
    encoder_kwargs,
    data_loader_kwargs,
    use_fp16,
    loss_kwargs,
    optimizer_kwargs,
    lr_kwargs,
    ema_kwargs,
    sampler_kwargs,
    pretrained_pkl,
    max_clip_norm,

    run_dir,                # Output directory.
    seed,                   # Global random seed.
    batch_size,             # Total batch size for one training iteration.
    max_batch_gpu,          # Limit batch size per GPU. None = no limit.
    total_nimg,             # Train for a total of N training images.
    status_nimg,            # Report status every N training images. None = disable.
    snapshot_nimg,          # Save model snapshot every N training images. None = disable.
    checkpoint_nimg,        # Save state checkpoint every N training images. None = disable.
    metrics_nimg,           # Compute eval metrics every N training images. None = disable.
    metrics_kwargs,         # dict(metrics, ref_path, num_samples, mind_num_samples, max_batch_size). Required if metrics_nimg is set.

    loss_scaling,           # Loss scaling factor for reducing FP16 under/overflows.
    cudnn_benchmark,        # Enable torch.backends.cudnn.benchmark?
    force_finite,           # Get rid of NaN/Inf gradients before feeding them to the optimizer.
):
    # Device.
    device = torch.device('cuda')

    # Initialize.
    prev_status_time = time.time()
    misc.set_random_seed(seed, dist.get_rank())
    torch.backends.cudnn.benchmark = cudnn_benchmark
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    # Validate batch size.
    batch_gpu_total = batch_size // dist.get_world_size()
    if max_batch_gpu is None or max_batch_gpu > batch_gpu_total:
        batch_gpu = batch_gpu_total
    else:
        batch_gpu = max_batch_gpu

    num_accumulation_rounds = batch_gpu_total // batch_gpu
    assert batch_size == batch_gpu * num_accumulation_rounds * dist.get_world_size()
    assert total_nimg % batch_size == 0
    assert status_nimg is None or status_nimg % batch_size == 0
    assert snapshot_nimg is None or snapshot_nimg % batch_size == 0
    assert checkpoint_nimg is None or checkpoint_nimg % batch_size == 0
    assert metrics_nimg is None or metrics_nimg % batch_size == 0
    if metrics_nimg is not None:
        assert metrics_kwargs is not None and metrics_kwargs.get('ref_path'), \
            '--metrics requires --metric-ref to be set'

    # Setup dataset and encoder.
    dist.print0('Loading dataset...')
    dataset_obj = dnnlib.util.construct_class_by_name(**dataset_kwargs)
    ref_image, ref_label = dataset_obj[0]
    dist.print0('Setting up encoder...')
    encoder = dnnlib.util.construct_class_by_name(**encoder_kwargs)
    ref_image = encoder.encode_latents(torch.as_tensor(ref_image).to(device).unsqueeze(0))

    # Setup the model. The base generator is not defined in this repo: its
    # class was saved with @persistence.persistent_class, so we instantiate it
    # directly from a pickled snapshot (forward pass + interpolant included):
    #   * fresh run -> --pretrained-pkl (the EMA of the pretrained base model)
    #   * resume    -> latest model-snapshot-*.pkl in run_dir
    # CheckpointIO.load_latest() below then restores the exact training weights
    # and FD-loss EMA moments.
    src_pkl = _latest_model_snapshot(run_dir) or pretrained_pkl
    if src_pkl is None:
        raise RuntimeError('No --pretrained-pkl given and no snapshot found to resume from.')
    dist.print0(f'Loading base generator from {src_pkl}...')
    with open(src_pkl, 'rb') as f:
        data = pickle.load(f)
    model = copy.deepcopy(data.ema).float()  # snapshots are stored as fp16; train in fp32
    del data
    if hasattr(model, 'use_fp16'):
        model.use_fp16 = bool(use_fp16)
    # Sanity-check that the loaded generator matches the dataset.
    assert model.img_resolution == ref_image.shape[-1], 'base generator / dataset resolution mismatch'
    assert model.img_channels == ref_image.shape[1], 'base generator / dataset channel mismatch'
    model.train().requires_grad_(True).to(device)

    # Print network summary.
    if dist.get_rank() == 0:
        with torch.no_grad():
            misc.print_module_summary(model, [
                torch.zeros([batch_gpu, model.img_channels, model.img_resolution, model.img_resolution], device=device),
                torch.ones([batch_gpu], device=device),
                torch.zeros([batch_gpu, model.label_dim], device=device),
            ], max_nesting=2)

    # Setup training state.
    dist.print0('Setting up training state...')
    state = dnnlib.EasyDict(cur_nimg=0, cur_step=0, total_elapsed_time=0)
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device])
    loss_fn = dnnlib.util.construct_class_by_name(**loss_kwargs)
    optimizer = dnnlib.util.construct_class_by_name(params=model.parameters(), **optimizer_kwargs)
    ema = dnnlib.util.construct_class_by_name(model=model, **ema_kwargs) if ema_kwargs is not None else None

    # Load previous checkpoint and decide how long to train.
    checkpoint = dist.CheckpointIO(
        state=state,
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        ema=ema
    )
    checkpoint.load_latest(run_dir)
    assert total_nimg > state.cur_nimg

    # Set up FD-loss feature extractors + reference stats, then warm-start the
    # EMA feature moments from base-model samples (skipped if already restored
    # from a checkpoint).
    loss_fn.setup(device)
    loss_fn.warmup(model=model, label_dim=model.label_dim, gen_batch=batch_gpu, device=device)

    dist.print0(f'Training from {state.cur_nimg // 1000} kimg to {total_nimg // 1000} kimg:')
    dist.print0()

    # Setup WandB (rank 0 only).
    wandb_run = None
    if dist.get_rank() == 0:
        if not state.get('wandb_run_id', None):
            state.wandb_run_id = wandb.util.generate_id()
        wandb_run = wandb.init(
            project='fd-loss',
            name=os.path.basename(run_dir),
            dir=run_dir,
            id=state.wandb_run_id,
            resume='allow',
        )
        monitoring.setup_wandb_metrics(wandb)

    # Main training loop.
    dataset_sampler = misc.InfiniteSampler(
        dataset=dataset_obj,
        rank=dist.get_rank(),
        num_replicas=dist.get_world_size(),
        seed=seed,
        start_idx=state.cur_nimg
    )
    dataset_iterator = iter(
        dnnlib.util.construct_class_by_name(
            dataset=dataset_obj,
            sampler=dataset_sampler,
            batch_size=batch_gpu,
            **data_loader_kwargs
        )
    )
    prev_status_nimg = state.cur_nimg
    cumulative_training_time = 0
    start_nimg = state.cur_nimg
    start_step = state.cur_step
    stats_jsonl = None
    step_stats = dnnlib.EasyDict()

    while True:
        done = (state.cur_nimg >= total_nimg)

        # Report status. Also force one report right after the very first
        # training step so we can sanity-check the run without waiting for a
        # full status tick.
        first_step_report = (state.cur_step == start_step + 1)
        if status_nimg is not None and (done or state.cur_nimg % status_nimg == 0 or first_step_report) and (state.cur_nimg != start_nimg or start_nimg == 0):
            cur_time = time.time()
            state.total_elapsed_time += cur_time - prev_status_time
            cur_process = psutil.Process(os.getpid())
            cpu_memory_usage = sum(p.memory_info().rss for p in [cur_process] + cur_process.children(recursive=True))
            dist.print0(' '.join(['Status:',
                'kimg',         f"{training_stats.report0('Progress/kimg',                              state.cur_nimg / 1e3):<9.1f}",
                'time',         f"{dnnlib.util.format_time(training_stats.report0('Timing/total_sec',   state.total_elapsed_time)):<12s}",
                'sec/tick',     f"{training_stats.report0('Timing/sec_per_tick',                        cur_time - prev_status_time):<8.2f}",
                'sec/kimg',     f"{training_stats.report0('Timing/sec_per_kimg',                        cumulative_training_time / max(state.cur_nimg - prev_status_nimg, 1) * 1e3):<7.3f}",
                'maintenance',  f"{training_stats.report0('Timing/maintenance_sec',                     cur_time - prev_status_time - cumulative_training_time):<7.2f}",
                'cpumem',       f"{training_stats.report0('Resources/cpu_mem_gb',                       cpu_memory_usage / 2**30):<6.2f}",
                'gpumem',       f"{training_stats.report0('Resources/peak_gpu_mem_gb',                  torch.cuda.max_memory_allocated(device) / 2**30):<6.2f}",
                'reserved',     f"{training_stats.report0('Resources/peak_gpu_mem_reserved_gb',         torch.cuda.max_memory_reserved(device) / 2**30):<6.2f}",
            ]))
            sec_per_tick = cur_time - prev_status_time
            sec_per_kimg = cumulative_training_time / max(state.cur_nimg - prev_status_nimg, 1) * 1e3
            cumulative_training_time = 0
            prev_status_nimg = state.cur_nimg
            prev_status_time = cur_time
            torch.cuda.reset_peak_memory_stats()

            # Flush training stats.
            training_stats.default_collector.update()
            if dist.get_rank() == 0:
                if stats_jsonl is None:
                    stats_jsonl = open(os.path.join(run_dir, 'stats.jsonl'), 'at')
                fmt = {'Progress/tick': '%.0f', 'Progress/kimg': '%.3f', 'timestamp': '%.3f'}
                items = [(name, value.mean) for name, value in training_stats.default_collector.as_dict().items()] + [('timestamp', time.time())]
                items = [f'"{name}": ' + (fmt.get(name, '%g') % value if np.isfinite(value) else 'NaN') for name, value in items]
                stats_jsonl.write('{' + ', '.join(items) + '}\n')
                stats_jsonl.flush()

            # W&B logging (rank 0 only).
            if wandb_run is not None:
                grid_np = None
                if ema is not None:
                    ema_model = ema.get()
                    if isinstance(ema_model, list):
                        ema_model = ema_model[0][0]
                    ema_model.eval()
                    grid = monitoring.generate_sample_grid(
                        ema_model, encoder, sampler_kwargs,
                        n_samples=16,
                        label_dim=model.label_dim,
                        # Cycle the seed by status-tick index so consecutive
                        # ticks use different noise/labels but every 20 ticks
                        # we revisit the same ones (handy for visual diffs).
                        seed=(state.cur_nimg // status_nimg) % 20,
                        device=device,
                    )
                    grid_np = grid.permute(1, 2, 0).cpu().numpy()

                # main_metrics: training loss + per-representation Frechet
                # distances FD_phi (and, once a validation normalizer is
                # available, FDr_phi and FDr^K).
                main_metrics = {
                    'loss': step_stats.get('loss', float('nan')),
                    'lr': step_stats.get('lr', float('nan')),
                    'grad_norm': step_stats.get('grad_norm', float('nan')),
                }
                for name in loss_fn.feature_extractor_names:
                    main_metrics[f'FD_{name}'] = step_stats.get(f'fd/{name}', float('nan'))

                metrics = {
                    'clip_coef': step_stats.get('clip_coef', float('nan')),
                    'sec_per_tick': sec_per_tick,
                    'sec_per_kimg': sec_per_kimg,
                }
                for name in loss_fn.feature_extractor_names:
                    metrics[f'FD_term_{name}'] = step_stats.get(f'fd_term/{name}', float('nan'))
                plot_caption = (
                    f"nimg: {state.cur_nimg}, "
                    f"nstep: {state.cur_step}, "
                    f"ntime: {dnnlib.util.format_time(state.total_elapsed_time)} "
                    f"({int(state.total_elapsed_time)}s)"
                )
                main_plots = {'samples': wandb.Image(grid_np, caption=plot_caption)} if grid_np is not None else None

                monitoring.log_to_wandb(
                    wandb,
                    cur_step=state.cur_step,
                    cur_nimg=state.cur_nimg,
                    elapsed_time=state.total_elapsed_time,
                    main_metrics=main_metrics,
                    metrics=metrics,
                    main_plots=main_plots,
                    plots=None,
                )

            # Update progress and check for abort.
            dist.update_progress(state.cur_nimg // 1000, total_nimg // 1000)
            if dist.should_stop() or dist.should_suspend():
                done = True

        # Compute eval metrics (FID / FD-DINOv2) on the current EMA model.
        # Runs on every rank because the feature accumulation is distributed,
        # but only rank 0 ends up with the final scalars and logs them to W&B.
        if (metrics_nimg is not None
                and (done or state.cur_nimg % metrics_nimg == 0)
                and state.cur_nimg != start_nimg):
            if ema is not None:
                ema_model = ema.get()
                if isinstance(ema_model, list):
                    ema_model = ema_model[0][0]
                ema_model.eval()

                metric_start = time.time()
                # Distinguish per-metric sample budgets in the log line.
                metric_names = list(metrics_kwargs['metrics'])
                fid_n = metrics_kwargs['num_samples']
                mind_n = metrics_kwargs.get('mind_num_samples', 5000)
                has_frechet = any(m in ('fid', 'fd_dinov2') for m in metric_names)
                has_mind = any(m in ('mind', 'mind_dinov2') for m in metric_names)
                samples_desc = []
                if has_frechet:
                    samples_desc.append(f'{fid_n} for FID/FD-DINOv2')
                if has_mind:
                    samples_desc.append(f'{mind_n} for MIND')
                dist.print0(f'Computing metrics ({", ".join(metric_names)}) on '
                            + ', '.join(samples_desc) + ' samples...')
                metric_results = evaluation.compute_metrics(
                    model=ema_model,
                    encoder=encoder,
                    sampler_kwargs=sampler_kwargs,
                    ref_path=metrics_kwargs['ref_path'],
                    num_samples=metrics_kwargs['num_samples'],
                    mind_num_samples=metrics_kwargs.get('mind_num_samples', 5000),
                    metrics=metrics_kwargs['metrics'],
                    max_batch_size=metrics_kwargs['max_batch_size'],
                    seed=0, # Fixed seed so each FID tick uses the same noise/labels
                    device=device,
                )
                metric_elapsed = time.time() - metric_start

                if dist.get_rank() == 0 and metric_results is not None:
                    msg = ', '.join(f'{k}={v:g}' for k, v in metric_results.items())
                    dist.print0(f'Metrics @ kimg {state.cur_nimg/1e3:.1f}: {msg} '
                                f'(took {metric_elapsed:.1f}s)')
                    if wandb_run is not None:
                        monitoring.log_to_wandb(
                            wandb,
                            cur_step=state.cur_step,
                            cur_nimg=state.cur_nimg,
                            elapsed_time=state.total_elapsed_time,
                            main_metrics=metric_results,
                            metrics={'metric_eval_sec': metric_elapsed},
                        )
                # Don't count the eval time as training time on the next tick.
                prev_status_time = time.time()

        # Save model snapshot.
        if snapshot_nimg is not None and state.cur_nimg % snapshot_nimg == 0 and (state.cur_nimg != start_nimg or start_nimg == 0) and dist.get_rank() == 0:
            ema_list = ema.get() if ema is not None else optimizer.get_ema(model) if hasattr(optimizer, 'get_ema') else model
            ema_list = ema_list if isinstance(ema_list, list) else [(ema_list, '')]
            for ema_model, ema_suffix in ema_list:
                data = dnnlib.EasyDict(encoder=encoder, dataset_kwargs=dataset_kwargs, loss_fn=loss_fn)
                data.ema = copy.deepcopy(ema_model).cpu().eval().requires_grad_(False).to(torch.float16)
                fname = f'model-snapshot-{state.cur_nimg//1000:07d}{ema_suffix}.pkl'
                dist.print0(f'Saving {fname} ... ', end='', flush=True)
                with open(os.path.join(run_dir, fname), 'wb') as f:
                    pickle.dump(data, f)
                dist.print0('done')
                del data # conserve memory

        # Save state checkpoint.
        if checkpoint_nimg is not None and (done or state.cur_nimg % checkpoint_nimg == 0) and state.cur_nimg != start_nimg:
            checkpoint.save(os.path.join(run_dir, f'training-state-{state.cur_nimg//1000:07d}.pt'))
            misc.check_ddp_consistency(model)

        # Done?
        if done:
            break

        # Evaluate FD-loss and accumulate gradients. `loss_stats` carries the
        # total loss plus the per-representation raw FD_phi and normalized
        # terms; we average them over accumulation rounds for logging.
        for k in list(step_stats.keys()):
            if k == 'loss' or k.startswith('fd/') or k.startswith('fd_term/'):
                step_stats[k] = 0.0
        step_stats.loss = 0.0
        batch_start_time = time.time()
        misc.set_random_seed(seed, dist.get_rank(), state.cur_step)
        optimizer.zero_grad(set_to_none=True)
        for round_idx in range(num_accumulation_rounds):
            with misc.ddp_sync(ddp, (round_idx == num_accumulation_rounds - 1)):
                images, labels = next(dataset_iterator)
                images = encoder.encode_latents(images.to(device))

                fd_loss, loss_stats = loss_fn(model=ddp, images=images, labels=labels.to(device))

                training_stats.report('Loss/loss', loss_stats['loss'])
                for k, v in loss_stats.items():
                    step_stats[k] = step_stats.get(k, 0.0) + float(v) / num_accumulation_rounds

                loss = fd_loss * (loss_scaling / num_accumulation_rounds)
                loss.backward()

        # Run optimizer and update weights.
        lr = dnnlib.util.call_func_by_name(cur_nimg=state.cur_nimg, batch_size=batch_size, **lr_kwargs)
        training_stats.report('Loss/learning_rate', lr)
        for g in optimizer.param_groups:
            g['lr'] = lr

        # Unscale the gradients
        inv_scale = 1 / loss_scaling
        for param in model.parameters():
            if param.grad is not None:
                param.grad.mul_(inv_scale)

                if force_finite:
                    torch.nan_to_num(param.grad, nan=0.0, posinf=0.0, neginf=0.0, out=param.grad)

        # Clip gradients. A value of `max_clip_norm <= 0` (or None) disables
        # clipping but we still compute the grad norm for logging by passing
        # max_norm=inf (the in-place rescale becomes a no-op).
        clip_norm = max_clip_norm if (max_clip_norm is not None and max_clip_norm > 0) else float('inf')
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
        clip_coef = min(1.0, clip_norm / (grad_norm.item() + 1e-12))

        optimizer.step()

        step_stats.lr = lr
        step_stats.grad_norm = grad_norm.item()
        step_stats.clip_coef = clip_coef

        # Update EMA and training state.
        state.cur_nimg += batch_size
        state.cur_step += 1
        if ema is not None:
            ema.update(cur_nimg=state.cur_nimg, batch_size=batch_size)
        cumulative_training_time += time.time() - batch_start_time

    if dist.get_rank() == 0 and wandb_run is not None:
        wandb.finish()

#----------------------------------------------------------------------------
