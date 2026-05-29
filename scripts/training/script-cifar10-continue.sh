export NCCL_NET=Socket
export NCCL_SOCKET_IFNAME=lo
export NCCL_IB_DISABLE=1

# Resume an FD-loss post-training run. Point --outdir at the existing
# timestamped run directory (which contains training-state-*.pt). Do NOT pass
# --pretrained-pkl when resuming; weights and EMA moments come from the
# checkpoint.
torchrun --standalone --nproc_per_node=2 train.py \
    --outdir=training-runs/cifar10-fdloss/<run-dir> \
    --data=datasets/cifar10.zip \
    --preset=fd-cifar10 \
    --lr=1e-5 \
    --feature-extractors=inception \
    --fd-ref=fid-refs/cifar10-fdloss.pkl \
    --batch-size=256 \
    --max-batch-gpu=128 \
    --no-fp16 \
    --status=20Ki \
    --snapshot=256Ki \
    --checkpoint=512Ki
