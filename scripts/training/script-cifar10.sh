# /etc/nccl.conf on GCE Deep Learning VMs forces NCCL_NET=gIB, which is
# Google's GPUDirect-RDMA networking stack for A3/H100 instances. On A2/A100
# (or any single-node run) gIB has no fabric to talk to and fails to init.
# Override here to use the built-in Socket transport for the control plane;
# NCCL still uses NVLink/P2P for actual GPU<->GPU traffic.
export NCCL_NET=Socket
export NCCL_SOCKET_IFNAME=lo
export NCCL_IB_DISABLE=1

# FD-loss post-training of a pretrained CIFAR-10 base generator as a 1-NFE
# generator. --batch-size is the global batch; --max-batch-gpu caps the
# per-GPU batch (the loop does gradient accumulation across the difference).
# --lr selects the learning rate (1e-6 for one-step bases, 1e-5 for a
# repurposed multi-step base). --feature-extractors picks the representation
# space(s): inception, dinov2, or both.
torchrun --standalone --nproc_per_node=2 train.py \
    --outdir=training-runs/cifar10-fdloss \
    --data=datasets/cifar10.zip \
    --preset=fd-cifar10 \
    --pretrained-pkl=/home/gregoiremourre/model-snapshot-0081788-0.100.pkl \
    --lr=1e-5 \
    --feature-extractors=inception \
    --fd-ref=fid-refs/cifar10-fdloss.pkl \
    --batch-size=256 \
    --max-batch-gpu=128 \
    --no-fp16 \
    --status=20Ki \
    --snapshot=256Ki \
    --checkpoint=512Ki \
    --metrics=256Ki \
    --metric-names=fid \
    --metric-num-samples=10000 \
    --metric-ref=fid-refs/cifar10.pkl \
    --metric-batch-size=256
