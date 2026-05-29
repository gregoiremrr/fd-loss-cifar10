export NCCL_NET=Socket
export NCCL_SOCKET_IFNAME=lo
export NCCL_IB_DISABLE=1

# Precompute FD-loss reference statistics (mu_r, Sigma_r) for the training set
# in each representation space used by the FD-loss.
torchrun --standalone --nproc_per_node=2 compute_fd_ref.py \
    --data=datasets/cifar10.zip \
    --dest=fid-refs/cifar10-fdloss.pkl \
    --feature-extractors=inception,dinov2 \
    --max-batch-size=256
