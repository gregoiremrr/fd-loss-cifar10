python calculate_metrics.py calc \
    --images=out/fdloss-cifar-10-1step \
    --ref=fid-refs/cifar10.pkl \
    --metrics=fid,fd_dinov2 \
    --max-batch-size=512
