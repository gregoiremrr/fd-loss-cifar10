# 1-NFE generation from an FD-loss post-trained model, then FID / FD_dinov2.
# Point --model (or the preset) at a snapshot from your FD-loss run.
torchrun --standalone --nproc_per_node=1 generate_images.py \
	--outdir=out/fdloss-cifar-10-1step \
	--subdirs \
	--seeds=0-49999 \
	--preset=fdloss-cifar-10-1step \
	--max-batch-size=2048 \
	--encoder-batch-size=2048

python calculate_metrics.py calc \
    --images=out/fdloss-cifar-10-1step \
    --ref=fid-refs/cifar10.pkl \
    --metrics=fid,fd_dinov2 \
    --max-batch-size=512
