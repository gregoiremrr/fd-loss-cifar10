torchrun --standalone --nproc_per_node=1 generate_images.py \
	--outdir=out/fdloss-cifar-10-1step \
	--subdirs \
	--seeds=0-49999 \
	--preset=fdloss-cifar-10-1step \
	--max-batch-size=2048 \
	--encoder-batch-size=2048
