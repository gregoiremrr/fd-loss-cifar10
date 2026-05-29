"""Frozen, differentiable feature extractors phi(.) for FD-loss.

Each extractor maps a batch of generated images in [0, 1] (NCHW, 3 channels,
float) to a (N, feature_dim) feature tensor, with gradients flowing back to
the input. The backbones are frozen (requires_grad_(False)) -- only the
generator receives gradients -- but we deliberately do NOT use no_grad /
inference_mode so the input can be optimized.

These mirror the representation models used in the FD-loss paper:
  - Inception-v3 (2048-d global pool, the standard FID Inception).
  - DINOv2 ViT-L/14 (1024-d CLS token).

The same extractors are used both to compute the reference statistics
(mu_r, Sigma_r) offline and to compute FD_phi during training, so the logged
FD values are self-consistent.
"""

import torch
import torch.nn.functional as F
from torch_utils import misc

#----------------------------------------------------------------------------

class FeatureExtractor(torch.nn.Module):
    name = None
    feature_dim = None

    def forward(self, images01):  # (N, 3, H, W) in [0, 1] => (N, feature_dim)
        raise NotImplementedError

#----------------------------------------------------------------------------
# Inception-v3, the standard FID feature space (2048-d global pool). We use the
# pytorch-fid port, which carries the original "2015-12-05" FID weights and is
# fully differentiable. Input is expected in [0, 1]; the module resizes to
# 299x299 and maps to [-1, 1] internally.

class InceptionFeatureExtractor(FeatureExtractor):
    name = 'inception'
    feature_dim = 2048

    def __init__(self):
        super().__init__()
        from pytorch_fid.inception import InceptionV3
        self.model = InceptionV3([3], resize_input=True, normalize_input=True)
        self.model.eval().requires_grad_(False)

    def forward(self, images01):
        feat = self.model(images01)[0]   # (N, 2048, 1, 1)
        return feat.flatten(1)

#----------------------------------------------------------------------------
# DINOv2 ViT-L/14 (1024-d CLS token). Same backbone as the eval-time
# DINOv2Detector, loaded via torch.hub.

class DINOv2FeatureExtractor(FeatureExtractor):
    name = 'dinov2'
    feature_dim = 1024

    def __init__(self, resolution=224):
        super().__init__()
        import warnings
        warnings.filterwarnings('ignore', 'xFormers is not available')
        import dnnlib
        torch.hub.set_dir(dnnlib.make_cache_dir_path('torch_hub'))
        self.resolution = int(resolution)
        self.model = torch.hub.load('facebookresearch/dinov2:main', 'dinov2_vitl14',
                                    trust_repo=True, verbose=False, skip_validation=True)
        self.model.eval().requires_grad_(False)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))

    def forward(self, images01):
        x = F.interpolate(images01, size=(self.resolution, self.resolution),
                          mode='bicubic', align_corners=False, antialias=True)
        x = (x - self.mean) / self.std
        return self.model(x)   # (N, 1024) CLS token

#----------------------------------------------------------------------------

_EXTRACTORS = {
    'inception': InceptionFeatureExtractor,
    'dinov2': DINOv2FeatureExtractor,
}

def build_feature_extractor(name):
    if name not in _EXTRACTORS:
        raise ValueError(f'Unknown feature extractor "{name}" (choices: {sorted(_EXTRACTORS)})')
    return _EXTRACTORS[name]()

#----------------------------------------------------------------------------
