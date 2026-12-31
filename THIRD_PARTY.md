# Third-Party Components

## Pretrained Feature Extractors (downloaded at runtime, not included)

### Phikon-v2
- Repository: https://huggingface.co/owkin/phikon-v2
- File: `model.safetensors` (1,213,455,560 bytes)
- Locked SHA-256: `261ae680fa699b3b951597fd57aa19c02ef735805acb104b93af69b36d928569`
- Project: Owkin Phikon-v2 (DINOv2 ViT-L/16 pathology foundation model)
- License: Owkin non-commercial research license (see https://huggingface.co/owkin/phikon-v2).
- Usage: frozen feature extractor for KID evaluation in `eval_pkg/extractors.py`.

### Inception-v3
- Source: `torchvision.models.inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)`
- License: BSD-3-Clause (`torchvision`).
- Usage: frozen 2048-D feature extractor for secondary KID evaluation.

## Re-implemented Generator Architectures

No third-party source files are vendored in this repository. Standalone inference definitions in `eval_pkg/generators.py` match the exported `state_dict` layouts of the sibling training repositories:

| Architecture | Reference | License of reference |
|---|---|---|
| Proposed ResNet-9 (`BlurPool`, `BatchNorm2d`, bilinear `UpBlock`) | Park et al., ECCV 2020; Zhang, ICML 2019 | BSD-2-Clause |
| CUT / GcGAN ResNet-9 (antialias `Downsample`/`Upsample`, `InstanceNorm2d`) | https://github.com/taesungp/contrastive-unpaired-translation | BSD-2-Clause |
| CycleGAN ResNet-9 (`ConvTranspose2d`, `InstanceNorm2d`) | https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix | BSD-3-Clause |

## Python Dependencies

All packages are pinned in `requirements.lock` and retain their respective licenses:

| Package | License |
|---|---|
| PyTorch, torchvision | BSD-3-Clause |
| NumPy | BSD-3-Clause |
| Pillow | MIT-CMU |
| safetensors, huggingface-hub, timm | Apache-2.0 |
| PyYAML | MIT |
| packaging | Apache-2.0 / BSD-2-Clause |
