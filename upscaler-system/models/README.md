# Models

This directory holds the AI upscaler and face restoration weights.  The app
will not start (or will run at very low quality) without them, so download
the files you need before launching.

## Required - Real-ESRGAN weights

| File | Used for | Download |
| --- | --- | --- |
| `RealESRGAN_x4plus.pth` | General photo / video upscaling (4x) | https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth |
| `RealESRGAN_x4plus_anime_6B.pth` | Anime / illustration upscaling (4x) | https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth |

Quick setup (Linux / macOS / Git Bash on Windows):

```bash
mkdir -p models
wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth \
     -O models/RealESRGAN_x4plus.pth
wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth \
     -O models/RealESRGAN_x4plus_anime_6B.pth
```

## Optional - GFPGAN (face enhancement)

Drop `GFPGANv1.4.pth` into this folder to enable the **Face Enhancement**
checkbox in the UI.  Download:

```
https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth
```

## Optional - other specialised models

The same folder layout works for any Real-ESRGAN compatible `.pth` -
just point `model_path` at it when constructing `AIUpscaler`.