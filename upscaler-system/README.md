# 🚀 AI Super Upscaler

A production-ready, free, open-source AI upscaler that rivals Topaz Video /
Photo AI in quality while keeping the workflow simpler and more transparent.

## ✨ Highlights

| Feature | Implementation |
| --- | --- |
| 8K upscaling | Real-ESRGAN (`RealESRGAN_x4plus.pth`) + post-processing |
| Anime mode | `RealESRGAN_x4plus_anime_6B.pth` (6 RRDB blocks, 4x) |
| Face restoration | GFPGAN hook (optional) |
| Anti-flicker video | `vs_temporalfix` (VapourSynth + TensorRT) with a portable 3-tap numpy fallback (0.15 / 0.7 / 0.15 weighted average) |
| GPU acceleration | PyTorch CUDA, FP16 by default, tiled processing for big frames |
| "Topaz" look | Unsharp mask + warm tint post-processing pass |
| Live preview | Gradio `change` events re-run the pipeline on every slider tick |
| Side-by-side | `gr.ImageSlider` for before / after comparison |

## 📁 Project layout

```
upscaler-system/
├── app.py                     # Main Gradio UI entry point
├── core/
│   ├── __init__.py
│   ├── upscaler.py            # Real-ESRGAN wrapper (AIUpscaler)
│   ├── image_processor.py     # Image enhancement pipeline
│   ├── video_processor.py     # Video pipeline with temporal smoothing
│   └── postprocess.py         # ImageEnhancer (the "Topaz glow")
├── models/
│   └── README.md              # Where to download the .pth weights
├── utils/
│   ├── __init__.py
│   ├── ffmpeg_utils.py        # FFmpeg wrappers
│   └── temporal_fix.py        # vs_temporalfix + numpy fallback
├── static/
│   └── style.css              # Premium dark theme
├── requirements.txt
└── README.md
```

## 🛠️ Installation

### 1. System dependencies

- **Python 3.10+**
- **FFmpeg** on PATH (`ffmpeg`, `ffprobe`)

### 2. Choose your backend

Pick the option that matches your hardware:

**A) NVIDIA GPU (CUDA) — fastest**
```bash
pip install -r requirements.txt
```

**B) Intel UHD / AMD integrated GPU (DirectML) — good speed on Windows**
```bash
# Requires Python 3.10 or 3.11 (not 3.12+)
pip install -r requirements.txt
pip install torch-directml
```
The upscaler will auto-detect DirectML and prefer it over CPU.

**C) CPU — always works, slower**
```bash
pip install -r requirements.txt
```

### 3. Model weights

See `models/README.md`.  At minimum you need
`RealESRGAN_x4plus.pth` for general use.  Anime and GFPGAN are optional.

## 🚀 Run

```bash
python app.py
```

Then open <http://localhost:7860>.

## 🧩 Architecture notes

- **No flicker.**  Real-ESRGAN is per-frame, so naive frame-by-frame use
  shimmers.  We always run frames through a temporal smoothing pass before
  re-encoding.  On NVIDIA RTX cards use `vs_temporalfix` (VapourSynth +
  TensorRT); everywhere else the 3-tap numpy fallback runs out of the box.

- **Lazy model loading.**  The Real-ESRGAN weights are only loaded the
  first time you actually run the upscale, so the UI starts instantly.

- **Auto device detection.**  The upscaler tries CUDA → MPS → DirectML → CPU
  in priority order.  On CPU or DirectML, tiling is enabled by default (256px /
  512px tiles) to keep memory usage low and the UI responsive.

- **Audio round-trip.**  The source audio is extracted losslessly with
  `-c:a copy` and muxed back into the final video.

## 📜 License

MIT.  Built on top of [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN),
[GFPGAN](https://github.com/TencentARC/GFPGAN), and
[VapourSynth](https://www.vapoursynth.com/).