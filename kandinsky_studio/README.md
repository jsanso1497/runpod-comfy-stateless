# Kandinsky Restoration Studio

Dedicated source candidate for high-quality local image/video restoration on an A100 80GB. Start with [the repository guide](../KANDINSKY_STUDIO_START_HERE.md). This directory is its own Docker build context and does not modify any other workspace.

The local-only update installer adds this directory, the top-level guide, and one manual GitHub Action. Source/model provenance is in [SOURCES.md](SOURCES.md). Delivered test results are in [VALIDATION_REPORT.md](VALIDATION_REPORT.md).

Developer checks:

```bash
python3 kandinsky_studio/checks/check_static.py
OMP_NUM_THREADS=2 python3 kandinsky_studio/checks/check_media.py
```

The media tests need torch, numpy, Pillow, psutil and FFmpeg. In an already built image, `checks/check_live.py` needs a running authenticated ComfyUI and `COMFY_PASSWORD`; it checks actual installed schemas and queues CPU-only media utility graphs. It never claims to validate GPU restoration.
