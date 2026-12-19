# Kandinsky Restoration Studio

A separate, additive workspace for `jsanso1497/runpod-comfy-stateless` and an A100 SXM 80GB. Existing Qwen, H3, SeedVR2 and other workspaces are not edited. This is an integration source candidate, not a GPU-certified release.

## Apply on your computer

Save `Kandinsky_Studio_Update.py` in Downloads. Open a terminal in the existing repository and run:

```bash
python3 ~/Downloads/Kandinsky_Studio_Update.py --repo "$PWD" --check
python3 ~/Downloads/Kandinsky_Studio_Update.py --repo "$PWD" --apply
```

The installer uses only Python's standard library. It verifies the repository, checks every payload hash and refuses to overwrite a different existing file. It does not fetch, pull, stage, commit or push. Review changes in GitHub Desktop, commit, and use **Push origin** there.

## Build the RunPod image

After your manual push, open GitHub Actions and run **Build Kandinsky Restoration Studio**. It builds this workspace only, checks actual node imports and schemas, runs CPU media/authentication checks, then publishes a separate container tag. It does not download the AI weights into the image.

Use the exact `ghcr.io/...@sha256:...` reference printed in the successful action's summary. The tag `ghcr.io/jsanso1497/runpod-comfy-stateless:kandinsky-studio-bf16` is created only after a successful build; this delivery does not establish that it already exists. For a private package, configure RunPod's registry credentials or explicitly make that package public.

## RunPod template

| Setting | Value |
| --- | --- |
| GPU | NVIDIA A100 SXM 80GB |
| System RAM | Prefer at least 128GB for video; larger clips may need more |
| Container disk | 80GB recommended starting allocation |
| Persistent volume | 200GB recommended starting allocation, mounted at `/workspace` |
| HTTP port | `8188` only |
| Container start command | Leave blank |
| Login username | `workbench` |

Disk/RAM values are conservative planning allowances, not measured inference requirements. The complete video process has host-memory and activation costs beyond weight size. Start with the supplied short clips.

Environment variables:

```text
COMFY_PASSWORD={{ RUNPOD_SECRET_comfy_password }}
HF_TOKEN={{ RUNPOD_SECRET_hf_token }}
KS_PREFETCH=both
```

`COMFY_PASSWORD` must be at least 16 characters. HF_TOKEN is optional for public model access; it is not a paid inference API key. No other model family, text encoder, prompt enhancer, face generator or Jupyter server is added. No processing calls go to a hosted inference API. The pod downloads code at image build and weights at first startup.

Open RunPod's **HTTPS** proxy for HTTP 8188 in its own tab. Do not expose internal ComfyUI port 8189. Basic authentication is used only behind HTTPS. The gateway applies no-cache headers to authentication responses as well as successful responses. No unauthenticated fallback is provided.

On first startup, `/startup.html`, `/status.json` and `/startup.log` show progress. Model downloads happen before ComfyUI is exposed as ready. Downloaded weights, inputs, outputs and saved personal workflows live under `/workspace/kandinsky-studio`; retain the volume to keep them.

## Models and quality defaults

**Image:** official Kandinsky ImageSR 2.0 Original 4B, full BF16 bundle and full VAE, pinned to the official baked-modulation revision. Native-size, 2x and 4x restoration. Creativity defaults to 1, with a separate 0/1/2 comparison. Compilation, acceleration, quantization and the tiny TAEF1 autoencoder are off in quality workflows. The optional accelerated workflow uses the same 4B weights and full VAE, not the smaller Flash 2B model.

**Video:** official Kandinsky 6.0 VSR 2.0 distilled-two-step BF16 bundle, with the matching KVAE and latent upscaler. The original trained two-step schedule is retained. Tile batch size 1; overlap 0.25; native attention; sparse NABLA off. The video bundle's exact revision is resolved at image build and recorded in `resolved-models.json`; pod startups reuse that immutable revision.

The original full-precision models are the quality baseline, not a claim that they outperform every alternative on every face. AI reconstruction can invent plausible pores, eyelashes and features. Compare likeness against the original.

## Workflows

Open **Workflows > 00_Kandinsky_Studio_v1.0.0**. Or use **Kandinsky guide** in the bottom-right corner to download a JSON and drag it into ComfyUI. Factory files are copied once into a versioned folder; your own saved workflows are not overwritten.

| File prefix | Purpose |
| --- | --- |
| 00 | Original-size image restoration, low creativity |
| 01 | 2x image restoration and source-size comparison |
| 02 | Advanced 4x image restoration |
| 03 | Compare independent creativity 0 / 1 / 2 outputs |
| 04 | Restore a short video, then save a selected original/restored still pair |
| 05 | 2x video restoration, downsampled back to source dimensions |
| 06 | Full 2x video restoration with audio |
| 07 | Advanced 4x video restoration, shorter default clip |
| 08 | Non-AI contact sheet to choose a working clip frame |
| 09 | Extract one original-video frame and run ImageSR on it |
| 10 | Optional accelerated original 4B image comparison |
| 11 | Extract and save an original frame, no AI |

The corresponding native API exports are in `kandinsky_studio/api_workflows`. Their sample image/video filenames are placeholders: use your uploaded input filename before queueing an API export.

### Best first test for your 1920 x 1080 source

With only the still, use **00** first, then **03**, then **01**. A 2x output is 3840 x 2160; a 4x output is 7680 x 4320. Larger is not necessarily more faithful. Avoid running restorations sequentially on an already restored result.

With the original video, use **08** to inspect the target moment, then **04** with the same start time. Click **Upload video** on the loader. The standard starting clip is 33 working frames, around 1.4 seconds at 24 fps. The frame-pair node selects working frame 16 by default. Move the clip start time so the desired moment is near the center, and adjust the frame index after viewing the contact sheet. Use 65 or 121 frames only after the short test works.

**05** is not native 1x VSR: it runs 2x restoration and ordinary downsampling. All 04-07 presets allow a literal crop before inference, disabled by default. This is useful for a small subject within a large frame. Crop coordinates must fit the input. There is no automatic face replacement or identity reference model.

### Timing, frame limits and output

The official VSR pipeline samples toward at most 24 fps and aligns lengths to `4n+1`, capped at 361 frames, approximately 15 seconds. This package uses a bounded loader before the model so a long uploaded video is not decoded entirely into RAM. It is not an unlimited-length video renderer, and it does not preserve 30/60 fps. There is no motion interpolation. Variable-frame-rate sources are sampled to a constant-rate working clip.

The `frame_index` in the video-to-still workflow is relative to the working clip. The exact extractor in 09/11 uses zero-based frames in the original video. They are not interchangeable indices.

The video output node must receive the VSR frame-rate and audio outputs together. MP4 output is high-quality H.264 CRF 14 with AAC audio. FFV1 MKV preserves the restored 8-bit RGB frame values losslessly, with decoded PCM audio. Audio is trimmed and re-encoded, not stream-copied bit-for-bit. The package rejects HDR transfer functions and does not claim a color-managed HDR/log workflow.

PNG stills are saved before any video re-encoding. Comparison folders include the original-size original, full-size restored PNG, workflow settings, and `compare.html`. Only the comparison reference is resized. Open outputs via the node's **Open saved result** button or the guide's **Saved results** link.

## Memory, models and recovery

An A100's 80GB VRAM does not guarantee every 8K video or 361-frame run will fit. Host-RAM checks can stop obviously excessive requests, but are not a complete CUDA memory predictor. On an out-of-memory error, reduce the clip length, use a crop, or use the image workflow. Keep tile batch size 1. Do not increase the distilled model's step count as a quality trick.

If changing scale manually, change the VSR scale, latent-upscaler target scale and memory-guard scale together. Prefer the supplied matching presets. 2.25x remains available in the official node but is not a custom preset here.

Model preparation modes are `both`, `image`, `video`, or `none`; use `both` for all included workflows. For an intentional later download from the pod terminal:

```bash
python /opt/kandinsky-studio/runtime/prefetch.py both
```

Then restart the pod to refresh model selectors. Do not modify the model folder layout or remove the JSON configuration files next to the video weights. Do not individually update custom nodes while validating this pinned workspace.

## Validation status

See `kandinsky_studio/VALIDATION_REPORT.md`. Local static and CPU utility tests do not certify a Docker image, actual CUDA inference, A100 peak memory, external RunPod login behavior or facial fidelity. The new GitHub Action adds installed-package, real ComfyUI, native media and authenticated HTTP checks before publication. A representative image/video inference still needs to run on your actual pod.

No remote repository changes, commits, container builds or pushes were performed during preparation of this update.
