# H3 A40 Identity Max: three reference-to-still workflows

This is an incremental update to the existing `h3_a40` image, based on the pinned repository sources at `53d53856132111b5e2e8b5968924f1754674f770`. It does not change authentication, model manifests, model downloads, existing workflows, or other workspaces. It does not push to GitHub.

## Workflows

Find the three new files in Workflows > 00_H3_A40_Identity after rebuilding and using the new image digest.

| Workflow | Required input | Default output | Starting reference settings |
| --- | --- | --- | --- |
| 07_H3_A40_Max_Video_Only | One video | 3 MP (1440 x 2176 approximately; exact aspect-rounded dimensions in report) | 5.2 s, 1 MP native cap |
| 08_H3_A40_Max_Photos_Only | 2-9 photos, including slot 1 | 4 MP | 2 MP/photo cap, start with 2-4 useful photos |
| 09_H3_A40_Max_Video_And_Photos | One video and 1-6 photos, including slot 1 | 3 MP | 5.2 s, 1 MP native cap; 1.5 MP/photo, start with 1-2 photos |

The default output aspect is 2:3, editable. MP controls use the existing binary-megapixel convention (1024 x 1024 pixels), and dimensions are rounded to multiples of 32. These are aggressive **starting proposals**, not measured A40 limits. Use 4 MP on video/hybrid only after a successful lower workload. Large numbers of images can consume more memory than larger output alone. No GPU benchmark or likeness guarantee is implied.

Photo slot 1 is the primary face; remaining slots are generic additional identity references. Use clear, consistent photos of one person; active photos are numbered in slot order. The prompt is fully editable; no enhancer is used. The photo-only graph has no video input and the video-only graph has no photo inputs. Hybrid requires both. Native video is the default, not a contact sheet. Optional keyframe mode is a deliberate fallback and uses image references instead of native video. The existing nine-picture total applies to keyframes plus photos.

## Long video

The video UI now permits up to 10 seconds. 5.2 s ordinarily supplies 124 frames at 24 fps. 10.0 s ordinarily supplies 226 frames after trimming to the native 17*n+5 grid (9.42 seconds of frames). Actual duration can be shorter if the source ends early. No audio processing, looping or invented frames is added. The existing decoder's 24 fps resampling remains in place.

For the three strict reference modes, the loader fits long native videos within 90% of its existing 2 GiB decoded float32 pixel guard. It uses the requested cap unless the clip needs a smaller canvas, and reports the requested and actual size. For 10 s and a 16:9 source, a 1 MP request is normally reduced to about 0.6 MP. Cropping can improve useful subject detail. This guard is for decoded pixels, **not** peak GPU memory or total host RAM. Older workflows retain the existing hard guard rather than the automatic fit.

## A40 tuning and validation

- Preserve INT8 HQ diffusion, INT8 32B encoder, FP16 video VAE, existing stage offloading, 2 GiB reserve, and one-frame output. No model substitution or extra model downloads.
- Keep standard H3 at 50 steps / ER-SDE / simple for quality comparisons. Eros Beta 7 Fix1 is still selectable, with its existing 8-step recipe; it is not assumed to give better likeness.
- Use the same seed and prompt for comparisons. Compare 5.2 s with 8 s and 10 s; compare output MP independently. Review actual image identity and anatomy against authorized original references, not just sharpness.
- Inspect encoding and rendering peak allocated and reserved CUDA bytes in the audit. These are PyTorch allocator measurements, not total device utilization; use `nvidia-smi` for whole-device observations. Encoding numbers belong to the original encode execution when reused from cache. Sampling reports include actual output size and runtime.
- If GPU memory is exhausted, reduce output by 0.5 MP, then reference count, reference size, or duration as necessary. Keep the 48 GB GPU with 128 GB host RAM and the existing 160 GB or greater persistent volume recommendation. More references are not automatically better. No silent precision fallback or automatic OOM retry is implemented.

## Install and run

From the repository terminal, run the provided installer. Review changes, commit locally, and push manually from GitHub Desktop. Run Actions > Build H3 A40 Identity Studio on the updated branch. Use the exact digest in the successful build summary; start a new build rather than rerunning an older commit. Keep existing RunPod ports/settings, authentication, and authorized model-license confirmation. Preserve persistent /workspace and verify its mount before deleting any old Pod.

Existing workflow files are not overwritten. The three new generated GUI/API files have unique filenames; saved personal copies are not modified. The installer refuses unrecognized changes and supports a dry run.

The installer adds regression checks to the existing CPU/schema test pipeline. It does not build a container or run on an A40; actual GPU capacity, performance and image likeness are unqualified until a real generation succeeds. The goal is to make a high-quality, adjustable starting point rather than claim a fixed maximum.
