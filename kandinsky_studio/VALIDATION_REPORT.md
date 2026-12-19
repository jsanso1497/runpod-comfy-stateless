# Validation report

Prepared December 19, 2026. Status: **integration source candidate, not GPU-certified**.

## Executed during preparation

| Suite | Checks | Result | Scope |
| --- | ---: | --- | --- |
| Static source and graph checks | 5 | Passed | Python syntax, immutable source pins, all 12 editable/API graph pairs, reciprocal links, cycles, precision defaults and gateway configuration |
| Native media and tensor utilities | 12 | Passed | Actual CPU PyTorch/FFmpeg frame extraction, bounded clip loading, 30-to-24 fps sampling, lower frame-rate preservation, audio, literal cropping, PNG comparison, MP4 export, RGB-lossless FFV1 round trip, traversal rejection and RAM guard |
| Gateway and local guide | 6 | Passed | Production Nginx configuration with paths/ports substituted and a mock upstream: authentication, no-cache headers, host/protocol forwarding, static files, range downloads, plus desktop/mobile guide rendering from supplied HTML in Chromium |
| Local installer safety | 10 | Passed | Dry run, additive install, unchanged existing workspaces and index, idempotency, conflict preflight, wrong repository rejection, symlink rejection, archive hash rejection, SSH origin support, subdirectory rejection and rollback on simulated failure |

**33 tests passed.** Several test methods contain multiple assertions and cases. All 12 workflow graphs were checked, not only one sample. The installer rollback and conflict checks used disposable local repositories; they did not touch the user's repository or contact GitHub.

The real Nginx HTTP checks used a mock upstream, not ComfyUI. Chromium rendered the supplied guide HTML directly; browser navigation to local HTTP/file URLs was blocked by this environment's browser policy. Desktop and 390-pixel mobile widths had no horizontal overflow. This is not an authenticated end-to-end ComfyUI browser test.

## Included build gates, not executed here

The new manual GitHub Action builds the CUDA image, checks package resolution, starts the actual pinned ComfyUI in CPU mode behind the production gateway, validates every API workflow against installed node schemas, uploads a synthetic video, queues a real CPU-only media graph, and checks authenticated downloads/range requests. Publication occurs only after those checks pass. The action writes the resolved model revisions and installed Python package list to its validation artifact.

## Not verified in this environment

Docker image build/publication, actual upstream custom-node imports, downloading the model weight files, CUDA inference, A100 peak VRAM and host RAM, original-versus-restored perceptual/identity quality, and RunPod external HTTPS routing were not executed here. Docker was unavailable, and direct upstream source downloads from the runtime were unavailable. Source and node interfaces were inspected through read-only GitHub tools.

A successful CPU build does not certify GPU restoration. Run one native-size image and one short 33-frame 2x video-to-still test on the actual A100 before extending resolution/duration or relying on the workspace. Keep the original media and reject outputs that change facial features.

## Remote changes

No user repository files were changed remotely. No Git commit, Git push, Docker publication or GitHub Actions run was initiated. The delivery is a local installer and an inspectable source archive.
