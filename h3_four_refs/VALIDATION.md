# Validation scope

Prepared December 27, 2026.

## Completed locally

44 CPU contract tests passed. Coverage includes the four labels and ordering,
optional blank slots, invalid/missing/animated references, path and symlink
rejection, reference checksums, snapshot reuse, changed-file rejection, separate
native image routing, workflow recovery, review/retry/continuation and unchanged
legacy single-reference worker generation.

The original disk-chain source fixture is byte-exact against Git blob
`127988c0a310265913d52d38b67c7a8a6b5cf6cc`. The transformed worker function is compared
with the original for first and continuation chunks at three retry indices.
Non-reference nodes remain equal. Controller integration executes the transformed
controller with real temporary configs/snapshots and a fake generation client;
video/media operations and model execution are explicitly mocked.

Python source was parsed/compiled and the GitHub Action YAML was parsed. The
installer is tested separately for preflight, application, idempotency, rollback,
conflict refusal, wrong baseline refusal and symlink safety. Verification logs are
included in the downloadable source bundle.

## Required in the new GitHub Action before publication

Resolve the known working base tag to an immutable digest. Verify actual installed
source hashes and retained startup fix. Build the new image. Test actual worker
recipes, all four reference selectors, resume/repeat workflows, prompt routing,
changed-reference refusal and fresh/existing workspace setup. Execute the pinned
native conditioning method with CPU encoder/resizer test doubles to confirm four
separate images reach both conditioning payloads while source video remains.

Start actual ComfyUI on CPU and check custom-node registration and Relay socket
contracts. Retain actual PyAV history/timing/audio, restart recovery and preview
checks. Export all provenance before publishing a separate container tag.

These build gates are configured but have not been run while authoring this
package. No Docker daemon or network access to the registry was available in the
local authoring environment.

## Not established by this package

Four-reference GPU inference, peak memory, runtime, facial likeness, transition
quality, model use of conflicting references, native 4K generation and pixel-exact
opening-frame anchoring. The original single-reference build was reported working
by James; that does not certify the new four-reference version. Start with a short
reviewed generation on the new image.
