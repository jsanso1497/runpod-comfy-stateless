# H3 Four Reference Chain

This is an additive update for `jsanso1497/runpod-comfy-stateless`. It extends the
startup-fixed H3 image at commit `b7771295cad85a07e0db7e87afbc2adbbb21295b`, which
James reported working well. The original image tags, source folders and workflows
are retained. This update does not install a different model or prompt enhancer.

## Install locally

Save `H3_Four_Reference_Update.py` into Downloads. Open a terminal in the existing
repository and run:

```bash
python3 "$HOME/Downloads/H3_Four_Reference_Update.py" --check &&
python3 "$HOME/Downloads/H3_Four_Reference_Update.py" --apply
```

Review the added files in GitHub Desktop, commit, and use **Push origin** there.
The installer does not fetch, pull, stage, commit, push, launch an Action or edit
RunPod. It refuses conflicting files and supports `--rollback` for unmodified
files added by this package. Do not rerun an older update installer afterward.

## Build

After the manual push, run **Actions > Build H3 Four Reference Chain > Run workflow**
on `main`. This is a NEW action, not another refresh of the original image.

The action pulls the known startup-fix image, resolves its exact registry digest,
and verifies the installed source hashes before applying the reference extension.
It retains the existing BF16 weights, encoder, VAEs, matched adapters, sampler,
24 fps source timing and 18-frame continuation. Publication is blocked until the
new CPU checks and inherited schema/media/recovery checks pass.

Use the exact `ghcr.io/...@sha256:...` image reference printed by the successful
Action. The new tags are `h3-swap-four-refs` and `h3-swap-four-refs-<commit>`.
These tags do not exist merely because this package was supplied. No build or
publication was performed while creating this download.

## RunPod

Keep the working A100 SXM 80GB setup, environment variables, HTTP 8188, password,
and `/workspace` volume. Change only the container image after the build passes.
Keep start-command and entrypoint overrides blank. No new model files are required.
Do not run two Pods against the same writable workspace at the same time.

Keep the old image reference for rollback. Finish incomplete old runs with their
original image. Use a NEW run name for this image; existing engine checks prevent
mixing different builds in an unfinished chain. Do not delete your persistent volume.

## Open the new workflow

In ComfyUI:

```text
Workflows > H3_Character_Replacement_2026-12-25.1_ECONOMY
          > 03_Four_Reference_Continuation_Chain
```

The folder keeps the inherited release name intentionally. The new filename is
separate from the working single-reference workflows. Do not use the older
`00_START_HERE_Swap_Preview` to test four references; it remains a single-reference
preview. The first chunk of workflow 03 is the four-reference test.

Upload the source video and reference images into `/workspace/input` through
`/files/`, then refresh ComfyUI's file lists. Select:

| Slot | Label | Required |
| --- | --- | --- |
| Image 1 | Face reference | Yes |
| Image 2 | Additional reference of the character | No |
| Image 3 | Additional reference of the character | No |
| Image 4 | Additional reference of the character | No |

Image 1 supplies facial identity. Images 2-4 have no fixed body, wardrobe, profile
or rear-view assignments. They are views/details of the same replacement character.
The edited first frame may occupy any additional slot. Use `(none)` for unused
additional slots. Do not combine photographs into a collage.

Every supplied image is routed separately through native H3 reference conditioning
in EVERY generation chunk and EVERY retry. Source video supplies the performance
and scene; accepted generated history supplies transition context. No extra first-
frame or pose guide is inserted.

The native Picture tags are consecutive among supplied images. For example,
when Images 1 and 4 are populated, they become Picture 1 and Picture 2. Saved
metadata retains the original UI slot and the native tag. The automatic prompt
uses that mapping; optional text must not refer to a missing Picture tag.

## First test, then continue

Use a new run name such as `four_refs_01`. Keep the currently successful settings:
resolution **768**, window **124**, selection **largest** for the one person, and
**Review every chunk**. Leave the model, seed and mask settings as in the successful
comparison. Additional instructions can be blank; the reference prompt is automatic.

Set Duration to the full length you intend to process before starting. The first
roughly five-second window pauses for review. The supplied factory defaults to a
10-second test, allowing one transition to be evaluated without committing to a
long run. Queue ONCE, then use the same review page:

```text
https://YOUR-POD-ID-8188.proxy.runpod.net/_swap/chain
```

Inspect the first candidate, then use **Approve candidate and continue**, or
**Retry candidate** to regenerate only that candidate. The original review actions
and saved accepted chunks are retained. The inherited Auto check + retry option
still exists; the supplied factory deliberately starts in review-every-chunk mode.

Do not change references, duration, prompt or generation settings on a saved run.
Start a new run name when changing them. The update stores a checksum for every
reference, snapshots the files, and checks those snapshots before every queued job.
Changed/missing originals or snapshots cause a clear error rather than silent
reference loss or mixed-identity continuation.

## Limits and validation

The source may be 4K, but native generation remains at the existing 768 or 480
setting. Native 4K output and pixel-locking the supplied edited first frame are NOT
added. Four-reference appearance assignments are prompt-directed, not separate
regional identity strengths. The trained swap adapter may not use every reference
perfectly; a visual comparison is still required.

Additional references increase conditioning work. The four-reference version has
not been GPU-benchmarked here, and A100 memory/speed/likeness are not certified.
Start with the short review test. Keep reference sizing at the inherited `match`
setting; no automatic lower-precision fallback is introduced.

See `h3_four_refs/VALIDATION.md` for the exact test scope. Local checks cover source
patching, reference order/roles, snapshots, mocked generation jobs, retries,
continuation/recovery and installer safety. The GitHub Action runs installed-image
CPU checks before publishing. No GPU/model execution has been claimed for this
new version.
