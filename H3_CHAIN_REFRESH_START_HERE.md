# H3 Swap Chain Refresh

Prepared December 25, 2026 for `jsanso1497/runpod-comfy-stateless`.

This is the first, conservative update from the research: refresh the existing Akatz V1.5 BF16 economy chain to Relay 2.0.4. Geiru and CodecOPSD are NOT installed or silently mixed into the existing graph. This is a source candidate, not a GPU-certified release.

## Apply locally

Save `H3_Swap_Chain_Update.py` in Downloads. Open Terminal at the root of your existing repository:

```bash
python3 "$HOME/Downloads/H3_Swap_Chain_Update.py" --check
python3 "$HOME/Downloads/H3_Swap_Chain_Update.py" --apply
```

The installer needs Python 3.9 or newer and only its standard library. It is offline. It adds this guide, `h3_chain_refresh/`, and one new manual GitHub Action. It does not modify the existing `h3_character_swap/` source, other workspaces, existing build actions, credentials or model files. It does not fetch, pull, stage, commit or push. It refuses conflicting files and symlink destinations.

Review the new files in GitHub Desktop, commit there, then click **Push origin** yourself. A suggested commit summary is `Refresh H3 swap chain to Relay 2.0.4 with safe resume checks`.

## Build

After your manual push, open GitHub Actions and run **Build H3 Swap Chain Refresh**. The workflow is manual only.

The Action reads the exact H3 source tree from the existing repository's reviewed December 19 commit, creates an isolated temporary build context, and changes only the integration/runtime boundaries described below. It does not reset or rewrite your repository. Later unrelated changes to the repository cannot silently change this reviewed source baseline.

A successful Action publishes a separate container tag, `h3-swap-chain-refresh`, plus a commit-specific tag. Existing `h3-character-swap-economy`, full-BF16, H3 still, Qwen and restoration tags are not changed. **Use the exact image digest printed in the successful Action summary**, also saved in the `h3-swap-chain-refresh-build` artifact as `image-reference.txt`. This delivery does not establish that the image has already been built or published.

Publication is blocked until the inherited tests, actual installed-node/schema checks, synthetic PyAV media checks, Open workflow/restart check and tiny-preview decoder check succeed. Those checks do not perform H3 inference.

## Changes

* Relay 2.0.1 is replaced by the immutable Relay 2.0.4 source revision. PyAV 17.0.0 is explicitly included because the old integration did not install Relay's own dependency declaration.
* Automatic independent batches now record their engine build and refuse to resume an unfinished batch on a different build. The existing continuation runner already fingerprints the pin/model manifests; its algorithm remains unchanged.
* Three labeled shortcuts are added to a new versioned factory folder. Existing saved personal workflows are not overwritten.
* The image gate checks actual Relay socket names, 16-bit RGB continuation history, frame-exact source preparation, audio sample retention and overwrite refusal, not just whether node names exist.

Preserved: pruned BF16 Ref2VA, BF16 H3 reference encoder, the original video/audio VAEs, Akatz V1.5 plus its separate FL2V Turbo8 adapter at strength 1.0 each, 8 steps, `er_sde`, `normal`, CFG 1, normal stage offload, manual prompts, previews, authenticated file access and recoverable workflow metadata. No additional image/video model or prompt-enhancer download is added. The mandatory H3 reference encoder is not a prompt enhancer.

## RunPod

Keep the previous BF16 economy configuration. The existing target is one **A100 SXM 80GB**, not A100 40GB. The earlier planning allowances were about 125GB host RAM, 80GB container disk and a 300GB persistent volume at `/workspace`; these are not newly measured minimums. Retain a larger existing volume when necessary. Do not operate old and new Pods against the same writable workspace simultaneously.

Expose **HTTP 8188 only**. Leave TCP ports, start command and entrypoint overrides blank. Open the RunPod HTTPS proxy in its own browser tab. Login username: `workbench`.

Use the same environment rows:

```text
H3_SWAP_VARIANTS=akatz
H3_SWAP_PROMPT_ASSIST=0
H3_SWAP_DATA=/workspace
H3_SWAP_MAX_UPLOAD_MB=1024
H3_SWAP_SAVE_METADATA=1
H3_SWAP_PREVIEW_METHOD=taesd
H3_SWAP_FILE_BROWSER=1
H3_SWAP_FILES_BACKEND=builtin
WB_AUTH_MODE=basic
WB_PASSWORD={{ RUNPOD_SECRET_comfy_password }}
HF_TOKEN={{ RUNPOD_SECRET_hf_token }}
```

`WB_PASSWORD` is the password variable for this older economy workspace. Do not substitute the newer workbench's `COMFY_PASSWORD` variable. No Ollama prompt model or cloud inference key is needed. Existing model-license restrictions and authorization requirements remain unchanged.

The built-in Files page is at `/files/`; readiness is at `/_swap/status`. Existing correctly cached model files use the same destinations. They are verified rather than intentionally replaced.

## First generation

Open:

```text
Workflows > H3_Character_Replacement_2026-12-25.1_ECONOMY
```

| Workflow | Use |
| --- | --- |
| `00_START_HERE_Swap_Preview` | The existing short native single-reference preview, for checking identity and the tracked person mask before a long run. |
| `01_Auto_Independent_Chunks` | The previous automatic BF16 economy path. A 10-second first test, original source/reference for each chunk, 12-frame overlap, first-chunk approval, then automatic generation and joining. |
| `02_Continuation_Chain_Review` | A separate 10-second test of the original disk-backed 18-frame history path. Review every chunk is selected deliberately. |

Upload the source and reference, select them in the workflow, and change the target-person description when necessary. Review the mask and preview before increasing duration. For the automatic mode, queue once and review at `/_swap/economy`. For the continuation mode, use `/_swap/chain`.

The 12-frame independent-chunk overlap and the 18-frame continuation history are different methods. Neither is Geiru's 22-frame latent continuation. Independent chunks avoid generated-history feedback but can still show joins. The continuation mode can still accumulate identity, lighting or texture drift. There is no new visual-quality or speed guarantee.

**Use a new run name for this build.** Do not continue unfinished old batches under a different engine. Keep their original image digest to resume them there. Completed outputs remain files on disk and are not deleted. Use the native History **Open workflow** action on an actual generated chunk or final output, not on the launcher's status message.

## Validation status

Local tests cover the new source transformation, archive/path rejection, model-spec preservation, resume identity changes, workflow shortcut generation and schema-check logic. The installer is separately exercised for clean installation, idempotence, conflict refusal, rollback and symlink refusal. See `h3_chain_refresh/VALIDATION.json` for the actual local results.

Not run in the authoring environment: a full clone/archive build of the complete source tree, the inherited full test suite, Docker, actual ComfyUI startup, PyAV 17 media execution, CUDA inference, A100 memory measurements, visual identity/seam review or the external RunPod login path. The provided Action is configured to run the available CPU/build gates before publication. A successful CPU build is not GPU qualification.

## Rollback

To remove only the unchanged files created by the local installer:

```bash
python3 "$HOME/Downloads/H3_Swap_Chain_Update.py" --rollback
```

The installer keeps its local receipt outside your repository in `~/.h3-chain-updates/`. Rollback refuses to remove files you edited. It does not touch Git history, models or generated media. For a deployed Pod, stop the new Pod and return to your previous container digest. Do not delete the persistent volume.
