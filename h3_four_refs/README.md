# Four-reference extension

Entry guide: `../H3_FOUR_REFERENCES_START_HERE.md`.

`Dockerfile` layers this extension onto the working startup-fixed image. The
workflow resolves that image to an immutable digest and `patch_image.py` refuses
unexpected installed source hashes. Existing H3 images and source are not replaced.

`runtime/four_references.py` owns the generic reference contract, verified snapshots,
separate native input routing and recovery. `runtime/four_reference_nodes.py` adds
the public controller with one face and three optional generic image selectors.

The test fixture `tests/fixtures/disk_chain_before.py` is a byte-exact copy of the
existing project source, checked against its Git blob hash. Tests compare the
transformed worker function with that baseline for first/continuation chunks and
retries. Controller integration uses fake generation/media helpers explicitly;
these are not GPU inference tests.

`checks/check_installed.py` runs against the built image's real modules and actual
worker recipe. It tests native reference ordering using the exact pinned native
method with CPU encoder/resizer test doubles, not model weights. The action also
retains real ComfyUI schema startup, PyAV media, recovery and preview checks.
