# Isolated H3 chain refresh build overlay

Start with `../H3_CHAIN_REFRESH_START_HERE.md`.

The installer adds this folder; it does not rewrite the original H3 package. `build_context.py` reads a reviewed local Git tree and makes its changes in a new temporary directory outside the repository. The new manual Action then builds that directory using the inherited BF16 economy Dockerfile.

The refreshed source, exact model lock, full installed package list and generated editable workflow JSONs are exported in the Action's build artifact. This avoids shipping guessed copies of large native graphs. Graphs are generated from the pinned upstream Relay recipe by the repository's existing graph builder.

Developer checks:

```bash
python3 -m unittest discover -s h3_chain_refresh/tests -v
```

The Python tests use standard-library fixtures and do not execute H3. Production image checks are in `runtime/chain_refresh_check.py`. The immutable baseline and upstream source provenance are in `SOURCES.json`.

Do not change the Relay pin without rechecking media, paths, schemas, model scheduling and resume behavior. Do not replace the 18-frame handoff with another continuation scheme inside the existing runner. Geiru and CodecOPSD need separate qualified implementations.
