"""Resolve model revisions at build time, without downloading model weights."""
from pathlib import Path
import json
import re
import time
from huggingface_hub import HfApi

base = Path(__file__).resolve().parents[1]
manifest = json.loads((base / 'manifest.json').read_text())
api = HfApi()
for key, model in manifest['models'].items():
    for attempt in range(4):
        try:
            info = api.model_info(model['repo_id'], revision=model['revision'])
            if not re.fullmatch(r'[0-9a-f]{40}', info.sha):
                raise ValueError('Model Hub did not return an immutable revision')
            model['revision'] = info.sha
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    print(f'Locked {key}: {model["repo_id"]}@{model["revision"]}')
(base / 'resolved-models.json').write_text(json.dumps(manifest, indent=2) + '\n')
