"""Download only restoration bundles, into a persistent workspace."""
from pathlib import Path
import json
import os
from huggingface_hub import snapshot_download

BASE = Path('/opt/kandinsky-studio')
ROOT = Path('/workspace/kandinsky-studio')

def download(mode: str = 'both') -> None:
    if mode not in {'both', 'image', 'video', 'none'}:
        raise ValueError('KS_PREFETCH must be both, image, video or none')
    if mode == 'none':
        return
    manifest = json.loads((BASE / 'resolved-models.json').read_text())
    selected = ['image', 'video'] if mode == 'both' else [mode]
    for key in selected:
        spec = manifest['models'][key]
        dest = ROOT / spec['directory']
        print(f'Downloading/checking {key} restoration model. Revision: {spec["revision"]}', flush=True)
        snapshot_download(repo_id=spec['repo_id'], revision=spec['revision'], local_dir=str(dest),
                          allow_patterns=spec['allow_patterns'], max_workers=2,
                          token=os.environ.get('HF_TOKEN') or None)
        required = ['model_index.json', 'transformer/config.json', 'vae/config.json']
        if key == 'video':
            required += ['scheduler/scheduler_config.json', 'latent_upscaler/config.json',
                         'transformer/diffusion_pytorch_model.safetensors',
                         'vae/diffusion_pytorch_model.safetensors',
                         'latent_upscaler/diffusion_pytorch_model.safetensors']
        missing = [name for name in required if not (dest / name).is_file()]
        if missing:
            raise RuntimeError(f'{key} model bundle is incomplete: {missing}')
        for component in ('transformer', 'vae'):
            if not list((dest / component).glob('*.safetensors')):
                raise RuntimeError(f'No safetensors weights in {key}/{component}')
        (dest / 'KANDINSKY_STUDIO_REVISION.json').write_text(json.dumps(spec, indent=2))
    (ROOT / 'model-lock.json').write_text(json.dumps(manifest, indent=2))

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('mode', nargs='?', default=os.environ.get('KS_PREFETCH', 'both'))
    download(p.parse_args().mode)
