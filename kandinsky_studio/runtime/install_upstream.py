"""Install reviewed source revisions. Never runs on the user's local repository."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

BASE = Path('/opt/kandinsky-studio')
manifest = json.loads((BASE / 'manifest.json').read_text())
paths = {'comfyui': Path('/opt/ComfyUI'), 'imagesr': Path('/opt/upstream/imagesr'),
         'videosr': Path('/opt/upstream/videosr')}
for key, spec in manifest['sources'].items():
    dest = paths[key]
    dest.mkdir(parents=True, exist_ok=True)
    for args in (['git', 'init', str(dest)], ['git', '-C', str(dest), 'remote', 'add', 'origin', spec['url']],
                 ['git', '-C', str(dest), 'fetch', '--depth', '1', 'origin', spec['commit']],
                 ['git', '-C', str(dest), 'checkout', '--detach', 'FETCH_HEAD']):
        subprocess.run(args, check=True)
    actual = subprocess.check_output(['git', '-C', str(dest), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != spec['commit']:
        raise RuntimeError(f'Source pin mismatch for {key}')
env = {**os.environ, 'PIP_CONSTRAINT': str(BASE / 'constraints.txt')}
subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', '/opt/ComfyUI/requirements.txt',
                str(paths['imagesr']), '-r', str(paths['videosr'] / 'comfyui/requirements.txt')],
               env=env, check=True)
custom = paths['comfyui'] / 'custom_nodes'
# Video's repository root is NOT a ComfyUI extension. Copy the documented subfolder.
for key, name in [('imagesr', 'kandinsky-imagesr'), ('videosr', 'kandinsky6-sr')]:
    shutil.copytree(paths[key] / 'comfyui', custom / name)
shutil.copytree(BASE / 'custom_nodes/kandinsky_studio', custom / 'kandinsky_studio')
for path in paths.values():
    shutil.rmtree(path / '.git', ignore_errors=True)
