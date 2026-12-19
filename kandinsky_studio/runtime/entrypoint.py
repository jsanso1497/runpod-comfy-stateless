"""Supervise authenticated Nginx and loopback-only ComfyUI."""
from pathlib import Path
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

BASE = Path('/opt/kandinsky-studio')
ROOT = Path('/workspace/kandinsky-studio')
RUN = Path('/run/kandinsky-studio')
children = []

def status(state, message):
    obj = {'state': state, 'message': message, 'release': '1.0.0', 'time': time.time()}
    tmp = ROOT / 'status.json.tmp'
    tmp.write_text(json.dumps(obj))
    tmp.replace(ROOT / 'status.json')
    print(message, flush=True)

def shutdown(*_):
    for process in reversed(children):
        if process.poll() is None:
            process.terminate()
    for process in children:
        try:
            process.wait(timeout=12)
        except subprocess.TimeoutExpired:
            process.kill()
    raise SystemExit(0)

def main():
    os.umask(0o022)
    for name in ['input', 'output', 'temp', 'user', 'models', 'cache', 'logs']:
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    password = os.environ.get('COMFY_PASSWORD') or os.environ.get('WB_PASSWORD') or ''
    if len(password) < 16 or '\n' in password or '\r' in password or '\0' in password:
        raise RuntimeError('Set COMFY_PASSWORD to a unique password of at least 16 characters, without newlines.')
    subprocess.run(['htpasswd', '-iBc', str(RUN / 'htpasswd'), 'workbench'],
                   input=password + '\n', text=True, stdout=subprocess.DEVNULL, check=True)
    os.chmod(RUN / 'htpasswd', 0o644)
    (ROOT / 'logs/startup.log').touch()
    status('starting', 'Preparing Kandinsky Restoration Studio.')
    subprocess.run(['nginx', '-t', '-c', str(BASE / 'runtime/nginx.conf')], check=True)
    children.append(subprocess.Popen(['nginx', '-c', str(BASE / 'runtime/nginx.conf'), '-g', 'daemon off;']))
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, shutdown)
    # Immutable factory workflows live in a versioned folder. Personal copies are never replaced.
    factory = ROOT / 'user/default/workflows/00_Kandinsky_Studio_v1.0.0'
    factory.mkdir(parents=True, exist_ok=True)
    for source in (BASE / 'workflows').glob('*.json'):
        target = factory / source.name
        if not target.exists():
            shutil.copy2(source, target)
    extra = ROOT / 'extra_model_paths.yaml'
    extra.write_text('kandinsky_studio:\n  base_path: /workspace/kandinsky-studio/models\n'
                     '  diffusion_models: diffusion_models\n  kandinsky6_sr: diffusion_models\n')
    cpu = os.environ.get('KS_CPU_TEST') == '1'
    if not cpu:
        import torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError('A CUDA GPU with native BF16 is required. Select your A100 80GB.')
        print(f'GPU: {torch.cuda.get_device_name(0)}', flush=True)
        status('downloading', 'Preparing model weights. Download progress is in startup.log and the RunPod logs.')
        with (ROOT / 'logs/startup.log').open('a') as log:
            downloader = subprocess.Popen([sys.executable, str(BASE / 'runtime/prefetch.py'),
                                           os.environ.get('KS_PREFETCH', 'both')], stdout=log, stderr=subprocess.STDOUT)
            children.append(downloader)
            if downloader.wait() != 0:
                raise RuntimeError('Model preparation failed. Read /startup.log, correct the cause, and restart the pod.')
    status('loading', 'Models are prepared. Starting ComfyUI and loading node definitions.')
    args = [sys.executable, '/opt/ComfyUI/main.py', '--listen', '127.0.0.1', '--port', '8189',
            '--input-directory', str(ROOT/'input'), '--output-directory', str(ROOT/'output'),
            '--temp-directory', str(ROOT/'temp'), '--user-directory', str(ROOT/'user'),
            '--extra-model-paths-config', str(extra), '--preview-method', 'none', '--disable-auto-launch',
            '--use-pytorch-cross-attention']
    if cpu:
        args += ['--cpu']
    else:
        args += ['--reserve-vram', '4']
    # Keep auth credentials out of ComfyUI's child environment.
    env = {k:v for k,v in os.environ.items() if k not in {'COMFY_PASSWORD', 'WB_PASSWORD'}}
    comfy = subprocess.Popen(args, env=env)
    children.append(comfy)
    for _ in range(180):
        if comfy.poll() is not None:
            raise RuntimeError('ComfyUI exited during startup; see the RunPod container log.')
        try:
            with urllib.request.urlopen('http://127.0.0.1:8189/object_info', timeout=3) as r:
                info = json.load(r)
            required = {'LoadKandinskyImageSR', 'KandinskyImageSRUpscale', 'Kandinsky6VSRUpscale',
                        'Kandinsky6SRVAELoader', 'Kandinsky6LatentUpscalerLoader', 'KSLoadClip', 'KSCompare'}
            missing = required - info.keys()
            if missing:
                raise RuntimeError('Required nodes failed to import: ' + ', '.join(sorted(missing)))
            status('ready', 'Kandinsky Studio is ready. Open ComfyUI or the workflow guide.')
            break
        except (OSError, ValueError):
            time.sleep(2)
    else:
        raise RuntimeError('ComfyUI did not become ready. Check container logs.')
    while True:
        if comfy.poll() is not None or children[0].poll() is not None:
            raise RuntimeError('A required service stopped. Restart the pod after inspecting its logs.')
        time.sleep(2)

if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        if ROOT.is_dir():
            status('error', str(exc))
        print(f'STARTUP ERROR: {exc}', file=sys.stderr, flush=True)
        # Keep the authenticated status page reachable after an error. No unprotected fallback.
        while children and children[0].poll() is None:
            time.sleep(10)
        sys.exit(1)
