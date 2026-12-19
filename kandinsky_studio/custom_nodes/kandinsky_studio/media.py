"""Bounded, local-only SDR media I/O. This module has no ComfyUI dependency."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import json
import math
import shutil
import subprocess
import tempfile

import numpy as np
import psutil
import torch
import torch.nn.functional as F

VIDEO_EXTENSIONS = {'.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v', '.mts', '.ts'}

def input_path(root: Path, name: str) -> Path:
    root = root.resolve()
    candidate = (root / name).resolve()
    if not candidate.is_relative_to(root) or not candidate.is_file():
        raise ValueError('Select an existing video inside the ComfyUI input folder.')
    if candidate.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError('Unsupported video extension.')
    return candidate

def probe(path: Path) -> dict:
    result = subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path)],
                            capture_output=True, text=True, timeout=60, check=True)
    data = json.loads(result.stdout)
    streams = data.get('streams', [])
    video = next((s for s in streams if s.get('codec_type') == 'video'), None)
    if video is None:
        raise ValueError('No video stream was found.')
    if video.get('color_transfer') in {'smpte2084', 'arib-std-b67'}:
        raise ValueError('This is HDR video. Convert it to correctly tone-mapped SDR before restoration.')
    width, height = int(video['width']), int(video['height'])
    rotation = float(video.get('tags', {}).get('rotate', 0))
    for item in video.get('side_data_list', []):
        if 'rotation' in item:
            rotation = float(item['rotation'])
    if round(rotation) % 180 == 90:
        width, height = height, width
    rate = None
    for key in ('avg_frame_rate', 'r_frame_rate'):
        try:
            value = Fraction(video.get(key, '0/1'))
            if value > 0:
                rate = value
                break
        except (ValueError, ZeroDivisionError):
            pass
    if rate is None:
        raise ValueError('Could not determine the source frame rate.')
    if width < 2 or height < 2 or width * height > 100_000_000:
        raise ValueError('Unsupported input frame dimensions.')
    return {'width': width, 'height': height, 'fps': float(rate), 'rate': str(rate),
            'audio': any(s.get('codec_type') == 'audio' for s in streams),
            'duration': data.get('format', {}).get('duration'), 'rotation': rotation}

def ensure_memory(estimated_bytes: float, label: str) -> None:
    available = psutil.virtual_memory().available
    if estimated_bytes > available * .72:
        raise MemoryError(f'{label} needs an estimated {estimated_bytes / 2**30:.1f} GiB of working RAM; '
                          f'{available / 2**30:.1f} GiB is currently available. Use fewer frames or a smaller crop.')

def run_ffmpeg(args: list[str]) -> None:
    completed = subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y', *args],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=900)
    if completed.returncode:
        raise RuntimeError('FFmpeg failed: ' + completed.stderr.decode('utf-8', errors='replace')[-3000:])

def read_raw(path: Path, width: int, height: int, align: bool) -> torch.Tensor:
    frame_size = width * height * 3
    size = path.stat().st_size
    if size % frame_size:
        raise ValueError('Decoded frame dimensions do not match the video metadata.')
    count = size // frame_size
    if align:
        count = ((count - 1) // 4) * 4 + 1
        if count < 5:
            raise ValueError('The selected range contains fewer than five frames. Choose an earlier start time.')
    elif count < 1:
        raise ValueError('That frame does not exist in this video.')
    ensure_memory(count * frame_size * 4 * 2, 'Decoded clip')
    mapped = np.memmap(path, mode='r', dtype=np.uint8, shape=(size // frame_size, height, width, 3))
    result = torch.empty((count, height, width, 3), dtype=torch.float32)
    for index in range(count):
        result[index].copy_(torch.from_numpy(np.array(mapped[index], copy=True)))
        result[index].div_(255)
    del mapped
    return result

def decode_audio(path: Path, start: float, duration: float, temp: Path, has_audio: bool):
    if not has_audio:
        return None
    audio = temp / 'audio.f32'
    run_ffmpeg(['-ss', str(start), '-i', str(path), '-map', '0:a:0', '-t', str(duration),
                '-vn', '-ac', '2', '-ar', '48000', '-f', 'f32le', str(audio)])
    values = np.fromfile(audio, dtype='<f4')
    if values.size < 2:
        raise ValueError('The input contains an audio stream, but audio decoding failed.')
    waveform = torch.from_numpy(values.reshape(-1, 2).T.copy()).unsqueeze(0)
    return {'waveform': waveform, 'sample_rate': 48000}

def load_clip(path: Path, start: float, max_frames: int, temp_root: Path):
    if not math.isfinite(start) or start < 0:
        raise ValueError('start_seconds must be a finite nonnegative number.')
    if max_frames < 5 or max_frames > 361 or (max_frames - 1) % 4:
        raise ValueError('Use 5 to 361 frames in 4n+1 increments, such as 33, 65 or 121.')
    info = probe(path)
    rate = min(Fraction(info['rate']), Fraction(24))
    fps = float(rate)
    expected = max_frames * info['height'] * info['width'] * 3
    ensure_memory(expected * 8, 'Input decode')
    temp_root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(temp_root).free < expected * 1.2:
        raise OSError('Not enough free temporary disk space to decode this clip.')
    with tempfile.TemporaryDirectory(prefix='ks-clip-', dir=temp_root) as td:
        temp = Path(td)
        raw = temp / 'frames.rgb'
        run_ffmpeg(['-ss', str(start), '-i', str(path), '-map', '0:v:0', '-an',
                    '-vf', f'fps=fps={rate}:round=near:start_time=0', '-frames:v', str(max_frames),
                    '-pix_fmt', 'rgb24', '-f', 'rawvideo', str(raw)])
        images = read_raw(raw, info['width'], info['height'], align=True)
        audio = decode_audio(path, start, len(images) / fps, temp, info['audio'])
    metadata = {**info, 'source': path.name, 'start_seconds': start, 'loaded_frames': len(images),
                'working_fps': fps, 'duration_seconds': len(images) / fps,
                'notes': 'SDR RGB. Sampled at no more than 24 fps; no AI frame interpolation.'}
    return images, fps, audio, metadata

def extract_frame(path: Path, index: int, temp_root: Path):
    if index < 0:
        raise ValueError('frame_index must be nonnegative.')
    info = probe(path)
    temp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='ks-frame-', dir=temp_root) as td:
        raw = Path(td) / 'frame.rgb'
        # select=n identifies a decoded source frame, not an interpolated timestamp.
        run_ffmpeg(['-i', str(path), '-map', '0:v:0', '-an', '-vf', f'select=eq(n\\,{index})',
                    '-frames:v', '1', '-vsync', '0', '-pix_fmt', 'rgb24', '-f', 'rawvideo', str(raw)])
        return read_raw(raw, info['width'], info['height'], align=False)

def resize(images: torch.Tensor, height: int, width: int) -> torch.Tensor:
    if tuple(images.shape[1:3]) == (height, width):
        return images
    output = torch.empty((len(images), height, width, 3), dtype=torch.float32, device='cpu')
    for index, image in enumerate(images):
        value = F.interpolate(image[..., :3].detach().float().cpu().permute(2, 0, 1).unsqueeze(0),
                              size=(height, width), mode='bicubic', align_corners=False, antialias=True)
        output[index].copy_(value[0].permute(1, 2, 0).clamp(0, 1))
    return output

def encode_video(images: torch.Tensor, fps: float, audio, target: Path, encoding: str,
                 output_hw: tuple[int, int] | None = None, interrupt=None):
    if not len(images) or not math.isfinite(fps) or fps <= 0:
        raise ValueError('Video output needs at least one frame and a positive frame rate.')
    target.parent.mkdir(parents=True, exist_ok=True)
    height, width = output_hw or tuple(images.shape[1:3])
    with tempfile.TemporaryDirectory(prefix='ks-encode-', dir=target.parent) as td:
        temp = Path(td)
        args = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
                '-pix_fmt', 'rgb24', '-s:v', f'{width}x{height}', '-r', str(fps), '-i', 'pipe:0']
        has_audio = audio is not None and audio.get('waveform') is not None
        if has_audio:
            wave = audio['waveform'][0].detach().float().cpu()
            if wave.ndim != 2 or not 1 <= wave.shape[0] <= 8:
                raise ValueError('Unexpected audio tensor shape.')
            sample_rate = int(audio['sample_rate'])
            wave = wave[:, :round(len(images) / fps * sample_rate)]
            audio_file = temp / 'audio.f32'
            wave.T.contiguous().numpy().astype('<f4', copy=False).tofile(audio_file)
            args += ['-f', 'f32le', '-ar', str(sample_rate), '-ac', str(wave.shape[0]), '-i', str(audio_file)]
        args += ['-map', '0:v:0']
        if has_audio:
            args += ['-map', '1:a:0']
        if encoding == 'h264_mp4':
            args += ['-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2,scale=out_color_matrix=bt709:out_range=tv',
                     '-c:v', 'libx264', '-preset', 'slow', '-crf', '14', '-pix_fmt', 'yuv420p',
                     '-colorspace', 'bt709', '-color_trc', 'bt709', '-color_primaries', 'bt709',
                     '-color_range', 'tv', '-movflags', '+faststart']
            if has_audio:
                args += ['-c:a', 'aac', '-b:a', '320k']
        elif encoding == 'ffv1_mkv':
            args += ['-c:v', 'ffv1', '-level', '3', '-g', '1', '-slicecrc', '1', '-pix_fmt', 'bgr0']
            if has_audio:
                args += ['-c:a', 'pcm_f32le']
        else:
            raise ValueError('Unknown video encoding.')
        args += ['-t', str(len(images) / fps), str(target)]
        with (temp / 'ffmpeg.log').open('w+b') as error:
            proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=error)
            try:
                for item in images:
                    if interrupt:
                        interrupt()
                    frame = resize(item.unsqueeze(0), height, width)[0]
                    pixels = (frame.detach().cpu().clamp(0, 1).numpy() * 255).round().astype(np.uint8)
                    proc.stdin.write(pixels.tobytes())
                proc.stdin.close()
                returncode = proc.wait(timeout=900)
                error.seek(0)
                detail = error.read().decode('utf-8', errors='replace')
                if returncode:
                    raise RuntimeError('FFmpeg encode failed: ' + detail[-3000:])
            except BaseException:
                proc.kill()
                proc.wait()
                target.unlink(missing_ok=True)
                raise
    return {'frames': len(images), 'fps': fps, 'width': width, 'height': height,
            'encoding': encoding, 'audio': has_audio, 'AI_restored': True,
            'audio_note': 'Selected clip audio decoded to stereo 48 kHz; AAC in MP4, PCM float in MKV.'}
