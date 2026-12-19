"""Non-generative workflow utilities for the official Kandinsky restoration nodes."""
from __future__ import annotations

from pathlib import Path
import json
import re
import uuid

import folder_paths
import comfy.model_management as mm
import numpy as np
from PIL import Image, ImageDraw
import torch

from . import media

WEB_DIRECTORY = './web'
CATEGORY = 'Kandinsky Studio / Utilities'

def videos():
    root = Path(folder_paths.get_input_directory())
    names = sorted(str(p.relative_to(root)) for p in root.rglob('*')
                   if p.is_file() and p.suffix.lower() in media.VIDEO_EXTENSIONS)
    return names or ['Upload a video first']

def source(name):
    return media.input_path(Path(folder_paths.get_input_directory()), name)

def png(image: torch.Tensor, target: Path):
    pixels = (image[..., :3].detach().float().cpu().clamp(0, 1).numpy() * 255).round().astype(np.uint8)
    Image.fromarray(pixels).save(target, compress_level=4)

def output_folder(prefix, kind):
    prefix = re.sub(r'[^A-Za-z0-9_-]+', '_', str(prefix)).strip('_')[:80] or 'Restoration'
    subfolder = f'{kind}/{prefix}_{uuid.uuid4().hex[:12]}'
    folder = Path(folder_paths.get_output_directory()) / subfolder
    folder.mkdir(parents=True)
    return folder, subfolder

class KSLoadClip:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'video': (videos(),),
                'start_seconds': ('FLOAT', {'default': 0., 'min': 0., 'max': 864000., 'step': .01}),
                'max_frames': ('INT', {'default': 33, 'min': 5, 'max': 361, 'step': 4})}}
    RETURN_TYPES = ('IMAGE', 'FLOAT', 'AUDIO', 'STRING')
    RETURN_NAMES = ('source_frames', 'frame_rate', 'audio', 'clip_details')
    FUNCTION = 'load'
    CATEGORY = CATEGORY
    DESCRIPTION = ('Load a bounded SDR clip, sampled at no more than 24 fps. Start with 33 frames; '
                   '121 frames is about 5 seconds at 24 fps. The VSR limit is 361 frames.')
    def load(self, video, start_seconds, max_frames):
        result = media.load_clip(source(video), start_seconds, max_frames, Path(folder_paths.get_temp_directory()))
        frames, fps, audio, meta = result
        return frames, fps, audio, json.dumps(meta, indent=2)
    @classmethod
    def IS_CHANGED(cls, video, **kwargs):
        path = source(video)
        return f'{path.stat().st_mtime_ns}:{path.stat().st_size}'

class KSExtractFrame:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'video': (videos(),), 'frame_index': ('INT', {'default': 0, 'min': 0, 'max': 10000000})}}
    RETURN_TYPES = ('IMAGE',)
    FUNCTION = 'extract'
    CATEGORY = CATEGORY
    DESCRIPTION = 'Extract one decoded, zero-based source frame as RGB. No model, upscaling or interpolation.'
    def extract(self, video, frame_index):
        return (media.extract_frame(source(video), frame_index, Path(folder_paths.get_temp_directory())),)
    IS_CHANGED = KSLoadClip.__dict__['IS_CHANGED']

class KSResourceGuard:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'images': ('IMAGE',), 'scale': (['2x', '4x'], {'default':'2x'})}}
    RETURN_TYPES = ('IMAGE',)
    FUNCTION = 'check'
    CATEGORY = CATEGORY
    DESCRIPTION = 'Estimates host-RAM demand before VSR. This is a safeguard, not a VRAM guarantee.'
    def check(self, images, scale):
        factor = int(scale[0])
        size = images.numel() * 4
        media.ensure_memory(size * (3 + 3 * factor * factor), 'Full-resolution VSR working tensors')
        return (images,)

class KSFramePair:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'original': ('IMAGE',), 'restored': ('IMAGE',),
                'source_fps': ('FLOAT', {'default':24.,'min':.1,'max':240.}),
                'restored_fps': ('FLOAT', {'default':24.,'min':.1,'max':240.}),
                'frame_index': ('INT', {'default':16,'min':0,'max':360})}}
    RETURN_TYPES = ('IMAGE','IMAGE')
    RETURN_NAMES = ('original_frame','restored_frame')
    FUNCTION = 'select'
    CATEGORY = CATEGORY
    def select(self, original, restored, source_fps, restored_fps, frame_index):
        if not 0 <= frame_index < len(restored):
            raise ValueError(f'Restored clip has {len(restored)} frames. Choose index 0 to {len(restored)-1}.')
        if source_fps <= 0 or restored_fps <= 0:
            raise ValueError('Frame rates must be positive.')
        source_index = round(frame_index / restored_fps * source_fps)
        if source_index >= len(original):
            raise ValueError('Matching source frame lies beyond the loaded clip.')
        return original[source_index:source_index+1], restored[frame_index:frame_index+1]

class KSResizeLike:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'images': ('IMAGE',), 'reference': ('IMAGE',)}}
    RETURN_TYPES = ('IMAGE',)
    FUNCTION = 'resize'
    CATEGORY = CATEGORY
    def resize(self, images, reference):
        return (media.resize(images, int(reference.shape[1]), int(reference.shape[2])),)

class KSFrameSheet:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'images': ('IMAGE',)}}
    RETURN_TYPES = ('IMAGE',)
    FUNCTION = 'sheet'
    CATEGORY = CATEGORY
    def sheet(self, images):
        indices = sorted(set(np.linspace(0, len(images)-1, min(9,len(images)), dtype=int).tolist()))
        width = 360
        thumb_height = max(1, round(width * images.shape[1] / images.shape[2]))
        height = thumb_height + 30
        sheet = Image.new('RGB', (width*3, height*((len(indices)+2)//3)), '#202020')
        draw = ImageDraw.Draw(sheet)
        for slot, index in enumerate(indices):
            array = (images[index].detach().cpu().clamp(0,1).numpy()*255).round().astype(np.uint8)
            thumb = Image.fromarray(array).resize((width,thumb_height),Image.Resampling.LANCZOS)
            x, y = slot%3*width, slot//3*height
            sheet.paste(thumb,(x,y))
            draw.text((x+8,y+thumb_height+7),f'Working clip frame {index}',fill='white')
        return (torch.from_numpy(np.asarray(sheet).copy()).float().div(255).unsqueeze(0),)

class KSCompare:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'original': ('IMAGE',), 'restored': ('IMAGE',),
                'label': ('STRING', {'default':'Restoration'})},
                'hidden': {'prompt':'PROMPT'}}
    RETURN_TYPES = ()
    FUNCTION = 'save'
    OUTPUT_NODE = True
    CATEGORY = CATEGORY
    DESCRIPTION = ('Save untouched source-frame pixels, restored pixels and an interactive slider. '
                   'The slider resizes only the reference to match the restored image. No alignment warp.')
    def save(self, original, restored, label, prompt=None):
        folder, subfolder = output_folder(label,'comparisons')
        png(original[0], folder/'original.png')
        png(restored[0], folder/'restored.png')
        with Image.open(folder/'original.png') as image:
            image.resize((int(restored.shape[2]),int(restored.shape[1])),Image.Resampling.LANCZOS).save(folder/'reference_matched.png')
        (folder/'workflow.json').write_text(json.dumps(prompt or {}, indent=2))
        (folder/'compare.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Restoration comparison</title>
<style>body{margin:0;background:#15171b;color:#f3f5f7;font:16px system-ui}main{max-width:1600px;margin:auto;padding:20px}a{color:#a5d5ff}#stage{position:relative;line-height:0;overflow:hidden}img{width:100%;display:block}#before{position:absolute;inset:0;clip-path:inset(0 50% 0 0)}input{width:100%;margin:20px 0}p{line-height:1.5}#line{position:absolute;top:0;bottom:0;left:50%;width:2px;background:white}</style>
<main><h1>Original / restored</h1><p>Left: original resized for comparison. Right: restored. Sharper detail may be generated, not recovered fact.</p>
<div id="stage"><img src="restored.png" alt="Restored image"><img id="before" src="reference_matched.png" alt="Resized original"><div id="line"></div></div>
<label>Comparison position<input id="slider" type="range" min="0" max="100" value="50"></label>
<p><a href="original.png" download>Original PNG, original size</a> | <a href="restored.png" download>Restored PNG, full size</a> | <a href="workflow.json" download>Workflow settings</a></p></main>
<script>const s=document.querySelector('#slider');s.addEventListener('input',()=>{document.querySelector('#before').style.clipPath=`inset(0 ${100-s.value}% 0 0)`;document.querySelector('#line').style.left=s.value+'%';});</script></html>''')
        return {'ui': {'images': [{'filename':name,'subfolder':subfolder,'type':'output'}
                                  for name in ['original.png','restored.png']],
                       'ks_compare':[f'/files/output/{subfolder}/compare.html']}}

class KSSaveVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'images':('IMAGE',), 'reference':('IMAGE',),
                'frame_rate':('FLOAT',{'default':24.,'min':.1,'max':240.}),
                'delivery':(['restored_size','source_size'],{'default':'restored_size'}),
                'encoding':(['h264_mp4','ffv1_mkv'],{'default':'h264_mp4'}),
                'label':('STRING',{'default':'Kandinsky_Video'})},
                'optional':{'audio':('AUDIO',)}, 'hidden':{'prompt':'PROMPT'}}
    RETURN_TYPES = ()
    FUNCTION = 'save'
    OUTPUT_NODE = True
    CATEGORY = CATEGORY
    DESCRIPTION = ('Save high-quality MP4 or a larger lossless-RGB FFV1 master. Source-size delivery '
                   'is 2x restoration followed by non-generative downsampling, not native 1x VSR.')
    def save(self, images, reference, frame_rate, delivery, encoding, label, audio=None, prompt=None):
        folder, subfolder = output_folder(label,'videos')
        suffix = '.mp4' if encoding == 'h264_mp4' else '.mkv'
        out = folder / ('restored'+suffix)
        hw = tuple(reference.shape[1:3]) if delivery == 'source_size' else None
        meta = media.encode_video(images, frame_rate, audio, out, encoding, hw, mm.throw_exception_if_processing_interrupted)
        meta['source_dimensions'] = [int(reference.shape[2]),int(reference.shape[1])]
        meta['delivery'] = delivery
        meta['workflow'] = prompt or {}
        (folder/'metadata.json').write_text(json.dumps(meta,indent=2))
        frame = media.resize(images[:1], *(hw or tuple(images.shape[1:3])))[0]
        png(frame,folder/'preview.png')
        return {'ui':{'images':[{'filename':'preview.png','subfolder':subfolder,'type':'output'}],
                      'ks_video':[f'/files/output/{subfolder}/{out.name}']}}


class KSCropImages:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'images': ('IMAGE',), 'enabled': ('BOOLEAN', {'default':False}),
                'x': ('INT', {'default':0, 'min':0, 'max':32768}),
                'y': ('INT', {'default':0, 'min':0, 'max':32768}),
                'width': ('INT', {'default':1920, 'min':64, 'max':32768}),
                'height': ('INT', {'default':1080, 'min':64, 'max':32768})}}
    RETURN_TYPES = ('IMAGE',)
    FUNCTION = 'crop'
    CATEGORY = CATEGORY
    DESCRIPTION = 'Optional literal pixel crop before restoration. Disabled means the entire frame passes unchanged.'
    def crop(self, images, enabled, x, y, width, height):
        if not enabled:
            return (images,)
        if x < 0 or y < 0 or width < 64 or height < 64 or x+width > images.shape[2] or y+height > images.shape[1]:
            raise ValueError('The requested crop must fit completely inside the source frame and be at least 64 x 64.')
        return (images[:, y:y+height, x:x+width, :].contiguous(),)

NODE_CLASS_MAPPINGS = {cls.__name__:cls for cls in [KSLoadClip,KSExtractFrame,KSResourceGuard,KSFramePair,
                                                 KSResizeLike,KSFrameSheet,KSCompare,KSSaveVideo,KSCropImages]}
NODE_DISPLAY_NAME_MAPPINGS = {
    'KSCropImages':'Optional Pixel Crop (No AI)',
    'KSLoadClip':'Load Short Video Clip (Kandinsky Studio)',
    'KSExtractFrame':'Extract Original Video Frame (No AI)',
    'KSResourceGuard':'Check VSR Memory Budget',
    'KSFramePair':'Select Matching Original / Restored Frame',
    'KSResizeLike':'Resize to Original Dimensions',
    'KSFrameSheet':'Preview Clip Frames with Indices',
    'KSCompare':'Save Before / After + Comparison Slider',
    'KSSaveVideo':'Save Restored Video + Audio'}
