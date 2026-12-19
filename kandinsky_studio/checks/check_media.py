"""Real CPU FFmpeg/tensor tests. No restoration model or GPU is exercised."""
from pathlib import Path
import importlib.util
import json
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

BASE=Path(__file__).resolve().parents[1]
TEMP=tempfile.TemporaryDirectory(prefix='kandinsky-media-check-')
ROOT=Path(TEMP.name)
for name in ('input','output','temp'):(ROOT/name).mkdir()
folder=types.ModuleType('folder_paths')
for name in ('input','output','temp'):
    setattr(folder,f'get_{name}_directory',lambda n=name:str(ROOT/n))
sys.modules['folder_paths']=folder
comfy=types.ModuleType('comfy');mm=types.ModuleType('comfy.model_management')
mm.throw_exception_if_processing_interrupted=lambda:None
comfy.model_management=mm
sys.modules['comfy']=comfy;sys.modules['comfy.model_management']=mm
path=BASE/'custom_nodes/kandinsky_studio/__init__.py'
spec=importlib.util.spec_from_file_location('ks_test',path,submodule_search_locations=[str(path.parent)])
ks=importlib.util.module_from_spec(spec);sys.modules['ks_test']=ks;spec.loader.exec_module(ks)

class MediaChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.video=ROOT/'input/source.mp4'
        subprocess.run(['ffmpeg','-v','error','-y','-f','lavfi','-i','testsrc2=size=192x108:rate=30',
                        '-f','lavfi','-i','sine=frequency=440:sample_rate=48000','-t','2.5',
                        '-c:v','libx264','-pix_fmt','yuv420p','-c:a','aac',str(cls.video)],check=True)
        cls.frames,cls.fps,cls.audio,cls.info=ks.media.load_clip(cls.video,.25,33,ROOT/'temp')
        cls.restored=ks.media.resize(cls.frames,216,384)

    def test_clip_frames_fps_and_audio(self):
        self.assertEqual(tuple(self.frames.shape),(33,108,192,3))
        self.assertEqual(self.fps,24)
        self.assertEqual(self.audio['waveform'].shape[1],2)
        self.assertEqual(self.audio['sample_rate'],48000)
        self.assertEqual(self.info['fps'],30)

    def test_original_frame_extraction(self):
        frame=ks.media.extract_frame(self.video,7,ROOT/'temp')
        self.assertEqual(tuple(frame.shape),(1,108,192,3))
        self.assertGreater(frame.max().item(),0)
        with self.assertRaises(ValueError):ks.media.extract_frame(self.video,10000,ROOT/'temp')

    def test_frame_pair(self):
        original,restored=ks.KSFramePair().select(self.frames,self.restored,24,24,16)
        self.assertTrue(torch.equal(original,self.frames[16:17]))
        self.assertEqual(tuple(restored.shape),(1,216,384,3))
        with self.assertRaises(ValueError):ks.KSFramePair().select(self.frames,self.restored,24,24,33)

    def test_crop(self):
        cropped=ks.KSCropImages().crop(self.frames,True,10,10,64,64)[0]
        self.assertTrue(torch.equal(cropped,self.frames[:,10:74,10:74,:]))
        self.assertIs(ks.KSCropImages().crop(self.frames,False,999,999,64,64)[0],self.frames)
        with self.assertRaises(ValueError):ks.KSCropImages().crop(self.frames,True,190,0,64,64)

    def test_comparison_preserves_original_pixels(self):
        result=ks.KSCompare().save(self.frames[0:1],self.restored[0:1],'../../ unsafe label',{})
        item=result['ui']['images'][0]
        folder=ROOT/'output'/item['subfolder']
        with Image.open(folder/'original.png') as image:
            original=np.array(image)
        expected=(self.frames[0].numpy()*255).round().astype(np.uint8)
        self.assertTrue(np.array_equal(original,expected))
        with Image.open(folder/'restored.png') as image:
            self.assertEqual(image.size,(384,216))
        self.assertTrue((folder/'compare.html').is_file())
        self.assertTrue(folder.resolve().is_relative_to((ROOT/'output').resolve()))

    def test_frame_sheet(self):
        result=ks.KSFrameSheet().sheet(self.frames)[0]
        self.assertEqual(result.shape[0],1)
        self.assertEqual(result.shape[2],1080)

    def test_video_mp4_and_audio(self):
        result=ks.KSSaveVideo().save(self.restored,self.frames,24,'source_size','h264_mp4','cpu_test',self.audio,{})
        path=ROOT/'output'/result['ui']['ks_video'][0].split('/files/output/',1)[1]
        info=ks.media.probe(path)
        self.assertEqual((info['width'],info['height']),(192,108))
        self.assertEqual(info['fps'],24)
        self.assertTrue(info['audio'])

    def test_ffv1_rgb_lossless(self):
        path=ROOT/'output/lossless.mkv'
        ks.media.encode_video(self.frames[:5],24,None,path,'ffv1_mkv')
        extracted=ks.media.extract_frame(path,0,ROOT/'temp')
        self.assertTrue(torch.equal(extracted,self.frames[:1]))
        self.assertFalse(ks.media.probe(path)['audio'])

    def test_path_traversal_rejected(self):
        with self.assertRaises(ValueError):ks.media.input_path(ROOT/'input','../../outside.mp4')
        outside=ROOT/'outside.mp4';outside.write_bytes(b'not video')
        link=ROOT/'input/escape.mp4';link.symlink_to(outside)
        with self.assertRaises(ValueError):ks.media.input_path(ROOT/'input','escape.mp4')

    def test_invalid_frame_counts(self):
        for count in (0,1,32,362):
            with self.assertRaises(ValueError):ks.media.load_clip(self.video,0,count,ROOT/'temp')
        with self.assertRaises(ValueError):ks.media.load_clip(self.video,float('nan'),33,ROOT/'temp')

    def test_memory_guard(self):
        with patch.object(ks.media.psutil,'virtual_memory',return_value=types.SimpleNamespace(available=1)):
            with self.assertRaises(MemoryError):ks.KSResourceGuard().check(self.frames,'2x')

    def test_source_lower_fps_is_not_increased(self):
        path=ROOT/'input/lowfps.mp4'
        subprocess.run(['ffmpeg','-v','error','-y','-f','lavfi','-i','testsrc2=size=128x96:rate=15',
                        '-t','2','-c:v','libx264',str(path)],check=True)
        frames,fps,audio,_=ks.media.load_clip(path,0,17,ROOT/'temp')
        self.assertEqual(fps,15)
        self.assertEqual(len(frames),17)
        self.assertIsNone(audio)

if __name__=='__main__':
    try:unittest.main(verbosity=2)
    finally:TEMP.cleanup()
