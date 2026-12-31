import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

P=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(P))
import build_workflows as builder
from identity_max_workflows import PROFILES
from nodepack.rules import resolve_mode, fit_native_dimensions
from nodepack import media


class IdentityMaxTests(unittest.TestCase):
    def test_required_media(self):
        for mode,slots,video in [('Video only',[],True),('Photos only',[1,3],False),('Video + photos',[1],True)]:
            self.assertEqual(resolve_mode(mode,slots,video),'References')
        for mode,slots,video in [('Video only',[1],True),('Video only',[],False),('Photos only',[1],False),('Photos only',[2,3],False),('Photos only',[1,2],True),('Video + photos',[],True),('Video + photos',[2],True),('Video + photos',[1],False)]:
            with self.assertRaises(ValueError):resolve_mode(mode,slots,video)

    def test_native_fit_keeps_aspect_and_budget(self):
        limit=2*1024**3*9//10
        for w,h in [(1920,1080),(1080,1920),(3840,2160),(10000,1000),(160,96)]:
            for seconds in (5.2,6.,8.,10.):
                frames=int(seconds*24)
                dw,dh=fit_native_dimensions(w,h,1.,frames)
                self.assertLessEqual(frames*dw*dh*12,limit)
                self.assertEqual((dw%32,dh%32),(0,0))
                self.assertLessEqual(abs(dw/dh-w/h)/(w/h),.2)
        w,h=fit_native_dimensions(1920,1080,1.,124)
        self.assertGreater(w*h,.9*1024**2)
        w,h=fit_native_dimensions(1920,1080,1.,240)
        self.assertLess(w*h,.7*1024**2)
        self.assertGreater(w*h,.5*1024**2)

    def test_distinct_graphs_and_defaults(self):
        for p in PROFILES:
            gui,api=builder.build(p)
            self.assertEqual(api['10']['inputs']['output_megapixels'],p['mp'])
            self.assertEqual(api['10']['inputs']['mode'],p['mode'])
            self.assertEqual(api['10']['inputs']['precision'],'INT8 HQ')
            self.assertEqual('11' in api,p['kind']!='photos')
            if '11' in api:self.assertEqual(api['11']['inputs']['duration_seconds'],5.2)
            self.assertEqual(sum(n['class_type']=='H3StudioOptionalImage' for n in api.values()),p['slots'])
            by={n['id']:n for n in gui['nodes']}
            for edge,src,out,dst,inp,kind in gui['links']:
                self.assertIn(edge,by[src]['outputs'][out]['links'])
                name=by[dst]['inputs'][inp]['name']
                self.assertEqual(by[dst]['inputs'][inp]['link'],edge)
                self.assertEqual(api[str(dst)]['inputs'][name],[str(src),out])
            self.assertEqual(api['19']['inputs'],{'plan':['12',0]})
            self.assertEqual(api['15']['inputs']['conditioning'],['19',0])

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg unavailable')
    def test_actual_long_clip(self):
        try:import torch
        except ImportError:self.skipTest('Torch unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'long.mp4'
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=160x96:rate=24','-t','10.5','-c:v','libx264','-pix_fmt','yuv420p','-y',str(path)],check=True)
            for duration,expected in [(5.2,124),(10.,226)]:
                result=media.extract(path,0.,duration,False,fit_decoded_budget=True)
                self.assertEqual(result['frames'].shape[0],expected)
                self.assertEqual(result['summary']['representation'],'native video')
                self.assertEqual(result['summary']['reference_frames'],expected)
                self.assertIn('decoded_budget_fit',result['summary'])

if __name__=='__main__':unittest.main()
