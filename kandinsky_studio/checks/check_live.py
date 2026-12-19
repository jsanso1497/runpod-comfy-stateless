"""Installed ComfyUI + authenticated gateway checks. Does not load AI weights."""
from pathlib import Path
import argparse
import base64
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
import uuid

BASE=Path(__file__).resolve().parents[1]
INPUT=Path('/workspace/kandinsky-studio/input')
REPORT=Path('/workspace/kandinsky-studio/live-check.json')

class Client:
    def __init__(self,base,password):
        self.base=base.rstrip('/')
        self.authorization='Basic '+base64.b64encode(('workbench:'+password).encode()).decode()
    def request(self,path,data=None,method=None,auth=True,headers=None):
        h={'Authorization':self.authorization} if auth else {}
        h.update(headers or {})
        if isinstance(data,dict):
            data=json.dumps(data).encode();h['Content-Type']='application/json'
        r=urllib.request.Request(self.base+path,data=data,headers=h,method=method)
        try:
            with urllib.request.urlopen(r,timeout=30) as out:
                return out.status,dict(out.headers),out.read()
        except urllib.error.HTTPError as e:
            return e.code,dict(e.headers),e.read()
    def json(self,path,data=None):
        status,headers,body=self.request(path,data)
        if status!=200:raise AssertionError(f'{path}: HTTP {status}: {body[:500]!r}')
        return json.loads(body)
    def upload(self,name,content):
        boundary='ks'+uuid.uuid4().hex
        data=(f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
              'Content-Type: application/octet-stream\r\n\r\n').encode()+content+(
              f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="type"\r\n\r\ninput\r\n--{boundary}--\r\n').encode()
        status,_,body=self.request('/upload/image',data,headers={'Content-Type':f'multipart/form-data; boundary={boundary}'})
        assert status==200,(status,body[:500])
        result=json.loads(body)
        return '/'.join(x for x in (result.get('subfolder',''),result['name']) if x)


def validate_schemas(info):
    checked=0
    dynamic={'image','video','unet_name','kvae_checkpoint','latent_upscaler_checkpoint'}
    for path in (BASE/'api_workflows').glob('*.json'):
        graph=json.loads(path.read_text())
        for key,node in graph.items():
            kind=node['class_type'];assert kind in info,f'Missing installed node: {kind}'
            schema=info[kind];inputs={**schema['input'].get('required',{}),**schema['input'].get('optional',{})}
            supplied=node['inputs']
            assert set(schema['input'].get('required',{}))<=set(supplied),f'{kind} required inputs changed'
            assert set(supplied)<=set(inputs),f'{kind} input names changed: {set(supplied)-set(inputs)}'
            for name,value in supplied.items():
                expected=inputs[name][0]
                if isinstance(value,list):
                    upstream=info[graph[value[0]]['class_type']]
                    actual=upstream['output'][value[1]]
                    assert expected==actual or expected=='*',f'{kind}.{name}: {expected} != {actual}'
                elif isinstance(expected,list) and name not in dynamic:
                    assert value in expected,f'{kind}.{name} no longer permits {value!r}'
                elif isinstance(expected,str):
                    if expected=='INT':assert isinstance(value,int) and not isinstance(value,bool)
                    if expected=='FLOAT':assert isinstance(value,(float,int)) and not isinstance(value,bool)
                    if expected=='BOOLEAN':assert isinstance(value,bool)
                    if expected=='STRING':assert isinstance(value,str)
            checked+=1
    return checked


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--url',default='http://127.0.0.1:8188');args=parser.parse_args()
    client=Client(args.url,os.environ['COMFY_PASSWORD'])
    for attempt in range(180):
        try:
            state=client.json('/status.json')
            if state['state']=='error':raise RuntimeError(state['message'])
            if state['state']=='ready':break
        except (OSError,AssertionError):pass
        time.sleep(2)
    else:raise RuntimeError('Workspace did not become ready')
    report={'gpu_inference_tested':False,'checks':[]}
    for path in ['/','/object_info','/studio/','/files/output/','/status.json','/startup.log']:
        status,headers,_=client.request(path,auth=False)
        assert status==401,(path,status)
        assert 'no-store' in headers.get('Cache-Control',''),(path,headers)
    report['checks'].append('Unauthenticated access rejected with no-cache headers')
    info=client.json('/object_info');report['node_instances_checked']=validate_schemas(info)
    report['checks'].append('Every workflow matches actual installed node input/output schemas')
    for path in ['/','/studio/','/studio-workflows/00_Image_Native_Faithful.json']:
        assert client.request(path)[0]==200,path
    report['checks'].append('Frontend, guide and workflow JSON served through authenticated gateway')
    INPUT.mkdir(parents=True,exist_ok=True)
    fixture=Path('/tmp/ks_cpu_fixture.mp4')
    subprocess.run(['ffmpeg','-v','error','-y','-f','lavfi','-i','testsrc2=size=192x108:rate=30',
                    '-f','lavfi','-i','sine=frequency=440:sample_rate=48000','-t','2.5',
                    '-c:v','libx264','-pix_fmt','yuv420p','-c:a','aac',str(fixture)],check=True)
    name=client.upload('ks_cpu_fixture.mp4',fixture.read_bytes())
    def n(kind,**inputs):return {'class_type':kind,'inputs':inputs}
    graph={
      '1':n('KSLoadClip',video=name,start_seconds=.25,max_frames=33),
      '2':n('KSFrameSheet',images=['1',0]),
      '3':n('SaveImage',images=['2',0],filename_prefix='CI_ContactSheet'),
      '4':n('KSFramePair',original=['1',0],restored=['1',0],source_fps=['1',1],restored_fps=['1',1],frame_index=16),
      '5':n('KSCompare',original=['4',0],restored=['4',1],label='CI_No_AI_Comparison'),
      '6':n('KSSaveVideo',images=['1',0],reference=['1',0],frame_rate=['1',1],delivery='source_size',
            encoding='h264_mp4',label='CI_No_AI_Video',audio=['1',2]),
      '7':n('KSExtractFrame',video=name,frame_index=7),
      '8':n('SaveImage',images=['7',0],filename_prefix='CI_Extracted_Frame')}
    queued=client.json('/prompt',{'prompt':graph,'client_id':'kandinsky-ci'})
    assert not queued.get('node_errors'),queued
    prompt_id=queued['prompt_id']
    for _ in range(180):
        history=client.json('/history/'+prompt_id)
        if prompt_id in history:break
        time.sleep(1)
    else:raise RuntimeError('CPU utility prompt did not finish')
    result=history[prompt_id]
    assert result.get('status',{}).get('status_str')=='success',result
    outputs=result['outputs'];assert {'3','5','6','8'}<=set(outputs),outputs.keys()
    for node,key in [('5','ks_compare'),('6','ks_video')]:
        link=outputs[node][key][0]
        status,headers,body=client.request(link)
        assert status==200 and len(body)>100,(link,status)
        assert client.request(link,auth=False)[0]==401
        if node=='6':
            status,headers,body=client.request(link,headers={'Range':'bytes=0-63'})
            assert status==206 and len(body)==64,(status,len(body))
    report['checks']+=['Real ComfyUI upload + queued CPU frame/audio/compare/export graph succeeded',
                       'Authenticated comparison and MP4 downloads; HTTP range requests supported']
    REPORT.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
