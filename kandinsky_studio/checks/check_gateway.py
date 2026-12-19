"""Exercise the production gateway against a mock upstream, not ComfyUI."""
from pathlib import Path
import base64
import http.server
import json
import os
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request
import urllib.error
import unittest

BASE=Path(__file__).resolve().parents[1]
ROOT=Path(tempfile.mkdtemp(prefix='ks-gateway-'))
os.chmod(ROOT,0o755)
PASSWORD='local-gateway-test-password-1234'
AUTH='Basic '+base64.b64encode(('workbench:'+PASSWORD).encode()).decode()

def freeport():
    with socket.socket() as s:s.bind(('127.0.0.1',0));return s.getsockname()[1]
class Backend(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        value=json.dumps({'host':self.headers.get('Host'),'proto':self.headers.get('X-Forwarded-Proto'),'path':self.path}).encode()
        self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(value)
    def log_message(self,*args):pass

class GatewayChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.public=freeport();cls.backend=http.server.ThreadingHTTPServer(('127.0.0.1',0),Backend)
        threading.Thread(target=cls.backend.serve_forever,daemon=True).start()
        for name in ('logs','input','output','run'):(ROOT/name).mkdir()
        (ROOT/'status.json').write_text('{"state":"ready","message":"Local mock gateway check"}')
        (ROOT/'logs/startup.log').write_text('mock test only')
        (ROOT/'output/test.bin').write_bytes(bytes(range(256)))
        subprocess.run(['htpasswd','-iBc',str(ROOT/'run/htpasswd'),'workbench'],input=PASSWORD+'\n',text=True,check=True,capture_output=True)
        os.chmod(ROOT/'run/htpasswd',0o644)
        conf=(BASE/'runtime/nginx.conf').read_text()
        conf=conf.replace('/run/kandinsky-studio',str(ROOT/'run')).replace('/workspace/kandinsky-studio',str(ROOT))
        conf=conf.replace('/opt/kandinsky-studio',str(BASE)).replace('listen 8188;',f'listen 127.0.0.1:{cls.public};')
        conf=conf.replace('127.0.0.1:8189',f'127.0.0.1:{cls.backend.server_port}')
        (ROOT/'nginx.conf').write_text(conf)
        subprocess.run(['nginx','-t','-c',str(ROOT/'nginx.conf')],check=True,capture_output=True)
        cls.nginx=subprocess.Popen(['nginx','-c',str(ROOT/'nginx.conf'),'-g','daemon off;'],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        for _ in range(30):
            try:
                with socket.create_connection(('127.0.0.1',cls.public),timeout=.2):break
            except OSError:time.sleep(.1)
        cls.base=f'http://127.0.0.1:{cls.public}'
    @classmethod
    def tearDownClass(cls):
        cls.nginx.terminate();cls.nginx.wait(timeout=5);cls.nginx.stderr.close()
        cls.backend.shutdown();cls.backend.server_close()
    def req(self,path,auth=True,headers=None):
        h={'Authorization':AUTH} if auth else {};h.update(headers or {})
        try:
            with urllib.request.urlopen(urllib.request.Request(self.base+path,headers=h),timeout=5) as r:return r.status,r.headers,r.read()
        except urllib.error.HTTPError as e:return e.code,e.headers,e.read()
    def test_auth_every_surface(self):
        for path in ('/','/object_info','/studio/','/status.json','/startup.log','/files/output/test.bin','/studio-workflows/00_Image_Native_Faithful.json'):
            status,headers,_=self.req(path,False)
            self.assertEqual(status,401,path);self.assertIn('no-store',headers.get('Cache-Control',''))
    def test_login_root_and_query(self):
        for path in ('/','/?utm_source=test','/object_info'):
            status,headers,_=self.req(path);self.assertEqual(status,200);self.assertIn('no-store',headers.get('Cache-Control',''))
    def test_host_proto_preserved(self):
        _,_,body=self.req('/object_info',headers={'Host':'example-8188.proxy.runpod.net','X-Forwarded-Proto':'https'})
        data=json.loads(body);self.assertEqual(data['host'],'example-8188.proxy.runpod.net');self.assertEqual(data['proto'],'https')
    def test_download_and_ranges(self):
        status,_,body=self.req('/files/output/test.bin');self.assertEqual(status,200);self.assertEqual(len(body),256)
        status,headers,body=self.req('/files/output/test.bin',headers={'Range':'bytes=0-63'})
        self.assertEqual(status,206);self.assertEqual(body,bytes(range(64)))
    def test_guide_and_workflows(self):
        status,_,body=self.req('/studio/');self.assertEqual(status,200);self.assertIn(b'Kandinsky',body)
        status,_,body=self.req('/studio-workflows/00_Image_Native_Faithful.json');self.assertEqual(status,200);self.assertIn('nodes',json.loads(body))
    def test_local_browser_guide(self):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest('Playwright is not installed; HTTP checks still apply.')
        if not Path('/usr/bin/chromium').exists():
            self.skipTest('Chromium is not installed; HTTP checks still apply.')
        (BASE/'reports').mkdir(exist_ok=True)
        with sync_playwright() as p:
            browser=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox'])
            context=browser.new_context(http_credentials={'username':'workbench','password':PASSWORD},viewport={'width':1200,'height':900})
            page=context.new_page();page.set_content((BASE/'site/index.html').read_text(),wait_until='load')
            self.assertEqual(page.locator('article').count(),12)
            self.assertTrue(page.get_by_role('heading',name='Kandinsky Restoration Studio').is_visible())
            self.assertEqual(page.evaluate('document.documentElement.scrollWidth <= window.innerWidth'),True)
            page.screenshot(path=str(BASE/'reports/guide-desktop.png'),full_page=True)
            page.set_viewport_size({'width':390,'height':844})
            self.assertEqual(page.evaluate('document.documentElement.scrollWidth <= window.innerWidth'),True)
            page.screenshot(path=str(BASE/'reports/guide-mobile.png'),full_page=True)
            context.close();browser.close()

if __name__=='__main__':unittest.main(verbosity=2)
