"""Offline source and workflow checks. Does not certify model inference."""
from pathlib import Path
import ast
import json
import re
import unittest

BASE = Path(__file__).resolve().parents[1]

class StaticChecks(unittest.TestCase):
    def test_python_parses(self):
        for path in BASE.rglob('*.py'):
            with self.subTest(file=str(path.relative_to(BASE))):
                ast.parse(path.read_text(), filename=str(path))

    def test_source_pins(self):
        manifest = json.loads((BASE/'manifest.json').read_text())
        self.assertEqual(set(manifest['sources']), {'comfyui','imagesr','videosr'})
        for item in manifest['sources'].values():
            self.assertRegex(item['commit'],r'^[0-9a-f]{40}$')
            self.assertTrue(item['url'].startswith('https://github.com/'))
        self.assertEqual(set(manifest['models']), {'image','video'})
        self.assertEqual(manifest['models']['image']['revision'],'44f95143faaac940723baba66e82ad01e8f0cba7')

    def test_workflow_graphs(self):
        files = sorted((BASE/'workflows').glob('*.json'))
        self.assertEqual(len(files),12)
        schemas = json.loads((BASE/'schemas.json').read_text())
        for path in files:
            with self.subTest(workflow=path.name):
                graph = json.loads(path.read_text())
                api = json.loads((BASE/'api_workflows'/path.name).read_text())
                nodes={n['id']:n for n in graph['nodes']}
                links={link[0]:link for link in graph['links']}
                self.assertEqual(len(nodes),len(graph['nodes']))
                self.assertEqual(len(links),len(graph['links']))
                self.assertEqual(set(api),{str(n['id']) for n in nodes.values() if n['type']!='Note'})
                for node in nodes.values():
                    if node['type']=='Note': continue
                    self.assertIn(node['type'],schemas)
                    self.assertEqual(len(node['widgets_values']),len(schemas[node['type']]['widgets']))
                    for slot, value in enumerate(node['inputs']):
                        if value['link'] is None: continue
                        link=links[value['link']]
                        self.assertEqual(link[3:5],[node['id'],slot])
                        self.assertEqual(link[5],value['type'])
                        self.assertEqual(api[str(node['id'])]['inputs'][value['name']],[str(link[1]),link[2]])
                    for slot,value in enumerate(node['outputs']):
                        for link_id in value['links']:
                            link=links[link_id]
                            self.assertEqual(link[1:3],[node['id'],slot])
                            self.assertEqual(link[5],value['type'])
                    for key,value in api[str(node['id'])]['inputs'].items():
                        if isinstance(value,list):
                            self.assertIn(value[0],api)
                            source=nodes[int(value[0])]
                            self.assertLess(value[1],len(source['outputs']))
                visited=set();active=set()
                def visit(key):
                    self.assertNotIn(key,active,'Workflow contains a cycle')
                    if key in visited:return
                    active.add(key)
                    for value in api[key]['inputs'].values():
                        if isinstance(value,list):visit(value[0])
                    active.remove(key);visited.add(key)
                for key in api:visit(key)

    def test_quality_defaults(self):
        for path in (BASE/'api_workflows').glob('*.json'):
            api=json.loads(path.read_text())
            for node in api.values():
                kind=node['class_type'];inputs=node['inputs']
                if kind=='LoadKandinskyImageSR':
                    self.assertEqual(inputs['transformer_weights'],'')
                    self.assertEqual(inputs['attention'],'native')
                    for k in ('compile_vae_decoder','compile_vae_encoder','compile_dit','taef1'):
                        self.assertFalse(inputs[k])
                if kind=='KandinskyImageSRUpscale':
                    self.assertIn(inputs['creativity'],[0,1,2])
                if kind=='Kandinsky6VSRUpscale':
                    self.assertEqual(inputs['steps'],2)
                    self.assertEqual(inputs['tiles_batch_size'],1)
                    self.assertFalse(inputs['use_nabla'])
                    lu=api[inputs['latent_upscaler'][0]]['inputs']
                    guard=api[inputs['images'][0]]['inputs']
                    self.assertEqual(lu['target_scale'],inputs['scale'])
                    self.assertEqual(guard['scale'],inputs['scale'])
                if kind=='KSLoadClip':
                    self.assertLessEqual(inputs['max_frames'],33)
                    self.assertEqual((inputs['max_frames']-1)%4,0)

    def test_gateway_security(self):
        conf=(BASE/'runtime/nginx.conf').read_text()
        self.assertIn('auth_basic_user_file',conf)
        self.assertIn('no-store',conf)
        self.assertNotIn('auth_basic off',conf)
        self.assertIn('127.0.0.1:8189',conf)
        startup=(BASE/'runtime/entrypoint.py').read_text()
        self.assertIn("'--listen', '127.0.0.1'",startup)
        self.assertNotIn('enable-cors-header',startup)
        self.assertIn('len(password) < 16',startup)

if __name__=='__main__':
    unittest.main(verbosity=2)
