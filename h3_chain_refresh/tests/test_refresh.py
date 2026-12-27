"""Standard-library tests; no model files, GPU, network, or real GitHub writes."""
from __future__ import annotations
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import types
import unittest
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

build = module("refresh_build", BASE / "build_context.py")
package = types.ModuleType("refresh_test_runtime")
package.__path__ = [str(BASE / "runtime")]
sys.modules[package.__name__] = package
runtime = module("refresh_test_runtime.chain_refresh", BASE / "runtime/chain_refresh.py")
sys.modules["refresh_test_runtime.chain_refresh"] = runtime
check = module("refresh_test_runtime.chain_refresh_check", BASE / "runtime/chain_refresh_check.py")


def fixture(root):
    (root / "swapkit").mkdir(parents=True)
    (root / "workflows").mkdir()
    (root / "tests").mkdir()
    (root / "swapkit/runtime.py").write_text(
        'import os\n'
        'async def main_async(root):\n'
        '    status={}\n'
        '    app=make_app(os.environ.get("WB_PASSWORD",""),status)\n'
        '    runner=web.AppRunner(app);await runner.setup();await web.TCPSite(runner,"0.0.0.0",8188).start()\n'
        '    logdir=root/"h3-swap/logs";logdir.mkdir(exist_ok=True)\n')
    (root / "pins.json").write_text(json.dumps({"release": "2026-10-22.1",
        "comfy": {"commit": "79be670e2d9be63e238785af307369d2b9039ed1"},
        "relay": {"commit": build.OLD_RELAY}}))
    (root / "assets.spec.json").write_text('{"assets":[{"id":"unchanged-model"}]}\n')
    (root / "requirements.txt").write_text("requests>=2.32,<3\n")
    (root / "swapkit/config.py").write_text('RELEASE = "2026-11-02.2"\n')
    (root / "swapkit/economy_batch.py").write_text(
        "from .recovery import SIMPLE_PROMPT\n"
        "def create(run, config):\n"
        "    run.mkdir(parents=True)\n"
        "    atomic_json(run/'config.json',config)\n"
        "def execute(state, config):\n"
        "    if state['status']=='complete':return state\n"
        "    client = Client()\n")
    (root / "Dockerfile.economy").write_text(
        "FROM example\nRUN python -m swapkit.build\n"
        "ENV H3_SWAP_PROMPT_ASSIST=0 H3_SWAP_FILES_BACKEND=builtin H3_SWAP_VARIANTS=akatz\n")
    (root / "swapkit/untouched.py").write_text("HISTORY=18\nSTEPS=8\nCFG=1\n")


def pair(kind="H3SwapDiskChain"):
    fields = {"run_name": "old", "duration_seconds": 19.0,
              "review_mode": "Auto check + retry"}
    if kind == "H3SwapEconomyBatch":
        fields = {"run_name": "old", "review_policy": "Approve first chunk"}
    nodes = [{"id": 1, "type": kind, "widgets_values_named": dict(fields),
              "widgets_values": list(fields.values()), "inputs": [], "outputs": []}]
    return {"id": "old", "nodes": nodes, "links": []}, {"1": {"class_type": kind, "inputs": dict(fields)}}


class SourceTests(unittest.TestCase):
    def test_patch_preserves_model_assets_and_sampling_source(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); fixture(root)
            assets = (root / "assets.spec.json").read_bytes()
            inference = (root / "swapkit/untouched.py").read_bytes()
            receipt = build.transform_tree(root)
            self.assertEqual((root / "assets.spec.json").read_bytes(), assets)
            self.assertEqual((root / "swapkit/untouched.py").read_bytes(), inference)
            self.assertEqual(json.loads((root / "pins.json").read_text())["relay"]["commit"], build.NEW_RELAY)
            self.assertIn("av==17.0.0", (root / "requirements.txt").read_text())
            self.assertIn("--finalize", (root / "Dockerfile.economy").read_text())
            self.assertIn("--static", (root / "Dockerfile.economy").read_text())
            self.assertFalse(receipt["gpu_validated"])

    def test_source_receipt_is_copied_into_image_before_finalize(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); fixture(root)
            receipt = build.transform_tree(root)
            saved = json.loads((root / "chain-refresh-source.json").read_text())
            self.assertEqual(saved, receipt)
            lines = (root / "Dockerfile.economy").read_text().splitlines()
            copy_receipt = (
                "COPY chain-refresh-source.json "
                "/opt/h3-swap/chain-refresh-source.json"
            )
            self.assertEqual(lines.count(copy_receipt), 1)
            self.assertLess(lines.index("RUN python -m swapkit.build"),
                            lines.index(copy_receipt))
            self.assertLess(lines.index(copy_receipt),
                            lines.index("RUN python -m swapkit.chain_refresh --finalize"))

    def test_fresh_workspace_log_init_before_gateway(self):
        import asyncio
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); fixture(root)
            build.transform_tree(root)
            workspace = root / "empty-workspace"; workspace.mkdir()
            logdir = workspace / "h3-swap/logs"
            self.assertFalse(logdir.exists())
            class GatewayReached(Exception):
                pass
            def gateway(password, status):
                self.assertTrue(logdir.is_dir())
                raise GatewayReached
            namespace = {"make_app": gateway}
            source = (root / "swapkit/runtime.py").read_text()
            exec(compile(source, "runtime.py", "exec"), namespace)
            for _ in range(2):
                with self.assertRaises(GatewayReached):
                    asyncio.run(namespace["main_async"](workspace))
            staged_test = root / "tests/test_chain_refresh_startup.py"
            compile(staged_test.read_text(), str(staged_test), "exec")
            self.assertIn("runtime.main_async()", staged_test.read_text())

    def test_resume_guard_precedes_client_creation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); fixture(root); build.transform_tree(root)
            text = (root / "swapkit/economy_batch.py").read_text()
            self.assertLess(text.index("require_runtime_identity(config.get"), text.index("client = Client"))
            self.assertLess(text.index("state['status']=='complete'"), text.index("require_runtime_identity(config.get"))
            self.assertIn("config['engine_identity'] = runtime_identity(ROOT)", text)

    def test_wrong_relay_pin_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); fixture(root)
            pins = json.loads((root / "pins.json").read_text()); pins["relay"]["commit"] = "0"*40
            (root / "pins.json").write_text(json.dumps(pins))
            with self.assertRaises(ValueError): build.transform_tree(root)

    def test_changed_patch_anchor_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); fixture(root)
            (root / "swapkit/config.py").write_text('RELEASE = "unexpected"\n')
            with self.assertRaises(ValueError): build.transform_tree(root)

    def test_no_output_inside_repository(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve(); (root / ".git").mkdir()
            with self.assertRaises(ValueError): build.prepare(root, root / "generated")

    def test_failed_build_stage_does_not_change_repository(self):
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d).resolve(); repo = directory / "repo"; repo.mkdir(); (repo / ".git").mkdir()
            sentinel = repo / "existing"; sentinel.write_text("keep me")
            destination = directory / "context"
            def bad_source(repo, stage):
                fixture(stage)
                (stage / "swapkit/config.py").write_text("invalid anchor")
            with patch.object(build, "extract_base", bad_source):
                with self.assertRaises(ValueError): build.prepare(repo, destination)
            self.assertFalse(destination.exists())
            self.assertEqual(sentinel.read_text(), "keep me")
            self.assertFalse(list(directory.glob("h3-chain-stage-*")))


class ArchiveTests(unittest.TestCase):
    def archive(self, names):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w") as out:
            for name, mode in names:
                info = tarfile.TarInfo(name)
                if mode == "file":
                    info.size = 2; out.addfile(info, io.BytesIO(b"ok"))
                else:
                    info.type = tarfile.SYMTYPE; info.linkname = "/tmp/escape"; out.addfile(info)
        return stream.getvalue()

    def test_valid_archive(self):
        self.assertEqual(build.archive_files(self.archive([("swapkit/test.py", "file")]))["swapkit/test.py"][0], b"ok")
    def test_parent_path_rejected(self):
        with self.assertRaises(ValueError): build.archive_files(self.archive([("../escape", "file")]))
    def test_absolute_path_rejected(self):
        with self.assertRaises(ValueError): build.archive_files(self.archive([("/escape", "file")]))
    def test_symlink_rejected(self):
        with self.assertRaises(ValueError): build.archive_files(self.archive([("link", "symlink")]))
    def test_duplicate_path_rejected(self):
        with self.assertRaises(ValueError): build.archive_files(self.archive([("file", "file"), ("file", "file")]))
    def test_parent_shadow_rejected(self):
        with self.assertRaises(ValueError): build.archive_files(self.archive([("a", "file"), ("a/b", "file")]))


class IdentityTests(unittest.TestCase):
    def test_stable_identity_is_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); fixture(root)
            first = runtime.runtime_identity(root)
            runtime.require_runtime_identity(first, runtime.runtime_identity(root))
    def test_missing_old_binding_rejected(self):
        with self.assertRaises(ValueError): runtime.require_runtime_identity(None, {"format": runtime.IDENTITY_FORMAT})
    def test_different_engine_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); fixture(root); old = runtime.runtime_identity(root)
            (root / "pins.json").write_text("changed")
            with self.assertRaises(ValueError): runtime.require_runtime_identity(old, runtime.runtime_identity(root))
    def test_changed_python_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); fixture(root); old = runtime.runtime_identity(root)
            (root / "swapkit/untouched.py").write_text("HISTORY=22\n")
            with self.assertRaises(ValueError): runtime.require_runtime_identity(old, runtime.runtime_identity(root))
    def test_tampered_manifest_cannot_reuse_a_digest(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); fixture(root); current = runtime.runtime_identity(root)
            changed = copy.deepcopy(current); changed["files"]["pins.json"] = "fake"
            with self.assertRaises(ValueError): runtime.require_runtime_identity(changed, current)


class WorkflowTests(unittest.TestCase):
    def test_continuation_shortcut_sets_review_only(self):
        canvas, api = pair(); originals = copy.deepcopy((canvas, api))
        changed, recipe = runtime.alias_pair(canvas, api, "02_Continuation_Chain_Review")
        self.assertEqual((canvas, api), originals)
        self.assertEqual(recipe["1"]["inputs"]["review_mode"], "Review every chunk")
        self.assertEqual(recipe["1"]["inputs"]["duration_seconds"], 10.0)
        self.assertNotEqual(changed["id"], canvas["id"])
    def test_independent_shortcut_keeps_approval(self):
        canvas, api = pair("H3SwapEconomyBatch")
        _, result = runtime.alias_pair(canvas, api, "01_Auto_Independent_Chunks")
        self.assertEqual(result["1"]["inputs"]["review_policy"], "Approve first chunk")
    def test_unknown_widget_layout_fails(self):
        canvas, api = pair(); canvas["nodes"][0]["widgets_values"][0] = "moved"
        with self.assertRaises(ValueError): runtime.alias_pair(canvas, api, "02_Continuation_Chain_Review")
    def test_finalizer_keeps_originals(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); fixture(root)
            pins = json.loads((root / "pins.json").read_text()); pins["relay"]["commit"] = build.NEW_RELAY
            (root / "pins.json").write_text(json.dumps(pins))
            (root / "precision-profile.json").write_text('{"profile":"bf16_economy"}')
            for source, target in runtime.ALIASES:
                canvas, api = pair("H3SwapEconomyBatch" if target.startswith("01_") else "H3SwapDiskChain")
                for suffix, value in ((".json", canvas), (".api.json", api)):
                    (root / "workflows" / (source + suffix)).write_text(json.dumps(value))
            before = {p.name: p.read_bytes() for p in (root / "workflows").iterdir()}
            report = runtime.finalize(root)
            self.assertEqual(len(report["shortcuts"]), 6)
            for name, content in before.items(): self.assertEqual((root / "workflows" / name).read_bytes(), content)


class SchemaTests(unittest.TestCase):
    def test_valid_relay_contract(self):
        schema = {"H3RelayExample": {"input": {"required": {"size": ["INT", {}]}}, "output": ["IMAGE"]}}
        documents = [(Path("fixture.api.json"), {"1": {"class_type": "H3RelayExample", "inputs": {"size": 18}}})]
        self.assertEqual(check.schema_contracts(schema, documents)["relay_nodes_checked"], 1)
    def test_missing_node_rejected(self):
        documents = [(Path("x"), {"1": {"class_type": "H3RelayGone", "inputs": {}}})]
        with self.assertRaises(ValueError): check.schema_contracts({}, documents)
    def test_unknown_socket_rejected(self):
        schema = {"H3RelayExample": {"input": {"required": {"size": ["INT", {}]}}, "output": []}}
        documents = [(Path("x"), {"1": {"class_type": "H3RelayExample", "inputs": {"old_socket": 18}}})]
        with self.assertRaises(ValueError): check.schema_contracts(schema, documents)
    def test_dangling_link_rejected(self):
        schema = {"H3RelayExample": {"input": {"required": {"image": ["IMAGE", {}]}}, "output": []}}
        documents = [(Path("x"), {"1": {"class_type": "H3RelayExample", "inputs": {"image": ["missing", 0]}}})]
        with self.assertRaises(ValueError): check.schema_contracts(schema, documents)


if __name__ == "__main__":
    unittest.main()
