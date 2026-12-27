"""CPU contract tests. No weights, GPU inference or remote writes."""
from __future__ import annotations
import ast
import copy
import importlib.util
import json
import hashlib
import os
import re
import math
import shutil
import sys
import fcntl
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
from PIL import Image

BUNDLE = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


refs = load_module("four_refs_test", BUNDLE / "runtime/four_references.py")
installer = load_module("four_refs_image_patch", BUNDLE / "patch_image.py")
BASE_SOURCE = BUNDLE / "tests/fixtures/disk_chain_before.py"


def controller_fixture():
    values = dict(action="Start new run", run_name="original", source_video="source.mp4",
        character_image="character.png", duration_seconds=19.0, start_seconds=0.0,
        resolution="768", window_frames="124", target_person="person", selection="largest",
        selection_index=0, mask_expansion=64, seed=904239, review_mode="Auto check + retry",
        max_retries=2, prompt="original")
    return {"id": "original", "nodes": [{"id": 1, "type": "H3SwapDiskChain", "inputs": [],
        "outputs": [{"name": "status", "type": "STRING", "links": [1]}], "size": [650, 850],
        "widgets_values_named": values, "widgets_values": list(values.values()), "properties": {}},
        {"id": 2, "type": "PreviewAny", "inputs": [{"name": "source", "link": 1}], "outputs": []},
        {"id": 3, "type": "Note", "widgets_values": ["old"], "widgets_values_named": {"text": "old"}}],
        "links": [[1, 1, 0, 2, 0, "STRING"]], "extra": {}, "version": 0.4}


def recipe_fixture():
    names = ("source", "reference", "prepare", "subject", "select", "expand_mask", "plan", "start",
             "end", "video", "save", "window", "append", "finish", "track", "recover", "first_frame", "detect")
    graph = {name: {"class_type": "Fixture", "inputs": {}} for name in names}
    graph["reference"]["class_type"] = "LoadImage"
    graph["reference_conditioning"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {
        "ref_images.ref_image_0": ["reference", 0], "ref_videos.ref_video_0": ["window", 5],
        "vae": ["video_vae", 0], "ref_image_size": "match", "prompt": "original"}}
    graph["video_vae"] = {"class_type": "VAELoader", "inputs": {"vae_name": "unchanged.safetensors"}}
    for name in ("model", "text", "sampler", "schedule", "adapter", "turbo", "guide", "history", "edit_mask"):
        graph[name] = {"class_type": "Unchanged", "inputs": {"sentinel": name}}
    return graph


def compile_functions(text, injected=None):
    """Execute exact reviewed function bodies, with explicit test-only dependencies."""
    parsed = ast.parse(text)
    functions = [node for node in parsed.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    namespace = {"copy": copy, "Path": Path, "HISTORY": 18, "MODES": ("Auto check + retry", "Review every chunk"), "FACE_BODY_CONTRACT": "face-body-roles-v1",
                 "ChainError": ValueError, "validate_api_graph": lambda graph: None,
                 "wire_references": refs.wire_references}
    if injected:
        namespace.update(injected)
    exec(compile(ast.Module(body=functions, type_ignores=[]), "reviewed_disk_chain.py", "exec"), namespace)
    return namespace


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.inputs = self.root / "input"
        self.inputs.mkdir()
        self.images = []
        for number in range(1, 5):
            path = self.inputs / f"image{number}.png"
            Image.new("RGB", (32, 48), (number * 40, 60, 90)).save(path)
            self.images.append(path)

    def config(self, selection=None):
        selection = self.images if selection is None else selection
        base = dict(reference=str(self.images[0]), reference_sha256=refs.digest(self.images[0]),
                    input_root=str(self.inputs), target_person="person", source=str(self.inputs / "source.mp4"),
                    duration_seconds=10.0, start_seconds=0.0, resolution="768", window_frames=124,
                    selection="largest", selection_index=0, mask_expansion=64, seed=904239,
                    review_mode="Review every chunk", max_retries=0, run_name="test_run")
        base.update(refs.create_reference_config(self.images[0], selection, self.inputs, "person"))
        return base

    def test_all_four_roles(self):
        config = self.config()
        rows = refs.reference_records(config)
        self.assertEqual([r["label"] for r in rows], [refs.FACE_LABEL] + [refs.EXTRA_LABEL] * 3)
        self.assertEqual([r["picture"] for r in rows], [1, 2, 3, 4])
        self.assertIn("<Picture 1> for the replacement character's facial identity", config["prompt"])
        for forbidden in ("BODY AND OUTFIT", "rear-view reference", "profile reference"):
            self.assertNotIn(forbidden, config["prompt"])

    def test_optional_blanks_keep_face_first_and_compact_native_numbers(self):
        config = self.config([self.images[0], None, None, self.images[3]])
        self.assertEqual([(r["slot"], r["picture"]) for r in config["character_references"]], [(1, 1), (4, 2)])
        self.assertIn("<Picture 2>", config["prompt"])
        self.assertNotIn("<Picture 4>", config["prompt"])

    def test_face_only_is_valid(self):
        config = self.config([self.images[0], None, None, None])
        self.assertEqual(len(refs.reference_records(config)), 1)
        self.assertNotIn("<Picture 2>", config["prompt"])

    def test_missing_face_rejected(self):
        with self.assertRaisesRegex(ValueError, "Image 1"):
            refs.create_reference_config(self.images[0], [None, self.images[1]], self.inputs, "person")

    def test_more_than_four_rejected(self):
        with self.assertRaises(ValueError):
            self.config(self.images + [self.images[0]])

    def test_primary_face_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            self.config([self.images[1], self.images[2]])

    def test_missing_additional_not_silently_dropped(self):
        with self.assertRaises(OSError):
            self.config([self.images[0], self.inputs / "missing.png"])

    def test_non_image_rejected(self):
        path = self.inputs / "broken.png"; path.write_bytes(b"not an image")
        with self.assertRaises(OSError): self.config([self.images[0], path])

    def test_animated_reference_rejected(self):
        path = self.inputs / "animated.webp"
        a, b = Image.new("RGB", (32, 32), "red"), Image.new("RGB", (32, 32), "blue")
        a.save(path, save_all=True, append_images=[b], duration=100, loop=0, lossless=True)
        with self.assertRaisesRegex(ValueError, "still image"):
            self.config([self.images[0], path])

    def test_external_path_rejected(self):
        outside = self.root / "outside.png"; Image.new("RGB", (32, 32)).save(outside)
        with self.assertRaises(ValueError): self.config([self.images[0], outside])

    def test_symlink_rejected(self):
        link = self.inputs / "linked.png"; link.symlink_to(self.images[1])
        with self.assertRaises(ValueError): self.config([self.images[0], link])

    def test_parent_traversal_rejected(self):
        with self.assertRaises(ValueError):
            self.config([self.images[0], self.inputs / "../input/image2.png"])

    def test_unknown_prompt_tags_rejected(self):
        for text in ("Use <Picture 5>", "Match <Video 2>", "Use <Subject 1>"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                refs.compose_prompt("person", 4, text)

    def test_extra_instructions_retained(self):
        self.assertTrue(refs.compose_prompt("person", 4, "Keep the blue jacket.").endswith("Keep the blue jacket."))

    def test_prompt_nul_and_oversize_rejected(self):
        for text in ("bad\x00text", "x" * 12001):
            with self.assertRaises(ValueError): refs.compose_prompt("person", 4, text)

    def test_original_change_rejects_resume(self):
        config = self.config(); self.images[2].write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Image 3 changed"):
            refs.validate_saved_references(config)

    def test_changed_prompt_contract_rejected(self):
        config = self.config(); config["prompt"] = "Changed instructions"
        with self.assertRaises(ValueError): refs.reference_records(config)

    def test_reference_reordering_rejected(self):
        config = self.config(); config["character_references"][1:3] = config["character_references"][2:0:-1]
        with self.assertRaises(ValueError): refs.reference_records(config)

    def test_legacy_body_contract_rejected(self):
        config = self.config(); config["body_reference"] = str(self.images[1])
        with self.assertRaises(ValueError): refs.reference_records(config)

    def test_stage_all_refs_and_reuse_exact_snapshots(self):
        config = self.config(); stage = self.inputs / "stage"; stage.mkdir()
        first = refs.stage_reference_set(config, stage, stage / "character.png")
        hashes = [refs.digest(path) for path in first]
        second = refs.stage_reference_set(config, stage, stage / "character.png")
        self.assertEqual(first, second)
        self.assertEqual(hashes, [r["sha256"] for r in config["character_references"]])
        self.assertFalse(list(stage.glob(".character-ref-*")))

    def test_staged_change_rejected_before_next_job(self):
        config = self.config(); stage = self.inputs / "stage"; stage.mkdir()
        paths = refs.stage_reference_set(config, stage, stage / "character.png")
        paths[3].write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "Image 4 changed"):
            refs.verify_reference_snapshots(config, paths)

    def test_incomplete_staged_list_rejected(self):
        config = self.config()
        with self.assertRaises(ValueError): refs.verify_reference_snapshots(config, self.images[:2])

    def test_staged_symlink_rejected(self):
        config = self.config(); stage = self.inputs / "stage"; stage.mkdir()
        (stage / "character_ref_2.png").symlink_to(self.images[1])
        with self.assertRaises(ValueError): refs.stage_reference_set(config, stage, stage / "character.png")

    def test_reference_summary_contains_all_images(self):
        self.assertEqual(refs.reference_file_map(self.config()), {f"Picture {i}": f"image{i}.png" for i in range(1, 5)})
        self.assertEqual(refs.reference_file_map({}), {})

    def test_four_images_route_separately_without_changing_video_or_vae(self):
        config = self.config(); graph = recipe_fixture(); graph["reference"]["inputs"]["image"] = "image1.png"
        before = copy.deepcopy(graph)
        refs.wire_references(graph, config, [p.name for p in self.images])
        cond = graph["reference_conditioning"]["inputs"]
        self.assertEqual([cond[f"ref_images.ref_image_{i}"] for i in range(4)],
                         [["reference", 0], ["character_reference_2", 0], ["character_reference_3", 0], ["character_reference_4", 0]])
        self.assertEqual(cond["vae"], before["reference_conditioning"]["inputs"]["vae"])
        self.assertEqual(cond["ref_videos.ref_video_0"], before["reference_conditioning"]["inputs"]["ref_videos.ref_video_0"])
        self.assertEqual(cond["ref_image_size"], "match")

    def test_missing_worker_reference_rejected(self):
        graph = recipe_fixture(); graph["reference"]["inputs"]["image"] = "image1.png"
        with self.assertRaises(ValueError): refs.wire_references(graph, self.config(), ["image1.png"])

    def test_worker_path_escape_rejected(self):
        graph = recipe_fixture(); graph["reference"]["inputs"]["image"] = "image1.png"
        with self.assertRaises(ValueError):
            refs.wire_references(graph, self.config(), ["image1.png", "../outside.png", "a.png", "b.png"])

    def test_visual_conditioning_must_be_connected(self):
        graph = recipe_fixture(); graph["reference"]["inputs"]["image"] = "image1.png"
        del graph["reference_conditioning"]["inputs"]["vae"]
        with self.assertRaises(ValueError): refs.wire_references(graph, self.config(), [p.name for p in self.images])

    def test_recovery_retains_every_selection_and_optional_gap(self):
        config = self.config([self.images[0], None, self.images[2], self.images[3]])
        workflows = self.root / "workflows"; workflows.mkdir()
        graph, _ = refs.make_workflow_pair(controller_fixture())
        (workflows / (refs.WORKFLOW + ".json")).write_text(json.dumps(graph))
        for resume in (False, True):
            ca, api = refs.recover_workflow(config, resume=resume, factory_root=self.root)
            values = ca["nodes"][0]["widgets_values_named"]
            self.assertEqual([values[x] for x in refs.FIELDS], ["image1.png", refs.NONE, "image3.png", "image4.png"])
            self.assertEqual(values, api["1"]["inputs"])
            self.assertEqual(values["action"], "Resume" if resume else "Start new run")
            self.assertEqual(values["run_name"] == config["run_name"], resume)

    def test_real_worker_function_preserves_non_reference_nodes_every_segment_retry(self):
        original = BASE_SOURCE.read_text()
        old = compile_functions(original)
        new = compile_functions(installer.change_chain(original))
        config = self.config(); base = recipe_fixture()
        legacy = copy.deepcopy(config)
        legacy.pop("reference_mode")
        previous = {"checkpoint": "accepted/history.npz", "checkpoint_sha256": "a" * 64}
        for history in (0, 18):
            for attempt in (0, 1, 2):
                with self.subTest(history=history, attempt=attempt):
                    segment = {"index": 0 if history == 0 else 1, "history_frames": history, "new_frames": 106}
                    args = (segment, "clip.mkv", "image1.png", "attempt", previous if history else None, attempt)
                    baseline = old["make_job"](base, legacy, *args)
                    actual = new["make_job"](base, config, *args, character_reference_files=[p.name for p in self.images])
                    for key in baseline:
                        if key not in ("reference", "reference_conditioning"):
                            self.assertEqual(actual[key], baseline[key], key)
                    extra_keys = {key for key in actual if key not in baseline}
                    self.assertEqual(extra_keys, {f"character_reference_{i}" for i in (2, 3, 4)})
                    cond = actual["reference_conditioning"]["inputs"]
                    for i in range(4): self.assertIn(f"ref_images.ref_image_{i}", cond)
                    self.assertEqual(actual["plan"]["inputs"]["history_frames"], "18")

    def test_legacy_single_reference_job_is_unchanged(self):
        old = compile_functions(BASE_SOURCE.read_text())
        new = compile_functions(installer.change_chain(BASE_SOURCE.read_text()))
        config = self.config(); config.pop("reference_mode")
        segment = {"index": 0, "history_frames": 0, "new_frames": 124}
        args = (recipe_fixture(), config, segment, "clip.mkv", "image1.png", "attempt")
        self.assertEqual(old["make_job"](*args), new["make_job"](*args))


class ControllerTests(unittest.TestCase):
    setUp = ReferenceTests.setUp
    config = ReferenceTests.config
    # Run the reviewed, transformed controller with a fake generation client.
    # Disk snapshots, config, review/retry state and checkpoint hashes are real;
    # model inference, video decoding/encoding and the quality gate are mocked.
    def controller(self):
        source = self.inputs / "source.mp4"; source.write_bytes(b"synthetic-source-fixture")
        output = self.root / "output"; output.mkdir(exist_ok=True)
        recipe = self.root / "base.api.json"; recipe.write_text(json.dumps(recipe_fixture()))
        package = types.ModuleType("four_refs_controller_fixture")
        package.__path__ = []
        precision = types.ModuleType("four_refs_controller_fixture.precision")
        precision.profile = lambda: "baseline"; precision.BF16 = "bf16_full"
        modules = patch.dict(sys.modules, {package.__name__: package, precision.__name__: precision})
        modules.start(); self.addCleanup(modules.stop)
        def inside(path, root):
            path, root = Path(path).resolve(), Path(root).resolve()
            if not path.is_relative_to(root) or path == root: raise ValueError("escape")
            return path
        def atomic(path, value):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(json.dumps(value))
        def normalized(config, path, logs, stop):
            Path(path).write_bytes(b"prepared-source")
            return {"frames": 240, "width": 32, "height": 32}
        def extract(source, target, segment, logs, stop):
            Path(target).write_bytes(b"source-window")
        def assemble(rows, source, path, frames, logs, stop, metadata=None):
            Path(path).write_bytes(b"assembled-fixture")
            return {"frames": frames}
        def receipt(path, *args): return json.loads((Path(path)/"receipt.json").read_text())
        plan = [{"index": 0, "history_frames": 0, "new_frames": 124, "input_frames": 124},
                {"index": 1, "history_frames": 18, "new_frames": 116, "input_frames": 134}]
        namespace = compile_functions(installer.change_chain(BASE_SOURCE.read_text()), {
            "__package__": package.__name__, "__file__": str(BASE_SOURCE),
            "json": json, "shutil": shutil, "math": math, "re": re, "os": os, "fcntl": fcntl,
            "VERSION": "2026-10-26.2", "RECIPE": recipe,
            "VIDEO_EXT": {".mp4"}, "IMAGE_EXT": {".png"}, "VALID_WINDOWS": (56,73,90,107,124),
            "read_json": lambda path: json.loads(Path(path).read_text()), "sha256": refs.digest,
            "json_digest": lambda value: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest(),
            "atomic_json": atomic, "inside": inside, "validate_prompt": lambda text: None,
            "metadata_enabled": lambda: False, "create_reference_config": refs.create_reference_config,
            "validate_saved_references": refs.validate_saved_references,
            "stage_reference_set": refs.stage_reference_set, "verify_reference_snapshots": refs.verify_reference_snapshots,
            "schema_check": lambda *a: None, "normalize_source": normalized,
            "plan_segments": lambda *a: copy.deepcopy(plan), "extract_segment": extract,
            "verify_receipt": receipt, "load_arrays": lambda *a, **k: {},
            "assess_join": lambda *a: {"verdict": "pass", "flags": []},
            "log_event": lambda *a: None, "check_stop": lambda *a: None, "Stopped": type("Stopped", (Exception,), {})})
        namespace.update(runtime_signature=lambda *a: {"fixture": "same-engine"}, assemble=assemble,
                         preview_part=lambda *a: None, join_preview=lambda *a: None)
        run = namespace["create_run"](source=source, reference=self.images[0], character_references=self.images,
            input_root=self.inputs, output_root=output, run_name="controller_test", duration=10,
            review="Review every chunk", retries=0, prompt="")
        class Client:
            def __init__(self): self.jobs = []; self.current = None
            def wait_idle(self): pass
            def clear_memory(self): pass
            def cancel_owned(self): pass
            def request(self, path):
                return {"H3SwapDiskSave": {}, "H3SwapDiskHistory": {}} if path == "/object_info" else {}
            def queue(self, graph):
                self.jobs.append(copy.deepcopy(graph))
                folder = output / graph["disk_save"]["inputs"]["folder"]
                (folder/"master.mkv").write_bytes(b"fake-render")
                (folder/"history.npz").write_bytes(b"fake-history")
                atomic(folder/"receipt.json", {"width": 32, "height": 32,
                    "files": {"history.npz": refs.digest(folder/"history.npz")}})
                return str(len(self.jobs))
            def wait(self, ident): return {"status": {"status_str": "success"}}
        return namespace, run, Client()

    def test_controller_review_retry_continue_keeps_four_snapshots(self):
        controller, run, client = self.controller()
        first = controller["execute"](run, client)
        self.assertEqual(first["status"], "needs_review"); self.assertEqual(len(client.jobs), 1)
        state_path = run/"state.json"
        # The same state transition used by the existing Retry candidate action.
        state = json.loads(state_path.read_text()); state.update(candidate=None, pending=None, attempt=1, status="retry_requested")
        state_path.write_text(json.dumps(state))
        retry = controller["execute"](run, client)
        self.assertEqual(retry["status"], "needs_review"); self.assertEqual(len(client.jobs), 2)
        state = json.loads(state_path.read_text()); state["candidate"]["manual_approval"] = True
        state_path.write_text(json.dumps(state))
        second = controller["execute"](run, client)
        self.assertEqual(second["status"], "needs_review"); self.assertEqual(len(client.jobs), 3)
        state = json.loads(state_path.read_text()); state["candidate"]["manual_approval"] = True
        state_path.write_text(json.dumps(state))
        done = controller["execute"](run, client)
        self.assertEqual(done["status"], "complete"); self.assertEqual(len(done["chunks"]), 2)
        ref_sets = []
        for graph in client.jobs:
            cond = graph["reference_conditioning"]["inputs"]
            identifiers = [cond[f"ref_images.ref_image_{i}"][0] for i in range(4)]
            ref_sets.append([graph[ident]["inputs"]["image"] for ident in identifiers])
        self.assertEqual(ref_sets[0], ref_sets[1]); self.assertEqual(ref_sets[1], ref_sets[2])
        self.assertNotEqual(client.jobs[0]["plan"]["inputs"]["seed"], client.jobs[1]["plan"]["inputs"]["seed"])
        self.assertIn("checkpoint", client.jobs[2])
        self.assertEqual(client.jobs[2]["track"]["inputs"]["initial_mask"], ["checkpoint", 1])

    def test_controller_rejects_changed_original_before_any_new_request(self):
        controller, run, client = self.controller()
        controller["execute"](run, client)
        self.images[1].write_bytes(b"changed-original")
        with self.assertRaisesRegex(ValueError, "Image 2 changed"):
            controller["execute"](run, client)
        self.assertEqual(len(client.jobs), 1)

    def test_controller_rejects_changed_snapshot_on_resume(self):
        controller, run, client = self.controller()
        controller["execute"](run, client)
        snapshot = self.inputs / "h3_chain_v2_controller_test" / "character_ref_3.png"
        snapshot.write_bytes(b"changed-snapshot")
        with self.assertRaisesRegex(ValueError, "Image 3 changed"):
            controller["execute"](run, client)
        self.assertEqual(len(client.jobs), 1)


class PatchAndWorkflowTests(unittest.TestCase):
    def test_reviewed_source_fixture_is_byte_exact(self):
        self.assertEqual(installer.blob(BASE_SOURCE.read_bytes()), installer.EXPECTED_BLOBS["swapkit/disk_chain.py"])

    def test_patch_compiles(self):
        compile(installer.change_chain(BASE_SOURCE.read_text()), "disk_chain.py", "exec")

    def test_unknown_baseline_anchor_fails(self):
        with self.assertRaises(ValueError):
            installer.change_chain(BASE_SOURCE.read_text().replace("prompt=None, body_reference=None", "prompt=None, other=None"))

    def test_inference_independent_functions_unchanged(self):
        a, b = ast.parse(BASE_SOURCE.read_text()), ast.parse(installer.change_chain(BASE_SOURCE.read_text()))
        before = {n.name: ast.dump(n) for n in a.body if isinstance(n, ast.FunctionDef)}
        after = {n.name: ast.dump(n) for n in b.body if isinstance(n, ast.FunctionDef)}
        for name in before.keys() - {"create_run", "make_job", "execute"}:
            self.assertEqual(before[name], after[name], name)

    def test_snapshot_check_precedes_job_submission(self):
        text = installer.change_chain(BASE_SOURCE.read_text())
        a = text.index("verify_reference_snapshots(config, character_reference_paths)")
        b = text.index("graph=make_job", a)
        c = text.index("ident=client.queue(graph)", b)
        self.assertLess(a, b); self.assertLess(b, c)
        self.assertIn("character_reference_files=[p.relative_to(inputs)", text)

    def test_changed_references_checked_before_comfy_client_created(self):
        text = installer.change_chain(BASE_SOURCE.read_text()).split("def execute(", 1)[1]
        self.assertLess(text.index("validate_saved_references(config)"), text.index("client=client or ComfyClient()"))

    def test_factory_has_exactly_four_selectors_and_review_first(self):
        original = controller_fixture(); before = copy.deepcopy(original)
        graph, api = refs.make_workflow_pair(original)
        self.assertEqual(original, before)
        values = graph["nodes"][0]["widgets_values_named"]
        self.assertEqual([key for key in values if key.startswith("image_")], list(refs.FIELDS))
        self.assertEqual(values["review_mode"], "Review every chunk")
        self.assertEqual(values["window_frames"], "124")
        self.assertEqual(values["resolution"], "768")
        self.assertEqual(values, api["1"]["inputs"])
        self.assertEqual(graph["links"], before["links"])

    def test_unknown_factory_widget_order_rejected(self):
        graph = controller_fixture(); graph["nodes"][0]["widgets_values"].reverse()
        with self.assertRaises(ValueError): refs.make_workflow_pair(graph)

    def test_review_page_names_new_workflow_without_changing_actions(self):
        old = '<p>Start a new shot in workflow <strong>06_H3_LowMemory_Chain_Control</strong> or <strong>09_H3_LowMemory_Face_Body_Chain</strong>. Keep other generation jobs out of the queue while a chain runs.</p>'
        source = "HTML=" + repr(old) + "\nACTIONS=('Approve candidate and continue', 'Retry candidate')\n"
        changed = installer.change_web(source)
        self.assertIn(refs.WORKFLOW, changed)
        self.assertIn("ACTIONS=('Approve candidate and continue', 'Retry candidate')", changed)

    def test_mutable_base_image_disallowed(self):
        self.assertFalse(installer.re_full_digest("ghcr.io/jsanso1497/runpod-comfy-stateless:latest"))
        self.assertTrue(installer.re_full_digest("ghcr.io/jsanso1497/runpod-comfy-stateless@sha256:" + "1" * 64))


if __name__ == "__main__":
    unittest.main()
