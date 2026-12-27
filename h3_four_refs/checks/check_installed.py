#!/usr/bin/env python3
"""Verify installed four-reference routing without weights or CUDA inference."""
from __future__ import annotations
import argparse
import ast
import asyncio
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types
from unittest.mock import patch

ROOT = Path("/opt/h3-swap")
BUNDLE = Path("/opt/h3-four-refs")
sys.path.insert(0, "/opt/ComfyUI")
sys.path.insert(0, str(ROOT))


def checked_native_conditioning() -> dict:
    """Execute the actual pinned native reference method using CPU test doubles.

    This checks image ordering in both conditioning payloads. It does not run the
    real image resizer, CLIP weights, VAE weights or diffusion model.
    """
    import numpy as np
    source = Path("/opt/ComfyUI/comfy_extras/nodes_minimax_h3.py").read_bytes()
    sha = hashlib.sha1(b"blob " + str(len(source)).encode() + b"\0" + source).hexdigest()
    if sha != "1ad3c6a4095fdcb756d6222f08ba589452b72091":
        raise ValueError("Native H3 source changed; requalify dynamic reference inputs")
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MiniMaxH3ReferenceToVideo")
    method = copy.deepcopy(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "execute"))
    method.decorator_list = []
    method.returns = None
    class Clip:
        def tokenize(self, prompt, **kwargs):
            self.items = kwargs["minimax_ref_items"]
            return prompt
        def encode_from_tokens_scheduled(self, tokens): return {"tokens": tokens}
    class Vae:
        def __init__(self): self.inputs = []
        def encode(self, image):
            self.inputs.append(image.copy())
            return np.zeros((1, 16, 7 if len(image) > 1 else 1, 2, 2), dtype=np.float32)
    namespace = {"math": math, "nodes": types.SimpleNamespace(), "CANVAS_MULTIPLE": 32,
        "REF_IMAGE_SHORT_EDGE": 2048, "FPS": 24,
        "_empty_av_latent": lambda *a: ({"fixture": True}, 22),
        "_resize": lambda image, *a: image, "adapt_canvas": lambda w, h: (w, h),
        "io": types.SimpleNamespace(NodeOutput=lambda *a: a),
        "node_helpers": types.SimpleNamespace(conditioning_set_values=lambda cond, values: {**cond, **values})}
    exec(compile(ast.Module(body=[method], type_ignores=[]), "installed_h3_reference_method", "exec"), namespace)
    images = {f"ref_image_{i}": np.full((1, 32, 32, 3), i / 10, dtype=np.float32) for i in range(4)}
    video = np.ones((22, 32, 32, 3), dtype=np.float32)
    clip, vae = Clip(), Vae()
    result = namespace["execute"](None, clip, "test", 32, 32, 22, vae=vae,
                                  ref_images=images, ref_videos={"ref_video_0": video})
    assert [row["type"] for row in clip.items] == ["image"] * 4 + ["video"]
    assert [row["kind"] for row in result[0]["minimax_refs"]] == ["image"] * 4 + ["video"]
    for i in range(4):
        np.testing.assert_array_equal(clip.items[i]["data"], images[f"ref_image_{i}"])
        np.testing.assert_array_equal(vae.inputs[i], images[f"ref_image_{i}"])
    return {"native_source_git_blob": sha, "ordered_images_in_text_path": 4,
            "ordered_images_in_visual_path": 4, "source_video_still_present": True,
            "scope": "Actual native execute method with CPU encoder/resizer test doubles"}


def run() -> dict:
    from PIL import Image
    from swapkit import disk_chain, recovery, disk_nodes, runtime
    from swapkit import four_references as refs, four_reference_nodes as nodes
    from swapkit.graphs import validate_graph
    from swapkit.disk_common import validate_api_graph
    from swapkit.precision import validate_recipe, PRUNED
    report = json.loads((ROOT / "four-reference-build.json").read_text())
    for name, expected in report["unchanged_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    canvas = json.loads((ROOT / "workflows" / (refs.WORKFLOW + ".json")).read_text())
    validate_graph(canvas)
    original = (BUNDLE / "originals/swapkit/disk_chain.py").read_text()
    parsed = ast.parse(original)
    functions = [n for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name in ("make_job", "retry_seed")]
    namespace = {"copy": copy, "HISTORY": 18, "FACE_BODY_CONTRACT": disk_chain.FACE_BODY_CONTRACT,
                 "ChainError": disk_chain.ChainError, "validate_api_graph": validate_api_graph}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "baseline_job_builder", "exec"), namespace)
    base = json.loads(disk_chain.RECIPE.read_text())
    checks = 0
    with tempfile.TemporaryDirectory(prefix="h3-four-ref-check-") as directory:
        workspace = Path(directory) / "workspace"
        inputs, outputs = workspace / "input", workspace / "output"
        inputs.mkdir(parents=True); outputs.mkdir()
        images = []
        for number in range(1, 5):
            path = inputs / f"image{number}.png"
            Image.new("RGB", (32, 32), (number * 40, 60, 90)).save(path)
            images.append(path)
        source = inputs / "source.mp4"; source.write_bytes(b"local-input-placeholder-not-decoded")
        with patch.dict(os.environ, {"H3_SWAP_DATA": str(workspace), "H3_SWAP_SAVE_METADATA": "1"}):
            with patch.object(disk_nodes, "_inputs", return_value=(inputs, outputs)), patch.object(nodes, "_inputs", return_value=(inputs, outputs)):
                required = nodes.H3SwapDiskChainFourReferences.INPUT_TYPES()["required"]
                control = next(n for n in canvas["nodes"] if n["type"] == refs.NODE)
                assert list(required) == list(control["widgets_values_named"]), "Widget order must round-trip"
                assert nodes.H3SwapDiskChainFourReferences.VALIDATE_INPUTS(
                    "Start new run", source.name, *[p.name for p in images], target_person="person") is True
            run_dir = disk_chain.create_run(source=source, reference=images[0], character_references=images,
                input_root=inputs, output_root=outputs, run_name="four_refs_cpu_check", duration=10,
                review="Review every chunk", retries=0, prompt="")
            config = json.loads((run_dir / "config.json").read_text())
            assert config["reference_mode"] == refs.MODE
            assert len(config["character_references"]) == 4
            for resume in (False, True):
                recovered, prompt = recovery.control_workflow(config, resume=resume)
                validate_graph(recovered); validate_api_graph(prompt)
                values = next(n for n in recovered["nodes"] if n["type"] == refs.NODE)["widgets_values_named"]
                assert [values[f] for f in refs.FIELDS] == [p.name for p in images]
                assert values["action"] == ("Resume" if resume else "Start new run")
            legacy = copy.deepcopy(config); legacy.pop("reference_mode")
            previous = {"checkpoint": str(run_dir / "prior-history.npz"), "checkpoint_sha256": "a" * 64}
            for history in (0, 18):
                for attempt in (0, 1, 2):
                    segment = {"index": 0 if history == 0 else 1, "history_frames": history, "new_frames": 106}
                    args = (segment, "source.mp4", images[0].name, "h3-cpu-check/attempt", previous if history else None, attempt)
                    old_job = namespace["make_job"](base, legacy, *args)
                    job = disk_chain.make_job(base, config, *args, character_reference_files=[p.name for p in images])
                    validate_api_graph(job); validate_recipe(job, diffusion=PRUNED)
                    for key in old_job:
                        if key not in ("reference", "reference_conditioning"):
                            assert job[key] == old_job[key], "Non-reference node changed: " + key
                    cond = job["reference_conditioning"]["inputs"]
                    assert all(f"ref_images.ref_image_{i}" in cond for i in range(4))
                    checks += 1
            images[3].write_bytes(b"changed")
            class NoQueue:
                def __getattr__(self, name):
                    raise AssertionError("Changed references must be rejected before contacting ComfyUI: " + name)
            try:
                disk_chain.execute(run_dir, client=NoQueue())
            except ValueError as exc:
                assert "Image 4 changed" in str(exc)
            else:
                raise AssertionError("Changed original reference was accepted")
        # Exercise the inherited first-start directory fix on an empty volume.
        fresh = Path(directory) / "fresh-workspace"
        class GatewayReached(Exception): pass
        def gateway(*args):
            assert (fresh / "h3-swap/logs").is_dir()
            raise GatewayReached()
        with patch.dict(os.environ, {"H3_SWAP_DATA": str(fresh), "H3_SWAP_VARIANTS": "akatz", "WB_AUTH_MODE": "basic",
                                     "WB_PASSWORD": "local-test-password-only", "H3_SWAP_SAVE_METADATA": "1"}), patch.object(runtime, "make_app", gateway):
            for _ in range(2):
                try: asyncio.run(runtime.main_async())
                except GatewayReached: pass
                else: raise AssertionError("Expected to stop before actual gateway creation")
    return {"ok": True, "actual_worker_comparisons": checks, "recovery_round_trips": 2,
            "changed_reference_blocks_queue": True, "fresh_and_existing_workspace_checked": True,
            "native_conditioning": checked_native_conditioning(),
            "scope": "Installed image CPU contracts and mocked native conditioning; no model inference",
            "gpu_validated": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = run()
    text = json.dumps(result, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text)
    print(text)
