#!/usr/bin/env python3
"""Patch only the installed, source-verified startup-fixed H3 image.

Executed inside the new image at build time. No network, Git operations or model
changes. Reject unexpected baseline sources before changing any installed file.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil

BASE_COMMIT = "b7771295cad85a07e0db7e87afbc2adbbb21295b"
VERSION = "2026-12-27.1"
EXPECTED_BLOBS = {
    "swapkit/disk_chain.py": "127988c0a310265913d52d38b67c7a8a6b5cf6cc",
    "swapkit/recovery.py": "1d79ecfd7ff8d5098465d1cbcc26631da41220b7",
    "swapkit/disk_control.py": "e856953c2ca334b423804cf7ada996d068e1f700",
    "swapkit/disk_web.py": "63241340f13e93f7691190134c9677346f42571b",
    "custom_nodes/H3SwapTools/__init__.py": "e78fe16fb53fe147bad8eb476ed4ca1b9fbc8183",
}


def blob(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def once(text: str, old: str, new: str, name: str = "source", count: int = 1) -> str:
    if text.count(old) != count:
        raise ValueError(f"Reviewed {name} anchor changed: expected {count} matches, found {text.count(old)}")
    return text.replace(old, new)


def change_chain(text: str) -> str:
    text = once(text,
        "from .recovery import export_run, ffmetadata, sidecars, enabled as metadata_enabled\n",
        "from .recovery import export_run, ffmetadata, sidecars, enabled as metadata_enabled\n"
        "from .four_references import (create_reference_config, validate_saved_references,\n"
        "    stage_reference_set, verify_reference_snapshots, wire_references)\n", "imports")
    text = once(text, "               prompt=None, body_reference=None):\n",
                "               prompt=None, body_reference=None, character_references=None):\n", "create signature")
    text = once(text,
        "    base=read_json(RECIPE)\n    validate_api_graph(base)\n    if body_reference is not None:\n",
        "    base=read_json(RECIPE)\n    validate_api_graph(base)\n"
        "    four_config = None\n"
        "    if character_references is not None:\n"
        "        if body_reference is not None:\n"
        "            raise ChainError('Use either generic character references or the legacy face/body mode')\n"
        "        four_config = create_reference_config(reference, character_references, input_root,\n"
        "            str(target), '' if prompt is None else prompt)\n"
        "        prompt = four_config['prompt']\n"
        "    if body_reference is not None:\n", "create reference config")
    text = once(text,
        "        if body_reference is not None:\n            config.update(reference_mode='face_body',",
        "        if four_config is not None:\n"
        "            config.update(four_config)\n"
        "            (run/'effective_prompt.txt').write_text(prompt+'\\n', encoding='utf-8')\n"
        "        if body_reference is not None:\n            config.update(reference_mode='face_body',", "save config")
    text = once(text,
        "def make_job(base, config, segment, source_file, reference_file, prefix, previous=None, attempt=0, *, body_reference_file=None):\n",
        "def make_job(base, config, segment, source_file, reference_file, prefix, previous=None, attempt=0, *, body_reference_file=None, character_reference_files=None):\n", "job signature")
    # Two mode guards, one in make_job and one in execute. No history code changes.
    text = once(text, "if mode not in ('single', 'face_body'):",
                "if mode not in ('single', 'face_body', 'four_refs'):", "reference modes", count=2)
    text = once(text,
        "    if mode == 'face_body':\n        if config.get('reference_roles_version') != FACE_BODY_CONTRACT or not body_reference_file:\n",
        "    if mode == 'four_refs':\n"
        "        if body_reference_file is not None:\n"
        "            raise ChainError('Legacy body slot is not allowed in the four-reference workflow')\n"
        "        wire_references(graph, config, character_reference_files)\n"
        "    elif mode == 'face_body':\n        if config.get('reference_roles_version') != FACE_BODY_CONTRACT or not body_reference_file:\n", "job routing")
    text = once(text,
        "    graph['prepare']['inputs'].update(duration_seconds=0.,resolution=config['resolution'])\n",
        "    if mode != 'four_refs' and character_reference_files is not None:\n"
        "        raise ChainError('Cannot add character references to an existing legacy run')\n\n"
        "    graph['prepare']['inputs'].update(duration_seconds=0.,resolution=config['resolution'])\n", "legacy job guard")
    text = once(text,
        "    if state.get('status')=='complete': return state\n    lock=",
        "    if state.get('status')=='complete': return state\n"
        "    if config.get('reference_mode') == 'four_refs':\n"
        "        validate_saved_references(config)\n"
        "    elif 'character_references' in config or 'four_reference_contract' in config:\n"
        "        raise ChainError('Additional references cannot be injected into a legacy run')\n"
        "    lock=", "early resume validation")
    text = once(text,
        "        if mode == 'face_body':\n            if (config.get('reference_roles_version') != FACE_BODY_CONTRACT\n",
        "        if mode == 'four_refs':\n"
        "            validate_saved_references(config)\n"
        "        elif mode == 'face_body':\n            if (config.get('reference_roles_version') != FACE_BODY_CONTRACT\n", "execute routing")
    text = once(text,
        "        body_reference = None\n        if mode == 'face_body':\n",
        "        character_reference_paths = (stage_reference_set(config, stage, reference)\n"
        "            if mode == 'four_refs' else None)\n"
        "        body_reference = None\n        if mode == 'face_body':\n", "snapshots")
    text = once(text,
        "                graph=make_job(base,config,segment,bounded_source.relative_to(inputs).as_posix(),\n",
        "                if character_reference_paths is not None:\n"
        "                    verify_reference_snapshots(config, character_reference_paths)\n"
        "                graph=make_job(base,config,segment,bounded_source.relative_to(inputs).as_posix(),\n", "per-job guard")
    text = once(text,
        "                    body_reference_file=body_reference.relative_to(inputs).as_posix() if body_reference is not None else None)\n",
        "                    body_reference_file=body_reference.relative_to(inputs).as_posix() if body_reference is not None else None,\n"
        "                    character_reference_files=[p.relative_to(inputs).as_posix() for p in character_reference_paths]\n"
        "                        if character_reference_paths is not None else None)\n", "per-job references")
    ast.parse(text)
    return text


def change_recovery(text: str) -> str:
    text = once(text,
        '    """Reconstruct the public controller from immutable saved run configuration."""\n',
        '    """Reconstruct the public controller from immutable saved run configuration."""\n'
        "    if config.get('reference_mode') == 'four_refs':\n"
        "        from .four_references import recover_workflow\n"
        "        return recover_workflow(config, resume=resume, factory_root=factory_root or ROOT)\n", "recovery")
    ast.parse(text)
    return text


def change_control(text: str) -> str:
    text = once(text, "from .disk_storage import verify_receipt\n",
        "from .disk_storage import verify_receipt\nfrom .four_references import reference_file_map\n", "summary import")
    text = once(text,
        "**({'Picture 2':Path(config['body_reference']).name} if config.get('reference_mode')=='face_body' else {})}}",
        "**({'Picture 2':Path(config['body_reference']).name} if config.get('reference_mode')=='face_body' else {}),\n"
        "                **reference_file_map(config)}}", "summary references")
    ast.parse(text)
    return text



def change_web(text: str) -> str:
    text = once(text,
        '<p>Start a new shot in workflow <strong>06_H3_LowMemory_Chain_Control</strong> or <strong>09_H3_LowMemory_Face_Body_Chain</strong>. Keep other generation jobs out of the queue while a chain runs.</p>',
        '<p>For face plus three additional character references, start <strong>03_Four_Reference_Continuation_Chain</strong>. Image 1 is the face; Images 2-4 are additional references of the character. Existing single-reference workflows remain available. Keep other generation jobs out of the queue while a chain runs.</p>',
        'review page instructions')
    ast.parse(text)
    return text


def change_registration(text: str) -> str:
    text += ("\n# Generic four-reference continuation; legacy controllers remain registered.\n"
             "from swapkit.four_reference_nodes import NODE_CLASS_MAPPINGS as FOUR_NODES\n"
             "from swapkit.four_reference_nodes import NODE_DISPLAY_NAME_MAPPINGS as FOUR_NAMES\n"
             "NODE_CLASS_MAPPINGS.update(FOUR_NODES)\n"
             "NODE_DISPLAY_NAME_MAPPINGS.update(FOUR_NAMES)\n")
    ast.parse(text)
    return text


TRANSFORMS = {"swapkit/disk_chain.py": change_chain, "swapkit/recovery.py": change_recovery,
              "swapkit/disk_control.py": change_control, "swapkit/disk_web.py": change_web,
              "custom_nodes/H3SwapTools/__init__.py": change_registration}


def apply(root: Path, bundle: Path, base_image: str) -> dict:
    if not re_full_digest(base_image):
        raise ValueError("Build with an immutable ghcr.io image digest, resolved from the startup-fixed tag")
    pins = json.loads((root / "pins.json").read_text())
    if (pins["relay"]["commit"] != "8ff1f1319fe3232a262f4437beca4d2320af2301"
            or pins["comfy"]["commit"] != "79be670e2d9be63e238785af307369d2b9039ed1"
            or json.loads((root / "precision-profile.json").read_text())["profile"] != "bf16_economy"):
        raise ValueError("The base is not the reviewed BF16 economy/Relay 2.0.4 build")
    startup = (root / "swapkit/runtime.py").read_text()
    marker = 'logdir=root/"h3-swap/logs";logdir.mkdir(parents=True,exist_ok=True)'
    if marker not in startup or startup.index(marker) > startup.index('app=make_app(os.environ.get("WB_PASSWORD","")'):
        raise ValueError("The fresh-workspace startup fix must be present in the base image")
    if not (root / "chain-refresh-source.json").is_file():
        raise ValueError("The working base must include its exported source receipt")
    outputs = {}
    for name, transform in TRANSFORMS.items():
        data = (root / name).read_bytes()
        if blob(data) != EXPECTED_BLOBS[name]:
            raise ValueError("Unexpected installed base source: " + name)
        outputs[name] = transform(data.decode("utf-8")).encode("utf-8")
    for name in ("four_references.py", "four_reference_nodes.py"):
        target = "swapkit/" + name
        if (root / target).exists():
            raise ValueError("Four-reference modules are already installed")
        data = (bundle / "runtime" / name).read_bytes()
        ast.parse(data, filename=name)
        outputs[target] = data
    protected = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                 for name in ("assets.lock.json", "assets.spec.json", "precision-profile.json", "requirements.txt", "swapkit/runtime.py", "swapkit/disk_common.py",
                              "swapkit/disk_storage.py", "swapkit/data/akatz_disk_base.api.json")}
    # Retain the exact before-sources for the installed CPU comparison gate.
    for name in TRANSFORMS:
        original = bundle / "originals" / name
        original.parent.mkdir(parents=True, exist_ok=True)
        original.write_bytes((root / name).read_bytes())
    for name, data in outputs.items():
        (root / name).write_bytes(data)
    # pins.json participates in existing disk-chain resume signatures. Old runs
    # therefore stay bound to their original image instead of silently migrating.
    pins["four_reference_update"] = {"version": VERSION, "base_commit": BASE_COMMIT,
                                    "base_image": base_image, "contract": "face-plus-three-additional-v1"}
    (root / "pins.json").write_text(json.dumps(pins, indent=2) + "\n")
    if protected != {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in protected}:
        raise AssertionError("Model/sampler/history files must remain unchanged")
    report = {"version": VERSION, "base_commit": BASE_COMMIT, "base_image": base_image,
              "source_before_git_blobs": EXPECTED_BLOBS,
              "source_after_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in outputs.items()},
              "unchanged_sha256": protected, "gpu_validated": False,
              "new_model_downloads": False, "first_frame_pixel_locked": False}
    (root / "four-reference-build.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def re_full_digest(value: str) -> bool:
    import re
    return bool(re.fullmatch(r"ghcr\.io/[a-z0-9_./-]+@sha256:[a-f0-9]{64}", value))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/opt/h3-swap"))
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--base-image", required=True)
    arguments = parser.parse_args()
    print(json.dumps(apply(arguments.root, arguments.bundle, arguments.base_image), indent=2))
