"""Four file-backed character references for the existing Relay disk chain.

Image 1 is the face. Images 2-4 are optional, generic character references.
The helpers never change the model, sampler, source timeline or history math.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import uuid

VERSION = "2026-12-27.1"
CONTRACT = "face-plus-three-additional-v1"
MODE = "four_refs"
NONE = "(none)"
NODE = "H3SwapDiskChainFourReferences"
WORKFLOW = "03_Four_Reference_Continuation_Chain"
FIELDS = ("image_1_face_reference", "image_2_additional_reference",
          "image_3_additional_reference", "image_4_additional_reference")
FACE_LABEL = "Face reference"
EXTRA_LABEL = "Additional reference of the character"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def label(slot: int) -> str:
    return FACE_LABEL if slot == 1 else EXTRA_LABEL


def _input_path(value: object, root: Path) -> Path:
    if not isinstance(value, (str, Path)) or not str(value) or "\x00" in str(value):
        raise ValueError("Select a reference image inside ComfyUI's input folder")
    root = Path(root).resolve(strict=True)
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    # Do not turn an escaping path or symlink into an apparently valid filename.
    if ".." in path.parts or any(p.is_symlink() for p in (path, *path.parents) if p != root):
        raise ValueError("Reference paths must not contain symlinks or parent traversal")
    path = path.resolve(strict=True)
    if not path.is_relative_to(root) or path == root or not path.is_file():
        raise ValueError("All four reference slots must use files inside ComfyUI input")
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError("Character references must be PNG, JPG or still WebP images")
    return path


def _verify_image(path: Path) -> None:
    from PIL import Image
    with Image.open(path) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("Use a still image, not an animated reference: " + path.name)
        image.verify()


def compose_prompt(target: str, count: int, additional: str = "") -> str:
    if not isinstance(target, str) or not 1 <= len(target.strip()) <= 1000 or "\x00" in target:
        raise ValueError("Describe the one source performer in 1-1000 characters")
    if type(count) is not int or not 1 <= count <= 4:
        raise ValueError("This workflow accepts one face and up to three additional references")
    if not isinstance(additional, str) or "\x00" in additional or len(additional) > 12000:
        raise ValueError("Additional instructions must be plain text, at most 12000 characters")
    allowed = {("Picture", str(i)) for i in range(1, count + 1)} | {("Video", "1"), ("Audio", "1")}
    tags = re.findall(r"<(Picture|Video|Audio|Subject)\s*(\d+)>", target + " " + additional)
    if any(tag not in allowed for tag in tags):
        raise ValueError("The instructions refer to a picture/video/audio slot that is not supplied")
    prompt = (f"Replace only {target.strip()} in <Video 1> with one character. "
              "Use <Picture 1> for the replacement character's facial identity. ")
    if count > 1:
        names = ", ".join(f"<Picture {i}>" for i in range(2, count + 1))
        prompt += (f"{names} are additional references of the same character. "
                   "Use their visible appearance details together as the action reveals different views. ")
    prompt += ("Follow the source performer's movements, expressions, interactions and timing. "
               "Preserve the source scene, camera and lighting. Use supplied generated history for "
               "continuity while retaining the original character references. Reference poses and "
               "backgrounds do not replace the source performance or scene.")
    if additional.strip():
        prompt += "\n\n" + additional.strip()
    return prompt


def create_reference_config(reference: Path, references: object, input_root: Path,
                            target: str, instructions: str = "") -> dict:
    if not isinstance(references, (list, tuple)) or not 1 <= len(references) <= 4:
        raise ValueError("Supply Image 1 plus at most three additional reference slots")
    if references[0] is None or str(references[0]) in ("", NONE):
        raise ValueError("Image 1 is required and must be the face reference")
    records = []
    for slot, value in enumerate(references, 1):
        if value is None or str(value) in ("", NONE):
            continue
        path = _input_path(value, input_root)
        _verify_image(path)
        records.append({"slot": slot, "picture": len(records) + 1, "path": str(path),
                        "sha256": digest(path), "label": label(slot)})
    if Path(reference).resolve(strict=True) != Path(records[0]["path"]):
        raise ValueError("Image 1 must match the run's primary face reference")
    instructions = "" if instructions is None else instructions
    effective = compose_prompt(target, len(records), instructions)
    roles = {f"Picture {row['picture']}": row["label"] for row in records}
    roles["Video 1"] = "Selected source performance and scene"
    return {"reference_mode": MODE, "four_reference_contract": CONTRACT,
            "character_references": records, "four_reference_instructions": instructions,
            "reference_roles": roles, "prompt": effective}


def reference_records(config: dict) -> list[dict]:
    if config.get("reference_mode") != MODE or config.get("four_reference_contract") != CONTRACT:
        raise ValueError("Four-reference contract is missing or changed. Start a new run")
    rows = config.get("character_references")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 4:
        raise ValueError("Saved reference list must contain one to four images")
    last_slot = 0
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError("Malformed saved reference record")
        slot = row.get("slot")
        if (type(slot) is not int or not last_slot < slot <= 4 or row.get("picture") != number
                or (number == 1 and slot != 1) or row.get("label") != label(slot)
                or not isinstance(row.get("path"), str)
                or not re.fullmatch(r"[a-f0-9]{64}", row.get("sha256", ""))):
            raise ValueError("Reference ordering, labels or checksums changed. Start a new run")
        last_slot = slot
    if (rows[0]["path"] != config.get("reference")
            or rows[0]["sha256"] != config.get("reference_sha256")):
        raise ValueError("The face reference does not match the saved primary reference")
    expected = compose_prompt(config["target_person"], len(rows), config.get("four_reference_instructions", ""))
    if config.get("prompt") != expected:
        raise ValueError("The saved four-reference prompt changed. Start a new run")
    if any(key in config for key in ("body_reference", "body_reference_sha256", "reference_roles_version")):
        raise ValueError("Cannot mix the legacy face/body contract with generic character references")
    return rows


def validate_saved_references(config: dict) -> None:
    for row in reference_records(config):
        path = _input_path(row["path"], Path(config["input_root"]))
        if digest(path) != row["sha256"]:
            raise ValueError(f"Image {row['slot']} changed. Start a new run; no generation was queued")


def stage_reference_set(config: dict, stage: Path, face_snapshot: Path) -> list[Path]:
    validate_saved_references(config)
    stage = Path(stage)
    if stage.is_symlink() or not stage.is_dir():
        raise ValueError("The reference staging folder must be a real directory")
    rows = reference_records(config)
    result = []
    for row in rows:
        source = Path(row["path"])
        target = (Path(face_snapshot) if row["slot"] == 1 else
                  stage / (f"character_ref_{row['slot']}" + source.suffix.lower()))
        if target.is_symlink():
            raise ValueError("Staged references must not be symlinks")
        if not target.exists():
            fd, temporary = tempfile.mkstemp(prefix=".character-ref-", dir=str(stage))
            try:
                with os.fdopen(fd, "wb") as output, source.open("rb") as original:
                    shutil.copyfileobj(original, output, length=4 * 1024 * 1024)
                    output.flush()
                    os.fsync(output.fileno())
                if digest(Path(temporary)) != row["sha256"]:
                    raise ValueError("Reference changed while taking a snapshot; start a new run")
                if target.exists() or target.is_symlink():
                    raise ValueError("A staged reference appeared during preparation")
                os.replace(temporary, target)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        result.append(target)
    verify_reference_snapshots(config, result)
    return result


def verify_reference_snapshots(config: dict, paths: object) -> None:
    rows = reference_records(config)
    if not isinstance(paths, (list, tuple)) or len(paths) != len(rows):
        raise ValueError("A required character snapshot is missing")
    for row, path in zip(rows, paths):
        path = Path(path)
        if path.is_symlink() or not path.is_file() or digest(path) != row["sha256"]:
            raise ValueError(f"Staged Image {row['slot']} changed; no new job was queued")


def wire_references(graph: dict, config: dict, filenames: object) -> None:
    rows = reference_records(config)
    if not isinstance(filenames, (list, tuple)) or len(filenames) != len(rows):
        raise ValueError("Every supplied reference must be present in every chunk and retry")
    for name in filenames:
        path = PurePosixPath(str(name))
        if (not isinstance(name, str) or not name or path.is_absolute()
                or ".." in path.parts or "\\" in name or "\x00" in name):
            raise ValueError("Worker references must be input-relative filenames")
    if graph["reference"]["inputs"]["image"] != filenames[0]:
        raise ValueError("Face reference routing changed")
    conditioning = graph["reference_conditioning"]["inputs"]
    if conditioning.get("vae") != ["video_vae", 0]:
        raise ValueError("Native visual reference VAE connection is missing")
    existing = {key for key in conditioning if key.startswith("ref_images.")}
    if existing != {"ref_images.ref_image_0"}:
        raise ValueError("Unexpected baseline image-reference sockets")
    for index, (row, filename) in enumerate(zip(rows, filenames)):
        title = f"Image {row['slot']}: {row['label']} (Picture {index + 1})"
        if index == 0:
            graph["reference"]["_meta"] = {"title": title}
        else:
            node_id = f"character_reference_{row['slot']}"
            if node_id in graph:
                raise ValueError("Reference node ID collision")
            graph[node_id] = {"class_type": "LoadImage", "inputs": {"image": filename},
                              "_meta": {"title": title}}
            conditioning[f"ref_images.ref_image_{index}"] = [node_id, 0]


def reference_file_map(config: dict) -> dict:
    if config.get("reference_mode") != MODE:
        return {}
    return {f"Picture {row['picture']}": Path(row["path"]).name
            for row in reference_records(config)}


def make_workflow_pair(original: dict) -> tuple[dict, dict]:
    graph = copy.deepcopy(original)
    matches = [node for node in graph["nodes"] if node.get("type") == "H3SwapDiskChain"]
    if len(matches) != 1:
        raise ValueError("Expected one original disk-chain controller")
    node = matches[0]
    if node.get("inputs"):
        raise ValueError("Review connected controller widgets before adapting this factory")
    old = node["widgets_values_named"]
    if node["widgets_values"] != list(old.values()):
        raise ValueError("Original controller widget order changed")
    values = {}
    for key, value in old.items():
        if key == "character_image":
            for index, field in enumerate(FIELDS):
                values[field] = "face.png" if index == 0 else NONE
        elif key == "prompt":
            values["additional_instructions"] = ""
        else:
            values[key] = value
    if not set(FIELDS) <= set(values) or "additional_instructions" not in values:
        raise ValueError("Original controller is missing expected reference widgets")
    values.update(action="Start new run", run_name="four_refs_test10", duration_seconds=10.0,
                  review_mode="Review every chunk", max_retries=0)
    node.update(type=NODE, title="ONE PERSON: face + three additional character references",
                widgets_values_named=values, widgets_values=list(values.values()), size=[690, 1000])
    node.setdefault("properties", {})["Node name for S&R"] = NODE
    note = ("Image 1: Face reference. Images 2, 3 and 4: Additional reference of the character. "
            "Upload files into /workspace/input, then refresh the file lists. Additional slots are optional. "
            "No fixed body, outfit, profile or rear-view roles. All supplied images enter EVERY chunk and retry. "
            "The edited first frame may go in any additional slot; it is not pixel-locked as the opening frame. "
            "Queue ONCE and review at /_swap/chain. Approve candidate and continue reuses the accepted history. "
            "The default 10-second run pauses after its first roughly five-second chunk. "
            "Choose the full desired duration before starting; do not change settings on Resume. "
            "Use a NEW run name for changed references. Generation remains at 768 or 480, not native 4K. "
            "Exact worker graphs and the reference mapping are saved with the run.")
    for item in graph["nodes"]:
        if item["type"] in ("Note", "MarkdownNote"):
            item["widgets_values"] = [note]
            item["widgets_values_named"] = {"text": note}
            item["title"] = "FOUR REFERENCES: unchanged Relay continuation"
    graph["id"] = str(uuid.uuid5(uuid.NAMESPACE_URL, "h3-four-references/" + VERSION))
    graph.setdefault("extra", {})["h3_four_references"] = {
        "version": VERSION, "contract": CONTRACT, "gpu_validated": False}
    api = {str(node["id"]): {"class_type": NODE, "inputs": dict(values), "_meta": {"title": node["title"]}}}
    return graph, api


def recover_workflow(config: dict, *, resume: bool, factory_root: Path) -> tuple[dict, dict]:
    rows = reference_records(config)
    path = Path(factory_root) / "workflows" / (WORKFLOW + ".json")
    graph = json.loads(path.read_text())
    nodes = [n for n in graph["nodes"] if n["type"] == NODE]
    if len(nodes) != 1:
        raise ValueError("Four-reference factory workflow is missing its controller")
    node = nodes[0]
    values = node["widgets_values_named"]
    def input_name(value):
        try:
            return Path(value).relative_to(Path(config["input_root"])).as_posix()
        except ValueError as exc:
            raise ValueError("Saved reference is outside input storage") from exc
    changes = {key: config[key] for key in ("duration_seconds", "start_seconds", "resolution",
               "target_person", "selection", "selection_index", "mask_expansion", "seed", "review_mode", "max_retries")}
    changes.update(action="Resume" if resume else "Start new run",
                   run_name=config["run_name"] if resume else config["run_name"][:46] + "_copy_" + uuid.uuid4().hex[:8],
                   source_video=input_name(config["source"]), window_frames=str(config["window_frames"]),
                   additional_instructions=config.get("four_reference_instructions", ""))
    changes.update({field: NONE for field in FIELDS})
    for row in rows:
        changes[FIELDS[row["slot"] - 1]] = input_name(row["path"])
    if not changes.keys() <= values.keys():
        raise ValueError("Four-reference controller schema changed")
    values.update(changes)
    node["widgets_values"] = list(values.values())
    node["title"] = ("RESUME SAVED RUN: " if resume else "REPEAT WITH NEW RUN NAME: ") + config["run_name"]
    for item in graph["nodes"]:
        if item["type"] in ("Note", "MarkdownNote"):
            text = ("Recovered four-reference controller for " + config["run_name"] + ". " +
                    ("Resume preserves accepted chunks. Do not change saved settings. " if resume else
                     "This copy starts a NEW run. Check the reference selections before queuing. ") +
                    "Image 1 is the face. Images 2-4 are generic additional character references. "
                    "Media files are not embedded. Exact worker graphs remain in each attempt/job.api.json.")
            item["widgets_values"] = [text]
            item["widgets_values_named"] = {"text": text}
    graph["id"] = str(uuid.uuid4())
    graph.setdefault("extra", {})["h3_recovery"] = {
        "source_run": config["run_name"], "kind": "resume" if resume else "repeat",
        "character_references": copy.deepcopy(rows), "assets_embedded": False,
        "model_profile": config.get("model_profile", "baseline")}
    api = {str(node["id"]): {"class_type": NODE, "inputs": dict(values), "_meta": {"title": node["title"]}}}
    return graph, api


def finalize(root: Path) -> dict:
    from .graphs import validate_graph
    root = Path(root)
    path = root / "workflows" / "06_H3_LowMemory_Chain_Control.json"
    graph, api = make_workflow_pair(json.loads(path.read_text()))
    validate_graph(graph)
    for suffix, value in ((".json", graph), (".api.json", api)):
        destination = root / "workflows" / (WORKFLOW + suffix)
        if destination.exists():
            raise ValueError("Four-reference factory already exists")
        destination.write_text(json.dumps(value, indent=2) + "\n")
    report = {"version": VERSION, "contract": CONTRACT, "workflow": WORKFLOW,
              "native_images_max": 4, "required_face_slot": 1, "generic_additional_slots": [2, 3, 4],
              "history_frames": 18, "sampler_changed": False, "models_changed": False,
              "first_frame_pixel_locked": False, "gpu_validated": False}
    (root / "four-reference-workflow.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--finalize", action="store_true", required=True)
    parser.parse_args()
    from .config import ROOT
    print(json.dumps(finalize(ROOT), indent=2))
