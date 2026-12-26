"""Factory shortcuts and engine-bound resume checks for the isolated refresh."""
from __future__ import annotations
import argparse
import copy
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import sys
import uuid

RELEASE = "2026-12-25.1"
RELAY = "8ff1f1319fe3232a262f4437beca4d2320af2301"
IDENTITY_FORMAT = "h3-chain-engine-v1"
ALIASES = (
    ("02B_Akatz_Native_Simple_Preview", "00_START_HERE_Swap_Preview"),
    ("15_H3_Economy_Auto_Independent", "01_Auto_Independent_Chunks"),
    ("10_Akatz_Simple_Single_Reference_Chain", "02_Continuation_Chain_Review"),
)


def sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def runtime_identity(root: Path) -> dict:
    """No model-weight reads. Immutable manifests, code and package versions only.

    Missing build files stay explicit in unit fixtures. The image audit requires
    all production manifests before publishing; None is never a fake file hash.
    """
    root = Path(root)
    files = {name: sha256(root / name) for name in (
        "pins.json", "assets.lock.json", "requirements.txt", "precision-profile.json",
        "build-provenance.json")}
    sources = {p.relative_to(root).as_posix(): sha256(p)
               for p in sorted((root / "swapkit").rglob("*.py"))}
    versions = {}
    for name in ("av", "torch", "numpy", "comfyui-frontend-package", "comfy-kitchen"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    material = {"files": files, "sources": sources, "packages": versions,
                "python": ".".join(map(str, sys.version_info[:3])), "release": RELEASE}
    digest = hashlib.sha256(json.dumps(material, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"format": IDENTITY_FORMAT, "sha256": digest, **material}


def require_runtime_identity(saved: object, current: dict) -> None:
    if not isinstance(saved, dict) or saved.get("format") != IDENTITY_FORMAT:
        raise ValueError("This unfinished batch predates engine-bound resume checks. "
                         "Continue it with its original container image, or start a new run name. "
                         "No existing output was changed.")
    if saved != current:
        raise ValueError("This batch was created with a different engine, dependency set, "
                         "or integration build. Resume with the original image digest, "
                         "or start a new run name. No existing output was changed.")


def set_widget(node: dict, name: str, value: object) -> None:
    named = node.get("widgets_values_named", {})
    if name not in named:
        raise ValueError(f"Missing reviewed widget: {node.get('type')}.{name}")
    position = list(named).index(name)
    values = node.get("widgets_values", [])
    if position >= len(values) or values[position] != named[name]:
        raise ValueError("Widget order changed; refusing a positional guess")
    values[position] = value
    named[name] = value


def alias_pair(canvas: dict, api: dict, target: str) -> tuple[dict, dict]:
    canvas, api = copy.deepcopy(canvas), copy.deepcopy(api)
    canvas["id"] = str(uuid.uuid5(uuid.NAMESPACE_URL, "h3-chain-refresh/" + RELEASE + "/" + target))
    canvas.setdefault("extra", {})["h3_chain_refresh"] = {
        "release": RELEASE, "relay": RELAY, "gpu_validated": False,
        "mode": "independent" if target.startswith("01_") else
                "18-frame continuation" if target.startswith("02_") else "single preview",
    }
    for node in canvas["nodes"]:
        values = {}
        if node["type"] == "H3SwapEconomyBatch":
            values = {"run_name": "relay204_independent10"}
        elif node["type"] == "H3SwapDiskChain":
            values = {"run_name": "relay204_continuation10", "duration_seconds": 10.0,
                      "review_mode": "Review every chunk"}
        for field, value in values.items():
            set_widget(node, field, value)
            ident = str(node["id"])
            if ident not in api or field not in api[ident]["inputs"]:
                raise ValueError("API/canvas mismatch in refresh shortcut")
            api[ident]["inputs"][field] = value
    return canvas, api


def finalize(root: Path) -> dict:
    root = Path(root)
    pins = json.loads((root / "pins.json").read_text())
    profile = json.loads((root / "precision-profile.json").read_text())
    if pins["relay"]["commit"] != RELAY or profile["profile"] != "bf16_economy":
        raise ValueError("Refresh is qualified only for the explicitly selected BF16 economy build")
    workflows = root / "workflows"
    outputs = []
    for source, target in ALIASES:
        pair = alias_pair(json.loads((workflows / (source + ".json")).read_text()),
                          json.loads((workflows / (source + ".api.json")).read_text()), target)
        for suffix, document in zip((".json", ".api.json"), pair):
            dest = workflows / (target + suffix)
            if dest.exists():
                raise ValueError("A refresh shortcut already exists")
            dest.write_text(json.dumps(document, indent=2) + "\n")
            outputs.append(dest.name)
    report = {"release": RELEASE, "relay_version": "2.0.4", "relay_commit": RELAY,
              "factory_folder": "H3_Character_Replacement_" + RELEASE + "_ECONOMY",
              "shortcuts": outputs, "default_method": "independent original-source chunks",
              "continuation_handoff_frames": 18, "geiru_enabled": False,
              "codecopsd_enabled": False, "gpu_validated": False,
              "new_run_required_for_unfinished_older_batches": True}
    (root / "chain-refresh-build.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    from .config import ROOT
    print(json.dumps(finalize(ROOT) if args.finalize else runtime_identity(ROOT), indent=2))


if __name__ == "__main__":
    main()
