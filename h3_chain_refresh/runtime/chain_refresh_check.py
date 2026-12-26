"""CPU-only release gates. Successful checks never certify CUDA or visual quality."""
from __future__ import annotations
import argparse
from fractions import Fraction
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.error
import urllib.request

from .chain_refresh import RELAY, RELEASE


def load_leaf(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load reviewed media source")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git_blob(path: Path) -> str:
    content = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()


def api_documents(root: Path):
    for directory in (root / "workflows", root / "swapkit/data"):
        for path in sorted(directory.glob("*.api.json")):
            yield path, json.loads(path.read_text())


def static_check(root: Path, comfy: Path) -> dict:
    from .graphs import validate_graph
    from .precision import PRUNED, validate_recipe
    from .disk_common import HISTORY
    pins = json.loads((root / "pins.json").read_text())
    precision = json.loads((root / "precision-profile.json").read_text())
    assert pins["relay"]["commit"] == RELAY, "Relay pin changed"
    assert pins["release"] == RELEASE, "Release pin changed"
    assert precision["profile"] == "bf16_economy", "Precision profile changed"
    assert HISTORY == 18, "Do not substitute Geiru's handoff for Relay's handoff"
    relay = comfy / "custom_nodes/h3-relay"
    project = tomllib.loads((relay / "pyproject.toml").read_text())["project"]
    assert project["version"] == "2.0.4", "Wrong Relay code installed"
    assert metadata.version("av") == "17.0.0", "Wrong PyAV runtime installed"
    assert git_blob(relay / "h3_relay/portable_video.py") == "e5d18dd727c9d1f03cc108f58fd07e819a711f9b", "Reviewed media implementation changed"
    for name in ("pins.json", "assets.lock.json", "requirements.txt", "precision-profile.json",
                 "build-provenance.json", "chain-refresh-build.json"):
        assert (root / name).is_file(), f"Missing production manifest: {name}"
    assert not (comfy / "custom_nodes/geiru_context_suite").exists(), "Unexpected experimental pack"
    recipes = []
    for path, recipe in api_documents(root):
        if any(n.get("class_type") == "UNETLoader" for n in recipe.values() if isinstance(n, dict)):
            validate_recipe(recipe, diffusion=PRUNED)
            recipes.append(path.relative_to(root).as_posix())
    assert len(recipes) >= 3, "Too few native generation recipes were checked"
    from .chain_refresh import ALIASES
    for _, target in ALIASES:
        validate_graph(json.loads((root / "workflows" / (target + ".json")).read_text()))
    return {"ok": True, "scope": "Pinned code, manifests, graph topology and BF16 sampler/model recipe",
            "generation_recipes": recipes, "handoff_frames": HISTORY, "gpu_validated": False}


def schema_contracts(schema: dict, documents) -> dict:
    """Check actual Relay socket names, not only whether a node ID is installed.

    Core dynamic sockets and native loops retain ComfyUI's own validation. This
    test intentionally does not pretend to validate unloaded model contents.
    """
    errors, checked = [], 0
    for path, document in documents:
        for ident, node in document.items():
            if not isinstance(node, dict) or not node.get("class_type", "").startswith("H3Relay"):
                continue
            kind = node["class_type"]
            checked += 1
            info = schema.get(kind)
            if info is None:
                errors.append(f"{path.name}:{ident}: missing {kind}")
                continue
            fields = info.get("input", {})
            required = fields.get("required", {})
            allowed = set(required) | set(fields.get("optional", {})) | set(fields.get("hidden", {}))
            supplied = node.get("inputs", {})
            missing = set(required) - set(supplied)
            unknown = set(supplied) - allowed
            if missing or unknown:
                errors.append(f"{path.name}:{ident}:{kind}: missing={sorted(missing)}, unknown={sorted(unknown)}")
            for name, value in supplied.items():
                if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int):
                    source = document.get(value[0])
                    if not isinstance(source, dict):
                        errors.append(f"{path.name}:{ident}.{name}: dangling source link")
                    elif source.get("class_type", "").startswith("H3Relay"):
                        ports = schema.get(source["class_type"], {}).get("output", [])
                        if not 0 <= value[1] < len(ports):
                            errors.append(f"{path.name}:{ident}.{name}: invalid Relay output socket")
    if not checked:
        errors.append("No Relay API nodes were found")
    if errors:
        raise ValueError("Relay contract mismatch:\n" + "\n".join(errors[:80]))
    return {"ok": True, "relay_nodes_checked": checked,
            "scope": "Actual installed Relay input/output socket contracts; no inference",
            "gpu_validated": False}


def schema_smoke(root: Path, comfy: Path) -> dict:
    from .check import inspect_schema
    with tempfile.TemporaryDirectory(prefix="h3-refresh-schema-") as directory:
        directory = Path(directory)
        user = directory / "user"
        user.mkdir()
        log = directory / "comfy.log"
        with log.open("w") as stream:
            process = subprocess.Popen(
                [sys.executable, str(comfy / "main.py"), "--cpu", "--listen", "127.0.0.1",
                 "--port", "8389", "--user-directory", str(user), "--disable-auto-launch"],
                cwd=comfy, stdout=stream, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 240
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError("Actual ComfyUI CPU startup failed")
                    try:
                        with urllib.request.urlopen("http://127.0.0.1:8389/object_info", timeout=10) as response:
                            schema = json.load(response)
                        break
                    except (urllib.error.URLError, TimeoutError, OSError):
                        time.sleep(1)
                else:
                    raise TimeoutError("Timed out waiting for the real ComfyUI node schema")
                registrations = inspect_schema(schema, selected={"akatz"}, check_models=False)
                if not registrations["ok"]:
                    raise ValueError(json.dumps(registrations))
                report = schema_contracts(schema, api_documents(root))
                report["registration_check"] = registrations
                return report
            except BaseException:
                stream.flush()
                print(log.read_text(errors="replace")[-24000:], file=sys.stderr)
                raise
            finally:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)


def media_check(comfy: Path) -> dict:
    import av
    import numpy as np
    portable = load_leaf(comfy / "custom_nodes/h3-relay/h3_relay/portable_video.py", "h3_reviewed_portable_video")
    with tempfile.TemporaryDirectory(prefix="h3-refresh-media-") as directory:
        directory = Path(directory)
        history = directory / "history.mkv"
        rng = np.random.default_rng(204)
        expected = rng.integers(0, 65536, size=(18, 32, 64, 3), dtype=np.uint16)
        portable.write_history(history, iter(expected), 64, 32)
        with av.open(str(history)) as media:
            decoded = np.stack([f.to_ndarray(format="rgb48le") for f in media.decode(video=0)])
        if not np.array_equal(expected, decoded):
            raise ValueError("16-bit continuation history did not round-trip exactly")
        original_hash = hashlib.sha256(history.read_bytes()).hexdigest()
        try:
            portable.write_history(history, iter(expected), 64, 32)
        except FileExistsError:
            pass
        else:
            raise ValueError("History writer did not reject an existing destination")
        if hashlib.sha256(history.read_bytes()).hexdigest() != original_hash:
            raise ValueError("Existing continuation history was modified")

        source, prepared = directory / "source.mkv", directory / "prepared.mkv"
        count, rate = 56, 48000
        audio_values = (np.sin(np.arange(count * 2000) * (2 * np.pi * 440 / rate)) * 12000).astype(np.int16)
        with av.open(str(source), "w") as out:
            video = out.add_stream("ffv1", rate=24)
            video.width, video.height, video.pix_fmt = 64, 32, "yuv420p"
            audio = out.add_stream("pcm_s16le", rate=rate)
            audio.layout = "mono"
            for index in range(count):
                pixels = np.empty((32, 64, 3), dtype=np.uint8)
                pixels[:] = ((index * 3) % 256, (index * 5) % 256, (index * 7) % 256)
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                frame.pts, frame.time_base = index, Fraction(1, 24)
                out.mux(video.encode(frame))
                sound = av.AudioFrame.from_ndarray(audio_values[index*2000:(index+1)*2000][None, :], format="s16", layout="mono")
                sound.sample_rate = rate
                sound.pts, sound.time_base = index * 2000, Fraction(1, rate)
                out.mux(audio.encode(sound))
            out.mux(video.encode())
            out.mux(audio.encode())
        dimensions = portable.prepare_portable(str(source), str(prepared), canvas=lambda w, h: (64, 32),
                                               fps=24, frame_limit=43, source_exact=True)
        with av.open(str(prepared)) as media:
            frames = list(media.decode(video=0))
        with av.open(str(prepared)) as media:
            sounds = list(media.decode(audio=0))
        if dimensions != (64, 32) or len(frames) != 43:
            raise ValueError("Source-exact preparation changed the requested frame count or dimensions")
        times = np.array([float(f.pts * f.time_base) for f in frames])
        if not np.allclose(times - times[0], np.arange(43)/24, atol=0.0011):
            raise ValueError("Prepared source timing is not a contiguous 24 fps timeline")
        received = np.concatenate([f.to_ndarray().reshape(-1) for f in sounds])
        wanted = audio_values[:43 * 2000]
        if len(received) < len(wanted) or not np.array_equal(received[:len(wanted)], wanted):
            raise ValueError("Prepared source audio did not retain the requested PCM samples")
        return {"ok": True, "pyav": av.__version__, "history_frames": 18,
                "history_rgb16_bit_exact": True, "overwrite_rejected": True,
                "prepared_frames": len(frames), "source_audio_prefix_sample_exact": True,
                "scope": "Actual Relay PyAV media functions on synthetic CPU inputs",
                "gpu_validated": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--static", action="store_true")
    parser.add_argument("--schema", action="store_true")
    parser.add_argument("--media", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    from .config import ROOT
    comfy = Path("/opt/ComfyUI")
    if args.schema:
        result = schema_smoke(ROOT, comfy)
    elif args.media:
        result = media_check(comfy)
    else:
        result = static_check(ROOT, comfy)
    result["release"] = RELEASE
    text = json.dumps(result, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
