#!/usr/bin/env python3
"""Prepare an isolated build from a reviewed, local Git tree. No network calls."""
from __future__ import annotations
import argparse
import ast
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import tempfile

RELEASE = "2026-12-25.1"
BASE_COMMIT = "23b17203b012130f41e5d29a0e73cb024f0dded4"
BASE_TREE = "14dcd6ce0bb1d09af0f870f348be9a014bdcb2e4"
OLD_RELAY = "e2a7665b6eb8ea37a88c0de2c9c6b69a8f7c9220"
NEW_RELAY = "8ff1f1319fe3232a262f4437beca4d2320af2301"
PYAV = "17.0.0"
HERE = Path(__file__).resolve().parent


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def patch_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise ValueError(f"Reviewed patch anchor changed in {path.name}; refusing a guessed edit.")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def archive_files(data: bytes) -> dict[str, tuple[bytes, int]]:
    """Validate the entire archive before creating files; links are prohibited."""
    result = {}
    total = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        for member in archive:
            name = member.name.rstrip("/")
            p = PurePosixPath(name)
            if (not name or "\\" in name or "\x00" in name or p.is_absolute()
                    or any(x in ("", ".", "..") for x in name.split("/"))):
                raise ValueError("Unsafe archive path")
            if member.isdir():
                continue
            if not member.isfile() or member.issym() or member.islnk():
                raise ValueError("Links and special files are not allowed in the source archive")
            if name in result or member.size > 16 * 1024 * 1024:
                raise ValueError("Duplicate or oversized source file")
            total += member.size
            if total > 64 * 1024 * 1024 or len(result) >= 5000:
                raise ValueError("Unexpectedly large source archive")
            handle = archive.extractfile(member)
            if handle is None:
                raise ValueError("Unreadable source member")
            result[name] = (handle.read(), 0o755 if member.mode & 0o111 else 0o644)
    for name in result:
        if any(str(parent) in result for parent in PurePosixPath(name).parents if str(parent) != "."):
            raise ValueError("A source file shadows another file's parent directory")
    return result


def extract_base(repo: Path, destination: Path) -> None:
    spec = f"{BASE_COMMIT}:h3_character_swap"
    try:
        tree = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--verify", spec], text=True,
            stderr=subprocess.PIPE).strip()
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("The reviewed source commit is not available locally. "
                           "The supplied GitHub Action uses fetch-depth: 0. "
                           "This script never fetches or pulls.") from exc
    if tree != BASE_TREE:
        raise ValueError("Reviewed H3 source tree does not match its immutable pin")
    data = subprocess.check_output(["git", "-C", str(repo), "archive", "--format=tar", spec])
    files = archive_files(data)
    for name, (content, mode) in files.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        path.chmod(mode)


def transform_tree(root: Path, bundle: Path = HERE) -> dict:
    """Change integration/runtime boundaries only; never inference or seam math."""
    pins_path = root / "pins.json"
    pins = json.loads(pins_path.read_text())
    if pins["relay"]["commit"] != OLD_RELAY:
        raise ValueError("Unexpected baseline Relay pin")
    if pins["comfy"]["commit"] != "79be670e2d9be63e238785af307369d2b9039ed1":
        raise ValueError("Unexpected baseline ComfyUI pin")
    before = hashlib.sha256((root / "assets.spec.json").read_bytes()).hexdigest()
    pins["relay"]["commit"] = NEW_RELAY
    pins["release"] = RELEASE
    pins["reviewed_repository_head"] = BASE_COMMIT
    pins["chain_refresh"] = {"relay_version": "2.0.4", "pyav": PYAV,
                              "base_tree": BASE_TREE, "profile": "bf16_economy"}
    dump(pins_path, pins)
    req = root / "requirements.txt"
    if any(line.strip().startswith(("av=", "av>", "av<", "av["))
           for line in req.read_text().splitlines()):
        raise ValueError("Review the existing PyAV requirement before changing it")
    req.write_text(req.read_text().rstrip() + "\n# Relay 2.0.4 in-process media runtime.\nav==" + PYAV + "\n")
    patch_once(root / "swapkit/config.py", 'RELEASE = "2026-11-02.2"',
               'RELEASE = "' + RELEASE + '"')
    # Fresh volumes do not yet have h3-swap/. Create the full log path before
    # opening the HTTP gateway, so a filesystem error cannot leak its session.
    patch_once(root / "swapkit/runtime.py",
               '    app=make_app(os.environ.get("WB_PASSWORD",""),status)\n'
               '    runner=web.AppRunner(app);await runner.setup();await web.TCPSite(runner,"0.0.0.0",8188).start()\n'
               '    logdir=root/"h3-swap/logs";logdir.mkdir(exist_ok=True)\n',
               '    logdir=root/"h3-swap/logs";logdir.mkdir(parents=True,exist_ok=True)\n'
               '    app=make_app(os.environ.get("WB_PASSWORD",""),status)\n'
               '    runner=web.AppRunner(app);await runner.setup();await web.TCPSite(runner,"0.0.0.0",8188).start()\n')
    startup_test = root / "tests/test_chain_refresh_startup.py"
    if startup_test.exists():
        raise ValueError("Startup regression test would overwrite an existing test")
    startup_test.write_text('''"""Exercise actual pre-gateway runtime initialization without weights or CUDA."""
import asyncio
import pytest


def test_fresh_and_existing_workspace_startup(tmp_path, monkeypatch):
    from swapkit import runtime
    workspace = tmp_path / "workspace"
    monkeypatch.setenv("H3_SWAP_DATA", str(workspace))
    monkeypatch.setenv("H3_SWAP_VARIANTS", "akatz")
    monkeypatch.setenv("WB_AUTH_MODE", "basic")
    monkeypatch.setenv("WB_PASSWORD", "local-test-password-only")
    monkeypatch.setenv("H3_SWAP_SAVE_METADATA", "1")
    logdir = workspace / "h3-swap" / "logs"
    class GatewayReached(Exception):
        pass
    def gateway(password, status):
        assert logdir.is_dir(), "Initialize log parents before starting gateway"
        raise GatewayReached
    monkeypatch.setattr(runtime, "make_app", gateway)
    assert not workspace.exists()
    for _ in range(2):
        with pytest.raises(GatewayReached):
            asyncio.run(runtime.main_async())
    assert logdir.is_dir()
''', encoding="utf-8")
    economy = root / "swapkit/economy_batch.py"
    patch_once(economy, "from .recovery import SIMPLE_PROMPT\n",
               "from .recovery import SIMPLE_PROMPT\n"
               "from .chain_refresh import runtime_identity, require_runtime_identity\n")
    patch_once(economy, "    run.mkdir(parents=True)\n    atomic_json(run/'config.json',config)",
               "    config['engine_identity'] = runtime_identity(ROOT)\n"
               "    run.mkdir(parents=True)\n    atomic_json(run/'config.json',config)")
    patch_once(economy, "    if state['status']=='complete':return state\n",
               "    if state['status']=='complete':return state\n"
               "    require_runtime_identity(config.get('engine_identity'), runtime_identity(ROOT))\n")
    for filename in ("chain_refresh.py", "chain_refresh_check.py"):
        target = root / "swapkit" / filename
        if target.exists():
            raise ValueError("Refresh module would overwrite an existing source module")
        shutil.copyfile(bundle / "runtime" / filename, target)
    docker = root / "Dockerfile.economy"
    # Keep the preparation receipt in the image for the required CI export.
    # A file in the build context is not included unless the Dockerfile copies it.
    patch_once(docker, "RUN python -m swapkit.build\n",
               "RUN python -m swapkit.build\n"
               "COPY chain-refresh-source.json /opt/h3-swap/chain-refresh-source.json\n"
               "RUN python -m swapkit.chain_refresh --finalize\n")
    patch_once(docker, "ENV H3_SWAP_PROMPT_ASSIST=0 H3_SWAP_FILES_BACKEND=builtin H3_SWAP_VARIANTS=akatz\n",
               "RUN python -m swapkit.chain_refresh_check --static\n"
               "ENV H3_SWAP_PROMPT_ASSIST=0 H3_SWAP_FILES_BACKEND=builtin H3_SWAP_VARIANTS=akatz\n")
    after = hashlib.sha256((root / "assets.spec.json").read_bytes()).hexdigest()
    if before != after:
        raise AssertionError("The refresh must not modify the model asset specification")
    for path in (root / "swapkit").rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    receipt = {
        "release": RELEASE, "base_commit": BASE_COMMIT, "base_tree": BASE_TREE,
        "relay_before": OLD_RELAY, "relay_after": NEW_RELAY,
        "pyav": PYAV, "base_asset_spec_sha256": before,
        "profile": "bf16_economy", "source_copy_only": True,
        "original_repository_files_modified": False,
        "gpu_validated": False,
        "not_installed": ["Geiru", "CodecOPSD", "additional LoRAs", "prompt enhancers"],
    }
    dump(root / "chain-refresh-source.json", receipt)
    return receipt


def prepare(repo: Path, output: Path) -> dict:
    repo = repo.resolve(strict=True)
    output = output.absolute()
    if not (repo / ".git").exists():
        raise ValueError("Use the root of the existing Git repository")
    if output.exists() or output.is_symlink():
        raise ValueError("The build destination must not already exist")
    if output.is_relative_to(repo):
        raise ValueError("Build context must be outside the repository")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.parent.resolve() != output.parent:
        raise ValueError("Build destination parents must not contain symlinks")
    temporary = Path(tempfile.mkdtemp(prefix="h3-chain-stage-", dir=output.parent))
    try:
        extract_base(repo, temporary)
        receipt = transform_tree(temporary)
        os.rename(temporary, output)
        return receipt
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.repo, args.output), indent=2))


if __name__ == "__main__":
    main()
