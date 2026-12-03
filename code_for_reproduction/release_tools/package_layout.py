"""Locate and verify the external data package using only the standard library."""
from __future__ import annotations
import hashlib
import json
import lzma
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def layout():
    path = ROOT / "PACKAGE_LAYOUT.json"
    return json.loads(path.read_text()) if path.is_file() else None


def data_directory(override=None):
    value = override or os.environ.get("RESCUE_DATA_DIR")
    return Path(value).expanduser().resolve() if value else (ROOT.parent / "paper_training_data").resolve()


def data_manifest(directory=None):
    directory = data_directory(directory)
    path = directory / "DATA_MANIFEST.json"
    if not path.is_file():
        raise FileNotFoundError("Data package not found. Place paper_training_data next to code_for_reproduction or set RESCUE_DATA_DIR.")
    expected = layout()
    if expected and sha256(path) != expected["data_manifest_sha256"]:
        raise ValueError("The data manifest does not match this code package.")
    manifest = json.loads(path.read_text())
    if manifest.get("schema_version") not in {1, 2}:
        raise ValueError("Unsupported data manifest version.")
    expanded_paths, stored_paths = set(), set()
    for item in manifest["files"]:
        storage = item.get("storage", item)
        for value in (item["path"], storage["path"]):
            relative = Path(value)
            if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                raise ValueError("Unsafe path in data manifest.")
        if item["path"] in expanded_paths or storage["path"] in stored_paths:
            raise ValueError("Duplicate path in data manifest.")
        expanded_paths.add(item["path"])
        stored_paths.add(storage["path"])
        if storage.get("compression", "none") not in {"none", "xz"}:
            raise ValueError("Unsupported data compression.")
        if not isinstance(item["bytes"], int) or item["bytes"] < 0:
            raise ValueError("Invalid expanded data size.")
    return manifest


def _stored_path(directory, item):
    path = directory / item.get("storage", item)["path"]
    if any(p.is_symlink() for p in [path, *path.parents] if p != directory):
        raise ValueError("Data storage paths must not contain symlinks.")
    return path


def _read_archived(directory, item, output=None):
    storage = item.get("storage", item)
    path = _stored_path(directory, item)
    opener = lzma.open if storage.get("compression") == "xz" else open
    digest, size = hashlib.sha256(), 0
    with opener(path, "rb") as handle:
        while True:
            chunk = handle.read(min(1024 * 1024, item["bytes"] - size + 1))
            if not chunk:
                break
            size += len(chunk)
            if size > item["bytes"]:
                raise ValueError("Expanded data exceeds its archived size: " + item["path"])
            digest.update(chunk)
            if output is not None:
                output.write(chunk)
    if size != item["bytes"] or digest.hexdigest() != item["sha256"]:
        raise ValueError("Data differs from the archived identity: " + item["path"])


def copy_data_file(directory, item, target):
    """Expand one input into a new workspace file and verify its original bytes."""
    target = Path(target)
    with target.open("xb") as output:
        _read_archived(Path(directory), item, output)


def verify_data(directory=None):
    directory = data_directory(directory)
    manifest = data_manifest(directory)
    errors = []
    for item in manifest["files"]:
        try:
            path = _stored_path(directory, item)
            storage = item.get("storage", item)
            if (not path.is_file() or path.stat().st_size != storage["bytes"]
                    or sha256(path) != storage["sha256"]):
                raise ValueError("Stored data differs from its manifest: " + storage["path"])
            _read_archived(directory, item)
        except (OSError, EOFError, ValueError, lzma.LZMAError) as error:
            errors.append(str(error))
    return {"passed": not errors, "files_checked": len(manifest["files"]),
            "bytes_checked": sum(x["bytes"] for x in manifest["files"]), "errors": errors,
            "stored_bytes_checked": sum(x.get("storage", x)["bytes"] for x in manifest["files"]),
            "data_manifest_sha256": sha256(directory / "DATA_MANIFEST.json")}
