"""Check lossless data expansion and integrity failures without training or API calls."""
from __future__ import annotations

import hashlib
import json
import lzma
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from release_tools import package_layout, run_with_data


class DataPackageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.code = self.root / "code"
        self.data = self.root / "data"
        self.code.mkdir()
        self.data.mkdir()
        self.patch = patch.object(package_layout, "ROOT", self.code)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.original = b'{"episode_seed": 3000000, "rescue_ratio": 0.5}\n' * 100
        self.stored = self.data / "record.json.xz"
        self.stored.write_bytes(lzma.compress(self.original))
        self.item = {
            "path": "results/record.json",
            "sha256": hashlib.sha256(self.original).hexdigest(),
            "bytes": len(self.original),
            "storage": {
                "path": self.stored.name,
                "compression": "xz",
                "sha256": package_layout.sha256(self.stored),
                "bytes": self.stored.stat().st_size,
            },
        }
        self.write_manifest()

    def write_manifest(self, version=2):
        manifest = self.data / "DATA_MANIFEST.json"
        manifest.write_text(json.dumps({"schema_version": version, "files": [self.item]}))
        (self.code / "PACKAGE_LAYOUT.json").write_text(json.dumps({
            "data_manifest_sha256": package_layout.sha256(manifest),
        }))

    def test_exact_expansion_preserves_stored_input(self):
        before = self.stored.read_bytes()
        self.assertTrue(package_layout.verify_data(self.data)["passed"])
        output = self.root / "expanded.json"
        package_layout.copy_data_file(self.data, self.item, output)
        self.assertEqual(output.read_bytes(), self.original)
        self.assertEqual(self.stored.read_bytes(), before)

    def test_corrupted_container_is_rejected(self):
        self.stored.write_bytes(self.stored.read_bytes()[:-8])
        self.assertFalse(package_layout.verify_data(self.data)["passed"])

    def test_wrong_expanded_identity_is_rejected(self):
        self.item["sha256"] = "0" * 64
        self.write_manifest()
        self.assertFalse(package_layout.verify_data(self.data)["passed"])

    def test_expansion_cannot_exceed_recorded_size(self):
        self.item["bytes"] = len(self.original) - 1
        self.write_manifest()
        self.assertFalse(package_layout.verify_data(self.data)["passed"])

    def test_unsafe_destination_and_storage_paths_are_rejected(self):
        original_path = self.item["path"]
        self.item["path"] = "../outside.json"
        self.write_manifest()
        with self.assertRaises(ValueError):
            package_layout.data_manifest(self.data)
        self.item["path"] = original_path
        self.item["storage"]["path"] = "../outside.json.xz"
        self.write_manifest()
        with self.assertRaises(ValueError):
            package_layout.data_manifest(self.data)

    def test_uncompressed_manifest_remains_supported(self):
        self.item.pop("storage")
        self.item["path"] = "record.json"
        (self.data / "record.json").write_bytes(self.original)
        self.write_manifest(version=1)
        self.assertTrue(package_layout.verify_data(self.data)["passed"])
        output = self.root / "legacy.json"
        package_layout.copy_data_file(self.data, self.item, output)
        self.assertEqual(output.read_bytes(), self.original)

    def test_workspace_excludes_credentials_and_editor_history(self):
        (self.code / "example.py").write_text("pass\n")
        for name in [".env", ".DS_Store", ".cursorindexingignore", "AGENTS.md"]:
            (self.code / name).write_text("local-only fixture\n")
        (self.code / ".specstory").mkdir()
        (self.code / ".specstory/history.md").write_text("local-only fixture\n")
        with patch.object(run_with_data, "ROOT", self.code):
            copied = {p.relative_to(self.code).as_posix() for p in run_with_data.code_files()}
        self.assertEqual(copied, {"example.py", "PACKAGE_LAYOUT.json"})


if __name__ == "__main__":
    unittest.main()
