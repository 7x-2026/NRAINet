import hashlib
import json
import unittest
from pathlib import Path


class SourceManifestTests(unittest.TestCase):
    def test_release_manifest_covers_current_runtime_sources(self):
        root = Path(__file__).resolve().parents[2]
        manifest = json.loads((root / "provenance/source_manifest.json").read_bytes())
        listed = {entry["file"]: entry["release_sha256"] for entry in manifest}
        files = {
            path.relative_to(root).as_posix(): path
            for path in (root / "src").rglob("*.py")
            if path.is_file()
        }

        self.assertEqual(len(manifest), len(listed), "Duplicate source paths in the release manifest")
        self.assertEqual(files.keys(), listed.keys())
        for name, path in files.items():
            with self.subTest(file=name):
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), listed[name])
