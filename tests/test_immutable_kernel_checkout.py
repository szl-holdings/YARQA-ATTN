# SPDX-License-Identifier: Apache-2.0
"""Offline regression for immutable kernel signature verification checkout."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import szl_verify_signatures as verifier


class TestImmutableKernelCheckout(unittest.TestCase):
    def test_commit_and_branch_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()

            def git(*args):
                return subprocess.check_output(
                    ["git", "-C", str(source), *args], text=True
                ).strip()

            git("init", "-q", "-b", "main")
            git("config", "user.email", "test@example.invalid")
            git("config", "user.name", "Offline fixture")
            git("config", "uploadpack.allowFilter", "true")
            git("config", "uploadpack.allowReachableSHA1InWant", "true")
            metadata = source / "build" / "torch-cpu" / "metadata.json"
            metadata.parent.mkdir(parents=True)
            metadata.write_text("first")
            git("add", ".")
            git("commit", "-qm", "first")
            first = git("rev-parse", "HEAD")
            metadata.write_text("second")
            git("commit", "-qam", "second")

            original_run = subprocess.run

            def local_run(args, *a, **kw):
                args = [source.as_uri() if x == "https://huggingface.co/kernels/test/kernel"
                        else x for x in args]
                return original_run(args, *a, **kw)

            with patch.object(verifier.subprocess, "run", side_effect=local_run):
                immutable = verifier.clone("test/kernel", first, root / "immutable")
                moving = verifier.clone("test/kernel", "main", root / "moving")
                with self.assertRaises(subprocess.CalledProcessError):
                    verifier.clone("test/kernel", "0" * 40, root / "missing")

            self.assertEqual((immutable / "build/torch-cpu/metadata.json").read_text(), "first")
            self.assertEqual((moving / "build/torch-cpu/metadata.json").read_text(), "second")


if __name__ == "__main__":
    unittest.main()
