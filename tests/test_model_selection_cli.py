"""Exercise real CLI argument/asset failures without GPU inference or downloads."""
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time
import unittest


REPO = Path(__file__).resolve().parent.parent
BINARY = Path(os.environ.get("PARAKETTO_TEST_BINARY", REPO / "paraketto.cuda"))
DIARIZER = "Nemotron-3-Diarization.q8_0.gguf"


class ModelSelectionCLI(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="paraketto-selector-cli-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        # A copy isolates /proc/self/exe lookup from this checkout's real weights.
        self.binary = self.root / "paraketto.cuda"
        shutil.copy2(BINARY, self.binary)
        self.cache = self.root / "cache" / "paraketto"
        self.cache.mkdir(parents=True)
        self.download_marker = self.root / "download-attempted"
        fake_curl = self.root / "curl"
        fake_curl.write_text('#!/bin/sh\n: > "$PARAKETTO_DOWNLOAD_MARKER"\nexit 99\n')
        fake_curl.chmod(0o700)
        self.env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1",
                        XDG_CACHE_HOME=str(self.cache.parent),
                        PATH=str(self.root) + os.pathsep + os.environ.get("PATH", ""),
                        PARAKETTO_DOWNLOAD_MARKER=str(self.download_marker))

    def invoke(self, *args, success=False, expect_download=False):
        result = subprocess.run([str(self.binary), *map(str, args)], env=self.env,
                                cwd=self.root, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0 if success else 1, result.stderr)
        self.assertEqual(self.download_marker.exists(), expect_download)
        return result.stdout + result.stderr

    def header(self, path, version):
        path.write_bytes(b"PRKT" + struct.pack("<I", version))
        return path

    def test_help_and_invalid_arguments(self):
        help_text = self.invoke("--help", success=True)
        for option in ("v2|v3|ultra", "--cache-dir DIR", "--diarize", "--diarize-precision"):
            self.assertIn(option, help_text)
        for flag in ("--weights", "--diarize-weights", "--diarization-weights"):
            with self.subTest(flag=flag):
                self.assertNotIn(flag, help_text)
                self.assertIn(f"Unknown option: {flag}", self.invoke("--diarize", flag, "custom", "audio.wav"))
        self.assertNotIn("--diarization-", help_text)
        for args, message in [
            (("--model",), "requires"),
            (("--model", "--server"), "requires"),
            (("--model", "bogus", "audio.wav"), "Unknown model"),
            (("--cache-dir", "--diarize"), "requires a directory path"),
            (("--modle", "ultra", "audio.wav"), "Unknown option"),
            (("--diarize",), "No WAV files"),
            (("--jsonl", "audio.wav"), "--jsonl requires --diarize"),
            (("--server", "--diarize"), "command-line mode"),
            (("--diarization-precision", "q8", "audio.wav"), "requires --diarize"),
            (("--diarize-precision", "bf16", "--diarize", "audio.wav"), "requires fp16 or q8"),
        ]:
            with self.subTest(args=args):
                self.assertIn(message, self.invoke(*args))

    def test_linked_weights_in_selected_cache_must_match_preset_architecture(self):
        weights = self.root / "custom weights.bin"
        chosen = self.root / "trial models"
        chosen.mkdir()
        for preset, filename, expected, actual in [
            ("v2", "paraketto-fp16.bin", 2, 3),
            ("v3", "paraketto-v3-fp16.bin", 3, 2),
            ("ultra", "paraketto-ultra-fp16.bin", 3, 2),
        ]:
            self.header(weights, actual)
            (chosen / filename).symlink_to(weights)
            with self.subTest(preset=preset):
                output = self.invoke("--cache-dir", chosen, "--model", preset, "audio.wav")
                self.assertIn(f"Model {preset} requires architecture v{expected}", output)
                self.assertIn(f"weights have architecture v{actual}", output)

    def test_missing_preset_downloads_from_project_repo(self):
        for flags, filename in [
            ((), "paraketto-ultra-fp16.bin"),
            (("--model", "v2"), "paraketto-fp16.bin"),
            (("--model", "v3"), "paraketto-v3-fp16.bin"),
        ]:
            with self.subTest(flags=flags):
                output = self.invoke(*flags, "audio.wav", expect_download=True)
                self.assertIn(str(self.cache / filename), output)
                self.assertRegex(output, r"localoptima/paraketto/resolve/[0-9a-f]{40}/" + filename.replace(".", r"\."))
                self.download_marker.unlink()

    def test_explicit_cache_dir_skips_beside_executable_and_xdg(self):
        chosen = self.root / "trial cache"
        asr = "paraketto-ultra-fp16.bin"
        for directory in (self.cache, self.root):
            self.header(directory / asr, 2)
            (directory / DIARIZER).touch()
        # A miss in the requested directory downloads only the model in use.
        output = self.invoke("--cache-dir", chosen, "audio.wav", expect_download=True)
        self.assertIn("Downloading " + str(chosen / asr), output)
        self.assertNotIn(DIARIZER, output)
        self.download_marker.unlink()
        self.header(chosen / asr, 3)
        output = self.invoke("--diarize", "audio.wav", "--cache-dir", chosen, expect_download=True)
        self.assertIn("Downloading " + str(chosen / DIARIZER), output)
        self.download_marker.unlink()

    def test_default_is_ultra_and_presets_use_xdg_cache(self):
        self.header(self.cache / "paraketto-ultra-fp16.bin", 2)
        self.assertIn("Model ultra requires architecture v3", self.invoke("audio.wav"))
        self.header(self.cache / "paraketto-fp16.bin", 3)
        self.assertIn("Model v2 requires architecture v2", self.invoke("--model", "v2", "audio.wav"))
        self.header(self.cache / "paraketto-v3-fp16.bin", 2)
        self.assertIn("Model v3 requires architecture v3", self.invoke("--model", "v3", "audio.wav"))

    def test_local_file_precedes_default_cache(self):
        # Invalid cached magic would give a different error if it took precedence.
        (self.cache / "paraketto-ultra-fp16.bin").write_bytes(b"badmagic")
        self.header(self.root / "paraketto-ultra-fp16.bin", 2)
        self.assertIn("Model ultra requires architecture v3", self.invoke("--model", "ultra", "audio.wav"))

    def test_diarize_download_and_retry(self):
        self.header(self.cache / "paraketto-ultra-fp16.bin", 3)
        first = self.invoke("--diarize", "first.wav", "second.wav", expect_download=True)
        self.assertIn("Download failed: https://huggingface.co/localoptima/paraketto/resolve/", first)
        self.assertIn(str(self.cache / DIARIZER), first)
        self.download_marker.unlink()
        # A successful HTTP transfer with wrong bytes must also leave the cache empty.
        (self.root / "curl").write_text(
            '#!/bin/sh\n: > "$PARAKETTO_DOWNLOAD_MARKER"\nprintf corrupt\n')
        second = self.invoke("audio.wav", "--diarize", expect_download=True)
        self.assertIn("SHA-256 mismatch", second)
        self.assertFalse(list(self.cache.glob(DIARIZER + "*")))

    def test_interrupted_download_permissions_and_retry(self):
        self.header(self.cache / "paraketto-ultra-fp16.bin", 3)
        curl = self.root / "curl"
        # Report the staging inode's actual permissions, then block until killed.
        curl.write_text('#!/bin/sh\nprintf partial\nexec 3>&1\n'
                        'stat -Lc %a /proc/self/fd/3 > "$PARAKETTO_DOWNLOAD_MARKER"\n'
                        'exec sleep 30\n')
        for mask, mode in [(0o022, "644"), (0o077, "600")]:
            with self.subTest(mask=mask):
                with subprocess.Popen([self.binary, "--diarize", "meeting.wav"], env=self.env,
                                      cwd=self.root, umask=mask, stderr=subprocess.DEVNULL) as proc:
                    try:
                        for _ in range(250):
                            if self.download_marker.exists() and self.download_marker.stat().st_size:
                                break
                            time.sleep(.02)
                        self.assertEqual(self.download_marker.read_text().strip(), mode)
                        self.assertFalse((self.cache / DIARIZER).exists())
                    finally:
                        proc.kill()
                        proc.wait(timeout=5)
                self.download_marker.unlink()
        curl.write_text('#!/bin/sh\n: > "$PARAKETTO_DOWNLOAD_MARKER"\nexit 99\n')
        self.assertIn("Download failed", self.invoke("--diarize", "meeting.wav", expect_download=True))
        self.assertFalse(list(self.cache.glob(DIARIZER + "*")))


if __name__ == "__main__":
    unittest.main()
