"""Exercise real CLI argument/asset failures without GPU inference or downloads."""
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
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
        for option in ("v2|v3|ultra", "--cache-dir DIR", "--diarize-weights FILE", "--diarize-precision"):
            self.assertIn(option, help_text)
        self.assertNotIn("--diarization-", help_text)
        for args, message in [
            (("--model",), "requires"),
            (("--model", "--server"), "requires"),
            (("--model", "bogus", "audio.wav"), "Unknown model"),
            (("--cache-dir", "--diarize"), "requires a directory path"),
            (("--weights",), "requires"),
            (("--weights", "--model", "ultra"), "requires"),
            (("--modle", "ultra", "audio.wav"), "Unknown option"),
            (("--diarize",), "No WAV files"),
            (("--jsonl", "audio.wav"), "--jsonl requires --diarize"),
            (("--server", "--diarize"), "command-line mode"),
            (("--diarization-weights", "--diarize"), "requires a file path"),
            (("--diarization-weights", "custom", "audio.wav"), "requires --diarize"),
            (("--diarization-precision", "q8", "audio.wav"), "requires --diarize"),
            (("--diarize-weights", "--diarize"), "--diarize-weights requires a file path"),
            (("--diarize-weights", "custom", "audio.wav"), "requires --diarize"),
            (("--diarize-precision", "bf16", "--diarize", "audio.wav"), "requires fp16 or q8"),
        ]:
            with self.subTest(args=args):
                self.assertIn(message, self.invoke(*args))

    def test_explicit_mismatch_in_both_argument_orders(self):
        weights = self.root / "custom weights.bin"
        for preset, expected, actual in [("v2", 2, 3), ("v3", 3, 2), ("ultra", 3, 2)]:
            self.header(weights, actual)
            for flags in [("--model", preset, "--weights", weights),
                          ("--weights", weights, "--model", preset)]:
                with self.subTest(preset=preset, flags=flags):
                    output = self.invoke(*flags, "audio.wav")
                    self.assertIn(f"Model {preset} requires architecture v{expected}", output)
                    self.assertIn(f"weights have architecture v{actual}", output)

    def test_missing_explicit_weights_never_download(self):
        missing = self.root / "missing.bin"
        for model_flags in [(), ("--model", "v2"), ("--model", "v3"), ("--model", "ultra")]:
            with self.subTest(model_flags=model_flags):
                self.assertIn(str(missing), self.invoke(*model_flags, "--weights", missing, "audio.wav"))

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
        # An explicit PRKT wins over the selected directory too.
        missing = self.root / "missing-asr.bin"
        self.assertIn(str(missing), self.invoke("--cache-dir", chosen, "--weights", missing, "audio.wav"))

    def test_default_is_ultra_and_presets_use_xdg_cache(self):
        self.header(self.cache / "paraketto-ultra-fp16.bin", 2)
        self.assertIn("Model ultra requires architecture v3", self.invoke("audio.wav"))
        self.header(self.cache / "paraketto-fp16.bin", 3)
        self.assertIn("Model v2 requires architecture v2", self.invoke("--model", "v2", "audio.wav"))
        self.header(self.cache / "paraketto-v3-fp16.bin", 2)
        self.assertIn("Model v3 requires architecture v3", self.invoke("--model", "v3", "audio.wav"))

    def test_local_file_precedes_cache_and_override_precedes_local(self):
        # Invalid cached magic would give a different error if it took precedence.
        (self.cache / "paraketto-ultra-fp16.bin").write_bytes(b"badmagic")
        self.header(self.root / "paraketto-ultra-fp16.bin", 2)
        self.assertIn("Model ultra requires architecture v3", self.invoke("--model", "ultra", "audio.wav"))
        explicit = self.root / "explicit.bin"
        explicit.write_bytes(b"badmagic")
        output = self.invoke("--model", "ultra", "--weights", explicit, "audio.wav")
        self.assertIn("Invalid PRKT model header", output)
        self.assertIn(str(explicit), output)

    def test_diarize_download_and_retry(self):
        self.header(self.cache / "paraketto-ultra-fp16.bin", 3)
        first = self.invoke("--diarize", "first.wav", "second.wav", expect_download=True)
        self.assertIn("Download failed: https://huggingface.co/localoptima/paraketto/resolve/", first)
        self.assertIn(str(self.cache / DIARIZER), first)
        self.download_marker.unlink()
        # A successful HTTP transfer with wrong bytes must also leave the cache empty.
        (self.root / "curl").write_text(
            '#!/bin/sh\n: > "$PARAKETTO_DOWNLOAD_MARKER"\nprintf corrupt > "$4"\n')
        second = self.invoke("audio.wav", "--diarize", expect_download=True)
        self.assertIn("SHA-256 mismatch", second)
        self.assertFalse(list(self.cache.glob(DIARIZER + "*")))

    def test_diarization_weights_override_never_downloads(self):
        self.header(self.cache / "paraketto-ultra-fp16.bin", 3)
        (self.cache / DIARIZER).touch()
        for flag in ("--diarize-weights", "--diarization-weights"):
            with self.subTest(flag=flag):
                output = self.invoke(flag, "missing.gguf", "--cache-dir", self.cache, "--diarize", "audio.wav")
                self.assertIn("Cannot open diarization weights: missing.gguf", output)


if __name__ == "__main__":
    unittest.main()
