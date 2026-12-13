"""Offline native-parity tests for ``ideogram_tokens.token_ids``."""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = (
    ROOT / "node_library" / "language" / "llama_cpp_chat" / "ideogram_tokens.py"
)

IM_START_ID = 151644
PAD_ID = 151643


def _load_ideogram_tokens():
    spec = importlib.util.spec_from_file_location(
        "ideogram_tokens_under_test", MODULE_PATH
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from {MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _find_comfy_root() -> Path | None:
    for env_var in ("COMFYUI_DIR", "COMFYUI_PATH"):
        raw = os.environ.get(env_var)
        if raw:
            candidate = Path(raw).expanduser()
            if (candidate / "comfy").is_dir():
                return candidate
    default = Path.home() / ".local" / "share" / "comfyui-test" / "ComfyUI"
    if (default / "comfy").is_dir():
        return default
    return None


def _load_native_tokenizers():
    try:
        import torch
        import transformers  # noqa: F401
    except ImportError:
        return None

    comfy_root = _find_comfy_root()
    if comfy_root is not None and str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    try:
        if "comfy.model_management" not in sys.modules:
            import torch

            if not torch.cuda.is_available():
                import comfy.cli_args

                if not comfy.cli_args.args.cpu:
                    comfy.cli_args.args.cpu = True

        from comfy.text_encoders.ideogram4 import (
            Ideogram4Qwen3VLTokenizer,
            Ideogram4Tokenizer,
        )
    except ImportError:
        return None

    return Ideogram4Tokenizer(), Ideogram4Qwen3VLTokenizer()


def _native_ids(tokenizer, text: str) -> list[int]:
    batches = tokenizer.tokenize_with_weights(text)["qwen3vl_8b"]
    return [int(tok) for batch in batches for tok, _weight in batch]


class TestIdeogramTokensOffline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ideogram_tokens = _load_ideogram_tokens()
        cls.native = _load_native_tokenizers()

    def _require_native(self):
        if self.native is None:
            self.skipTest(
                "Installed CPU ComfyUI / transformers not available in this environment"
            )
        return self.native

    def _assert_matches_native(self, text: str) -> list[int]:
        native_tok, native_vl_tok = self._require_native()
        got = self.ideogram_tokens.token_ids(text)
        expected = _native_ids(native_tok, text)
        expected_vl = _native_ids(native_vl_tok, text)

        self.assertIsInstance(got, list)
        self.assertTrue(all(type(tok) is int for tok in got))
        self.assertEqual(got, expected)
        self.assertEqual(got, expected_vl)
        self.assertGreater(len(got), 0)
        self.assertEqual(got[0], IM_START_ID)
        self.assertNotEqual(got[-1], PAD_ID)
        return got

    def test_rejects_non_string(self):
        for bad in (None, 123, b"hello", ["hello"]):
            with self.assertRaises(TypeError):
                self.ideogram_tokens.token_ids(bad)

    def test_plain_prompts(self):
        for prompt in (
            "A red apple on a wooden table.",
            "Replace the blue sedan with a vintage red bicycle parked near the curb.",
        ):
            self._assert_matches_native(prompt)

    def test_non_ascii_prompts(self):
        for prompt in (
            "café 🚀 日本語 — naïve résumé",
            "München, 東京, 서울, 北京, €100, ½ cup",
        ):
            self._assert_matches_native(prompt)

    def test_special_tokens_and_disabled_weights(self):
        for prompt in (
            "<|endoftext|>",
            "a <|endoftext|> b <|im_end|> c",
            "(red apple:1.5) and [blue:0.8] {curly:2.0}",
            '{"edit_caption": "add a\\nhat\\tnow"}',
        ):
            self._assert_matches_native(prompt)

    def test_already_templated_not_double_wrapped(self):
        templated_user = (
            "<|im_start|>user\nDescribe the image.<|im_end|>\n<|im_start|>assistant\n"
        )
        ids_user = self._assert_matches_native(templated_user)
        self.assertEqual(ids_user.count(IM_START_ID), 2)

        templated_sys = (
            "<|im_start|>system\nYou are helpful.<|im_end|>\n"
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        )
        ids_sys = self._assert_matches_native(templated_sys)
        self.assertEqual(ids_sys.count(IM_START_ID), 3)

    def test_empty_and_whitespace(self):
        empty_ids = self._assert_matches_native("")
        self.assertEqual(empty_ids, [151644, 872, 198, 151645, 198, 151644, 77091, 198])
        self._assert_matches_native("   \n\t  ")

    def test_long_prompts(self):
        medium_long = "The quick brown fox jumps over the lazy dog. " * 30
        medium_ids = self._assert_matches_native(medium_long)
        self.assertGreater(len(medium_ids), 250)

        over_512 = "apple " * 600
        over_ids = self._assert_matches_native(over_512)
        self.assertGreater(len(over_ids), 512)


if __name__ == "__main__":
    unittest.main()
