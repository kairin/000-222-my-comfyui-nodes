"""Offline mock unit tests for LlamaCppIdeogramEncode."""

import importlib.util
import math
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
NODE_DIR = ROOT / "node_library" / "language" / "llama_cpp_chat"
MODULE_PATH = NODE_DIR / "ideogram_encode.py"
PKG_NAME = "_test_llama_cpp_chat_ideogram"


def _load_ideogram_encode():
    saved = {
        name: sys.modules.get(name)
        for name in (
            PKG_NAME,
            f"{PKG_NAME}.ideogram_tokens",
            f"{PKG_NAME}.ideogram_wire",
            f"{PKG_NAME}.ideogram_encode",
        )
    }

    pkg = types.ModuleType(PKG_NAME)
    pkg.__path__ = [str(NODE_DIR)]

    tokens_stub = types.ModuleType(f"{PKG_NAME}.ideogram_tokens")
    tokens_stub.token_ids = lambda text: [1]

    wire_stub = types.ModuleType(f"{PKG_NAME}.ideogram_wire")
    wire_stub.fetch = lambda model, tokens: torch.zeros(
        (1, len(tokens), 53248), dtype=torch.float32
    )

    sys.modules[PKG_NAME] = pkg
    sys.modules[f"{PKG_NAME}.ideogram_tokens"] = tokens_stub
    sys.modules[f"{PKG_NAME}.ideogram_wire"] = wire_stub

    try:
        spec = importlib.util.spec_from_file_location(
            f"{PKG_NAME}.ideogram_encode", MODULE_PATH
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {MODULE_PATH}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[f"{PKG_NAME}.ideogram_encode"] = module
        spec.loader.exec_module(module)
        return module
    finally:
        for name, original in saved.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


ideogram_encode = _load_ideogram_encode()
LlamaCppIdeogramEncode = ideogram_encode.LlamaCppIdeogramEncode


class TestLlamaCppIdeogramEncode(unittest.TestCase):
    def test_node_metadata_and_no_forced_cache_change(self):
        self.assertEqual(LlamaCppIdeogramEncode.CATEGORY, "text/llama.cpp")
        self.assertEqual(LlamaCppIdeogramEncode.FUNCTION, "encode")
        self.assertEqual(LlamaCppIdeogramEncode.RETURN_TYPES, ("CONDITIONING",))
        self.assertEqual(LlamaCppIdeogramEncode.RETURN_NAMES, ("conditioning",))

        input_types = LlamaCppIdeogramEncode.INPUT_TYPES()
        required = input_types["required"]
        optional = input_types.get("optional", {})
        self.assertIn("text", required)
        self.assertIn("model", required)
        self.assertEqual(required["model"][1]["default"], ideogram_encode.DEFAULT_MODEL)

        self.assertNotIn("seed", required)
        self.assertNotIn("seed", optional)
        self.assertFalse(getattr(LlamaCppIdeogramEncode, "NOT_IDEMPOTENT", False))
        if hasattr(LlamaCppIdeogramEncode, "IS_CHANGED"):
            first = LlamaCppIdeogramEncode.IS_CHANGED(
                "hello", ideogram_encode.DEFAULT_MODEL
            )
            second = LlamaCppIdeogramEncode.IS_CHANGED(
                "hello", ideogram_encode.DEFAULT_MODEL
            )
            self.assertEqual(first, second)
            if isinstance(first, float):
                self.assertFalse(math.isnan(first))

    def test_encode_returns_conditioning_with_extras_metadata(self):
        fake_tokens = [151644, 872, 198, 9906, 151645]
        expected_cond = torch.arange(
            len(fake_tokens) * 53248, dtype=torch.float32
        ).reshape(1, len(fake_tokens), 53248)

        with (
            patch.object(
                ideogram_encode.ideogram_tokens, "token_ids", return_value=fake_tokens
            ) as mock_tok,
            patch.object(
                ideogram_encode.ideogram_wire, "fetch", return_value=expected_cond
            ) as mock_fetch,
        ):
            result = LlamaCppIdeogramEncode().encode(
                "hello", model=" qwen3-vl-8b-abliterated-q4 "
            )

        mock_tok.assert_called_once_with("hello")
        mock_fetch.assert_called_once_with("qwen3-vl-8b-abliterated-q4", fake_tokens)

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 1)
        conditioning = result[0]
        self.assertIsInstance(conditioning, list)
        self.assertEqual(len(conditioning), 1)

        cond, extras = conditioning[0]
        self.assertIsInstance(cond, torch.Tensor)
        self.assertEqual(tuple(cond.shape), (1, len(fake_tokens), 53248))
        self.assertEqual(cond.dtype, torch.float32)
        self.assertEqual(cond.device.type, "cpu")
        self.assertTrue(cond.is_contiguous())
        self.assertTrue(torch.isfinite(cond).all())
        self.assertTrue(torch.equal(cond, expected_cond))

        self.assertIsInstance(extras, dict)
        self.assertEqual(set(extras.keys()), {"pooled_output", "attention_mask"})
        self.assertIsNone(extras["pooled_output"])
        mask = extras["attention_mask"]
        self.assertIsInstance(mask, torch.Tensor)
        self.assertEqual(tuple(mask.shape), (1, len(fake_tokens)))
        self.assertEqual(mask.dtype, torch.long)
        self.assertTrue(
            torch.equal(mask, torch.ones((1, len(fake_tokens)), dtype=torch.long))
        )

    def test_encode_default_model_and_non_contiguous_tensor(self):
        fake_tokens = [10, 20, 30]
        base = torch.arange(6 * 53248, dtype=torch.float32).reshape(1, 6, 53248)
        non_contig = base[:, ::2, :]
        self.assertFalse(non_contig.is_contiguous())

        with (
            patch.object(
                ideogram_encode.ideogram_tokens, "token_ids", return_value=fake_tokens
            ),
            patch.object(
                ideogram_encode.ideogram_wire, "fetch", return_value=non_contig
            ) as mock_fetch,
        ):
            (conditioning,) = LlamaCppIdeogramEncode().encode("prompt")

        mock_fetch.assert_called_once_with(ideogram_encode.DEFAULT_MODEL, fake_tokens)
        cond, _ = conditioning[0]
        self.assertTrue(cond.is_contiguous())
        self.assertTrue(torch.equal(cond, non_contig))

    def test_encode_rejects_invalid_text_and_model(self):
        with (
            patch.object(ideogram_encode.ideogram_tokens, "token_ids") as mock_tok,
            patch.object(ideogram_encode.ideogram_wire, "fetch") as mock_fetch,
        ):
            node = LlamaCppIdeogramEncode()
            for bad_text in (None, 123):
                with self.assertRaises(TypeError):
                    node.encode(bad_text)
            for bad_model in ("", "   ", None, 42):
                with self.assertRaises(ValueError):
                    node.encode("hello", model=bad_model)

        mock_tok.assert_not_called()
        mock_fetch.assert_not_called()

    def test_encode_rejects_invalid_token_counts(self):
        node = LlamaCppIdeogramEncode()
        for bad_tokens in ([], [1] * 513, "not-a-sequence"):
            with (
                patch.object(
                    ideogram_encode.ideogram_tokens,
                    "token_ids",
                    return_value=bad_tokens,
                ),
                patch.object(ideogram_encode.ideogram_wire, "fetch") as mock_fetch,
            ):
                with self.assertRaises(ValueError):
                    node.encode("hello")
                mock_fetch.assert_not_called()

    def test_encode_rejects_invalid_wire_tensor(self):
        fake_tokens = [1, 2, 3, 4]
        node = LlamaCppIdeogramEncode()

        with (
            patch.object(
                ideogram_encode.ideogram_tokens, "token_ids", return_value=fake_tokens
            ),
            patch.object(ideogram_encode.ideogram_wire, "fetch", return_value=[[0.0]]),
            self.assertRaises(TypeError),
        ):
            node.encode("hello")

        bad_tensors = [
            torch.zeros((1, 4, 2560), dtype=torch.float32),
            torch.zeros((1, 3, 53248), dtype=torch.float32),
            torch.zeros((1, 4, 53248), dtype=torch.float16),
            torch.full((1, 4, 53248), float("nan"), dtype=torch.float32),
            torch.full((1, 4, 53248), float("inf"), dtype=torch.float32),
        ]
        for tensor in bad_tensors:
            with (
                patch.object(
                    ideogram_encode.ideogram_tokens,
                    "token_ids",
                    return_value=fake_tokens,
                ),
                patch.object(
                    ideogram_encode.ideogram_wire, "fetch", return_value=tensor
                ),
                self.assertRaises(ValueError),
            ):
                node.encode("hello")

    def test_encode_propagates_tokenizer_and_wire_errors(self):
        node = LlamaCppIdeogramEncode()

        with (
            patch.object(
                ideogram_encode.ideogram_tokens,
                "token_ids",
                side_effect=ValueError("bad prompt"),
            ),
            patch.object(ideogram_encode.ideogram_wire, "fetch") as mock_fetch,
        ):
            with self.assertRaisesRegex(ValueError, "bad prompt"):
                node.encode("hello")
            mock_fetch.assert_not_called()

        with (
            patch.object(
                ideogram_encode.ideogram_tokens, "token_ids", return_value=[1, 2]
            ),
            patch.object(
                ideogram_encode.ideogram_wire,
                "fetch",
                side_effect=ConnectionError("router down"),
            ),
            self.assertRaisesRegex(ConnectionError, "router down"),
        ):
            node.encode("hello")


if __name__ == "__main__":
    unittest.main()
