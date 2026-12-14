"""Required regression controls for Ideogram encoder mutation and token limits."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
COMPARE_PATH = ROOT / "scripts" / "compare_ideogram.py"
NODE_DIR = ROOT / "node_library" / "language" / "llama_cpp_chat"


def _load_compare():
    spec = importlib.util.spec_from_file_location(
        "compare_ideogram_mutations", COMPARE_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_node():
    package = "_test_ideogram_limit_node"
    saved = {
        name: sys.modules.get(name)
        for name in (
            package,
            f"{package}.ideogram_tokens",
            f"{package}.ideogram_wire",
            f"{package}.ideogram_encode",
        )
    }
    pkg = type(sys)(package)
    pkg.__path__ = [str(NODE_DIR)]
    tokens = type(sys)(f"{package}.ideogram_tokens")
    tokens.token_ids = lambda text: [1]
    wire = type(sys)(f"{package}.ideogram_wire")
    wire.fetch = lambda model, values, **_: torch.zeros(
        (1, len(values), 53248), dtype=torch.float32
    )
    sys.modules.update(
        {
            package: pkg,
            f"{package}.ideogram_tokens": tokens,
            f"{package}.ideogram_wire": wire,
        }
    )
    try:
        spec = importlib.util.spec_from_file_location(
            f"{package}.ideogram_encode", NODE_DIR / "ideogram_encode.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        for name, value in saved.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


compare = _load_compare()
node_module = _load_node()


def _reference(tokens: int = 2) -> np.ndarray:
    values = np.arange(13 * tokens * 4096, dtype=np.float32)
    return values.reshape(1, 13, tokens, 4096) / 1000.0 + 1.0


def _interleave(reference: np.ndarray) -> np.ndarray:
    return reference.transpose(0, 2, 3, 1).reshape(1, reference.shape[2], 53248).copy()


class TestIdeogramCompareMutations(unittest.TestCase):
    def test_shifted_transposed_and_final_normalized_taps_fail(self) -> None:
        reference = _reference()
        variants = {
            "shifted": _interleave(np.roll(reference, 1, axis=1)),
            "transposed": reference.reshape(1, reference.shape[2], 53248).copy(),
            "final-normalized": _interleave(
                np.concatenate((reference[:, :-1], reference[:, -1:] / 100.0), axis=1)
            ),
        }
        for name, candidate in variants.items():
            with self.subTest(name=name):
                report = compare.compare_arrays(candidate, reference, profile="strict")
                self.assertFalse(report["passed"])

    def test_template_token_change_and_truncated_tensor_fail(self) -> None:
        reference = _reference(tokens=2)
        candidate = _interleave(reference)
        changed = compare.compare_arrays(
            candidate,
            reference,
            candidate_tokens=np.array([151644, 9]),
            reference_tokens=np.array([151644, 10]),
            profile="strict",
        )
        self.assertFalse(changed["passed"])
        self.assertFalse(changed["token_match"])
        with self.assertRaises(compare.InputValidationError):
            compare.compare_arrays(candidate[:, :1], reference, profile="strict")

    def test_511_and_512_tokens_are_forwarded_but_513_is_rejected(self) -> None:
        node = node_module.LlamaCppIdeogramEncode()
        for count in (511, 512):
            with (
                self.subTest(count=count),
                patch.object(
                    node_module.ideogram_tokens, "token_ids", return_value=[1] * count
                ),
                patch.object(
                    node_module.ideogram_wire,
                    "fetch",
                    return_value=torch.zeros((1, count, 53248), dtype=torch.float32),
                ) as fetch,
            ):
                node.encode("boundary")
                self.assertEqual(len(fetch.call_args.args[1]), count)
        with (
            patch.object(
                node_module.ideogram_tokens, "token_ids", return_value=[1] * 513
            ),
            patch.object(node_module.ideogram_wire, "fetch") as fetch,
        ):
            with self.assertRaisesRegex(ValueError, "between 1 and 512"):
                node.encode("too long")
            fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
