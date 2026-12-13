"""Run in the ComfyUI environment with unittest discovery."""

import unittest

import torch

from custom_nodes.spark_text_encoder.wire import (
    decode_result,
    encode_result,
    pack,
    unpack,
)


class TestWire(unittest.TestCase):
    def test_image_and_empty_input(self):
        for tensors in ({}, {"image": torch.zeros(1, 32, 32, 3)}):
            meta, recovered = unpack(pack({"text": "café"}, tensors))
            self.assertEqual(meta, {"text": "café"})
            self.assertEqual(recovered.keys(), tensors.keys())
            for name, tensor in tensors.items():
                self.assertTrue(torch.equal(tensor, recovered[name]))

    def test_full_conditioning(self):
        cond = torch.arange(24).reshape(2, 3, 4).transpose(1, 2).bfloat16()
        fields = {
            "pooled_output": None,
            "attention_mask": torch.ones(2, 4),
            "start_percent": 0.5,
        }
        rows, caption = decode_result(
            encode_result([[cond, fields], [cond.clone(), {}]], "hello")
        )
        self.assertEqual(caption, "hello")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0][0].dtype, cond.dtype)
        self.assertTrue(torch.equal(rows[0][0], cond))
        self.assertTrue(
            torch.equal(rows[0][1].pop("attention_mask"), fields.pop("attention_mask"))
        )
        self.assertEqual(rows[0][1], fields)

    def test_invalid_header(self):
        for data in [b"", b"\xff" * 16, b"\x00" * 16]:
            with self.assertRaises(ValueError):
                unpack(data)
