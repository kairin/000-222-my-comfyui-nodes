"""Verified Spark encoder envelope tests."""

import hashlib
import json
import struct
import unittest

import torch
from safetensors import SafetensorError

from custom_nodes.spark_text_encoder.wire import (
    bind_result,
    decode_result,
    decode_verified_result,
    encode_result,
    validate_identity,
)

IDENTITY = {
    "version": 1,
    "worker": "spark-a",
    "release": "0.48.2",
    "type": "IDEOGRAM4",
    "sha256": ["a" * 64],
    "lora_sha256": None,
}
VERIFIED = {
    "request_id": "1" * 32,
    "profile": "ideogram46",
    "identity": IDENTITY,
}


def conditioning(value=1.0):
    return torch.full((1, 2, 53248), value)


class TestVerifiedWire(unittest.TestCase):
    def test_legacy_reply_remains_decodable(self):
        body = encode_result([[conditioning(), {}]], "caption")
        rows, caption = decode_result(body)
        self.assertEqual(caption, "caption")
        self.assertEqual(tuple(rows[0][0].shape), (1, 2, 53248))

    def test_verified_round_trip(self):
        body = encode_result([[conditioning(), {}]], "caption")
        bound = bind_result(body, VERIFIED)
        rows, caption = decode_verified_result(bound, VERIFIED)
        self.assertEqual(caption, "caption")
        self.assertEqual(tuple(rows[0][0].shape), (1, 2, 53248))
        # A known external digest proves the bytes, rather than hashing a value
        # and comparing it to itself.
        self.assertEqual(
            hashlib.sha256(bound).hexdigest(),
            "a19cf3d52be3ea43acdc8e6dd7b151328feb7d57ffa942463026ecdc8f258daa",
        )

    def test_verified_float16_and_bfloat16_round_trip(self):
        for dtype in (torch.float16, torch.bfloat16):
            tensor = torch.full((1, 2, 53248), 1.5, dtype=dtype)
            body = encode_result([[tensor, {}]], f"caption-{dtype}")
            bound = bind_result(body, VERIFIED)
            rows, caption = decode_verified_result(bound, VERIFIED)
            self.assertEqual(caption, f"caption-{dtype}")
            self.assertEqual(rows[0][0].dtype, dtype)
            self.assertEqual(tuple(rows[0][0].shape), (1, 2, 53248))
            self.assertTrue(torch.equal(rows[0][0], tensor))

    def test_legacy_multi_row_with_mask_and_pooled_round_trip(self):
        row0 = torch.full((1, 3, 53248), 1.0)
        row1 = torch.full((1, 2, 53248), 2.0)
        mask0 = torch.ones((1, 3), dtype=torch.int64)
        mask1 = torch.zeros((1, 2), dtype=torch.int64)
        pool0 = torch.full((1, 768), 0.25)
        pool1 = torch.full((1, 768), 0.75)
        body = encode_result(
            [
                [row0, {"attention_mask": mask0, "pooled_output": pool0}],
                [row1, {"attention_mask": mask1, "pooled_output": pool1}],
            ],
            "multi-row caption",
        )
        rows, caption = decode_result(body)
        self.assertEqual(caption, "multi-row caption")
        self.assertEqual(len(rows), 2)
        self.assertTrue(torch.equal(rows[0][0], row0))
        self.assertTrue(torch.equal(rows[0][1]["attention_mask"], mask0))
        self.assertTrue(torch.equal(rows[0][1]["pooled_output"], pool0))
        self.assertTrue(torch.equal(rows[1][0], row1))
        self.assertTrue(torch.equal(rows[1][1]["attention_mask"], mask1))
        self.assertTrue(torch.equal(rows[1][1]["pooled_output"], pool1))

    def test_mismatched_request_is_rejected(self):
        body = bind_result(encode_result([[conditioning(), {}]], "caption"), VERIFIED)
        for wrong in (
            dict(VERIFIED, request_id="2" * 32),
            dict(VERIFIED, profile="other_profile"),
            dict(VERIFIED, identity={**IDENTITY, "worker": "spark-b"}),
            dict(VERIFIED, identity={**IDENTITY, "sha256": ["b" * 64]}),
        ):
            with self.assertRaises(ValueError):
                decode_verified_result(body, wrong)

    def _rewrite_header(self, body, mutate):
        header_length = struct.unpack_from(">I", body)[0]
        header = json.loads(body[4 : 4 + header_length])
        mutate(header)
        rewritten = json.dumps(header).encode()
        return struct.pack(">I", len(rewritten)) + rewritten + body[4 + header_length :]

    def test_bad_shape_dtype_and_identity_are_rejected(self):
        for tensor in (
            torch.ones(1, 2, 3),
            torch.ones(1, 2, 53248, dtype=torch.int32),
            torch.ones(1, 2, 53248, dtype=torch.float64),
            torch.ones(1, 0, 53248),
            torch.ones(2, 2, 53248),
            torch.ones(2, 53248),
            conditioning(float("nan")),
            conditioning(float("inf")),
            conditioning(float("-inf")),
        ):
            with self.assertRaises(ValueError):
                bind_result(encode_result([[tensor, {}]], "caption"), VERIFIED)

        body = bind_result(encode_result([[conditioning(), {}]], "caption"), VERIFIED)
        tampered_dtype = self._rewrite_header(
            body, lambda h: h["verified_rows"][0].__setitem__("dtype", "float16")
        )
        tampered_shape = self._rewrite_header(
            body, lambda h: h["verified_rows"][0].__setitem__("shape", [1, 3, 53248])
        )
        wrong_len_rows = self._rewrite_header(
            body,
            lambda h: h["verified_rows"].append(
                {"shape": [1, 2, 53248], "dtype": "float32"}
            ),
        )
        missing_rows = self._rewrite_header(body, lambda h: h.pop("verified_rows"))
        for bad in (tampered_dtype, tampered_shape, wrong_len_rows, missing_rows):
            with self.assertRaises(ValueError):
                decode_verified_result(bad, VERIFIED)

        for truncated in (b"", body[:10], body[:-10]):
            with self.assertRaises((ValueError, SafetensorError)):
                decode_verified_result(truncated, VERIFIED)

        header_length = struct.unpack_from(">I", body)[0]
        corrupted_header = body[:4] + b"{not-json" + body[13:]
        corrupted_safetensors = (
            body[: 4 + header_length] + b"corrupt!" + body[4 + header_length + 8 :]
        )
        corrupted_nan_payload = body[:-4] + b"\xff" * 4
        for corrupted in (
            corrupted_header,
            corrupted_safetensors,
            corrupted_nan_payload,
        ):
            with self.assertRaises((ValueError, SafetensorError)):
                decode_verified_result(corrupted, VERIFIED)

        with self.assertRaises(ValueError):
            decode_verified_result(struct.pack(">I", 1024**2 + 1) + b"x" * 8, VERIFIED)
        for invalid in (
            {},
            dict(IDENTITY, sha256=["no"]),
            dict(IDENTITY, worker="bad worker"),
        ):
            with self.assertRaises(ValueError):
                validate_identity(invalid)


class TestVerifiedMetadata(unittest.TestCase):
    def test_valid_metadata_per_row(self):
        conditions = [
            [
                conditioning(),
                {
                    "attention_mask": torch.tensor([[0, 1]]),
                    "pooled_output": None,
                    "clip_start_percent": 0.25,
                },
            ],
            [
                torch.ones(1, 3, 53248),
                {
                    "attention_mask": torch.ones(1, 3),
                    "pooled_output": torch.ones(1, 768),
                },
            ],
            [conditioning(), {"attention_mask": torch.zeros(1, 2, dtype=torch.bool)}],
        ]
        body = bind_result(encode_result(conditions, "ok"), VERIFIED)
        rows, _ = decode_verified_result(body, VERIFIED)
        for (_, actual), (_, expected) in zip(rows, conditions, strict=True):
            self.assertEqual(set(actual), set(expected))
            for key, value in expected.items():
                if isinstance(value, torch.Tensor):
                    self.assertTrue(torch.equal(actual[key], value))
                else:
                    self.assertEqual(actual[key], value)

    def test_malformed_secondary_fields_rejected_on_both_sides(self):
        from custom_nodes.spark_text_encoder.wire import pack, unpack

        good = encode_result([[conditioning(), {}], [conditioning(), {}]], "ok")
        for message in [good, bind_result(good, VERIFIED)]:
            for key, value in [
                ("attention_mask", torch.ones(1, 9)),
                ("attention_mask", torch.ones(2, 2)),
                ("attention_mask", torch.tensor([[0.0, float("nan")]])),
                ("attention_mask", torch.tensor([[0, 2]])),
                ("attention_mask", [0, 1]),
                ("pooled_output", torch.tensor([[float("inf")]])),
                ("pooled_output", torch.ones(2, 4)),
                ("pooled_output", torch.ones(1, 0)),
                ("pooled_output", torch.ones(1, 2, dtype=torch.int64)),
                ("pooled_output", "invalid"),
                ("other", torch.tensor([float("-inf")])),
            ]:
                meta, tensors = unpack(message)
                if isinstance(value, torch.Tensor):
                    tensors["1/" + key] = value
                else:
                    meta["rows"][1][key] = value
                check = decode_verified_result if "verified" in meta else bind_result
                with (
                    self.subTest(check=check.__name__, key=key, value=value),
                    self.assertRaises(ValueError),
                ):
                    check(pack(meta, tensors), VERIFIED)

    def test_reject_ambiguous_and_orphan_fields(self):
        from custom_nodes.spark_text_encoder.wire import pack, unpack

        good = encode_result([[conditioning(), {"pooled_output": None}]], "ok")
        for message in [good, bind_result(good, VERIFIED)]:
            for key in ("0/pooled_output", "1/attention_mask", "0/", "00", "0/a/b"):
                meta, tensors = unpack(message)
                tensors[key] = torch.ones(1, 2)
                check = decode_verified_result if "verified" in meta else bind_result
                with (
                    self.subTest(check=check.__name__, key=key),
                    self.assertRaises(ValueError),
                ):
                    check(pack(meta, tensors), VERIFIED)

    def test_nonfinite_plain_metadata(self):
        good = encode_result([[conditioning(), {"schedule": {"start": 0.25}}]], "ok")
        for message in [good, bind_result(good, VERIFIED)]:
            check = decode_verified_result if message != good else bind_result
            size = struct.unpack_from(">I", message)[0]
            header = message[4 : 4 + size].replace(b"0.25", b"1e999")
            bad = struct.pack(">I", len(header)) + header + message[4 + size :]
            with self.subTest(check=check.__name__), self.assertRaises(ValueError):
                check(bad, VERIFIED)
