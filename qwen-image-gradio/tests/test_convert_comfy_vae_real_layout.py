"""The converter against the REAL tensor layout of both VAE files (names and shapes from their headers, no weights).

tests/data/qwen21_vae_shapes.json holds the names and shapes of
  community: KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF  vae/qwen_image_2.1_vae_bf16.safetensors
  base:      Qwen/Qwen-Image-2.1                                     vae/diffusion_pytorch_model.safetensors
tests/data/qwen21_vae_config.json is the base repo's vae/config.json.
"""
import json
from pathlib import Path

import pytest
from tools.convert_comfy_vae import build_mapping, target_shapes

DATA = Path(__file__).parent / "data"
LAYOUT = json.loads((DATA / "qwen21_vae_shapes.json").read_text())
COMMUNITY = LAYOUT["community"]["shapes"]
BASE = LAYOUT["base"]["shapes"]


def test_every_community_tensor_maps_once_onto_the_base_layout():
    mapping = build_mapping(COMMUNITY, BASE)  # raises on an unmapped name, a duplicate, a gap or a shape mismatch
    assert len(COMMUNITY) == len(BASE) == len(mapping) == 238
    assert {m["target"] for m in mapping.values()} == set(BASE)


def test_only_the_size_one_time_axis_is_dropped():
    mapping = build_mapping(COMMUNITY, BASE)
    squeezed = [m for m in mapping.values() if m["ops"] == ["squeeze_dim2"]]
    assert len(squeezed) == 76
    assert all(len(m["src_shape"]) == 5 and m["src_shape"][2] == 1 for m in squeezed)
    assert all(m["ops"] == [] and m["src_shape"] == m["dst_shape"] for m in mapping.values() if m not in squeezed)


def test_the_base_file_is_exactly_what_diffusers_builds():
    """If a diffusers update changes AutoencoderKLQwenImage21, this fails before a conversion would."""
    pytest.importorskip("diffusers")
    built = target_shapes(DATA / "qwen21_vae_config.json")
    assert {k: list(v) for k, v in built.items()} == BASE
