"""Offline tests for the mapping in tools/convert_comfy_vae.py (tiny made-up tensors)."""
import pytest
import torch
from tools.convert_comfy_vae import MappingError, build_mapping, map_key, map_state_dict


@pytest.mark.parametrize(
    "src, dst",
    [
        ("conv1.weight", "quant_conv.weight"),
        ("conv2.bias", "post_quant_conv.bias"),
        ("encoder.conv1.weight", "encoder.conv_in.weight"),
        ("decoder.head.0.gamma", "decoder.norm_out.gamma"),
        ("decoder.head.2.weight", "decoder.conv_out.weight"),
        ("encoder.middle.0.residual.0.gamma", "encoder.mid_block.resnets.0.norm1.gamma"),
        ("decoder.middle.2.residual.6.weight", "decoder.mid_block.resnets.1.conv2.weight"),
        ("decoder.middle.1.to_qkv.weight", "decoder.mid_block.attentions.0.to_qkv.weight"),
        ("encoder.downsamples.1.downsamples.0.shortcut.weight", "encoder.down_blocks.1.resnets.0.conv_shortcut.weight"),
        ("encoder.downsamples.2.downsamples.2.time_conv.weight", "encoder.down_blocks.2.downsampler.time_conv.weight"),
        ("encoder.downsamples.0.downsamples.2.resample.1.bias", "encoder.down_blocks.0.downsampler.resample.1.bias"),
        ("decoder.upsamples.3.upsamples.2.residual.3.gamma", "decoder.up_blocks.3.resnets.2.norm2.gamma"),
        ("decoder.upsamples.0.upsamples.3.time_conv.bias", "decoder.up_blocks.0.upsampler.time_conv.bias"),
    ],
)
def test_map_key(src, dst):
    assert map_key(src) == dst


@pytest.mark.parametrize(
    "bad",
    ["encoder.mystery.weight", "decoder.middle.1.residual.2.weight", "encoder.downsamples.0.downsamples.1.foo.weight", "conv3.weight"],
)
def test_map_key_rejects_unknown(bad):
    with pytest.raises(MappingError):
        map_key(bad)


def _tiny():
    src = {
        "encoder.conv1.weight": torch.arange(2 * 3 * 1 * 3 * 3, dtype=torch.bfloat16).reshape(2, 3, 1, 3, 3),
        "encoder.conv1.bias": torch.ones(2, dtype=torch.bfloat16),
        "encoder.middle.1.proj.weight": torch.full((2, 2, 1, 1), 3.0, dtype=torch.bfloat16),  # already 4-D
        "encoder.middle.0.residual.0.gamma": torch.ones(2, 1, 1, 1, dtype=torch.bfloat16),  # no reshape
    }
    dst = {
        "encoder.conv_in.weight": (2, 3, 3, 3),
        "encoder.conv_in.bias": (2,),
        "encoder.mid_block.attentions.0.proj.weight": (2, 2, 1, 1),
        "encoder.mid_block.resnets.0.norm1.gamma": (2, 1, 1, 1),
    }
    return src, dst


def test_rename_and_squeeze_keep_values_and_dtype():
    src, dst = _tiny()
    new, mapping = map_state_dict(src, dst)
    assert set(new) == set(dst)
    assert mapping["encoder.conv1.weight"]["ops"] == ["squeeze_dim2"]
    assert mapping["encoder.middle.1.proj.weight"]["ops"] == []
    assert mapping["encoder.middle.0.residual.0.gamma"]["ops"] == []
    assert new["encoder.conv_in.weight"].shape == (2, 3, 3, 3)
    assert torch.equal(new["encoder.conv_in.weight"], src["encoder.conv1.weight"][:, :, 0])
    assert all(t.dtype == torch.bfloat16 for t in new.values())
    for k, t in new.items():
        assert tuple(t.shape) == dst[k]


def test_unmapped_name_is_rejected():
    src, dst = _tiny()
    src["encoder.surprise.weight"] = torch.zeros(1)
    with pytest.raises(MappingError, match="unmapped"):
        map_state_dict(src, dst)


def test_unexpected_shape_is_rejected():
    src, dst = _tiny()
    src["encoder.conv1.bias"] = torch.ones(5, dtype=torch.bfloat16)
    with pytest.raises(MappingError, match="shape mismatch"):
        map_state_dict(src, dst)


def test_non_singleton_time_axis_is_rejected():
    src, dst = _tiny()
    src["encoder.conv1.weight"] = torch.zeros(2, 3, 2, 3, 3, dtype=torch.bfloat16)
    with pytest.raises(MappingError, match="shape mismatch"):
        map_state_dict(src, dst)


def test_missing_target_is_rejected():
    src, dst = _tiny()
    del src["encoder.conv1.bias"]
    with pytest.raises(MappingError, match="not covered"):
        map_state_dict(src, dst)


def test_target_not_in_model_is_rejected():
    src, dst = _tiny()
    del dst["encoder.conv_in.bias"]
    with pytest.raises(MappingError, match="target not in model"):
        build_mapping({k: tuple(v.shape) for k, v in src.items()}, dst)
