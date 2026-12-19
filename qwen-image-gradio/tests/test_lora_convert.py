import torch
from qwen_lora import split_fused_gate_up, discover


def test_split_fused_gate_up():
    h, i, r = 6, 4, 2
    B = torch.arange(2 * h * r, dtype=torch.float32).reshape(2 * h, r)
    A = torch.randn(r, i)
    sd = {
        "diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_A.weight": A,
        "diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_B.weight": B,
        "diffusion_model.transformer_blocks.0.attn.to_k.lora_A.weight": A,
    }
    out, n = split_fused_gate_up(sd)
    p = "diffusion_model.transformer_blocks.0.img_mlp."
    assert n == 1
    assert torch.equal(out[p + "gate_layer.lora_B.weight"], B[:h])
    assert torch.equal(out[p + "proj.lora_B.weight"], B[h:])
    assert torch.equal(out[p + "gate_layer.lora_A.weight"], A)
    assert torch.equal(out[p + "proj.lora_A.weight"], A)
    assert not any("gate_up" in k for k in out)
    assert "diffusion_model.transformer_blocks.0.attn.to_k.lora_A.weight" in out


def test_discover_finds_loras(tmp_path):
    (tmp_path / "a.safetensors").write_bytes(b"")
    (tmp_path / "b.txt").write_bytes(b"")
    found = discover([str(tmp_path / "*.safetensors")])
    assert list(found) == ["a"]
    assert found["a"].path.endswith("a.safetensors")
