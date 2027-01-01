"""The app's VAE choice: decode the same latents with another VAE and compare (fakes on the CPU, no model)."""
import json

import app
import pytest
import torch
from PIL import Image


class FakeVae:
    """Decodes z to an image tensor (B, C, T, H, W) in [-1, 1]; `shift` makes a different VAE."""

    def __init__(self, shift=0.0):
        self.shift, self.dtype, self.decoded = shift, torch.float32, []

    def decode(self, z, return_dict=False):
        self.decoded.append(z)
        return (torch.clamp(z + self.shift, -1, 1),)

    def to(self, *_):
        return self


class FakeProcessor:
    @staticmethod
    def postprocess(x, output_type="pil"):
        arr = ((x[0].permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).numpy()
        return [Image.fromarray(arr)]


class FakePipe:
    """Like the real pipeline: denoise, then vae.decode(z)[0][:, :, 0], then image_processor.postprocess."""

    def __init__(self):
        self.vae, self.image_processor, self.calls = FakeVae(), FakeProcessor(), 0

    def __call__(self, **kw):
        self.calls += 1
        g = torch.Generator().manual_seed(1234)
        z = torch.rand(1, 3, 1, 8, 8, generator=g) * 2 - 1
        x = self.vae.decode(z, return_dict=False)[0][:, :, 0]
        return type("Out", (), {"images": self.image_processor.postprocess(x)})()

    def disable_lora(self):
        pass


def test_image_diff_identical_and_different():
    a = Image.new("RGBA", (4, 4), (10, 20, 30, 255))
    assert app.image_diff(a, a.copy()) == {"same_size": True, "identical": True, "max_abs": 0, "mean_abs": 0.0,
                                          "psnr_db": None}
    b = Image.new("RGBA", (4, 4), (12, 20, 30, 255))
    d = app.image_diff(a, b)
    assert not d["identical"] and d["max_abs"] == 2 and d["mean_abs"] == 0.5 and d["psnr_db"] > 40
    assert app.image_diff(a, Image.new("RGBA", (5, 4))) == {"same_size": False, "identical": False}
    json.dumps(d)  # the result goes into the .json next to the image


def test_capture_decode_records_z_and_restores_decode():
    vae = FakeVae()
    with app.capture_decode(vae) as cap:
        out = vae.decode(torch.ones(1, 1, 1, 2, 2), return_dict=False)
    assert torch.equal(cap.z, torch.ones(1, 1, 1, 2, 2)) and torch.equal(out[0], torch.ones(1, 1, 1, 2, 2))
    assert "decode" not in vars(vae), "the spy must be removed after the block"


def test_choices_show_extras_after_the_original(monkeypatch):
    monkeypatch.setattr(app, "EXTRA_VAES", {"community": "/x"})
    assert app.vae_choices() == ["original", "community"]


@pytest.fixture
def fake_app(tmp_path, monkeypatch):
    pipe = FakePipe()
    extra = {"same": FakeVae(), "shifted": FakeVae(shift=0.1)}
    monkeypatch.setattr(app, "get_pipe", lambda *_: pipe)
    monkeypatch.setattr(app, "get_vae", lambda label: extra[label])
    monkeypatch.setattr(app, "EXTRA_VAES", {"same": "/x", "shifted": "/y"})
    monkeypatch.setattr(app, "OUT_DIR", tmp_path)
    cpu_generator = torch.Generator
    monkeypatch.setattr(app.torch, "Generator", lambda *_: cpu_generator())  # the app asks for "cuda"
    return pipe, extra, tmp_path


def run(vae_choice):
    return app.generate("a cat", "", None, 8, 8, 1, 1.0, 7, {}, vae_choice, progress=lambda *a, **k: None)


def test_original_runs_as_before(fake_app):
    pipe, extra, out = fake_app
    _img, status = run("original")
    assert pipe.calls == 1 and not extra["same"].decoded and "VAE:" not in status
    meta_path = next(out.rglob("*.json"))
    assert meta_path.with_suffix(".md").is_file()
    meta = json.loads(meta_path.read_text())
    assert meta["vae"] == "original" and "vae_diff_vs_original" not in meta


def test_an_identical_vae_gives_identical_pixels_from_one_denoising_run(fake_app):
    pipe, extra, out = fake_app
    _img, status = run("same")
    assert pipe.calls == 1, "one denoising run; both VAEs decode its latents"
    assert torch.equal(extra["same"].decoded[0], pipe.vae.decoded[0]), "the extra VAE got the very same latents"
    assert "identical to the original VAE" in status
    orig = list(out.rglob("*-original-vae.png"))
    all_pngs = list(out.rglob("*.png"))
    assert len(orig) == 1 and len(all_pngs) == 2
    assert len({p.parent for p in all_pngs}) == 1
    meta_path = next(out.rglob("*.json"))
    assert meta_path.with_suffix(".md").is_file()
    meta = json.loads(meta_path.read_text())
    assert meta["vae"] == "same" and meta["vae_diff_vs_original"]["identical"] is True


def test_a_different_vae_reports_the_difference(fake_app):
    _img, status = run("shifted")
    assert "vs the original VAE on the same latents: max abs" in status and "PSNR" in status


def test_an_unknown_choice_falls_back_to_the_original(fake_app):
    _pipe, extra, _ = fake_app
    _img, status = run("removed since")
    assert "VAE:" not in status and not extra["same"].decoded and not extra["shifted"].decoded


@pytest.mark.parametrize("extras, visible", [({}, False), ({"community": "/x"}, True)])
def test_the_vae_choice_shows_only_when_there_is_another_vae(monkeypatch, extras, visible):
    monkeypatch.setattr(app, "EXTRA_VAES", extras)
    demo = app.build()
    radios = [b for b in demo.blocks.values() if b.__class__.__name__ == "Radio" and b.label.startswith("VAE")]
    assert len(radios) == 1 and radios[0].visible is visible
    assert [c[0] for c in radios[0].choices] == ["original", *extras]
