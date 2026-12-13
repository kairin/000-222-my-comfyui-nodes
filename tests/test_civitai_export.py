import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image, PngImagePlugin

from custom_nodes.spark_civitai_export import describe_export
from custom_nodes.spark_civitai_export.formatter import export, trace


def workflow():
    def node(kind, **inputs):
        return {"class_type": kind, "inputs": inputs}

    return {
        "load": node("CheckpointLoaderSimple", ckpt_name="local/example.safetensors"),
        "lora": node(
            "LoraLoader",
            model=["load", 0],
            lora_name="private/Local Ω.safetensors",
            strength_model=0.7,
            strength_clip=0.4,
        ),
        "positive": node("CLIPTextEncode", text="a ceramic cup"),
        "negative": node("CLIPTextEncode", text="blur"),
        "steps": node("PrimitiveInt", value=23),
        "base": node(
            "KSampler",
            model=["lora", 0],
            positive=["positive", 0],
            negative=["negative", 0],
            seed=123,
            cfg=5.5,
            steps=["steps", 0],
            sampler_name="euler",
            scheduler="normal",
            denoise=1,
        ),
        "switch": node(
            "ComfySwitchNode",
            switch=False,
            on_false=["base", 0],
            on_true=["inactive", 0],
        ),
        "decode": node("VAEDecode", samples=["switch", 0]),
        "save": node("SaveImage", images=["decode", 0]),
    }


class TestExport(unittest.TestCase):
    def test_copy_preserves_source_and_unknown_lora(self):
        with tempfile.TemporaryDirectory() as temp:
            src = Path(temp) / "test.png"
            info = PngImagePlugin.PngInfo()
            info.add_text("workflow", '{"nodes":[]}')
            info.add_text("prompt", json.dumps(workflow()))
            im = Image.new("RGBA", (16, 16), (22, 45, 12, 120))
            im.save(src, pnginfo=info)
            original = src.read_bytes()
            dest, report = export(src, temp)
            second, _ = export(src, temp)
            self.assertNotEqual(dest, second)
            self.assertEqual(original, src.read_bytes())
            self.assertEqual(report["passes"][0]["steps"], 23)
            with Image.open(dest) as copy:
                self.assertEqual(copy.tobytes(), im.tobytes())
                self.assertEqual(json.loads(copy.text["prompt"]), workflow())
                self.assertEqual(copy.text["workflow"], '{"nodes":[]}')
                self.assertEqual(json.loads(copy.text["spark_civitai"]), report)
                self.assertIn(
                    "Local Ω.safetensors — model 0.7, CLIP 0.4", copy.text["parameters"]
                )
                self.assertNotIn("private/", copy.text["parameters"])
            with self.assertRaisesRegex(ValueError, "already"):
                export(dest, temp)

    def test_output_selection_and_unknown_switch(self):
        graph = workflow()
        graph["second"] = graph["save"]
        with self.assertRaisesRegex(ValueError, "save-id"):
            trace(graph)
        self.assertEqual(trace(graph, "save")["passes"][0]["seed"], 123)
        graph["switch"]["inputs"]["switch"] = ["unknown", 0]
        with self.assertRaisesRegex(ValueError, "active switch"):
            trace(graph, "save")

    def test_readable_report(self):
        report = trace(workflow())
        summary = describe_export(
            {
                "original": "a.png",
                "copy": "Civitai/a.png",
                "width": 16,
                "height": 16,
                "input_bytes": 1024,
                "output_bytes": 2048,
                "elapsed_ms": 2.5,
                "passes": 1,
            },
            report,
        )
        for value in (
            "Civitai/a.png",
            "1,024",
            "2,048",
            "2.5 ms",
            "KSampler #base",
            "Local Ω.safetensors",
            "CLIP 0.4",
            "Seed 123",
            "23 steps",
        ):
            self.assertIn(value, summary)
        self.assertNotIn("private/", summary)

    def test_missing_graph(self):
        with tempfile.TemporaryDirectory() as temp:
            src = Path(temp) / "test.png"
            Image.new("RGB", (8, 8)).save(src)
            with self.assertRaisesRegex(ValueError, "prompt and workflow"):
                export(src, temp)
