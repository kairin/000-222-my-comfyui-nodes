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

    def test_provider_has_no_invented_sampler(self):
        from custom_nodes.spark_civitai_export.formatter import parameters

        graph = workflow()
        graph["save"]["inputs"]["images"] = ["choice", 0]
        graph["choice"] = {
            "class_type": "SeedreamProviderImage",
            "inputs": {
                "use_comfy_balance": True,
                "comfy_balance": ["provider", 0],
                "bypass_image": ["decode", 0],
            },
        }
        graph["provider"] = {
            "class_type": "ByteDanceSeedreamNodeV3",
            "inputs": {"model": "seedream 5.5", "model.seed": 47, "prompt": "a garden"},
        }
        report = trace(graph)
        text = parameters(report, (64, 64))
        self.assertIn("Steps: 0, Sampler trace: unavailable", text)
        self.assertIn("a garden", text)
        self.assertNotIn("CFG scale:", text)
        self.assertEqual(report["passes"], [])
        graph["choice"]["inputs"]["use_comfy_balance"] = False
        self.assertEqual(trace(graph)["passes"][0]["seed"], 123)

    def test_direct_provider_prefers_generated_output_and_only_sent_seed(self):
        graph = workflow()
        graph["save"]["inputs"]["images"] = ["choice", 0]
        graph["choice"] = {
            "class_type": "SeedreamProviderImage",
            "inputs": {"use_comfy_balance": False, "byteplus": ["ark", 0],
                       "bypass_image": ["decode", 0]},
        }
        graph["ark"] = {
            "class_type": "SparkArkImageGenerate",
            "inputs": {"endpoint_id": "ep-private", "seed": 42, "prompt": "a lighthouse"},
        }
        provider = trace(graph)["provider"]
        self.assertEqual(provider["model"], "BytePlus ModelArk")
        self.assertEqual(provider["positive"], "a lighthouse")
        self.assertNotIn("seed", provider)
        graph["ark"]["inputs"].update(send_seed=True, endpoint_id="dola-seedream-5-5-261028")
        provider = trace(graph)["provider"]
        self.assertEqual(provider["seed"], 42)
        self.assertEqual(provider["model"], "dola-seedream-5-5-261028")

    def test_custom_sampler_without_cfg(self):
        from custom_nodes.spark_civitai_export.formatter import parameters

        graph = workflow()
        graph.update(
            {
                "base": {
                    "class_type": "SamplerCustomAdvanced",
                    "inputs": {
                        "noise": ["noise", 0],
                        "guider": ["guider", 0],
                        "sampler": ["selector", 0],
                        "sigmas": ["scheduler", 0],
                    },
                },
                "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": 543}},
                "guider": {
                    "class_type": "BasicGuider",
                    "inputs": {"model": ["load", 0], "conditioning": ["positive", 0]},
                },
                "selector": {
                    "class_type": "KSamplerSelect",
                    "inputs": {"sampler_name": "euler"},
                },
                "scheduler": {
                    "class_type": "Ideogram4Scheduler",
                    "inputs": {"steps": 12},
                },
            }
        )
        text = parameters(trace(graph), (32, 32))
        for value in ("a ceramic cup", "Steps: 12", "Seed: 543", "Ideogram4Scheduler"):
            self.assertIn(value, text)
        self.assertNotIn("CFG scale:", text)

    def test_runtime_switch_and_lora_stack(self):
        graph = workflow()
        graph["switch"]["inputs"]["switch"] = ["test", 0]
        graph["test"] = {"class_type": "ImpactIsNotEmptySEGS", "inputs": {}}
        graph["lora"] = {
            "class_type": "Lora Loader (LoraManager)",
            "inputs": {
                "model": ["load", 0],
                "loras": {
                    "__value__": [
                        {
                            "name": "one",
                            "active": True,
                            "strength": "0.8",
                            "clipStrength": "0.6",
                        },
                        {"name": "off", "active": False, "strength": "1"},
                        {"name": "two", "active": True, "strength": "0.4"},
                    ]
                },
            },
        }
        report = trace(
            graph, runtime=lambda node, slot: False if node == "test" else None
        )
        self.assertEqual(
            [row["file"] for row in report["passes"][0]["loras"]], ["one", "two"]
        )
        self.assertEqual(report["passes"][0]["loras"][0]["clip"], 0.6)
