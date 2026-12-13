"""Exercise the unified node without installing ComfyUI or loading model weights."""

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


class TestUnifiedImageSave(unittest.TestCase):
    def setUp(self):
        source = (Path(__file__).resolve().parents[1] / "node_library" / "metadata"
                  / "spark_image_output" / "__init__.py")
        self.args = SimpleNamespace(disable_metadata=False)
        modules = patch.dict(sys.modules, {
            "folder_paths": Mock(), "comfy.cli_args": SimpleNamespace(args=self.args),
            "PIL": SimpleNamespace(Image=Mock()),
        })
        modules.start()
        self.addCleanup(modules.stop)
        spec = importlib.util.spec_from_file_location("test_image_saver", source)
        self.lib = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.lib)
        self.writer = Mock()
        self.writer.save_images.return_value = {"ui": {"images": [
            {"subfolder": "test", "filename": "a.png"}, {"subfolder": "test", "filename": "b.png"}
        ]}}
        saver = Mock()
        saver.SeeSeeCivitaiSaveImage.return_value = self.writer
        self.lib.metadata_modules = lambda: (saver, Mock())
        self.lib.final_record = Mock(return_value="cup\nNegative prompt: blur\nSteps: 3")
        self.node = self.lib.CivitaiWorkflowSave()
        self.batch = SimpleNamespace(shape=(2, 16, 24, 3))

    def test_original_inputs_and_outputs(self):
        result = self.node.save_images(self.batch, "original", True)["result"]
        self.writer.save_images.assert_called_once()
        self.assertIs(result[0], self.batch)
        self.assertIn("Steps: 3", result[1])
        self.assertEqual(result[2], "test/a.png")
        self.assertEqual(json.loads(result[3]), ["test/a.png", "test/b.png"])

    def test_native_json_is_namespaced(self):
        fields = {"steps": 30, "cfg": 6.5, "parameters": "custom", "nested": [True, None]}
        result = self.node.save_images(self.batch, embed_workflow=False, metadata_json=json.dumps(fields))
        args = self.writer.save_images.call_args.args
        self.assertEqual(args[4], {"spark_metadata": fields})
        self.assertIsNone(args[3])
        self.assertEqual(json.loads(result["result"][4])["profile"], "Civitai")
        self.assertIn("Steps: 3", result["result"][1])

    def test_invalid_native_json_stops_before_write(self):
        for value in ("", "no match", "[]", '{"cfg": NaN}', '{"cfg": 1e999}'):
            with self.assertRaisesRegex(ValueError, "metadata_json"):
                self.node.save_images(self.batch, metadata_json=value)
        self.writer.save_images.assert_not_called()

    def test_disabled_native_json(self):
        self.args.disable_metadata = True
        self.node.save_images(self.batch, metadata_json='{"name":"sample"}')
        self.assertNotIn("spark_metadata", self.writer.save_images.call_args.args[4])

    def test_prepared_image_does_not_write_until_connected(self):
        packet, = self.lib.SparkPrepareImage().pack(images=self.batch, metadata_json='{"passes":[]}')
        self.writer.save_images.assert_not_called()
        result = self.lib.SparkSavePreparedImage().write(packet)
        self.writer.save_images.assert_called_once()
        self.assertEqual(self.writer.save_images.call_args.args[4]["spark_metadata"], {"passes": []})
        self.assertEqual(json.loads(result["ui"]["spark_details"][0])["profile"], "Civitai")

    def test_nested_native_switches_follow_shared_controls(self):
        graph = {"s": {"inputs": {"images": ["c", 0]}},
                 "flag": {"class_type": "PrimitiveBoolean", "inputs": {"value": False}},
                 "c": {"class_type": "ComfySwitchNode", "inputs": {
                     "switch": ["flag", 0], "on_true": ["third", 0], "on_false": ["b", 0]}},
                 "b": {"class_type": "ComfySwitchNode", "inputs": {
                     "switch": True, "on_true": ["second", 0], "on_false": ["first", 0]}}}
        traced, changed = self.lib._trace_inputs(graph, "s")
        self.assertTrue(changed)
        self.assertEqual(traced["s"]["inputs"]["images"], ["second", 0])
        self.assertEqual(graph["s"]["inputs"]["images"], ["c", 0])
        graph["flag"]["class_type"] = "Unknown"
        self.assertFalse(self.lib._trace_inputs(graph, "s")[1])

    def test_inspector_exposes_loader_values_without_architecture_rules(self):
        saver, _ = self.lib.metadata_modules()
        def stage(name):
            return SimpleNamespace(node_id="7", seed=1, steps=4, cfg=5, sampler="euler",
                                   scheduler="normal", denoise=1, positive="", negative="",
                                   model=SimpleNamespace(name="name", filename=name, category="diffusion_models"))
        passes = [stage("folder/first.safetensors"), stage("next.gguf")]
        saver.trace.return_value = SimpleNamespace(passes=passes)
        self.lib.has_single_image_lineage = Mock(return_value=True)
        self.lib._lora_settings = Mock(return_value=[])
        inspect = self.lib.SparkInspectImage().inspect_image
        report = json.loads(inspect(self.batch, "8")[0])
        self.assertEqual(report["primary_model_file"], "next.gguf")
        self.assertEqual(report["passes"][0]["model_file"], "folder/first.safetensors")
        self.assertEqual(report["passes"][1]["model_category"], "diffusion_models")
        passes[-1].model = None
        self.assertIsNone(json.loads(inspect(self.batch, "8")[0])["primary_model_file"])
        saver.trace.return_value = None
        self.assertIsNone(json.loads(inspect(self.batch, "8")[0])["primary_model_file"])

    def test_selected_image_only(self):
        graph = {"s": {"inputs": {"images": ["pick", 0]}},
                 "pick": {"class_type": "easy imageIndexSwitch", "inputs": {
                     "index": 6, "image6": ["resize", 0], "image0": ["other", 0]}},
                 "resize": {"class_type": "SparkDownscaleLongestSide1536",
                            "inputs": {"image": ["decoded", 0]}}}
        self.node.save_images(self.batch, prompt=graph, unique_id="s")
        self.assertEqual(self.lib.final_record.call_args.args[3]["s"]["inputs"]["images"], ["decoded", 0])
        self.assertEqual(graph["s"]["inputs"]["images"], ["pick", 0])

    def test_catalog_and_llama_metadata_share_one_write(self):
        helper = Mock()
        helper.build_metadata.return_value = ({"width": 24}, "text\nNegative prompt: \nSteps: 2")
        self.lib._helper = lambda _: helper
        out = self.node.save_images(self.batch, catalog_prefix="catalog/x", model="example",
                                    generated_text="text", embed_workflow=False, prompt={"private": 1},
                                    extra_pnginfo={"workflow": {"private": 1}})
        self.writer.save_images.assert_called_once()
        args = self.writer.save_images.call_args.args
        self.assertEqual(args[1], "catalog/x")
        self.assertIsNone(args[3])
        self.assertNotIn("workflow", args[4])
        self.assertEqual(args[4]["llama_cpp"]["model"], "example")
        self.assertEqual(json.loads(out["result"][4])["profile"], "llama.cpp")

    def test_server_metadata_switch(self):
        self.args.disable_metadata = True
        self.assertEqual(self.node.save_images(self.batch)["result"][1], "")
        self.assertEqual(self.writer._build(), "")

    def test_failed_trace_preserves_supplied_text(self):
        self.lib.parameters_for_image = Mock(side_effect=ValueError("no second pass"))
        result = self.node.save_images(self.batch, positive_prompt="blue", refiner_positive="sharp")
        self.assertIn("blue", result["result"][1])
        self.assertTrue(json.loads(result["result"][4])["warnings"])
        self.writer.save_images.assert_called_once()

    def test_lora_list_preserves_stacks_and_repeats_without_registry(self):
        graph = Mock()
        graph.class_type.side_effect = {
            "s": "KSampler", "m": "Lora Loader (LoraManager)", "r": "Power Lora Loader (rgthree)",
        }.get
        graph.inputs.side_effect = {
            "s": {"model": ["r", 0]},
            "r": {"model": ["m", 0],
                  "lora_1": {"on": True, "lora": "local.safetensors", "strength": -0.5, "strengthTwo": 0},
                  "lora_2": {"on": False, "lora": "off.safetensors", "strength": 1}},
            "m": {"loras": {"__value__": [
                {"name": "private\\local.safetensors", "strength": 0.65, "clipStrength": 0.45, "active": True},
                {"name": "unused", "strength": 0, "active": True},
                {"name": "disabled", "strength": 1, "active": False},
            ]}},
        }.get
        stage = SimpleNamespace(node_id="s", loras=[])
        self.assertEqual(self.lib._lora_settings(graph, stage), [
            ("local.safetensors", "model 0.65, CLIP 0.45"),
            ("local.safetensors", "model -0.5, CLIP 0"),
        ])

    def test_pass_lists_leave_parameters_and_negative_prompt_intact(self):
        graph = Mock()
        graph.inputs.return_value = {}
        graph.class_type.return_value = "KSampler"
        saver = Mock()
        saver.Graph.return_value = graph
        saver.trace.return_value.passes = [
            SimpleNamespace(node_id=str(i), loras=[
                SimpleNamespace(name="local", filename="local.safetensors", weight=weight)
            ]) for i, weight in enumerate((0.25, 0.75))
        ]
        suffix = '\nNegative prompt: blur\nSteps: 7, Hashes: {"model":"1234567890"}'
        text = "line one\nline two" + suffix
        output = self.lib._prompt_loras(saver, {}, None, "end", text)
        self.assertTrue(output.startswith("line one\nline two\n\nLoRAs used"))
        self.assertIn("Pass 1\n1. local.safetensors — model 0.25", output)
        self.assertIn("Pass 2\n1. local.safetensors — model 0.75", output)
        self.assertTrue(output.endswith(suffix))
        saver.trace.return_value.passes = []
        self.assertEqual(self.lib._prompt_loras(saver, {}, None, "end", text), text)

    def test_native_branch_follows_selected_image_and_model(self):
        graph = {
            "save": {"inputs": {"images": ["route", 0]}},
            "route": {"class_type": "BranchNode", "inputs": {
                "branch": "SDXL Test", "branch_names": {"__value__": ["Depth", "SDXL Test"]},
                "autogrow.branch0": ["unused", 0], "autogrow.branch1": ["decode", 0]}},
            "decode": {"inputs": {"samples": ["sampler", 0]}},
            "sampler": {"inputs": {"model": ["models", 0]}},
            "models": {"class_type": "BranchNode", "inputs": {
                "branch": "base", "branch_names": ["base", "other"],
                "autogrow": {"branch0": ["checkpoint", 0], "branch1": ["unused", 0]}}},
        }
        traced, changed = self.lib._trace_inputs(graph, "save")
        self.assertTrue(changed)
        self.assertEqual(traced["save"]["inputs"]["images"], ["decode", 0])
        self.assertEqual(traced["sampler"]["inputs"]["model"], ["checkpoint", 0])
        self.assertEqual(graph["sampler"]["inputs"]["model"], ["models", 0])
        self.assertEqual(graph["save"]["inputs"]["images"], ["route", 0])

    def test_native_branch_does_not_guess_a_missing_selection(self):
        args = {"branch": "missing", "branch_names": ["other"], "autogrow.branch0": ["other", 0]}
        self.assertIsNone(self.lib._selected_branch(args))
        args["branch"] = "other"
        del args["autogrow.branch0"]
        self.assertIsNone(self.lib._selected_branch(args))
