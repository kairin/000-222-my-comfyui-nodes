import unittest

from scripts.kandinsky_graph import add_upscale


class TestKandinskyGraph(unittest.TestCase):
    def test_stages_compose_and_preserve_existing_nodes(self):
        source = {"class_type": "LoadImage", "inputs": {"image": "sample.png"}}
        graph = {"7": source}
        link = ["7", 0]
        for scale, creativity in ((1, 0), (2, 2), (4, 8)):
            output = add_upscale(
                graph,
                link,
                model_name="upscale.safetensors",
                vae_name="vae.safetensors",
                scale=scale,
                creativity=creativity,
            )
            stage = graph[output[0]]
            inputs = stage["inputs"]
            self.assertEqual(stage["class_type"], "KandinskyImageSR2Upscale")
            self.assertEqual(inputs["image"], link)
            self.assertEqual(inputs["upscale_factor"], str(scale))
            self.assertEqual(inputs["creativity"], creativity)
            self.assertEqual(
                graph[inputs["model"][0]]["inputs"]["model_name"], "upscale.safetensors"
            )
            self.assertEqual(
                graph[inputs["vae"][0]]["inputs"]["vae_name"], "vae.safetensors"
            )
            link = output
        self.assertEqual(len(graph), 10)
        self.assertIs(graph["7"], source)

    def test_invalid_configuration_leaves_graph_unchanged(self):
        for overrides in (
            {"scale": 3},
            {"scale": True},
            {"creativity": -1},
            {"creativity": 9},
            {"creativity": 2.5},
            {"model_name": " "},
            {"vae_name": ""},
            {"image": ["missing", 0]},
            {"image": ["1", -1]},
        ):
            graph = {"1": {}}
            args = {"image": ["1", 0], "model_name": "model", "vae_name": "vae"}
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                add_upscale(graph, **(args | overrides))
            self.assertEqual(graph, {"1": {}})
