"""Check outgoing fields without credentials or provider calls."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


class ArkControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from custom_nodes import spark_ark_image
        cls.ark = spark_ark_image

    def test_presets_and_seed(self):
        node = self.ark.ArkImageGenerate()
        with patch.object(self.ark, "read_api_key", return_value="offline"), patch.object(
            self.ark, "generate_image", side_effect=lambda body, key: body
        ):
            for preset in self.ark.PRESETS:
                for forward in (False, True):
                    with self.subTest(preset=preset, forward=forward):
                        body = node.generate(
                            "mock", "test", "1K", "auto", False, seed=51,
                            size_preset=preset, width=1408, height=1696, send_seed=forward,
                        )
                        if preset == "Custom":
                            expected = "1408x1696"
                        elif preset.endswith("Auto"):
                            expected = preset.split()[0].strip("()")
                        else:
                            expected = preset.split()[1]
                        self.assertEqual(body["size"], expected)
                        self.assertEqual(body.get("seed"), 51 if forward else None)

    def test_linked_size_and_invalid_custom(self):
        self.assertEqual(self.ark.resolve_size("1056x1056", "Linked size", 0, 0), "1056x1056")
        with self.assertRaises(ValueError):
            self.ark.resolve_size("1K", "Custom", 512, 512)

    def test_agent_plan_route_and_models(self):
        node = self.ark.ArkImageGenerate()
        calls = []

        def fake_generate(body, key, url=self.ark.ARK_IMAGE_URL):
            calls.append((body, key, url))
            return body

        with patch.object(self.ark, "read_api_key", return_value="offline-plan") as read_key, patch.object(
            self.ark, "generate_image", side_effect=fake_generate
        ):
            for model in self.ark.AGENT_PLAN_MODELS:
                with self.subTest(model=model):
                    body = node.generate(
                        "", "test", "1K", "auto", False,
                        size_preset="(1K) Auto",
                        billing_route=self.ark.BILLING_ROUTE_AGENT_PLAN,
                        plan_model=model,
                    )
                    self.assertEqual(body["model"], model)
                    read_key.assert_called_with(self.ark.BILLING_ROUTE_AGENT_PLAN)
                    self.assertEqual(calls[-1][2], self.ark.ARK_AGENT_PLAN_IMAGE_URL)

    def test_platform_route_default(self):
        node = self.ark.ArkImageGenerate()
        with patch.object(self.ark, "read_api_key", return_value="offline") as read_key, patch.object(
            self.ark, "generate_image", side_effect=lambda body, key: body
        ) as gen:
            body = node.generate("ep-test", "test", "1K", "auto", False)
            self.assertEqual(body["model"], "ep-test")
            read_key.assert_called_once_with()
            gen.assert_called_once()
            self.assertNotIn("url", gen.call_args.kwargs)

    def test_invalid_route_or_plan_model(self):
        node = self.ark.ArkImageGenerate()
        with self.assertRaises(ValueError):
            node.generate("ep-test", "test", "1K", "auto", False, billing_route="Other")
        with self.assertRaises(ValueError):
            node.generate(
                "", "test", "1K", "auto", False,
                billing_route=self.ark.BILLING_ROUTE_AGENT_PLAN,
                plan_model="unknown-model",
            )

    def test_read_api_key_agent_plan(self):
        with patch.dict(os.environ, {"AGENT_API_KEY": "env-test-key"}, clear=False):
            self.assertEqual(self.ark.read_api_key(self.ark.BILLING_ROUTE_AGENT_PLAN), "env-test-key")

        with TemporaryDirectory() as temp:
            key_dir = Path(temp) / ".dotfiles/.comfy/.bytedance/.seedream"
            key_dir.mkdir(parents=True)
            key_file = key_dir / ".api-token-subscript"
            key_file.write_text("file-test-key\n", encoding="utf-8")
            os.chmod(key_file, 0o600)
            with patch.dict(os.environ, {"AGENT_API_KEY": ""}, clear=False), patch.object(
                Path, "home", return_value=Path(temp)
            ):
                self.assertEqual(self.ark.read_api_key(self.ark.BILLING_ROUTE_AGENT_PLAN), "file-test-key")
                os.chmod(key_file, 0o644)
                with self.assertRaises(RuntimeError):
                    self.ark.read_api_key(self.ark.BILLING_ROUTE_AGENT_PLAN)
