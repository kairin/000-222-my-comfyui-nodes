"""Compare a custom node with its built-in replacement on a test ComfyUI.

Run this only against a separate test installation of ComfyUI, for example
`--url http://127.0.0.1:8199`. Do not run it against a live server unless the
owner approves.

The graphs are API-format, on small CPU-only images or synthetic strings.
They use the raw ComfyUI routes (`/prompt`, `/history`, `/view`, `/object_info`),
which have no compatibility guarantee.

It cannot see browser scripts, bypassed nodes, muted nodes, or the behaviour of
real paid provider nodes. A pass is not evidence about any of those.

Usage (--url is required when running tests):

    uv run --no-project --with websocket-client python scripts/native_equivalence.py --list
    uv run --no-project --with websocket-client \\
        python scripts/native_equivalence.py provider-gate --url http://127.0.0.1:8199
    uv run --no-project --with websocket-client \\
        python scripts/native_equivalence.py --all --url http://127.0.0.1:8199 --json

Add --insecure strictly for owner-approved runs on a server with a self-signed
certificate (never for normal or test-installation runs).
"""

from __future__ import annotations

import argparse
import datetime
import http.client
import itertools
import json
import os
import ssl
import sys
import tempfile
import time
import urllib.parse
import uuid
from pathlib import Path

DEFAULT_RECORD_PATH = Path("docs/native-migration-record.json")
BUILTIN_TESTS = (
    "provider-gate",
    "provider-lazy",
    "lazy-switch-kj",
    "get-image-size-and-count",
    "something-to-string",
    "simple-remove-think",
)
CORE_ONLY_TEST_CLASSES = {
    "lazy-switch-kj": "LazySwitchKJ",
    "get-image-size-and-count": "GetImageSizeAndCount",
    "something-to-string": "SomethingToString",
    "simple-remove-think": "SimpleRemoveThinkNode",
}
PAID_GENERATOR_CLASSES = frozenset(
    {
        "ByteDanceSeedreamNodeV3",
        "SparkArkImageGenerate",
    }
)


class EquivalenceError(RuntimeError):
    """Raised when a server call, graph check, or equivalence test fails."""


class Server:
    def __init__(self, base: str, insecure: bool = False) -> None:
        parsed = urllib.parse.urlparse(base.strip())
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.netloc
            or not parsed.hostname
        ):
            raise ValueError(f"Invalid server URL (must be http or https): {base!r}")
        self.base = base.rstrip("/")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.insecure = insecure
        self.ctx: ssl.SSLContext | None = None
        if self.scheme == "https":
            self.ctx = ssl.create_default_context()
            if insecure:
                self.ctx.check_hostname = False
                self.ctx.verify_mode = ssl.CERT_NONE
        self._object_info_cache: dict | None = None

    def _connect(self, timeout: int = 60) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(
                self.host, self.port, timeout=timeout, context=self.ctx
            )
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def call(self, path: str, body: dict | None = None, timeout: int = 60) -> bytes:
        full_path = f"{self.base_path}{path}"
        method = "POST" if body is not None else "GET"
        payload = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn = self._connect(timeout=timeout)
        try:
            conn.request(method, full_path, body=payload, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
        finally:
            conn.close()
        if resp.status >= 400:
            snippet = raw.decode("utf-8", errors="replace").strip()[:400]
            raise EquivalenceError(f"HTTP {resp.status} on {method} {path}: {snippet}")
        return raw

    def object_info(self) -> dict:
        if self._object_info_cache is not None:
            return self._object_info_cache
        try:
            raw = self.call("/object_info")
            data = json.loads(raw.decode("utf-8"))
            if isinstance(data, dict):
                self._object_info_cache = data
                return data
        except (EquivalenceError, json.JSONDecodeError):
            pass
        self._object_info_cache = {}
        return self._object_info_cache

    def check_no_paid_nodes(self, graph: dict) -> None:
        info = self.object_info()
        for node in graph.values():
            cls = node.get("class_type", "")
            if cls in PAID_GENERATOR_CLASSES:
                raise EquivalenceError(
                    f"Refusing to run paid generator node class: {cls}"
                )
            cls_info = info.get(cls)
            if isinstance(cls_info, dict) and cls_info.get("api_node") is True:
                raise EquivalenceError(
                    f"Refusing to run API/paid generator node class: {cls}"
                )

    def try_prompt_expect_error(self, graph: dict, client_id: str) -> bool:
        """Post a CPU-only stand-in graph expected to fail validation or execution."""
        self.check_no_paid_nodes(graph)
        try:
            reply = json.loads(
                self.call("/prompt", {"prompt": graph, "client_id": client_id}).decode(
                    "utf-8"
                )
            )
        except EquivalenceError:
            return True
        if reply.get("node_errors"):
            return True
        prompt_id = reply.get("prompt_id")
        if not prompt_id:
            return True
        for _ in range(30):
            history = json.loads(self.call(f"/history/{prompt_id}").decode("utf-8"))
            if prompt_id in history:
                status = history[prompt_id].get("status") or {}
                if status.get("status_str") == "error":
                    return True
                if status.get("completed") is not None:
                    return False
            time.sleep(0.5)
        return False

    def run(self, graph: dict, client_id: str) -> dict:
        self.check_no_paid_nodes(graph)
        reply = json.loads(
            self.call("/prompt", {"prompt": graph, "client_id": client_id}).decode(
                "utf-8"
            )
        )
        if reply.get("node_errors"):
            raise EquivalenceError(
                f"Validation errors: {json.dumps(reply['node_errors'])[:800]}"
            )
        prompt_id = reply["prompt_id"]
        for _ in range(120):
            history = json.loads(self.call(f"/history/{prompt_id}").decode("utf-8"))
            if prompt_id in history:
                entry = history[prompt_id]
                status = entry.get("status") or {}
                messages = status.get("messages") or []
                cached_nodes = []
                for msg in messages:
                    if not (isinstance(msg, list) and len(msg) >= 2):
                        continue
                    kind, data = msg[0], msg[1]
                    if kind == "execution_error" and isinstance(data, dict):
                        node_type = data.get("node_type", "unknown")
                        exc_msg = data.get("exception_message", "execution error")
                        raise EquivalenceError(
                            f"Execution error in {node_type}: {' '.join(str(exc_msg).split())}"
                        )
                    if kind == "execution_cached" and isinstance(data, dict):
                        # An execution error later in the history takes priority.
                        cached_nodes.extend(data.get("nodes") or [])
                if status.get("status_str") == "error":
                    raise EquivalenceError("Execution failed with status_str=error")
                if cached_nodes:
                    raise EquivalenceError(
                        f"Cached result detected (execution_cached): {cached_nodes}"
                    )
                if status.get("completed") is not None:
                    return entry
            time.sleep(1)
        raise EquivalenceError("Timed out waiting for the run to finish.")

    def view(self, image: dict) -> bytes:
        query = urllib.parse.urlencode(
            {k: image[k] for k in ("filename", "subfolder", "type")}
        )
        return self.call("/view?" + query)


class Graph:
    def __init__(self) -> None:
        self.nodes: dict[str, dict] = {}
        self._ids = itertools.count(1)

    def add(self, class_type: str, **inputs) -> str:
        node_id = str(next(self._ids))
        self.nodes[node_id] = {"class_type": class_type, "inputs": inputs}
        return node_id


def make_image(
    graph: Graph,
    kind: str,
    color: int,
    *,
    width: int = 64,
    height: int = 48,
    batch_size: int = 1,
    alpha: float = 0.25,
) -> list:
    if kind == "grayscale":
        val = round(((color & 0xFF) / 255.0) * 0.5 + 0.25, 4)
        mask = graph.add("SolidMask", value=val, width=width, height=height)
        feathered = graph.add(
            "FeatherMask",
            mask=[mask, 0],
            left=max(1, width // 4),
            top=max(1, height // 4),
            right=max(1, width // 4),
            bottom=max(1, height // 4),
        )
        return [graph.add("MaskToImage", mask=[feathered, 0]), 0]
    base = graph.add(
        "EmptyImage", width=width, height=height, batch_size=batch_size, color=color
    )
    if kind == "rgb":
        return [base, 0]
    mask = graph.add("SolidMask", value=alpha, width=width, height=height)
    return [graph.add("JoinImageWithAlpha", image=[base, 0], alpha=[mask, 0]), 0]


def provider_gate(server: Server) -> tuple[int, int]:
    """SeedreamProviderImage and its RGBA variant against Switch plus alpha nodes."""
    graph = Graph()
    pairs = {}
    fresh = uuid.uuid4().int  # fresh colours on every run avoid cached results (T085)
    color_a = fresh & 0xFFFFFF
    color_b = ((fresh >> 24) & 0xFFFFFF) ^ 0x55AA55
    # The mask has no image input, so changing the image alone leaves it cached.
    alpha = 0.25 + ((fresh >> 64) & 0xFFFFFFFF) / (1 << 33)
    configs = [
        ("rgb", 64, 48, 1, 64, 48, 1),
        ("rgba", 64, 48, 1, 64, 48, 1),
        ("rgb", 64, 48, 4, 80, 32, 4),  # batch of 4 + unequal sizes
    ]
    for kind, w1, h1, b1, w2, h2, b2 in configs:
        first = make_image(
            graph, kind, color_a, width=w1, height=h1, batch_size=b1, alpha=alpha
        )
        second = make_image(
            graph, kind, color_b, width=w2, height=h2, batch_size=b2, alpha=1.0 - alpha
        )
        for choice in (True, False):
            for variant in ("rgb", "rgba"):
                custom_type = (
                    "SeedreamProviderImage"
                    if variant == "rgb"
                    else "SeedreamProviderImageRGBA"
                )
                custom = graph.add(
                    custom_type,
                    use_comfy_balance=choice,
                    comfy_balance=first,
                    byteplus=second,
                )
                switch = graph.add(
                    "ComfySwitchNode", switch=choice, on_true=first, on_false=second
                )
                split = graph.add("SplitImageWithAlpha", image=[switch, 0])
                if variant == "rgb":
                    native = split
                else:
                    native = graph.add(
                        "JoinImageWithAlpha", image=[split, 0], alpha=[split, 1]
                    )
                label = (
                    f"source={kind} batch={b1} {w1}x{h1}/{w2}x{h2} "
                    f"comfy_balance={choice} variant={variant}"
                )
                pairs[label] = (
                    graph.add("PreviewImage", images=[custom, 0]),
                    graph.add("PreviewImage", images=[native, 0]),
                )
    result = server.run(graph.nodes, str(uuid.uuid4()))
    outputs = result["outputs"]
    passed = 0
    total = len(pairs)
    for label, (old, new) in pairs.items():
        same = server.view(outputs[old]["images"][0]) == server.view(
            outputs[new]["images"][0]
        )
        if same:
            passed += 1
        print("MATCH" if same else "DIFF ", label, file=sys.stderr)
    return passed, total


def provider_lazy(server: Server, base: str, insecure: bool) -> tuple[int, int]:
    """Only the selected provider branch may run, for the custom and native gate."""
    try:
        from websocket import create_connection
    except ImportError:
        raise EquivalenceError(
            "Run with: uv run --no-project --with websocket-client ..."
        ) from None
    ws_url = base.replace("https://", "wss://").replace("http://", "ws://")
    passed = 0
    total = 2
    for choice in (True, False):
        client_id = str(uuid.uuid4())
        sslopt = {"cert_reqs": ssl.CERT_NONE} if insecure else None
        fresh = uuid.uuid4().int  # new colours on every run avoid cached results
        graph = Graph()
        left = graph.add(
            "EmptyImage", width=64, height=48, batch_size=1, color=fresh & 0xFFFFFF
        )
        right = graph.add(
            "EmptyImage",
            width=64,
            height=48,
            batch_size=1,
            color=(fresh >> 24) & 0xFFFFFF,
        )
        paid_a = graph.add("ImageInvert", image=[left, 0])
        paid_b = graph.add("ImageInvert", image=[right, 0])
        switch = graph.add(
            "ComfySwitchNode", switch=choice, on_true=[paid_a, 0], on_false=[paid_b, 0]
        )
        graph.add("PreviewImage", images=[switch, 0])
        custom = graph.add(
            "SeedreamProviderImage",
            use_comfy_balance=choice,
            comfy_balance=[paid_a, 0],
            byteplus=[paid_b, 0],
        )
        graph.add("PreviewImage", images=[custom, 0])
        server.check_no_paid_nodes(graph.nodes)
        ws = create_connection(
            f"{ws_url}/ws?clientId={client_id}", sslopt=sslopt, timeout=120
        )
        try:
            reply = json.loads(
                server.call(
                    "/prompt", {"prompt": graph.nodes, "client_id": client_id}
                ).decode("utf-8")
            )
            if reply.get("node_errors"):
                raise EquivalenceError(
                    f"Validation errors: {json.dumps(reply['node_errors'])[:800]}"
                )
            ran, cached, error = [], [], None
            while True:
                frame = ws.recv()
                if not isinstance(frame, str):
                    continue
                message = json.loads(frame)
                data = message.get("data") or {}
                if data.get("prompt_id") != reply["prompt_id"]:
                    continue
                kind = message.get("type")
                if kind == "execution_cached":
                    cached = data.get("nodes") or []
                elif kind == "execution_error":
                    error = f"{data.get('node_type')}: {data.get('exception_message')}"
                    break
                elif kind == "executing":
                    if data["node"] is None:
                        break
                    ran.append(data["node"])
        finally:
            ws.close()
        skipped, used = (paid_b, paid_a) if choice else (paid_a, paid_b)
        from_cache = paid_a in cached or paid_b in cached
        good = error is None and not from_cache and used in ran and skipped not in ran
        if good:
            passed += 1
        print(
            "OK  " if good else "FAIL",
            f"comfy_balance={choice} nodes run: {ran}",
            file=sys.stderr,
        )
        if error:
            raise EquivalenceError(f"Execution error: {' '.join(error.split())}")
        if from_cache:
            raise EquivalenceError(
                "Cached result detected (execution_cached); run the test again"
            )

    # R7: fan-out of 7 consumers on ComfySwitchNode (both polarities), missing
    # selected input, and invalid node behind unselected branch (CPU-only stand-ins,
    # zero paid nodes).
    total += 4
    for polarity in (True, False):
        fan_graph = Graph()
        f_fresh = uuid.uuid4().int
        img_a = make_image(fan_graph, "rgb", f_fresh & 0xFFFFFF)
        img_b = make_image(fan_graph, "rgb", (f_fresh >> 24) & 0xFFFFFF)
        sw = fan_graph.add(
            "ComfySwitchNode", switch=polarity, on_true=img_a, on_false=img_b
        )
        fan_previews = [fan_graph.add("PreviewImage", images=[sw, 0]) for _ in range(7)]
        fan_res = server.run(fan_graph.nodes, str(uuid.uuid4()))
        fan_outs = fan_res.get("outputs") or {}
        fan_bytes = [server.view(fan_outs[pid]["images"][0]) for pid in fan_previews]
        fan_ok = len(set(fan_bytes)) == 1 and len(fan_bytes[0]) > 0
        if fan_ok:
            passed += 1
        print(
            "OK  " if fan_ok else "FAIL",
            f"fan-out=7 switch={polarity}",
            file=sys.stderr,
        )

    miss_graph = Graph()
    miss_sw = miss_graph.add("ComfySwitchNode", switch=True)
    miss_graph.add("PreviewImage", images=[miss_sw, 0])
    miss_ok = server.try_prompt_expect_error(miss_graph.nodes, str(uuid.uuid4()))
    if miss_ok:
        passed += 1
    print(
        "OK  " if miss_ok else "FAIL", "missing selected input fails", file=sys.stderr
    )

    inv_graph = Graph()
    inv_ok_img = make_image(inv_graph, "rgb", (f_fresh >> 8) & 0xFFFFFF)
    inv_bad = inv_graph.add("NonExistentStandinNode", x=1)
    inv_sw = inv_graph.add(
        "ComfySwitchNode", switch=True, on_true=inv_ok_img, on_false=[inv_bad, 0]
    )
    inv_graph.add("PreviewImage", images=[inv_sw, 0])
    inv_ok = server.try_prompt_expect_error(inv_graph.nodes, str(uuid.uuid4()))
    if inv_ok:
        passed += 1
    print(
        "OK  " if inv_ok else "FAIL",
        "invalid node behind unselected branch rejected",
        file=sys.stderr,
    )

    return passed, total


def lazy_switch_kj(server: Server) -> tuple[int, int]:
    """LazySwitchKJ against built-in ComfySwitchNode (both polarities, image and text)."""
    graph = Graph()
    fresh = uuid.uuid4().int
    img_a = make_image(graph, "rgb", fresh & 0xFFFFFF)
    img_b = make_image(graph, "rgb", ((fresh >> 24) & 0xFFFFFF) ^ 0x33CC33)
    text_a = f"kj-true-{uuid.uuid4().hex[:8]}"
    text_b = f"kj-false-{uuid.uuid4().hex[:8]}"

    image_pairs: list[tuple[str, str, str]] = []
    text_pairs: list[tuple[str, str, str]] = []
    for choice in (True, False):
        custom_img = graph.add(
            "LazySwitchKJ", switch=choice, on_false=img_b, on_true=img_a
        )
        native_img = graph.add(
            "ComfySwitchNode", switch=choice, on_false=img_b, on_true=img_a
        )
        image_pairs.append(
            (
                f"image switch={choice}",
                graph.add("PreviewImage", images=[custom_img, 0]),
                graph.add("PreviewImage", images=[native_img, 0]),
            )
        )
        custom_txt = graph.add(
            "LazySwitchKJ", switch=choice, on_false=text_b, on_true=text_a
        )
        native_txt = graph.add(
            "ComfySwitchNode", switch=choice, on_false=text_b, on_true=text_a
        )
        text_pairs.append(
            (
                f"string switch={choice}",
                graph.add("PreviewAny", source=[custom_txt, 0]),
                graph.add("PreviewAny", source=[native_txt, 0]),
            )
        )

    result = server.run(graph.nodes, str(uuid.uuid4()))
    outputs = result.get("outputs") or {}
    passed = 0
    total = len(image_pairs) + len(text_pairs)
    for label, old_prev, new_prev in image_pairs:
        old_img = (outputs.get(old_prev) or {}).get("images", [None])[0]
        new_img = (outputs.get(new_prev) or {}).get("images", [None])[0]
        same = (
            old_img is not None
            and new_img is not None
            and server.view(old_img) == server.view(new_img)
        )
        if same:
            passed += 1
        print("MATCH" if same else "DIFF ", f"LazySwitchKJ {label}", file=sys.stderr)
    for label, old_prev, new_prev in text_pairs:
        old_text = (outputs.get(old_prev) or {}).get("text")
        new_text = (outputs.get(new_prev) or {}).get("text")
        same = old_text is not None and old_text == new_text
        if same:
            passed += 1
        print("MATCH" if same else "DIFF ", f"LazySwitchKJ {label}", file=sys.stderr)
    return passed, total


def get_image_size_and_count(server: Server) -> tuple[int, int]:
    """GetImageSizeAndCount against built-in GetImageSize plus passthrough image."""
    graph = Graph()
    fresh = uuid.uuid4().int
    configs = [
        (64, 48, 1, fresh & 0xFFFFFF),
        (80, 32, 4, ((fresh >> 24) & 0xFFFFFF) ^ 0x4488CC),
    ]
    image_pairs: list[tuple[str, str, str]] = []
    scalar_pairs: list[tuple[str, str, str]] = []
    for w, h, batch, color in configs:
        img = make_image(graph, "rgb", color, width=w, height=h, batch_size=batch)
        custom = graph.add("GetImageSizeAndCount", image=img)
        native = graph.add("GetImageSize", image=img)
        image_pairs.append(
            (
                f"{w}x{h}x{batch} passthrough",
                graph.add("PreviewImage", images=[custom, 0]),
                graph.add("PreviewImage", images=img),
            )
        )
        for idx, (c_slot, n_slot, field) in enumerate(
            ((1, 0, "width"), (2, 1, "height"), (3, 2, "count"))
        ):
            _ = idx
            scalar_pairs.append(
                (
                    f"{w}x{h}x{batch} {field}",
                    graph.add("PreviewAny", source=[custom, c_slot]),
                    graph.add("PreviewAny", source=[native, n_slot]),
                )
            )

    result = server.run(graph.nodes, str(uuid.uuid4()))
    outputs = result.get("outputs") or {}
    passed = 0
    total = len(image_pairs) + len(scalar_pairs)
    for label, old_prev, new_prev in image_pairs:
        old_img = (outputs.get(old_prev) or {}).get("images", [None])[0]
        new_img = (outputs.get(new_prev) or {}).get("images", [None])[0]
        same = (
            old_img is not None
            and new_img is not None
            and server.view(old_img) == server.view(new_img)
        )
        if same:
            passed += 1
        print(
            "MATCH" if same else "DIFF ",
            f"GetImageSizeAndCount {label}",
            file=sys.stderr,
        )
    for label, old_prev, new_prev in scalar_pairs:
        old_text = (outputs.get(old_prev) or {}).get("text")
        new_text = (outputs.get(new_prev) or {}).get("text")
        same = old_text is not None and old_text == new_text
        if same:
            passed += 1
        print(
            "MATCH" if same else "DIFF ",
            f"GetImageSizeAndCount {label}",
            file=sys.stderr,
        )
    return passed, total


def something_to_string(server: Server) -> tuple[int, int]:
    """SomethingToString (no prefix/suffix) against built-in PreviewAny."""
    graph = Graph()
    fresh = uuid.uuid4().int
    cases: list[tuple[str, object]] = [
        ("str", f"hello-{uuid.uuid4().hex[:8]}"),
        ("int", (fresh % 1000) + 1),
        ("float", round(((fresh >> 8) % 1000) / 100.0 + 0.25, 2)),
        ("bool", bool(fresh & 1)),
    ]
    pairs: list[tuple[str, str, str]] = []
    for label, val in cases:
        custom = graph.add("SomethingToString", input=val, prefix="", suffix="")
        old_prev = graph.add("PreviewAny", source=[custom, 0])
        new_prev = graph.add("PreviewAny", source=val)
        pairs.append((label, old_prev, new_prev))

    result = server.run(graph.nodes, str(uuid.uuid4()))
    outputs = result.get("outputs") or {}
    passed = 0
    total = len(pairs)
    for label, old_prev, new_prev in pairs:
        old_text = (outputs.get(old_prev) or {}).get("text")
        new_text = (outputs.get(new_prev) or {}).get("text")
        same = old_text is not None and old_text == new_text
        if same:
            passed += 1
        print(
            "MATCH" if same else "DIFF ", f"SomethingToString {label}", file=sys.stderr
        )
    return passed, total


def simple_remove_think_node(server: Server) -> tuple[int, int]:
    """SimpleRemoveThinkNode against RegexReplace + StringReplace (no TextGenerate)."""
    graph = Graph()
    tag = uuid.uuid4().hex[:8]
    sample_think = f"<think>step 1 {tag}\nstep 2</think>\nFinal answer {tag}"
    sample_plain = f"Plain answer {tag}"

    pairs: list[tuple[str, str, str]] = []
    for label, text in (("with_think", sample_think), ("plain", sample_plain)):
        custom = graph.add("SimpleRemoveThinkNode", text=text)
        regex = graph.add(
            "RegexReplace",
            string=text,
            regex_pattern=r"<think>.*?</think>\s*",
            replace="",
            case_insensitive=True,
            multiline=False,
            dotall=True,
            count=0,
        )
        cleaned = graph.add(
            "StringReplace",
            string=[regex, 0],
            find="\r\n",
            replace="\n",
        )
        pairs.append(
            (
                label,
                graph.add("PreviewAny", source=[custom, 0]),
                graph.add("PreviewAny", source=[cleaned, 0]),
            )
        )

    # Capture reference test in RegexReplace + StringReplace (T054, without TextGenerate).
    cap_input = f"<think>internal {tag}</think>  Keep: {tag}"
    cap_regex = graph.add(
        "RegexReplace",
        string=cap_input,
        regex_pattern=r"<think>.*?</think>\s*(Keep:\s*\S+)",
        replace=r"\1",
        case_insensitive=True,
        multiline=False,
        dotall=True,
        count=1,
    )
    cap_cleaned = graph.add(
        "StringReplace",
        string=[cap_regex, 0],
        find="Keep:",
        replace="Result:",
    )
    cap_expected = graph.add("PreviewAny", source=f"Result: {tag}")
    pairs.append(
        (
            "capture_reference",
            graph.add("PreviewAny", source=[cap_cleaned, 0]),
            cap_expected,
        )
    )

    for node in graph.nodes.values():
        if node.get("class_type") == "TextGenerate":
            raise EquivalenceError("Deprecated TextGenerate must not be used")

    result = server.run(graph.nodes, str(uuid.uuid4()))
    outputs = result.get("outputs") or {}
    passed = 0
    total = len(pairs)
    for label, old_prev, new_prev in pairs:
        old_text = (outputs.get(old_prev) or {}).get("text")
        new_text = (outputs.get(new_prev) or {}).get("text")
        same = old_text is not None and old_text == new_text
        if same:
            passed += 1
        print(
            "MATCH" if same else "DIFF ",
            f"SimpleRemoveThinkNode {label}",
            file=sys.stderr,
        )
    return passed, total


def _fresh_value_for_type(graph: Graph, slot_type: str, seed_int: int) -> object:
    upper = slot_type.upper()
    if upper == "IMAGE":
        return make_image(graph, "rgb", seed_int & 0xFFFFFF)
    if upper == "MASK":
        mask = graph.add("SolidMask", value=0.5, width=64, height=48)
        return [mask, 0]
    if upper in ("STRING", "TEXT"):
        return f"equiv-{uuid.uuid4().hex[:12]}"
    if upper == "INT":
        return (seed_int % 100) + 1
    if upper == "FLOAT":
        return round(((seed_int % 1000) / 1000.0) + 0.1, 4)
    if upper == "BOOLEAN":
        return bool(seed_int & 1)
    return f"equiv-{uuid.uuid4().hex[:8]}"


def _infer_input_types(entry: dict, record: dict) -> dict[str, str]:
    types: dict[str, str] = {}
    class_name = entry["class_name"]
    tmpl = (record.get("editor_templates") or {}).get(class_name) or {}
    node_tmpl = tmpl.get("node") or {}
    for inp in node_tmpl.get("inputs") or []:
        if isinstance(inp, dict) and inp.get("name"):
            types[inp["name"]] = str(inp.get("type") or "STRING")
    return types


def _infer_output_types(entry: dict, record: dict) -> dict[str, str]:
    types: dict[str, str] = {}
    class_name = entry["class_name"]
    tmpl = (record.get("editor_templates") or {}).get(class_name) or {}
    node_tmpl = tmpl.get("node") or {}
    for idx, out in enumerate(node_tmpl.get("outputs") or []):
        if isinstance(out, dict):
            types[str(idx)] = str(out.get("type") or "IMAGE")
    return types


def run_downscale_cases(server: Server, entry: dict, record: dict) -> tuple[int, int]:
    """Run below-limit, rounding, grayscale, and area/lanczos cases for T037."""
    class_name = entry["class_name"]
    if class_name == "SparkAnyPaintWorkingImage":
        cases = [
            (64, 48, 256, "rgb", "below_limit_noop"),
            (321, 199, 256, "rgb", "odd_aspect_rounding"),
            (321, 199, 256, "grayscale", "grayscale_area"),
            (320, 199, 256, "rgba", "rgba_area"),
        ]
    else:
        cases = [
            (64, 48, None, "rgb", "below_limit_noop"),
            (1601, 999, None, "rgb", "odd_aspect_rounding"),
            (1601, 999, None, "grayscale", "grayscale_lanczos"),
            (1600, 999, None, "rgba", "rgba_lanczos"),
        ]
    passed = 0
    total = len(cases)
    for w, h, max_edge, img_kind, case_label in cases:
        layout = entry["layout"]
        graph = Graph()
        fresh = uuid.uuid4().int
        img = make_image(graph, img_kind, fresh & 0xFFFFFF, width=w, height=h)

        node_map: dict[str, str] = {}
        for ln in layout.get("nodes") or []:
            node_map[ln["key"]] = graph.add(
                ln["class_type"], **dict(ln.get("values") or {})
            )
        for link in layout.get("links") or []:
            f_key, f_slot = link["from"].split(".", 1)
            t_key, t_inp = link["to"].split(".", 1)
            graph.nodes[node_map[t_key]]["inputs"][t_inp] = [
                node_map[f_key],
                int(f_slot),
            ]
        for inp_name, target in (layout.get("inputs") or {}).items():
            if inp_name == "image":
                targets = [target] if isinstance(target, str) else list(target)
                for tgt in targets:
                    t_key, t_inp = tgt.split(".", 1)
                    graph.nodes[node_map[t_key]]["inputs"][t_inp] = img
        custom_inputs: dict[str, object] = {"image": img}
        if max_edge is not None:
            for tgt in (layout.get("widgets") or {}).values():
                t_key, t_inp = tgt.split(".", 1)
                graph.nodes[node_map[t_key]]["inputs"][t_inp] = max_edge
            custom_inputs["max_edge"] = max_edge
        custom_id = graph.add(class_name, **custom_inputs)
        nat_key, nat_slot = layout["outputs"]["0"].split(".", 1)
        old_prev = graph.add("PreviewImage", images=[custom_id, 0])
        new_prev = graph.add("PreviewImage", images=[node_map[nat_key], int(nat_slot)])
        result = server.run(graph.nodes, str(uuid.uuid4()))
        outputs = result.get("outputs") or {}
        same = server.view(outputs[old_prev]["images"][0]) == server.view(
            outputs[new_prev]["images"][0]
        )
        if same:
            passed += 1
        print(
            "MATCH" if same else "DIFF ",
            f"{class_name} {case_label} {w}x{h} max_edge={max_edge}",
            file=sys.stderr,
        )
    return passed, total


def run_layout_test(server: Server, entry: dict, record: dict) -> tuple[int, int]:
    """Build and run an API-format equivalence test from a Replacement layout."""
    layout = entry.get("layout")
    if not isinstance(layout, dict):
        raise EquivalenceError(f"Entry {entry['class_name']!r} has no layout")

    class_name = entry["class_name"]
    if class_name in ("SparkAnyPaintWorkingImage", "SparkDownscaleLongestSide1536"):
        return run_downscale_cases(server, entry, record)
    graph = Graph()
    input_types = _infer_input_types(entry, record)
    output_types = _infer_output_types(entry, record)

    # 1. Build layout nodes with their static literal values.
    node_map: dict[str, str] = {}
    for ln in layout.get("nodes") or []:
        node_map[ln["key"]] = graph.add(
            ln["class_type"], **dict(ln.get("values") or {})
        )

    # 2. Wire internal layout links.
    for link in layout.get("links") or []:
        from_key, from_slot = link["from"].split(".", 1)
        to_key, to_input = link["to"].split(".", 1)
        graph.nodes[node_map[to_key]]["inputs"][to_input] = [
            node_map[from_key],
            int(from_slot),
        ]

    # 3. Generate fresh inputs/widgets and wire both layout and custom node.
    custom_inputs: dict[str, object] = {}
    fresh_base = uuid.uuid4().int

    for idx, (inp_name, target) in enumerate((layout.get("inputs") or {}).items()):
        slot_type = input_types.get(inp_name, "IMAGE")
        val = _fresh_value_for_type(
            graph, slot_type, (fresh_base >> (idx * 8)) ^ (idx + 1)
        )
        custom_inputs[inp_name] = val
        targets = [target] if isinstance(target, str) else list(target)
        for tgt in targets:
            t_key, t_inp = tgt.split(".", 1)
            graph.nodes[node_map[t_key]]["inputs"][t_inp] = val

    for idx, (w_name, tgt) in enumerate((layout.get("widgets") or {}).items()):
        slot_type = input_types.get(w_name, "STRING")
        val = _fresh_value_for_type(
            graph, slot_type, (fresh_base >> ((idx + 4) * 8)) ^ (idx + 17)
        )
        custom_inputs[w_name] = val
        t_key, t_inp = tgt.split(".", 1)
        graph.nodes[node_map[t_key]]["inputs"][t_inp] = val

    # unused_inputs go to the custom node only.
    for idx, unused_name in enumerate(layout.get("unused_inputs") or []):
        slot_type = input_types.get(unused_name, "IMAGE")
        custom_inputs[unused_name] = _fresh_value_for_type(
            graph, slot_type, (fresh_base >> ((idx + 8) * 8)) ^ (idx + 31)
        )

    # dropped_widgets with required non-null values go to the custom node only.
    for w_name, req_val in (layout.get("dropped_widgets") or {}).items():
        if req_val is not None:
            custom_inputs[w_name] = req_val

    custom_id = graph.add(class_name, **custom_inputs)

    # 4. Wire comparison nodes for every output (or direct UI text for output nodes).
    comparisons: list[tuple[str, str, str, str]] = []
    layout_outputs = layout.get("outputs") or {}
    if not layout_outputs:
        # Output node (e.g. SparkCaptionCanvasPreview / SparkCaptionEffectivePrompt -> PreviewAny)
        first_key = next(iter(node_map))
        comparisons.append(("ui", "ui_text", custom_id, node_map[first_key]))
    for out_idx_str, nat_ref in layout_outputs.items():
        nat_key, nat_slot = nat_ref.split(".", 1)
        out_type = output_types.get(out_idx_str, "IMAGE").upper()
        if out_type in ("STRING", "TEXT", "BOOLEAN", "INT", "FLOAT"):
            old_prev = graph.add("PreviewAny", source=[custom_id, int(out_idx_str)])
            new_prev = graph.add(
                "PreviewAny", source=[node_map[nat_key], int(nat_slot)]
            )
            comparisons.append((out_idx_str, "text", old_prev, new_prev))
        else:
            old_prev = graph.add("PreviewImage", images=[custom_id, int(out_idx_str)])
            new_prev = graph.add(
                "PreviewImage", images=[node_map[nat_key], int(nat_slot)]
            )
            comparisons.append((out_idx_str, "image", old_prev, new_prev))

    result = server.run(graph.nodes, str(uuid.uuid4()))
    outputs = result.get("outputs") or {}
    passed = 0
    total = len(comparisons)
    for out_idx_str, kind, old_prev, new_prev in comparisons:
        if kind == "ui_text":
            old_text = (outputs.get(old_prev) or {}).get("text")
            new_text = (outputs.get(new_prev) or {}).get("text")
            same = old_text is not None and old_text == new_text
        elif kind == "text":
            old_text = (outputs.get(old_prev) or {}).get("text")
            if old_text is None:
                old_text = (outputs.get(custom_id) or {}).get("text")
            new_text = (outputs.get(new_prev) or {}).get("text")
            same = old_text is not None and old_text == new_text
        else:
            old_img = (outputs.get(old_prev) or {}).get("images", [None])[0]
            new_img = (outputs.get(new_prev) or {}).get("images", [None])[0]
            same = (
                old_img is not None
                and new_img is not None
                and server.view(old_img) == server.view(new_img)
            )
        if same:
            passed += 1
        print(
            "MATCH" if same else "DIFF ",
            f"{class_name} output={out_idx_str} ({kind})",
            file=sys.stderr,
        )
    return passed, total


def load_record_if_present(path: Path, required: bool = False) -> dict | None:
    if not path.exists():
        if required:
            raise EquivalenceError(f"Record file not found: {path}")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EquivalenceError(f"Invalid record JSON at {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise EquivalenceError(f"Record at {path} must be a JSON object")
    return data


def list_test_names(record: dict | None) -> list[str]:
    names = list(BUILTIN_TESTS)
    if record:
        for entry in record.get("entries") or []:
            if (
                isinstance(entry, dict)
                and entry.get("replacement_type") == "builtin_layout"
                and isinstance(entry.get("layout"), dict)
            ):
                cls = entry.get("class_name")
                if cls and cls not in names:
                    names.append(cls)
    return names


def _behaviours_complete(entry: dict) -> bool:
    beh = entry.get("behaviours")
    if not isinstance(beh, dict):
        return False
    for key in ("bypass", "mute", "missing_input", "browser_script"):
        note = beh.get(key)
        if not isinstance(note, dict):
            return False
        kept = note.get("kept")
        if kept not in ("yes", "no", "not_applicable"):
            return False
        if kept == "no" and not str(note.get("note") or "").strip():
            return False
    return True


def _templates_exist(entry: dict, record: dict) -> bool:
    templates = record.get("editor_templates")
    if not isinstance(templates, dict):
        return False
    if entry.get("class_name") not in templates:
        return False
    layout = entry.get("layout")
    if not isinstance(layout, dict):
        return False
    for ln in layout.get("nodes") or []:
        if ln.get("class_type") not in templates:
            return False
    return True


def update_record_with_result(
    record: dict, entry_class: str, test_result: dict
) -> None:
    entries = record.get("entries") or []
    target_entry = None
    for entry in entries:
        if isinstance(entry, dict) and entry.get("class_name") == entry_class:
            target_entry = entry
            break
    if target_entry is None:
        return

    tests = target_entry.setdefault("tests", [])
    replaced = False
    for idx, existing in enumerate(tests):
        if (
            isinstance(existing, dict)
            and existing.get("name") == test_result["name"]
            and existing.get("target") == test_result["target"]
        ):
            tests[idx] = test_result
            replaced = True
            break
    if not replaced:
        tests.append(test_result)

    today = test_result["date"]
    target_entry["updated"] = today

    any_failed = any(t.get("cases_passed", 0) < t.get("cases_total", 1) for t in tests)
    all_passed = bool(tests) and all(
        t.get("cases_total", 0) >= 1 and t.get("cases_passed") == t.get("cases_total")
        for t in tests
    )
    if any_failed:
        target_entry["status"] = "failed"
        if not str(target_entry.get("reason") or "").strip():
            target_entry["reason"] = "equivalence test failed"
    elif (
        all_passed
        and _behaviours_complete(target_entry)
        and (
            target_entry.get("replacement_type") != "builtin_layout"
            or _templates_exist(target_entry, record)
        )
    ):
        target_entry["status"] = "verified"
    else:
        target_entry["status"] = "candidate"


def save_record_atomic(record: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".native-record-", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2)
            handle.write("\n")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _make_test_result(
    name: str,
    passed: int,
    total: int,
    insecure: bool,
    record: dict | None,
) -> dict:
    ref = (record or {}).get("reference_versions") or {}
    return {
        "name": name,
        "target": "owner_run" if insecure else "test_installation",
        "cases_total": max(1, total),
        "cases_passed": passed,
        "comfyui": str(ref.get("comfyui") or "unknown"),
        "frontend": str(ref.get("frontend") or "unknown"),
        "date": datetime.date.today().isoformat(),
    }


def _entry_classes_for_test(test_name: str, record: dict | None) -> list[str]:
    if test_name in ("provider-gate", "provider-lazy"):
        return ["SeedreamProviderImage", "SeedreamProviderImageRGBA"]
    if test_name in CORE_ONLY_TEST_CLASSES:
        return [CORE_ONLY_TEST_CLASSES[test_name]]
    if record:
        for entry in record.get("entries") or []:
            if isinstance(entry, dict) and entry.get("class_name") == test_name:
                return [test_name]
    return [test_name]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("test", nargs="?", help="Test name to run (see --list)")
    parser.add_argument(
        "--list", action="store_true", help="Print available test names and exit"
    )
    parser.add_argument("--all", action="store_true", help="Run all available tests")
    parser.add_argument(
        "--url",
        help="ComfyUI server URL (required when running tests, no default)",
    )
    parser.add_argument(
        "--record",
        type=Path,
        default=DEFAULT_RECORD_PATH,
        help="Path to native-migration-record.json",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Print one TestResult JSON object per test to stdout",
    )
    parser.add_argument(
        "--write-record",
        action="store_true",
        help="Update the record file atomically with TestResult outcomes",
    )
    parser.add_argument(
        "--insecure",
        action="store_true",
        help=(
            "Disable TLS certificate verification (strictly for owner-approved "
            "runs only; never for normal or test-installation runs)"
        ),
    )
    args = parser.parse_args(argv)

    record = load_record_if_present(args.record, required=args.write_record)
    available = list_test_names(record)

    if args.list:
        for name in available:
            print(name)
        return 0

    if not args.all and not args.test:
        parser.error("Provide a TEST name, --all, or --list.")
    if args.all and args.test:
        parser.error("Pass either TEST or --all, not both.")
    if not args.url or not args.url.strip():
        parser.error("Pass a non-empty --url.")

    selected = available if args.all else [args.test]
    for name in selected:
        if name not in available:
            print(f"Unknown test: {name}", file=sys.stderr)
            return 2

    try:
        server = Server(args.url, insecure=args.insecure)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    all_passed = True
    results: list[tuple[str, dict]] = []

    for name in selected:
        try:
            if name == "provider-gate":
                passed, total = provider_gate(server)
            elif name == "provider-lazy":
                passed, total = provider_lazy(
                    server, args.url.rstrip("/"), args.insecure
                )
            elif name == "lazy-switch-kj":
                passed, total = lazy_switch_kj(server)
            elif name == "get-image-size-and-count":
                passed, total = get_image_size_and_count(server)
            elif name == "something-to-string":
                passed, total = something_to_string(server)
            elif name == "simple-remove-think":
                passed, total = simple_remove_think_node(server)
            else:
                if record is None:
                    raise EquivalenceError(f"Record file required for test {name!r}")
                entry = next(
                    (
                        e
                        for e in (record.get("entries") or [])
                        if isinstance(e, dict) and e.get("class_name") == name
                    ),
                    None,
                )
                if entry is None:
                    raise EquivalenceError(f"Entry not found in record: {name}")
                passed, total = run_layout_test(server, entry, record)
        except EquivalenceError as exc:
            print(f"ERROR {name}: {exc}", file=sys.stderr)
            tr = _make_test_result(name, 0, 1, args.insecure, record)
            all_passed = False
            results.extend((cls, tr) for cls in _entry_classes_for_test(name, record))
            if args.json_output:
                print(json.dumps(tr))
            continue

        tr = _make_test_result(name, passed, total, args.insecure, record)
        if passed < total:
            all_passed = False
        results.extend((cls, tr) for cls in _entry_classes_for_test(name, record))
        if args.json_output:
            print(json.dumps(tr))
        else:
            print(f"{name}: {'PASS' if passed == total else 'FAIL'} ({passed}/{total})")

    if args.write_record and record is not None:
        for entry_class, tr in results:
            update_record_with_result(record, entry_class, tr)
        save_record_atomic(record, args.record)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
