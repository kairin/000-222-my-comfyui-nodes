"""Compare a custom node with its built-in replacement on a test ComfyUI.

Run this only against a separate test installation of ComfyUI, for example
`--url http://127.0.0.1:8199`. Do not run it against a live server unless the
owner approves.

The graphs are API-format, on small CPU-only images. The tests cover image
selection and alpha handling, and check that only the selected branch
executes. They use the raw ComfyUI routes (`/prompt`, `/history`, `/view`),
which have no compatibility guarantee.

It cannot see browser scripts, bypassed nodes, muted nodes, or the behaviour of
real paid provider nodes. A pass is not evidence about any of those.

Usage (--url is required):

    uv run --no-project python scripts/native_equivalence.py provider-gate --url http://127.0.0.1:8199
    uv run --no-project --with websocket-client \
        python scripts/native_equivalence.py provider-lazy --url http://127.0.0.1:8199

Add --insecure for a server with a self-signed certificate.
"""

import argparse
import itertools
import json
import ssl
import sys
import time
import urllib.parse
import urllib.request
import uuid


class Server:
    def __init__(self, base: str, insecure: bool) -> None:
        self.base = base.rstrip("/")
        self.ctx = ssl._create_unverified_context() if insecure else None

    def call(self, path: str, body: dict | None = None) -> bytes:
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(
            self.base + path, data=data, headers={"Content-Type": "application/json"}
        )
        return urllib.request.urlopen(request, context=self.ctx, timeout=60).read()

    def run(self, graph: dict, client_id: str) -> dict:
        reply = json.loads(
            self.call("/prompt", {"prompt": graph, "client_id": client_id})
        )
        if reply.get("node_errors"):
            raise SystemExit(
                f"Validation errors: {json.dumps(reply['node_errors'])[:800]}"
            )
        prompt_id = reply["prompt_id"]
        for _ in range(120):
            history = json.loads(self.call(f"/history/{prompt_id}"))
            if (
                prompt_id in history
                and history[prompt_id]["status"].get("completed") is not None
            ):
                return history[prompt_id]
            time.sleep(1)
        raise SystemExit("Timed out waiting for the run to finish.")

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


def make_image(graph: Graph, kind: str, color: int) -> list:
    base = graph.add("EmptyImage", width=64, height=48, batch_size=1, color=color)
    if kind == "rgb":
        return [base, 0]
    mask = graph.add("SolidMask", value=0.25, width=64, height=48)
    return [graph.add("JoinImageWithAlpha", image=[base, 0], alpha=[mask, 0]), 0]


def provider_gate(server: Server) -> bool:
    """SeedreamProviderImage and its RGBA variant against Switch plus alpha nodes."""
    graph = Graph()
    pairs = {}
    for kind in ("rgb", "rgba"):
        first = make_image(graph, kind, 0xFF0000)
        second = make_image(graph, kind, 0x0000FF)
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
                label = f"source={kind} comfy_balance={choice} variant={variant}"
                pairs[label] = (
                    graph.add("PreviewImage", images=[custom, 0]),
                    graph.add("PreviewImage", images=[native, 0]),
                )
    result = server.run(graph.nodes, str(uuid.uuid4()))
    outputs = result["outputs"]
    ok = True
    for label, (old, new) in pairs.items():
        same = server.view(outputs[old]["images"][0]) == server.view(
            outputs[new]["images"][0]
        )
        ok &= same
        print("MATCH" if same else "DIFF ", label)
    return ok


def provider_lazy(server: Server, base: str, insecure: bool) -> bool:
    """Only the selected provider branch may run, for the custom and native gate."""
    try:
        from websocket import create_connection
    except ImportError:
        raise SystemExit(
            "Run with: uv run --no-project --with websocket-client ..."
        ) from None
    ws_url = base.replace("https://", "wss://").replace("http://", "ws://")
    ok = True
    for choice in (True, False):
        client_id = str(uuid.uuid4())
        sslopt = {"cert_reqs": ssl.CERT_NONE} if insecure else None
        ws = create_connection(
            f"{ws_url}/ws?clientId={client_id}", sslopt=sslopt, timeout=120
        )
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
        reply = json.loads(
            server.call("/prompt", {"prompt": graph.nodes, "client_id": client_id})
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
        ws.close()
        skipped, used = (paid_b, paid_a) if choice else (paid_a, paid_b)
        from_cache = paid_a in cached or paid_b in cached
        good = error is None and not from_cache and used in ran and skipped not in ran
        ok &= good
        print("OK  " if good else "FAIL", f"comfy_balance={choice} nodes run: {ran}")
        if error:
            print("     the run failed:", " ".join(error.split()))
        if from_cache:
            print("     a stand-in result came from the cache; run the test again")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("test", choices=("provider-gate", "provider-lazy"))
    parser.add_argument("--url", required=True)
    parser.add_argument("--insecure", action="store_true")
    args = parser.parse_args()
    if not args.url:
        parser.error("Pass a non-empty --url.")
    server = Server(args.url, args.insecure)
    if args.test == "provider-gate":
        passed = provider_gate(server)
    else:
        passed = provider_lazy(server, args.url.rstrip("/"), args.insecure)
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
