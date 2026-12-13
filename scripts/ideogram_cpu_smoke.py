"""Exercise a patched local llama-server with a small synthetic Qwen3-VL GGUF.

Run as a standalone script in a ComfyUI CPU environment with gguf-py on PYTHONPATH.
Attention is zero and one FFN channel carries a known residual through 36 blocks.
The NumPy recurrence tests tap indices and pre-norm output independently.
"""

import argparse
import concurrent.futures
import http.client
import importlib.util
import json
import os
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import gguf
import numpy as np


def make_fixture():
    w = gguf.GGUFWriter("fixture.gguf", "qwen3vl")
    w.add_name("ideogram-test")
    w.add_context_length(512)
    w.add_embedding_length(4096)
    w.add_block_count(36)
    w.add_head_count(1)
    w.add_head_count_kv(1)
    w.add_key_length(64)
    w.add_value_length(64)
    w.add_rope_dimension_count(64)
    w.add_rope_dimension_sections([8, 12, 12, 0])
    w.add_num_deepstack_layers(3)
    w.add_feed_forward_length(32)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_tokenizer_model("llama")
    vocab = (
        ["<unk>", "<s>", "</s>"]
        + [f"<0x{i:02X}>" for i in range(256)]
        + ["▁", "a", "b", "c"]
    )
    w.add_token_list(vocab)
    w.add_token_scores([0.0] * len(vocab))
    w.add_token_types([2, 3, 3] + [6] * 256 + [1] * 4)
    emb = np.random.default_rng(42).uniform(0.1, 1, (len(vocab), 4096)).astype("f")
    w.add_tensor("token_embd.weight", emb)
    w.add_tensor("output_norm.weight", np.full(4096, 2, dtype="f"))
    x = emb[[260, 261, 262]].copy()
    refs = []
    for i in range(36):

        def add(n, t, i=i):
            w.add_tensor(f"blk.{i}.{n}.weight", t)

        for n in ["attn_norm", "ffn_norm"]:
            add(n, np.ones(4096, dtype="f"))
        for n in ["attn_q_norm", "attn_k_norm"]:
            add(n, np.ones(64, dtype="f"))
        for n in ["attn_q", "attn_k", "attn_v"]:
            add(n, np.zeros((64, 4096), dtype="f"))
        add("attn_output", np.zeros((4096, 64), dtype="f"))
        gate = np.zeros((32, 4096), dtype="f")
        gate[0, 0] = 1
        down = np.zeros((4096, 32), dtype="f")
        down[:, 0] = np.linspace(0, 0.02, 4096)
        add("ffn_gate", gate)
        add("ffn_up", gate.copy())
        add("ffn_down", down)
        y = x[:, :1] / np.sqrt((x * x).mean(axis=1, keepdims=True) + 1e-6)
        x = x + (y * y / (1 + np.exp(-y))) * down[:, 0]
        if i % 3 == 0 or i == 35:
            refs.append(x.copy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    np.save("reference.npy", np.stack(refs)[None])


def check(server, wire, router):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = [
        server,
        "-m",
        "fixture.gguf",
        "-a",
        "fixture",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        "512",
        "-np",
        "1",
        "-t",
        "4",
        "--no-warmup",
    ]
    if router:
        args = [
            server,
            "--models-dir",
            "models",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            "512",
            "-np",
            "1",
            "-t",
            "4",
            "--no-warmup",
        ]
    data = {
        "model": "fixture",
        "tokens": [260, 261, 262],
        "layers": list(range(1, 35, 3)) + [36],
    }

    def post(body, path="/ideogram/encode"):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=45)
        try:
            c.request(
                "POST", path, json.dumps(body), {"Content-Type": "application/json"}
            )
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def chat():
        code, res = post(
            {
                "model": "fixture",
                "prompt": [260, 261],
                "n_predict": 1,
                "temperature": 0,
                "seed": 42,
            },
            "/completion",
        )
        assert code == 200, (code, res[:130])
        return json.loads(res)["content"]

    def encode():
        code, b = post(data)
        assert code == 200, (code, b[:140])
        got = np.frombuffer(b, dtype="<f4").reshape(1, 13, 3, 4096)
        ref = np.load("reference.npy")
        print("max absolute errors", np.max(abs(ref - got), axis=(0, 2, 3)))
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
        return b

    with open("run.log", "w") as f:
        p = subprocess.Popen(args, stdout=f, stderr=f)
        try:
            for _ in range(100):
                if p.poll() != None:
                    raise RuntimeError("startup failed")
                try:
                    c = http.client.HTTPConnection("127.0.0.1", port)
                    c.request("GET", "/health")
                    if c.getresponse().status == 200:
                        break
                except OSError:
                    pass
                time.sleep(0.1)
            else:
                raise RuntimeError("Server did not become ready")
            if p.poll() is not None:
                raise RuntimeError("Server exited")
            if router:
                print("load", post({"model": "fixture"}, "/models/load")[0])
            first = chat()
            for part in [
                {"layers": [37]},
                {"tokens": [-1]},
                {"tokens": [999999]},
                {"tokens": [False]},
                {"tokens": []},
                {"tokens": [1] * 513},
                {"model": "missing"},
            ]:
                s, b = post(dict(data, **part))
                print("denied", list(part), s)
                assert 400 <= s < 500, (s, b[:100])
            b = encode()
            # Exercise the package's HTTP client against the real binary, including router chunking.
            wire.SERVER_PORT = port
            output = wire.fetch("fixture", data["tokens"]).numpy()
            ref = np.load("reference.npy").transpose(0, 2, 3, 1).reshape(1, 3, -1)
            np.testing.assert_allclose(output, ref, rtol=1e-5, atol=1e-5)
            with concurrent.futures.ThreadPoolExecutor(3) as pool:
                a, b2, c = pool.submit(encode), pool.submit(encode), pool.submit(chat)
                assert a.result() == b2.result() == b
                assert c.result() == first == chat()
            print("PASS")
        finally:
            p.terminate()
            p.wait(15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    server = str(parser.parse_args().server.resolve(strict=True))
    path = (
        Path(__file__).resolve().parents[1]
        / "node_library/language/llama_cpp_chat/ideogram_wire.py"
    )
    spec = importlib.util.spec_from_file_location("wire", path)
    wire = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wire)
    original = Path.cwd()
    with tempfile.TemporaryDirectory() as scratch:
        try:
            os.chdir(scratch)
            make_fixture()
            Path("models").mkdir()
            Path("models/fixture.gguf").symlink_to("../fixture.gguf")
            for router in [False, True]:
                check(server, wire, router)
        finally:
            os.chdir(original)


if __name__ == "__main__":
    main()
