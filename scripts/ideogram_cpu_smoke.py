"""Exercise a patched local llama-server with a synthetic non-zero-attention Qwen3-VL GGUF.

Run as a standalone script in a ComfyUI CPU environment with gguf-py on PYTHONPATH.
Non-zero GQA attention (with q/k norm and NeoX RoPE) and SwiGLU FFN run across 36 blocks.
The NumPy recurrence tests tap indices, attention/RoPE math, and pre-norm output independently.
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

HEAD_COUNT = 2
HEAD_COUNT_KV = 1
HEAD_DIM = 64
EMBED_DIM = 4096
FFN_DIM = 32
NUM_BLOCKS = 36
RMS_EPS = 1e-6
ROPE_THETA = 5000000.0
TOKENS = [260, 261, 262, 263]


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = RMS_EPS) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * weight


def _apply_neox_rope(x: np.ndarray, positions: np.ndarray) -> np.ndarray:
    # x: (T, n_heads, head_dim)
    half = HEAD_DIM // 2
    inv_freq = 1.0 / (
        ROPE_THETA ** (np.arange(0, HEAD_DIM, 2, dtype=np.float64) / HEAD_DIM)
    )
    angles = positions[:, None].astype(np.float64) * inv_freq[None, :]
    cos = np.cos(angles)[:, None, :].astype(np.float32)
    sin = np.sin(angles)[:, None, :].astype(np.float32)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def make_fixture() -> None:
    rng = np.random.default_rng(42)
    w = gguf.GGUFWriter("fixture.gguf", "qwen3vl")
    w.add_name("ideogram-test")
    w.add_context_length(512)
    w.add_embedding_length(EMBED_DIM)
    w.add_block_count(NUM_BLOCKS)
    w.add_head_count(HEAD_COUNT)
    w.add_head_count_kv(HEAD_COUNT_KV)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_rope_dimension_count(HEAD_DIM)
    w.add_rope_freq_base(ROPE_THETA)
    w.add_rope_dimension_sections([24, 20, 20, 0])
    w.add_num_deepstack_layers(3)
    w.add_feed_forward_length(FFN_DIM)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_tokenizer_model("llama")
    vocab = (
        ["<unk>", "<s>", "</s>"]
        + [f"<0x{i:02X}>" for i in range(256)]
        + ["▁", "a", "b", "c", "d"]
    )
    w.add_token_list(vocab)
    w.add_token_scores([0.0] * len(vocab))
    w.add_token_types([2, 3, 3] + [6] * 256 + [1] * 5)
    emb = rng.uniform(0.1, 1.0, (len(vocab), EMBED_DIM)).astype("f")
    w.add_tensor("token_embd.weight", emb)
    w.add_tensor("output_norm.weight", np.full(EMBED_DIM, 2.0, dtype="f"))

    x = emb[TOKENS].copy()
    n_tokens = len(TOKENS)
    positions = np.arange(n_tokens, dtype=np.int64)
    causal_mask = np.triu(np.full((n_tokens, n_tokens), -1e9, dtype=np.float32), k=1)
    refs = []

    for i in range(NUM_BLOCKS):

        def add(n: str, t: np.ndarray, idx: int = i) -> None:
            w.add_tensor(f"blk.{idx}.{n}.weight", t)

        attn_norm = rng.uniform(0.85, 1.15, EMBED_DIM).astype("f")
        ffn_norm = rng.uniform(0.85, 1.15, EMBED_DIM).astype("f")
        q_norm = np.linspace(0.7, 1.3, HEAD_DIM, dtype="f")
        k_norm = np.linspace(1.2, 0.8, HEAD_DIM, dtype="f")

        wq = rng.uniform(-0.03, 0.03, (HEAD_COUNT * HEAD_DIM, EMBED_DIM)).astype("f")
        wk = rng.uniform(-0.03, 0.03, (HEAD_COUNT_KV * HEAD_DIM, EMBED_DIM)).astype("f")
        wv = rng.uniform(-0.03, 0.03, (HEAD_COUNT_KV * HEAD_DIM, EMBED_DIM)).astype("f")
        wo = rng.uniform(-0.03, 0.03, (EMBED_DIM, HEAD_COUNT * HEAD_DIM)).astype("f")

        gate = rng.uniform(-0.03, 0.03, (FFN_DIM, EMBED_DIM)).astype("f")
        up = rng.uniform(-0.03, 0.03, (FFN_DIM, EMBED_DIM)).astype("f")
        down = rng.uniform(-0.03, 0.03, (EMBED_DIM, FFN_DIM)).astype("f")

        add("attn_norm", attn_norm)
        add("ffn_norm", ffn_norm)
        add("attn_q_norm", q_norm)
        add("attn_k_norm", k_norm)
        add("attn_q", wq)
        add("attn_k", wk)
        add("attn_v", wv)
        add("attn_output", wo)
        add("ffn_gate", gate)
        add("ffn_up", up)
        add("ffn_down", down)

        # Self-attention (GQA 2:1, q/k norm, NeoX RoPE, causal mask)
        h_in = _rms_norm(x, attn_norm)
        q = (h_in @ wq.T).reshape(n_tokens, HEAD_COUNT, HEAD_DIM)
        k = (h_in @ wk.T).reshape(n_tokens, HEAD_COUNT_KV, HEAD_DIM)
        v = (h_in @ wv.T).reshape(n_tokens, HEAD_COUNT_KV, HEAD_DIM)

        q = _apply_neox_rope(_rms_norm(q, q_norm), positions)
        k = _apply_neox_rope(_rms_norm(k, k_norm), positions)

        # Repeat KV heads for GQA (HEAD_COUNT // HEAD_COUNT_KV == 2)
        k_rep = np.repeat(k, HEAD_COUNT // HEAD_COUNT_KV, axis=1)
        v_rep = np.repeat(v, HEAD_COUNT // HEAD_COUNT_KV, axis=1)

        # (HEAD_COUNT, T, HEAD_DIM)
        q_h = np.transpose(q, (1, 0, 2))
        k_h = np.transpose(k_rep, (1, 0, 2))
        v_h = np.transpose(v_rep, (1, 0, 2))

        scores = (q_h @ np.transpose(k_h, (0, 2, 1))) / np.sqrt(
            np.float32(HEAD_DIM)
        ) + causal_mask[None, :, :]
        scores_max = np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores - scores_max)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        attn_out = np.transpose(probs @ v_h, (1, 0, 2)).reshape(
            n_tokens, HEAD_COUNT * HEAD_DIM
        )
        x = x + (attn_out @ wo.T)

        # SwiGLU FFN
        f_in = _rms_norm(x, ffn_norm)
        ffn_out = (_silu(f_in @ gate.T) * (f_in @ up.T)) @ down.T
        x = x + ffn_out

        if i % 3 == 0 or i == 35:
            refs.append(x.copy())

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    np.save("reference.npy", np.stack(refs)[None])


def _min_token_cosine(a: np.ndarray, b: np.ndarray) -> float:
    # a, b: (..., T, D) -> flatten everything except T and D, or compare last axis
    a_flat = a.reshape(-1, a.shape[-1]).astype(np.float64)
    b_flat = b.reshape(-1, b.shape[-1]).astype(np.float64)
    dots = np.sum(a_flat * b_flat, axis=1)
    norms = np.linalg.norm(a_flat, axis=1) * np.linalg.norm(b_flat, axis=1)
    return float(np.min(dots / norms))


def check(server: str, wire: object, router: bool) -> None:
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
        "tokens": TOKENS,
        "layers": list(range(1, 35, 3)) + [36],
    }

    def post(body: dict, path: str = "/ideogram/encode") -> tuple[int, bytes]:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=45)
        try:
            c.request(
                "POST", path, json.dumps(body), {"Content-Type": "application/json"}
            )
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def chat() -> str:
        code, res = post(
            {
                "model": "fixture",
                "prompt": TOKENS[:2],
                "n_predict": 1,
                "temperature": 0,
                "seed": 42,
            },
            "/completion",
        )
        assert code == 200, (code, res[:130])
        return json.loads(res)["content"]

    def encode() -> bytes:
        code, b = post(data)
        assert code == 200, (code, b[:140])
        got = np.frombuffer(b, dtype="<f4").reshape(1, 13, len(TOKENS), EMBED_DIM)
        ref = np.load("reference.npy")
        max_abs = np.max(np.abs(ref - got), axis=(0, 2, 3))
        min_cos = _min_token_cosine(got, ref)
        print("max absolute errors", max_abs)
        print(f"min tap cosine {min_cos:.9f}")
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
        assert min_cos >= 0.999999, f"min cosine too low: {min_cos}"
        return b

    with open("run.log", "w", encoding="utf-8") as f:
        p = subprocess.Popen(args, stdout=f, stderr=f)
        try:
            for _ in range(100):
                if p.poll() is not None:
                    raise RuntimeError("startup failed")
                try:
                    c = http.client.HTTPConnection("127.0.0.1", port)
                    c.request("GET", "/health")
                    if c.getresponse().status == 200:
                        c.close()
                        break
                    c.close()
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
            wire.SERVER_PORT = port
            output = wire.fetch("fixture", data["tokens"]).numpy()
            ref_interleaved = (
                np.load("reference.npy")
                .transpose(0, 2, 3, 1)
                .reshape(1, len(TOKENS), -1)
            )
            np.testing.assert_allclose(output, ref_interleaved, rtol=1e-5, atol=1e-5)
            out_cos = _min_token_cosine(output, ref_interleaved)
            assert out_cos >= 0.999999, f"interleaved min cosine too low: {out_cos}"
            with concurrent.futures.ThreadPoolExecutor(3) as pool:
                a, b2, c = pool.submit(encode), pool.submit(encode), pool.submit(chat)
                assert a.result() == b2.result() == b
                assert c.result() == first == chat()
            print("PASS")
        finally:
            p.terminate()
            p.wait(15)


def main() -> None:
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
