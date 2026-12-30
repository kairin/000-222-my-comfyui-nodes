"""Run, upload, and save ComfyUI workflows for Auto Remove-Replace v2."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import ssl
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote, urlparse

FIXED_V2_NAME = "Edit/Image Edit/Ideogram 4.6 - Auto Remove-Replace v2"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
DEFAULT_CA_PATH = "~/Apps/comfyui-lan-root.crt"


class HttpResponse(Protocol):
    status: int

    def read(self) -> bytes: ...


class HttpClient(Protocol):
    def request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> HttpResponse: ...

    def ws_track(
        self,
        client_id: str,
        prompt_id: str,
        timeout: float,
    ) -> list[str]: ...

    def close(self) -> None: ...


class _StdlibHttpClient:
    """HTTP/HTTPS + optional websocket client using stdlib http.client."""

    def __init__(
        self,
        base_url: str,
        insecure_tls: bool = False,
        timeout: float = 30.0,
    ) -> None:
        self.parsed = urlparse(base_url)
        self.base_path = self.parsed.path.rstrip("/")
        self.insecure_tls = insecure_tls
        self.timeout = timeout
        self.ssl_ctx = (
            _build_ssl_context(insecure_tls) if self.parsed.scheme == "https" else None
        )
        self._ws: Any = None
        self._ws_error: str = ""

    def _connect(self) -> http.client.HTTPConnection:
        host = self.parsed.hostname or ""
        if self.parsed.scheme == "https":
            return http.client.HTTPSConnection(
                host,
                self.parsed.port or 443,
                context=self.ssl_ctx,
                timeout=self.timeout,
            )
        return http.client.HTTPConnection(
            host,
            self.parsed.port or 80,
            timeout=self.timeout,
        )

    def request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> HttpResponse:
        conn = self._connect()
        try:
            req_headers = dict(headers or {})
            if self.parsed.netloc and "Host" not in req_headers:
                req_headers["Host"] = self.parsed.netloc
            full_path = f"{self.base_path}{path}"
            conn.request(method, full_path, body=body, headers=req_headers)
            resp = conn.getresponse()
            data = resp.read()
            return _SimpleResponse(resp.status, data)
        finally:
            conn.close()

    def ws_open(self, client_id: str, timeout: float) -> None:
        import websocket  # type: ignore[import-not-found]

        if self._ws is not None:
            try:
                self._ws.close()
            except OSError:
                pass
            self._ws = None
        self._ws_error = ""

        scheme = "wss" if self.parsed.scheme == "https" else "ws"
        ws_url = (
            f"{scheme}://{self.parsed.netloc}"
            f"{self.base_path}/ws?clientId={quote(client_id)}"
        )
        sslopt: dict[str, Any] = {}
        if scheme == "wss":
            if self.insecure_tls:
                sslopt = {"cert_reqs": ssl.CERT_NONE, "check_hostname": False}
            else:
                ca_file = os.path.expanduser(DEFAULT_CA_PATH)
                if os.path.isfile(ca_file):
                    sslopt = {"ca_certs": ca_file}

        self._ws = websocket.create_connection(
            ws_url, timeout=min(timeout, 30.0), sslopt=sslopt
        )

    def ws_track(
        self,
        client_id: str,
        prompt_id: str,
        timeout: float,
    ) -> list[str]:
        import websocket  # type: ignore[import-not-found]

        executed: list[str] = []
        if self._ws is None:
            self.ws_open(client_id, timeout)
        ws = self._ws
        deadline = time.monotonic() + timeout
        try:
            while time.monotonic() < deadline:
                ws.settimeout(min(2.0, max(0.2, deadline - time.monotonic())))
                try:
                    raw = ws.recv()
                except websocket.WebSocketTimeoutException:
                    try:
                        h_status, h_data = _http_json(
                            self, "GET", f"/history/{quote(prompt_id)}"
                        )
                        if (
                            h_status == 200
                            and isinstance(h_data, dict)
                            and prompt_id in h_data
                        ):
                            break
                    except (
                        OSError,
                        http.client.HTTPException,
                        json.JSONDecodeError,
                        ValueError,
                    ):
                        pass
                    continue
                if isinstance(raw, bytes):
                    continue
                msg = json.loads(raw)
                mtype = msg.get("type")
                data = msg.get("data") or {}
                if data.get("prompt_id") != prompt_id:
                    continue
                if mtype == "executing":
                    node_id = data.get("node")
                    if node_id is None:
                        break
                    executed.append(str(node_id))
                elif mtype == "execution_error":
                    node_type = str(data.get("node_type") or "unknown")
                    exc_type = str(data.get("exception_type") or "Error")
                    exc_msg = " ".join(str(data.get("exception_message") or "").split())
                    self._ws_error = f"{node_type} ({exc_type}): {exc_msg}"[:400]
                    break
                elif mtype in ("execution_success", "execution_interrupted"):
                    break
        finally:
            if self._ws is not None:
                try:
                    self._ws.close()
                except OSError:
                    pass
                self._ws = None
        return executed

    def close(self) -> None:
        if self._ws is not None:
            try:
                self._ws.close()
            except OSError:
                pass
            self._ws = None


class _SimpleResponse:
    def __init__(self, status: int, data: bytes) -> None:
        self.status = status
        self._data = data

    def read(self) -> bytes:
        return self._data


def _build_ssl_context(insecure_tls: bool) -> ssl.SSLContext:
    if insecure_tls:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx
    ca_file = os.path.expanduser(DEFAULT_CA_PATH)
    if os.path.isfile(ca_file):
        return ssl.create_default_context(cafile=ca_file)
    return ssl.create_default_context()


def validate_url(url: str, live: bool) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Invalid COMFYUI_URL")
    host = parsed.hostname.lower()
    if not live and host not in LOOPBACK_HOSTS:
        raise PermissionError("Non-loopback COMFYUI_URL requires --live")
    return url.rstrip("/")


def _parse_set_value(raw_val: str, existing: Any) -> Any:
    if isinstance(existing, bool):
        low = raw_val.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
    elif isinstance(existing, int):
        try:
            return int(raw_val)
        except ValueError:
            pass
    elif isinstance(existing, float):
        try:
            return float(raw_val)
        except ValueError:
            pass
    elif isinstance(existing, list) and len(existing) == 2:
        low = raw_val.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
        try:
            return int(raw_val)
        except ValueError:
            pass
        try:
            return float(raw_val)
        except ValueError:
            pass
    return raw_val


def apply_overrides(prompt: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    updated = json.loads(json.dumps(prompt))
    title_to_ids: dict[str, list[str]] = {}
    for node_id, node in updated.items():
        if not isinstance(node, dict):
            continue
        meta_title = (node.get("_meta") or {}).get("title") or node.get("title")
        if isinstance(meta_title, str):
            title_to_ids.setdefault(meta_title, []).append(node_id)

    for spec in overrides:
        if "=" not in spec or "." not in spec.split("=", 1)[0]:
            raise ValueError(
                f"Invalid --set format (expected NODE_TITLE.INPUT=VALUE): {spec}"
            )
        target, raw_val = spec.split("=", 1)
        node_title, input_name = target.rsplit(".", 1)
        matched_ids = title_to_ids.get(node_title)
        if not matched_ids:
            raise KeyError(f"Node title not found in prompt: {node_title}")
        for nid in matched_ids:
            inputs = updated[nid].setdefault("inputs", {})
            existing = inputs.get(input_name)
            inputs[input_name] = _parse_set_value(raw_val, existing)
    return updated


def _http_json(
    client: HttpClient, method: str, path: str, payload: Any = None
) -> tuple[int, Any]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    resp = client.request(method, path, body=body, headers=headers)
    raw = resp.read()
    data = json.loads(raw.decode("utf-8")) if raw else None
    return resp.status, data


def _infer_state(filenames: list[str]) -> str:
    for fn in filenames:
        if "NOT_EDITED" in fn:
            return "NOT_EDITED"
    if filenames:
        return "EDITED"
    return "UNKNOWN"


def _extract_images(
    outputs: dict[str, Any], node_ids: list[str] | None = None
) -> list[dict[str, str]]:
    imgs: list[dict[str, str]] = []
    for nid, out in outputs.items():
        if node_ids is not None and str(nid) not in node_ids:
            continue
        if isinstance(out, dict) and isinstance(out.get("images"), list):
            for img in out["images"]:
                if isinstance(img, dict) and img.get("filename"):
                    imgs.append(
                        {
                            "filename": str(img["filename"]),
                            "subfolder": str(img.get("subfolder", "")),
                            "type": str(img.get("type", "output")),
                        }
                    )
    return imgs


def _extract_raw_answer(outputs: dict[str, Any]) -> str:
    for out in outputs.values():
        if isinstance(out, dict) and isinstance(out.get("text"), list) and out["text"]:
            first = out["text"][0]
            if isinstance(first, str):
                return first
    return ""


def _append_record(records_path: Path, record: dict[str, Any]) -> None:
    records_path.parent.mkdir(parents=True, exist_ok=True)
    with records_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def run_queue_mode(
    args: argparse.Namespace,
    client_factory: Callable[[str, bool, float], HttpClient] | None = None,
) -> int:
    api_path = Path(args.api)
    if not api_path.is_file():
        print(f"API file not found: {api_path}", file=sys.stderr)
        return 2
    api_bytes = api_path.read_bytes()
    build_sha256 = hashlib.sha256(api_bytes).hexdigest()
    try:
        prompt = json.loads(api_bytes.decode("utf-8"))
        prompt = apply_overrides(prompt, args.set or [])
    except (json.JSONDecodeError, ValueError, KeyError) as exc:
        print(f"Invalid prompt or override: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "case": args.case,
                    "build_sha256": build_sha256,
                    "prompt": prompt,
                }
            )
        )
        return 0

    if not args.records:
        print("--records is required unless --dry-run is set", file=sys.stderr)
        return 2

    comfy_url = os.environ.get("COMFYUI_URL", "").strip()
    if not comfy_url:
        print("COMFYUI_URL is not set", file=sys.stderr)
        return 2
    try:
        base_url = validate_url(comfy_url, live=args.live)
    except (ValueError, PermissionError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    insecure = os.environ.get("COMFYUI_INSECURE_TLS", "") == "1"
    factory = client_factory or (lambda u, ins, t: _StdlibHttpClient(u, ins, t))
    records_path = Path(args.records)
    target_label = "live" if args.live else "local"
    client = factory(base_url, insecure, float(args.timeout))

    try:
        try:
            q_status, q_data = _http_json(client, "GET", "/queue")
        except (
            OSError,
            http.client.HTTPException,
            json.JSONDecodeError,
            ValueError,
        ) as exc:
            print(f"Server unreachable on /queue: {exc}", file=sys.stderr)
            return 2
        if q_status != 200 or not isinstance(q_data, dict):
            print(f"Unexpected /queue response: {q_status}", file=sys.stderr)
            return 2
        if q_data.get("queue_running") or q_data.get("queue_pending"):
            print("Queue is not empty; refusing to queue", file=sys.stderr)
            return 3

        client_id = uuid.uuid4().hex
        if hasattr(client, "ws_open"):
            try:
                client.ws_open(client_id, float(args.timeout))
            except (OSError, ImportError, ValueError):
                pass
        t0 = time.monotonic()
        try:
            p_status, p_data = _http_json(
                client, "POST", "/prompt", {"prompt": prompt, "client_id": client_id}
            )
        except (
            OSError,
            http.client.HTTPException,
            json.JSONDecodeError,
            ValueError,
        ) as exc:
            print(f"Failed to queue prompt: {exc}", file=sys.stderr)
            return 2
        if p_status != 200 or not isinstance(p_data, dict) or "prompt_id" not in p_data:
            detail = ""
            if isinstance(p_data, dict):
                err_part = p_data.get("error") or p_data.get("node_errors")
                if err_part:
                    detail = f": {json.dumps(err_part)[:400]}"
            print(f"Prompt rejected with status {p_status}{detail}", file=sys.stderr)
            return 2

        prompt_id = str(p_data["prompt_id"])
        executed_nodes: list[str] = []
        try:
            executed_nodes = client.ws_track(client_id, prompt_id, float(args.timeout))
        except (OSError, ImportError, json.JSONDecodeError, ValueError):
            executed_nodes = []

        # Poll /history/{prompt_id}; always run at least one check even near deadline
        hist_entry: dict[str, Any] | None = None
        deadline = t0 + float(args.timeout)
        while True:
            h_status, h_data = _http_json(client, "GET", f"/history/{quote(prompt_id)}")
            if h_status == 200 and isinstance(h_data, dict) and prompt_id in h_data:
                hist_entry = h_data[prompt_id]
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(0.5)

        elapsed = round(time.monotonic() - t0, 3)
        if hist_entry is None:
            timed_out_pass = False
            ws_err = str(getattr(client, "_ws_error", "") or "").strip()
            record = {
                "check": args.check or "run",
                "target": target_label,
                "case": args.case,
                "build_sha256": build_sha256,
                "prompt_id": prompt_id,
                "status": "error",
                "seconds": elapsed,
                "state": "ERROR",
                "executed_nodes": executed_nodes,
                "output_nodes": [],
                "execution_evidence": "verified" if executed_nodes else "unknown",
                "raw_answer": ws_err or "Timed out waiting for history",
                "pass": timed_out_pass,
            }
            _append_record(records_path, record)
            return 1

        status_info = hist_entry.get("status") or {}
        status_str = str(status_info.get("status_str", "success"))
        outputs = hist_entry.get("outputs") or {}
        output_nodes = (
            sorted(str(k) for k in outputs) if isinstance(outputs, dict) else []
        )

        all_imgs = _extract_images(outputs)
        download_imgs = list(all_imgs)
        if args.download:
            wanted_ids: list[str] = []
            for nid, node in prompt.items():
                if not isinstance(node, dict):
                    continue
                t = (node.get("_meta") or {}).get("title") or node.get("title")
                if t in args.download:
                    wanted_ids.append(str(nid))
            extra = _extract_images(outputs, wanted_ids)
            seen = {(i["filename"], i["subfolder"], i["type"]) for i in download_imgs}
            for item in extra:
                key = (item["filename"], item["subfolder"], item["type"])
                if key not in seen:
                    download_imgs.append(item)
                    seen.add(key)

        records_path.parent.mkdir(parents=True, exist_ok=True)
        for img in download_imgs:
            q_str = (
                f"/view?filename={quote(img['filename'])}"
                f"&subfolder={quote(img['subfolder'])}"
                f"&type={quote(img['type'])}"
            )
            v_resp = client.request("GET", q_str)
            if v_resp.status == 200:
                out_img = records_path.parent / Path(img["filename"]).name
                out_img.write_bytes(v_resp.read())

        is_ok = status_str == "success"
        raw_answer = _extract_raw_answer(outputs)
        if not is_ok:
            msgs = status_info.get("messages") or []
            err_text = ""
            if isinstance(msgs, list):
                for m in msgs:
                    if (
                        isinstance(m, list)
                        and len(m) >= 2
                        and m[0] == "execution_error"
                        and isinstance(m[1], dict)
                    ):
                        nt = str(m[1].get("node_type") or "unknown")
                        et = str(m[1].get("exception_type") or "Error")
                        em = " ".join(str(m[1].get("exception_message") or "").split())
                        err_text = f"{nt} ({et}): {em}"[:500]
                        break
            if not err_text:
                err_text = (
                    (json.dumps(msgs)[:500] if msgs else "")
                    or str(getattr(client, "_ws_error", "") or "").strip()
                    or "execution error"
                )
            raw_answer = err_text

        record = {
            "check": args.check or "run",
            "target": target_label,
            "case": args.case,
            "build_sha256": build_sha256,
            "prompt_id": prompt_id,
            "status": "success" if is_ok else "error",
            "seconds": elapsed,
            "state": _infer_state([i["filename"] for i in all_imgs])
            if is_ok
            else "ERROR",
            "executed_nodes": executed_nodes,
            "output_nodes": output_nodes,
            "execution_evidence": "verified" if executed_nodes else "unknown",
            "raw_answer": raw_answer,
            "pass": is_ok,
        }
        _append_record(records_path, record)
        print(json.dumps(record))
        return 0 if is_ok else 1
    finally:
        client.close()


def run_upload_mode(
    args: argparse.Namespace,
    client_factory: Callable[[str, bool, float], HttpClient] | None = None,
) -> int:
    up_path = Path(args.upload)
    if not up_path.is_file():
        print(f"Upload file not found: {up_path}", file=sys.stderr)
        return 2
    comfy_url = os.environ.get("COMFYUI_URL", "").strip()
    if not comfy_url:
        print("COMFYUI_URL is not set", file=sys.stderr)
        return 2
    try:
        base_url = validate_url(comfy_url, live=args.live)
    except (ValueError, PermissionError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    insecure = os.environ.get("COMFYUI_INSECURE_TLS", "") == "1"
    factory = client_factory or (lambda u, ins, t: _StdlibHttpClient(u, ins, t))
    client = factory(base_url, insecure, float(args.timeout))
    try:
        boundary = f"----ComfyUpload{uuid.uuid4().hex}"
        file_bytes = up_path.read_bytes()
        filename = up_path.name
        parts = [
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
                f"Content-Type: application/octet-stream\r\n\r\n"
            ).encode(),
            file_bytes,
            (
                f"\r\n--{boundary}\r\n"
                f'Content-Disposition: form-data; name="overwrite"\r\n\r\nfalse\r\n'
                f"--{boundary}--\r\n"
            ).encode(),
        ]
        body = b"".join(parts)
        resp = client.request(
            "POST",
            "/upload/image",
            body=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        if resp.status != 200:
            print(f"Upload failed with status {resp.status}", file=sys.stderr)
            return 2
        print(resp.read().decode("utf-8"))
        return 0
    except (OSError, http.client.HTTPException, ValueError) as exc:
        print(f"Upload error: {exc}", file=sys.stderr)
        return 2
    finally:
        client.close()


def run_save_mode(
    args: argparse.Namespace,
    client_factory: Callable[[str, bool, float], HttpClient] | None = None,
) -> int:
    if not args.confirm_save:
        print("--confirm-save is required to save a workflow", file=sys.stderr)
        return 2
    if args.name != FIXED_V2_NAME:
        print(f"Refusing to save under non-v2 name: {args.name}", file=sys.stderr)
        return 2

    wf_path = Path(args.save_workflow)
    if not wf_path.is_file():
        print(f"Workflow file not found: {wf_path}", file=sys.stderr)
        return 2
    wf_bytes = wf_path.read_bytes()

    comfy_url = os.environ.get("COMFYUI_URL", "").strip()
    if not comfy_url:
        print("COMFYUI_URL is not set", file=sys.stderr)
        return 2
    try:
        base_url = validate_url(comfy_url, live=args.live)
    except (ValueError, PermissionError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    insecure = os.environ.get("COMFYUI_INSECURE_TLS", "") == "1"
    factory = client_factory or (lambda u, ins, t: _StdlibHttpClient(u, ins, t))
    client = factory(base_url, insecure, float(args.timeout))
    try:
        list_status, wf_list = _http_json(client, "GET", "/api/userdata?dir=workflows")
        if list_status != 200 or not isinstance(wf_list, list):
            print(f"Failed to list workflows: {list_status}", file=sys.stderr)
            return 2
        count_before = len(wf_list)

        target_rel = f"workflows/{args.name}.json"
        if f"{args.name}.json" in wf_list or target_rel in wf_list:
            print(f"Workflow already exists on server: {args.name}", file=sys.stderr)
            return 3

        chk_resp = client.request("GET", f"/api/userdata/{quote(target_rel, safe='')}")
        if chk_resp.status == 200:
            print(f"Workflow already exists on server: {args.name}", file=sys.stderr)
            return 3

        save_resp = client.request(
            "POST",
            f"/api/userdata?file={quote(target_rel, safe='')}&overwrite=false&full_info=true",
            body=wf_bytes,
            headers={"Content-Type": "application/json"},
        )
        if save_resp.status in (409, 412):
            print(f"Workflow already exists on server: {args.name}", file=sys.stderr)
            return 3
        if save_resp.status not in (200, 201):
            print(f"Save failed with status {save_resp.status}", file=sys.stderr)
            return 2

        rb_resp = client.request("GET", f"/api/userdata/{quote(target_rel, safe='')}")
        if rb_resp.status != 200:
            print(f"Read-back failed with status {rb_resp.status}", file=sys.stderr)
            return 2
        rb_sha256 = hashlib.sha256(rb_resp.read()).hexdigest()

        _, wf_list_after = _http_json(client, "GET", "/api/userdata?dir=workflows")
        count_after = (
            len(wf_list_after) if isinstance(wf_list_after, list) else count_before + 1
        )

        print(
            json.dumps(
                {
                    "saved": args.name,
                    "sha256": rb_sha256,
                    "workflows_before": count_before,
                    "workflows_after": count_after,
                }
            )
        )
        return 0
    except (
        OSError,
        http.client.HTTPException,
        json.JSONDecodeError,
        ValueError,
    ) as exc:
        print(f"Save error: {exc}", file=sys.stderr)
        return 2
    finally:
        client.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run, upload, or save ComfyUI workflows.")
    p.add_argument("--api", help="Path to API-format prompt JSON")
    p.add_argument("--case", help="Scenario ID for records")
    p.add_argument("--check", default="run", help="Check name for records")
    p.add_argument(
        "--set", action="append", default=[], help="Override NODE_TITLE.INPUT=VALUE"
    )
    p.add_argument("--records", help="Path to JSONL records file")
    p.add_argument("--live", action="store_true", help="Allow non-loopback COMFYUI_URL")
    p.add_argument(
        "--dry-run", action="store_true", help="Print prompt without sending requests"
    )
    p.add_argument("--timeout", type=float, default=300.0, help="Timeout in seconds")
    p.add_argument(
        "--download",
        action="append",
        default=[],
        help="Extra node title outputs to download",
    )
    p.add_argument("--upload", help="Upload one image file")
    p.add_argument("--save-workflow", help="Path to UI-format workflow JSON to save")
    p.add_argument("--name", help="Workflow name on server (fixed v2 name only)")
    p.add_argument("--confirm-save", action="store_true", help="Confirm workflow save")
    return p


def main(
    argv: list[str] | None = None,
    client_factory: Callable[[str, bool, float], HttpClient] | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    modes = sum(bool(x) for x in (args.api, args.upload, args.save_workflow))
    if modes != 1:
        print(
            "Specify exactly one of --api, --upload, or --save-workflow",
            file=sys.stderr,
        )
        return 2

    if args.api:
        if not args.case:
            print("--case is required with --api", file=sys.stderr)
            return 2
        return run_queue_mode(args, client_factory=client_factory)
    if args.upload:
        return run_upload_mode(args, client_factory=client_factory)
    return run_save_mode(args, client_factory=client_factory)


if __name__ == "__main__":
    raise SystemExit(main())
