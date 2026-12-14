"""Operator-configured verified routes for the Spark encoder.

This module deliberately has no workflow inputs for hosts or ports.  Routes are
read from an operator-owned local file, and uncertainty after submitting a
request is surfaced instead of retried on another worker.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import threading
import time
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from typing import Any

from . import wire

ROUTES_ENV = "SPARK_ENCODER_ROUTES"
DEFAULT_TIMEOUT = 4.0
_WORKER = re.compile(r"[A-Za-z0-9_.-]{1,64}\Z")
_PROFILE_TYPES = {"ideogram46": "IDEOGRAM4"}


class RouteError(RuntimeError):
    """A route was unavailable before the request was submitted."""


class HeldRequestError(RuntimeError):
    """The worker may have received a request, so it must not be replayed."""


_last_outcome: dict[str, Any] = {"mode": "legacy", "state": "idle"}
_outcome_lock = threading.Lock()
_RECORDED_FIELDS = (
    "profile",
    "worker",
    "port",
    "request_id",
    "reason",
    "release",
    "sha256",
    "lora_sha256",
)


def reset_client_status() -> None:
    """Reset the recorded client routing outcome to the default idle state."""
    _record(mode="legacy", state="idle")


def client_status() -> dict[str, Any]:
    """Return non-sensitive local routing state for the node status panel."""
    with _outcome_lock:
        outcome = dict(_last_outcome)
    if os.environ.get(ROUTES_ENV) is None:
        if outcome.get("mode") == "legacy":
            return outcome
        return {"mode": "legacy", "state": "idle"}
    try:
        route_map = load_routes()
    except RouteError:
        return {
            "mode": "verified",
            "state": "misconfigured",
            "reason": "invalid route configuration",
        }
    sanitized_routes = {
        p: [
            {
                "worker": c["identity"]["worker"],
                "port": c["port"],
                "release": c["identity"]["release"],
                "type": c["identity"]["type"],
                "sha256": list(c["identity"]["sha256"]),
                "lora_sha256": c["identity"]["lora_sha256"],
            }
            for c in cs
        ]
        for p, cs in route_map.items()
    }
    state = outcome.get("state") if outcome.get("mode") == "verified" else "idle"
    result: dict[str, Any] = {
        "mode": "verified",
        "state": state or "idle",
        "routes": sanitized_routes,
    }
    if outcome.get("mode") == "verified":
        for key in _RECORDED_FIELDS:
            if key in outcome:
                val = outcome[key]
                result[key] = list(val) if isinstance(val, list) else val
    return result


def _record(**outcome: Any) -> None:
    with _outcome_lock:
        _last_outcome.clear()
        _last_outcome.update(outcome)


def _bounded(deadline: float, call):
    """Bound a blocking stdlib HTTP operation by the request's wall deadline.

    Socket timeouts alone do not bound a peer that drips bytes.  The caller
    closes the connection after this raises, though the peer may still
    complete an uncertain request. Never replay it.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Spark request deadline exceeded")
    result: list[object] = []
    failure: list[BaseException] = []

    def run():
        try:
            result.append(call())
        except BaseException as exc:  # noqa: BLE001 - propagate thread failures to caller
            failure.append(exc)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(remaining)
    if worker.is_alive():
        raise TimeoutError("Spark request deadline exceeded")
    if failure:
        raise failure[0]
    return result[0]


def _identity(value: Any) -> dict[str, Any]:
    """Validate an identity through the wire contract and copy it."""
    wire.validate_identity(value)
    return dict(value)


def load_routes(path: str | None = None) -> dict[str, list[dict[str, Any]]]:
    """Load the strict, loopback-only route configuration.

    An unset variable means legacy mode.  Invalid operator configuration is an error,
    rather than silently sending work to the legacy service.
    """
    configured = os.environ.get(ROUTES_ENV) if path is None else path
    if configured is None:
        return {}
    route_path = Path(configured)
    if not route_path.is_absolute() or not route_path.is_file():
        raise RouteError("Spark verified route configuration is not an absolute file")
    try:
        raw = json.loads(route_path.read_text())
    except (OSError, ValueError) as exc:
        raise RouteError("Spark verified route configuration is invalid") from exc
    if not isinstance(raw, dict) or not raw:
        raise RouteError("Spark verified route configuration must map profiles")
    result: dict[str, list[dict[str, Any]]] = {}
    for profile, candidates in raw.items():
        if not isinstance(profile, str) or not _WORKER.fullmatch(profile):
            raise RouteError("Spark verified route profile is invalid")
        if not isinstance(candidates, list) or not 1 <= len(candidates) <= 2:
            raise RouteError("Spark verified route needs one or two endpoints")
        ports: set[int] = set()
        workers: set[str] = set()
        normalized: list[dict[str, Any]] = []
        base: dict[str, Any] | None = None
        for candidate in candidates:
            if not isinstance(candidate, dict) or set(candidate) != {
                "port",
                "identity",
            }:
                raise RouteError("Spark verified route endpoint is invalid")
            port = candidate["port"]
            if (
                not isinstance(port, int)
                or isinstance(port, bool)
                or not 1 <= port <= 65535
            ):
                raise RouteError("Spark verified route port is invalid")
            if port in ports:
                raise RouteError("Spark verified route ports must be distinct")
            identity = _identity(candidate["identity"])
            worker = identity.get("worker")
            if not isinstance(worker, str) or not _WORKER.fullmatch(worker):
                raise RouteError("Spark verified route worker is invalid")
            if worker in workers:
                raise RouteError("Spark verified route workers must be distinct")
            comparable = dict(identity)
            comparable.pop("worker", None)
            if base is None:
                base = comparable
            elif base != comparable:
                raise RouteError("Spark verified route identities differ")
            ports.add(port)
            workers.add(worker)
            normalized.append({"port": port, "identity": identity})
        result[profile] = normalized
    return result


def _status(connection_factory, port: int, deadline: float) -> dict[str, Any]:
    remaining = max(0.001, deadline - time.monotonic())
    connection = connection_factory("127.0.0.1", port, timeout=remaining)
    try:
        _bounded(
            deadline,
            lambda: connection.request("GET", "/v1/status"),
        )
        response = _bounded(deadline, connection.getresponse)
        if response.status != 200:
            raise RouteError("worker status unavailable")
        content_type = response.getheader("Content-Type", "")
        if not content_type.startswith("application/json"):
            raise RouteError("worker status is invalid")
        raw = _bounded(deadline, lambda: response.read(1024 * 1024 + 1))
        if len(raw) > 1024 * 1024:
            raise RouteError("worker status is invalid")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise RouteError("worker status is invalid")
        return data
    except (OSError, ValueError, HTTPException) as exc:
        raise RouteError("worker status unavailable") from exc
    finally:
        connection.close()


def _status_matches(
    status: dict[str, Any], profile: str, expected: dict[str, Any], magic: bool
) -> bool:
    if _PROFILE_TYPES.get(profile) != expected.get("type"):
        return False
    if status.get("busy") is not False:
        return False
    identities = status.get("identities")
    if not isinstance(identities, dict):
        return False
    # Plain equality would accept JSON true or 1.0 as protocol version 1.
    try:
        observed = wire.validate_identity(identities.get(profile))
    except ValueError:
        return False
    if observed != expected:
        return False
    profiles = status.get("profiles")
    profile_data = profiles.get(profile) if isinstance(profiles, dict) else None
    if not isinstance(profile_data, dict):
        return False
    if profile_data.get("type") != expected["type"]:
        return False
    return not magic or bool(expected.get("lora_sha256"))


def _held_error(message: str, reason: str) -> HeldRequestError:
    exc = HeldRequestError(message)
    exc.reason = reason  # type: ignore[attr-defined]
    return exc


def _read_verified(
    response, request_id: str, verified: dict[str, Any], deadline: float
):
    if response.status != 200:
        raise _held_error(
            f"Spark verified request {request_id} was not accepted",
            f"HTTP {response.status}",
        )
    content_type = response.getheader("Content-Type", "")
    if content_type != "application/octet-stream":
        raise _held_error(
            f"Spark verified request {request_id} returned invalid content",
            "invalid content type",
        )
    body = _bounded(deadline, lambda: response.read(wire.LIMIT + 1))
    if len(body) > wire.LIMIT:
        raise _held_error(
            f"Spark verified request {request_id} exceeded the response limit",
            "oversized reply",
        )
    digest = response.getheader("X-Spark-SHA256")
    if not isinstance(digest, str) or digest != hashlib.sha256(body).hexdigest():
        raise _held_error(
            f"Spark verified request {request_id} has an invalid digest",
            "invalid digest",
        )
    try:
        return wire.decode_verified_result(body, verified)
    except Exception as exc:
        raise _held_error(
            f"Spark verified request {request_id} returned invalid tensors",
            "invalid tensors",
        ) from exc


def verified_remote(
    options: dict[str, Any],
    image,
    routes: dict[str, list[dict[str, Any]]] | None = None,
    connection_factory=HTTPConnection,
    timeout: float = DEFAULT_TIMEOUT,
):
    """Run one verified request, advancing only after a proven pre-submit failure."""
    route_map = load_routes() if routes is None else routes
    profile = options.get("profile")
    candidates = route_map.get(profile)
    if not candidates:
        _record(mode="verified", state="refused", reason="unconfigured profile")
        raise RouteError("No verified Spark route is configured for this profile")
    skipped: list[str] = []
    deadline = time.monotonic() + timeout
    for candidate in candidates:
        port, identity = candidate["port"], candidate["identity"]
        try:
            status = _status(connection_factory, port, deadline)
        except (RouteError, TimeoutError):
            skipped.append("unavailable")
            continue
        if not _status_matches(
            status, profile, identity, bool(options.get("magic_prompt"))
        ):
            skipped.append("incompatible or busy")
            continue
        request_id = secrets.token_hex(16)
        outgoing = dict(options)
        verified = {"request_id": request_id, "profile": profile, "identity": identity}
        outgoing["verified"] = verified
        data = wire.pack(outgoing, {} if image is None else {"image": image})
        connection = connection_factory(
            "127.0.0.1", port, timeout=max(0.001, deadline - time.monotonic())
        )
        submitted = False
        try:
            if hasattr(connection, "connect"):
                _bounded(deadline, connection.connect)
            submitted = True
            _bounded(
                deadline,
                lambda connection=connection, data=data: connection.request(
                    "POST",
                    wire.ROUTE,
                    data,
                    {"Content-Type": "application/octet-stream"},
                ),
            )
            response = _bounded(deadline, connection.getresponse)
            # Older workers also return 409 after an encoding has run.
            if (
                response.status == 409
                and response.getheader("X-Spark-Admission") == "identity-rejected"
            ):
                _record(
                    mode="verified",
                    state="refused",
                    profile=profile,
                    worker=identity["worker"],
                    port=str(port),
                    request_id=request_id,
                    reason="identity mismatch under lock (HTTP 409)",
                )
                raise RouteError(
                    f"Spark verified request {request_id} was rejected under lock (HTTP 409)"
                )
            if (
                response.status == 503
                and response.getheader("X-Spark-Admission") == "busy"
            ):
                skipped.append("busy")
                continue
            answer = _read_verified(response, request_id, verified, deadline)
            _record(
                mode="verified",
                state="completed",
                profile=profile,
                worker=identity["worker"],
                port=str(port),
                request_id=request_id,
                release=identity["release"],
                sha256=list(identity["sha256"]),
                lora_sha256=identity["lora_sha256"],
            )
            return answer
        except HeldRequestError as exc:
            _record(
                mode="verified",
                state="held",
                profile=profile,
                worker=identity["worker"],
                port=str(port),
                request_id=request_id,
                reason=getattr(exc, "reason", "held response error"),
            )
            raise
        except (OSError, HTTPException, TimeoutError) as exc:
            if submitted:
                reason = (
                    "timeout after submit"
                    if isinstance(exc, TimeoutError)
                    else "disconnect after submit"
                )
                _record(
                    mode="verified",
                    state="held",
                    profile=profile,
                    worker=identity["worker"],
                    port=str(port),
                    request_id=request_id,
                    reason=reason,
                )
                raise HeldRequestError(
                    f"Spark verified request {request_id} outcome is held"
                ) from exc
            skipped.append("unavailable")
        finally:
            connection.close()
    reason = ", ".join(skipped) or "unavailable"
    _record(
        mode="verified",
        state="unavailable",
        profile=profile,
        reason=reason,
    )
    raise RouteError(f"No verified Spark route accepted this request ({reason})")
