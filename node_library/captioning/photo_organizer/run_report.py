"""Run-scoped, optional process-memory observation and report formatting."""

from __future__ import annotations

from functools import partial
import os
import threading
import weakref
from time import monotonic


MIB = 1024 * 1024
_NVML_LOCK = threading.Lock()
_NVML_USERS = 0


def _scope(key):
    if not key:
        return "local"
    if isinstance(key, (tuple, list)):
        return "/".join(str(part) for part in key if part is not None) or "local"
    return str(key)


def _cuda_uuid():
    """Read the execution-thread CUDA UUID when torch exposes one."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        try:
            import comfy.model_management
            device = comfy.model_management.get_torch_device()
        except Exception:
            return None
        value = getattr(torch.cuda.get_device_properties(device), "uuid", None)
        return str(value) if value else None
    except Exception:
        return None


def _acquire_nvml():
    global _NVML_USERS
    try:
        import pynvml
        with _NVML_LOCK:
            if _NVML_USERS == 0:
                pynvml.nvmlInit()
            _NVML_USERS += 1
        return pynvml
    except Exception:
        return None


def _release_nvml(nvml):
    global _NVML_USERS
    if nvml is None:
        return
    with _NVML_LOCK:
        _NVML_USERS = max(0, _NVML_USERS - 1)
        if _NVML_USERS == 0:
            try:
                nvml.nvmlShutdown()
            except Exception:
                pass


def _nvml_reader(nvml, pid, gpu_uuid):
    """Return current process bytes on the requested device, or None."""
    if not gpu_uuid:
        return None
    expected_uuid = str(gpu_uuid).lower().removeprefix("gpu-")
    try:
        count = nvml.nvmlDeviceGetCount()
        for index in range(count):
            handle = nvml.nvmlDeviceGetHandleByIndex(index)
            uuid = nvml.nvmlDeviceGetUUID(handle)
            if isinstance(uuid, bytes):
                uuid = uuid.decode(errors="replace")
            if str(uuid).lower().removeprefix("gpu-") != expected_uuid:
                continue
            processes = getattr(nvml, "nvmlDeviceGetComputeRunningProcesses_v3", None)
            processes = processes(handle) if processes else nvml.nvmlDeviceGetComputeRunningProcesses(handle)
            for process in processes:
                if getattr(process, "pid", None) == pid:
                    used = getattr(process, "usedGpuMemory", None)
                    return used if isinstance(used, int) and 0 <= used < (1 << 63) else None
    except Exception:
        return None
    return None


class RunObservation:
    """One idempotent sampler. It deliberately stores no image or prompt object."""

    def __init__(self, key=None, *, pid=None, gpu_uuid=None, reader=None, clock=monotonic,
                 interval=0.25, is_active=None, prompt=None, on_abandon=None):
        self.key = key
        self.pid = os.getpid() if pid is None else pid
        self.gpu_uuid = gpu_uuid
        self.reader = reader
        self.clock = clock
        self.interval = interval
        self.is_active = is_active
        self.on_abandon = on_abandon
        try:
            self._prompt_ref = weakref.ref(prompt) if prompt is not None else None
        except TypeError:
            self._prompt_ref = None
        self._peak_bytes = None
        self._samples = 0
        self._started = False
        self.finished = False
        self.abandoned = False
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread = None
        self._nvml = None
        self._started_at = None
        self._finished_at = None

    def _active(self):
        if self._prompt_ref is not None and self._prompt_ref() is None:
            return False
        try:
            return True if self.is_active is None else bool(self.is_active())
        except Exception:
            return False

    def start(self):
        with self._lock:
            if self._started or self.finished:
                return self
            self._started = True
            self._started_at = self.clock()
            if self.gpu_uuid is None:
                self.gpu_uuid = _cuda_uuid()
            if self.reader is None:
                self._nvml = _acquire_nvml()
                if self._nvml is not None:
                    self.reader = partial(_nvml_reader, self._nvml)
            self.sample()
            if not self.finished:
                self._thread = threading.Thread(target=self._run, name="photo-organizer-memory", daemon=True)
                self._thread.start()
        return self

    def _run(self):
        while not self._stop.wait(self.interval):
            if not self.sample():
                return

    def sample(self):
        with self._lock:
            if self.finished:
                return False
            if not self._active():
                self._abandon_locked()
                return False
            try:
                value = self.reader(self.pid, self.gpu_uuid) if self.reader is not None else None
            except Exception:
                value = None
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                self._samples += 1
                self._peak_bytes = value if self._peak_bytes is None else max(self._peak_bytes, value)
            return True

    def _abandon_locked(self):
        if self.finished:
            return
        self.abandoned = True
        self._finish_locked(sample_exit=False)
        callback = self.on_abandon
        if callback is not None:
            try:
                callback()
            except Exception:
                pass

    def _finish_locked(self, sample_exit=True):
        if self.finished:
            return
        if sample_exit and self._active():
            try:
                value = self.reader(self.pid, self.gpu_uuid) if self.reader is not None else None
            except Exception:
                value = None
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                self._samples += 1
                self._peak_bytes = value if self._peak_bytes is None else max(self._peak_bytes, value)
        self.finished = True
        self._finished_at = self.clock()
        self._stop.set()
        _release_nvml(self._nvml)
        self._nvml = None

    def finish(self):
        with self._lock:
            self._finish_locked()
        return self

    def snapshot(self):
        with self._lock:
            return {
                "scope": _scope(self.key),
                "peak_mib": None if self._peak_bytes is None else self._peak_bytes / MIB,
                "samples": self._samples,
                "interval_seconds": self.interval,
                "status": "observed" if self._samples else "unavailable",
                "abandoned": self.abandoned,
                "duration_seconds": (self._finished_at - self._started_at
                                     if self._finished_at is not None and self._started_at is not None else None),
            }


def format_report(*, actual_backend=None, requested_backend=None, selection=None, resolved_engine=None,
                  capacity=None, counts=None, batches=None, observation=None):
    """Return the append-only, human-readable run section for Preview output."""
    counts, batches = counts or {}, batches or {}
    snapshot = observation.snapshot() if observation is not None else {
        "scope": "local", "peak_mib": None, "samples": 0, "interval_seconds": 0.25, "status": "unavailable"
    }
    actual_backend = actual_backend or requested_backend or "unknown"
    calls = sum(value for value in batches.values() if isinstance(value, int) and value > 0)
    submitted = counts.get("submitted")
    if submitted is None:
        submitted = sum(size * value for size, value in batches.items()
                        if isinstance(size, int) and isinstance(value, int) and size > 0 and value > 0)
    sizes = ", ".join(f"{size}×{value}" for size, value in sorted(batches.items(), reverse=True)
                      if isinstance(size, int) and isinstance(value, int) and value > 0) or "none"
    if not submitted:
        memory = "No inference measurement"
    elif snapshot["peak_mib"] is None:
        memory = "unavailable (no valid process reading on the inference GPU)"
    else:
        memory = (f"peak sampled process GPU memory: {snapshot['peak_mib']:.1f} MiB "
                  f"({snapshot['samples']} valid samples, {snapshot['interval_seconds']:.2f} s interval, "
                  "includes process-resident allocations)")
    lines = ["Run report", f"Run scope: {snapshot['scope']}", f"Vision backend: {actual_backend}"]
    if requested_backend and requested_backend != actual_backend:
        lines.append(f"Requested backend: {requested_backend}")
    if selection is not None or resolved_engine is not None:
        lines.append(f"Engine selection: {selection if selection is not None else 'Default engine'}")
    if actual_backend == "CLIP ViT-H/14":
        lines.append("TensorRT engine: not applicable")
    elif resolved_engine:
        lines.append(f"TensorRT engine: {resolved_engine}")
    if actual_backend == "CLIP ViT-H/14":
        lines.append("TensorRT capacity: not applicable")
    elif capacity is not None:
        lines.append(f"Capacity: {capacity}")
    tensor_rt = actual_backend != "CLIP ViT-H/14"
    lines.extend([f"Photos discovered: {counts.get('discovered', 0)}", f"Accepted photos: {counts.get('accepted', 0)}",
                  f"Skipped photos: {counts.get('skipped', 0)}", f"Submitted photos: {submitted}",
                  f"Rejected vectors: {counts.get('rejected', 0)}",
                  f"Calls: {calls if tensor_rt else 'not applicable'}",
                  f"Batch sizes: {sizes if tensor_rt else 'not applicable'}",
                  f"GPU memory: {memory}"])
    return "\n".join(lines)
