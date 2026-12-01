# -*- coding: utf-8 -*-
"""DFY shared runtime: pick the ONNX Runtime device, CPU threads and worker processes from the hardware.

Shared by Cetus, UrsaMajor, Sextans and Fornax. The canonical copy is Sextans/src/dfy_runtime.py;
the other repositories carry byte-identical copies kept in sync by Sextans/tools/sync_shared.py.

Supported range: ThinkPad L480 class (4-core 8th-gen i5, UHD 620, 8 GB RAM) up to i9 HX laptops with an
RTX 5070 Laptop GPU (8 GB).
- GPU: DirectML on a discrete adapter with at least 4 GB of dedicated VRAM. Integrated GPUs stay on the CPU.
  Measured on an i5-8350U / UHD 620 (ORT-DirectML 1.24.4): CLIP ViT-L/14 1194 ms on 4 CPU threads vs 1768 ms
  on the iGPU; YOLO11s 263 ms vs 169 ms, but the iGPU needed 73 s to load the model.
- CPU threads: the performance cores (P-cores only on hybrid Intel CPUs), at most 8. Same machine:
  CLIP ViT-L 2029 / 1510 / 1194 ms and YOLO11s 314 / 271 / 263 ms with 2 / 3 / 4 threads.
  allow_spinning=0 leaves the second hyper-thread of each core free for the UI.
- Batching: per model (cpu_batch). ViT-L gains nothing from CPU batches (batch 4: 1389 ms/img); the int8
  ViT-B/32 does (batch 8: 54 vs 72 ms/img). The GPU takes up to 16 images per call.
- Memory arena: on for CLIP ViT-L (+32 MB for 10 % speed). Elsewhere on unless the machine has < 12 GB:
  YOLO11s keeps +265 MB in the arena for 12 % speed, which an 8 GB L480 running Sextans cannot spare.
- Wavelet processes: one per physical core, at most 12, limited by free RAM. Bit-identical to the serial run.
  On the 4-core L480, one 256 px region in exact (RGB) mode: 68.1 s serial, 25.1 s with 3 processes, 24.6 s
  with 4. The fast mode has only 7 jobs, so rounds matter: 16.4 s with 3 processes vs 8.4 s with 4.
- GPU self-check: before a GPU session is used it runs a fixed probe input and must match the CPU. The
  UHD 620 runs YOLO11s correctly (max |diff| 0.001) but returns a near-constant LLR of about +10.7 for the
  CLIP ViT-L detector at every optimisation level, so a driver bug would otherwise flag every photo as AI.
  A mismatch logs the difference and uses the CPU instead.
- Any GPU error falls back to the CPU and the work continues.
- onnxruntime-directml 1.24.4 (the last DirectML release) on the CPU vs the CPU-only onnxruntime 1.32,
  same L480, 4 threads: CLIP ViT-L 1229 vs 1217 ms, YOLO11s 228 vs 190 ms. The ~40 ms per YOLO image is
  the price for using a discrete GPU at all; Fornax (CPU only) keeps the CPU-only package.

Overrides (environment): DFY_DEVICE=auto|cpu|gpu, DFY_THREADS=<n>, DFY_WORKERS=<n>.
"""
import ctypes
import os
import struct
import sys
from functools import lru_cache
from pathlib import Path

MIN_VRAM_BYTES = int(3.5 * 1024 ** 3)       # "4 GB" cards report slightly less than 4 GiB
MAX_CPU_THREADS = 8
MAX_WORKERS = 12
WORKER_MB = 350                              # measured: 271 MB peak per process at 512 px exact


def _env_int(name):
    try:
        value = int(os.environ.get(name, ""))
    except ValueError:
        return None
    return value if value > 0 else None


@lru_cache(maxsize=1)
def cpu_topology():
    """Return (performance_cores, physical_cores, logical_processors)."""
    logical = os.cpu_count() or 1
    if sys.platform == "win32":
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            length = ctypes.c_ulong(0)
            kernel32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(length))  # 0 = RelationProcessorCore
            buffer = ctypes.create_string_buffer(length.value)
            if length.value and kernel32.GetLogicalProcessorInformationEx(0, buffer, ctypes.byref(length)):
                raw, offset, classes = buffer.raw, 0, []
                while offset + 10 <= length.value:
                    relation, size = struct.unpack_from("<II", raw, offset)
                    if size == 0:
                        break
                    if relation == 0:
                        classes.append(raw[offset + 9])          # PROCESSOR_RELATIONSHIP.EfficiencyClass
                    offset += size
                if classes:
                    return classes.count(max(classes)), len(classes), logical
        except (OSError, AttributeError, struct.error):
            pass
    physical = max(1, logical // 2)
    return physical, physical, logical


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def memory_mb():
    """Return (total, available) physical memory in MB, or (None, None) when unknown."""
    if sys.platform != "win32":
        return None, None
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    try:
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.ullTotalPhys // 2 ** 20, status.ullAvailPhys // 2 ** 20
    except (OSError, AttributeError):
        pass
    return None, None


def cpu_threads():
    """ONNX Runtime intra-op threads: performance cores, at most MAX_CPU_THREADS."""
    return _env_int("DFY_THREADS") or max(1, min(MAX_CPU_THREADS, cpu_topology()[0]))


def worker_processes(per_worker_mb=WORKER_MB):
    """Processes for the wavelet analysis: one per physical core, at most MAX_WORKERS, bounded by free RAM."""
    override = _env_int("DFY_WORKERS")
    if override:
        return override
    workers = min(MAX_WORKERS, cpu_topology()[1])
    available = memory_mb()[1]
    if available:
        workers = min(workers, int(available * 0.6) // per_worker_mb)
    return max(1, workers)


# ---------------------------------------------------------------- GPU (DXGI adapter list, no extra dependency)
class _GUID(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16), ("Data3", ctypes.c_uint16),
                ("Data4", ctypes.c_ubyte * 8)]


class _AdapterDesc1(ctypes.Structure):
    _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", ctypes.c_uint32),
                ("DeviceId", ctypes.c_uint32), ("SubSysId", ctypes.c_uint32), ("Revision", ctypes.c_uint32),
                ("DedicatedVideoMemory", ctypes.c_size_t), ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t), ("LuidLow", ctypes.c_uint32),
                ("LuidHigh", ctypes.c_int32), ("Flags", ctypes.c_uint32)]


def _com(obj, index, *argtypes):
    vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtable[index])


@lru_cache(maxsize=1)
def gpu_adapters():
    """[(dxgi_index, name, dedicated_vram_bytes)] of hardware adapters, in DXGI order (= DirectML device_id)."""
    if sys.platform != "win32":
        return []
    found = []
    try:
        dxgi = ctypes.WinDLL("dxgi")
        iid = _GUID(0x770AAE78, 0xF26F, 0x4DBA,                       # IID_IDXGIFactory1
                    (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
        factory = ctypes.c_void_p()
        if dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0 or not factory:
            return []
        try:
            enum_adapters1 = _com(factory, 12, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))
            index = 0
            while index < 16:
                adapter = ctypes.c_void_p()
                if enum_adapters1(factory, index, ctypes.byref(adapter)) != 0:
                    break                                              # DXGI_ERROR_NOT_FOUND
                try:
                    desc = _AdapterDesc1()
                    if _com(adapter, 10, ctypes.POINTER(_AdapterDesc1))(adapter, ctypes.byref(desc)) == 0 \
                            and not desc.Flags & 2:                    # skip DXGI_ADAPTER_FLAG_SOFTWARE
                        found.append((index, desc.Description.strip(), int(desc.DedicatedVideoMemory)))
                finally:
                    _com(adapter, 2)(adapter)                          # IUnknown::Release
                index += 1
        finally:
            _com(factory, 2)(factory)
    except (OSError, AttributeError, ValueError):
        return []
    return found


def _directml_available():
    try:
        import onnxruntime as ort
    except ImportError:
        return False
    return "DmlExecutionProvider" in ort.get_available_providers()


def preferred_gpu(allow_gpu=True):
    """(dxgi_index, name, vram) of the adapter to use, or None for the CPU."""
    mode = os.environ.get("DFY_DEVICE", "auto").strip().lower()
    if not allow_gpu or mode == "cpu" or not _directml_available():
        return None
    adapters = sorted(gpu_adapters(), key=lambda a: -a[2])
    if mode == "gpu":
        return adapters[0] if adapters else (0, "GPU", 0)
    return adapters[0] if adapters and adapters[0][2] >= MIN_VRAM_BYTES else None


# ---------------------------------------------------------------- sessions
class Model:
    """An ONNX Runtime session on the best available device, with automatic CPU fallback.

    allow_gpu=False keeps a model on the CPU (int8-quantised models run better there).
    cpu_batch / gpu_batch: images per inference call on each device; arena: None = automatic (module notes).
    verify: GPU self-check on probe_feeds(). "cpu" compares with a temporary CPU session (fine for small
    models); (expected, tolerance) compares the first output with a stored CPU result (large models);
    None skips the check.
    """

    def __init__(self, path, *, allow_gpu=True, cpu_batch=1, gpu_batch=16, arena=None, log=None, verify="cpu"):
        self.path = str(path)
        self.log = log or (lambda message: None)
        self.cpu_batch, self.gpu_batch = cpu_batch, gpu_batch
        total = memory_mb()[0]
        self.arena = arena if arena is not None else not (total is not None and total < 12 * 1024)
        self.session, gpu = None, preferred_gpu(allow_gpu)
        if gpu is not None:
            try:
                self.session = self._create(gpu)
                if verify is not None:
                    self._verify(verify)
                self.device = f"GPU · {gpu[1]} · DirectML"
            except Exception as error:  # noqa: BLE001 - any driver problem means: use the CPU
                self.session = None
                self.log(f"GPU（{gpu[1]}）不可用，改用 CPU：{error}")
        if self.session is None:
            self._use_cpu()

    @property
    def on_gpu(self):
        return self.session.get_providers()[0] == "DmlExecutionProvider"

    @property
    def batch(self):
        """Images per inference call on the current device."""
        return self.gpu_batch if self.on_gpu else self.cpu_batch

    def run_batched(self, output_name, input_name, arrays):
        """Run a list of (C,H,W) float32 arrays in device-sized batches; return the stacked first output."""
        import numpy as np
        parts = []
        for start in range(0, len(arrays), self.batch):
            feed = np.stack(arrays[start:start + self.batch])
            parts.append(self.run([output_name], {input_name: feed})[0])
        return np.concatenate(parts) if parts else np.zeros((0,))

    def _verify(self, verify):
        import numpy as np
        feeds = probe_feeds(self.session)
        if feeds is None:
            return
        got = self.session.run(None, feeds)[0]
        if verify == "cpu":
            expected, tolerance = self._create(None).run(None, feeds)[0], 1e-2
        else:
            expected, tolerance = np.asarray(verify[0], dtype=np.float32), verify[1]
        if not np.allclose(got, expected, rtol=tolerance, atol=tolerance):
            worst = np.abs(got.astype(np.float64) - expected).max() if np.isfinite(got).all() else float("inf")
            raise RuntimeError(f"自检结果和 CPU 不一致（最大差 {worst:.3g}）")

    def _use_cpu(self):
        self.session = self._create(None)
        self.device = f"CPU · {cpu_threads()} 线程"

    def _create(self, gpu):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.intra_op_num_threads = cpu_threads()
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")   # idle cores stay idle
        options.enable_cpu_mem_arena = self.arena
        if gpu is None:
            return ort.InferenceSession(self.path, options, providers=["CPUExecutionProvider"])
        options.enable_mem_pattern = False                                           # required by DirectML
        session = ort.InferenceSession(self.path, options, providers=[
            ("DmlExecutionProvider", {"device_id": gpu[0]}), "CPUExecutionProvider"])
        if session.get_providers()[0] != "DmlExecutionProvider":
            raise RuntimeError("DirectML provider did not load")
        return session

    def get_inputs(self):
        return self.session.get_inputs()

    def get_outputs(self):
        return self.session.get_outputs()

    def run(self, output_names, feeds):
        try:
            return self.session.run(output_names, feeds)
        except Exception as error:  # noqa: BLE001
            if not self.on_gpu:
                raise
            self.log(f"GPU 推理出错，改用 CPU 继续：{error}")
            self._use_cpu()
            return self.session.run(output_names, feeds)


def probe_feeds(session):
    """Deterministic, platform-independent inputs for the GPU self-check (dynamic dimensions = 1).

    Values are sin(0.7311·i) in [-1, 1]; a stored reference stays valid on every machine. None when an input
    is not float32 (no check)."""
    import numpy as np
    feeds = {}
    for spec in session.get_inputs():
        if spec.type != "tensor(float)":
            return None
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in spec.shape]
        count = int(np.prod(shape))
        feeds[spec.name] = np.sin(np.arange(count, dtype=np.float64) * 0.7311).astype(np.float32).reshape(shape)
    return feeds


def shared_model_dir(name):
    """Install-wide model store shared by several apps (the installers hard-link it into each app)."""
    root = os.environ.get("DFY_SHARED_MODELS") or Path.home() / "DFY" / "shared"
    return Path(root) / name


def describe():
    """One line for logs and the About box."""
    perf, physical, logical = cpu_topology()
    total = memory_mb()[0]
    gpus = ", ".join(f"{name} {vram / 2 ** 30:.0f} GB" if vram >= 2 ** 30 else f"{name}（核显）"
                     for _, name, vram in gpu_adapters()) or "无"
    return (f"CPU {physical} 核 / {logical} 线程（性能核 {perf}）· 内存 {total / 1024:.0f} GB · 显卡 {gpus}"
            if total else f"CPU {physical} 核 / {logical} 线程 · 显卡 {gpus}")
