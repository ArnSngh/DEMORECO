import ctypes
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def memory_mib() -> tuple[float, float]:
    if sys.platform == "win32":
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)
        psapi = ctypes.WinDLL("psapi.dll", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(counters), counters.cb
        )
        if not ok:
            raise OSError("GetProcessMemoryInfo failed.")
        return (
            counters.WorkingSetSize / 1024**2,
            counters.PeakWorkingSetSize / 1024**2,
        )

    status_path = Path("/proc/self/status")
    if status_path.exists():
        values = {}
        for line in status_path.read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                key, value, _unit = line.split()
                values[key.rstrip(":")] = int(value) / 1024
        return values["VmRSS"], values["VmHWM"]

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mib = peak / 1024 if platform.system() != "Darwin" else peak / 1024**2
    return peak_mib, peak_mib


def report(stage: str) -> None:
    current, peak = memory_mib()
    print(f"{stage}: current_rss_mib={current:.1f}; peak_rss_mib={peak:.1f}")


def main() -> None:
    probe_started = time.perf_counter()
    cpu_affinity_count = None
    if hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
        available_cpus = os.sched_getaffinity(0)
        if available_cpus:
            os.sched_setaffinity(0, {min(available_cpus)})
            cpu_affinity_count = 1
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app import create_app

    application = create_app(
        test_config={
            "DATABASE_URL": "postgresql://probe:probe@127.0.0.1:5432/probe",
            "GROQ_API_KEY": None,
            "SUPABASE_URL": None,
            "SUPABASE_PUBLISHABLE_KEY": None,
            "SUPABASE_ANON_KEY": None,
            "TMDB_API_KEY": None,
            "TMDB_API_READ_ACCESS_TOKEN": None,
        }
    )
    embedding_service = application.extensions[
        "semantic_search_service"
    ].embedding_service
    report("app_initialized")

    load_started = time.perf_counter()
    embedding_service.warmup()
    loaded_at = time.perf_counter()
    report("model_loaded")

    vector = embedding_service.embed_query(
        "A thoughtful science fiction story about a distant planet"
    )
    finished_at = time.perf_counter()
    report("one_inference_complete")
    cache_root = Path(
        os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")
    )
    cache_bytes = 0
    seen_files = set()
    for path in cache_root.rglob("*"):
        if not path.is_file():
            continue
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino)
        if identity not in seen_files:
            seen_files.add(identity)
            cache_bytes += stat.st_size
    cache_mib = cache_bytes / 1024**2
    if os.getenv("VERCEL"):
        if not cache_root.resolve().is_relative_to(Path("/tmp").resolve()):
            raise RuntimeError("VERCEL model cache is not located under /tmp.")
    print(f"model_cache_mib={cache_mib:.1f}; cache_limit_mib=500")
    if cache_mib > 500:
        raise RuntimeError("Hugging Face model cache exceeds Vercel /tmp capacity.")
    print(
        f"python={platform.python_version()}; "
        f"platform={platform.platform()}; "
        f"cpu_count={os.cpu_count()}; "
        f"cpu_affinity_count={cpu_affinity_count}; "
        f"model_load_seconds={loaded_at - load_started:.2f}; "
        f"inference_seconds={finished_at - loaded_at:.2f}; "
        f"probe_total_seconds={time.perf_counter() - probe_started:.2f}; "
        f"vector_dimension={len(vector)}"
    )


if __name__ == "__main__":
    main()
