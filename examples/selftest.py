#!/usr/bin/env python3
"""colab-fleet round-trip check — reports the remote runtime and writes a result JSON.

  gpu_submit(".../examples/selftest.py", accel="cpu", outputs="/content/selftest.json")
  # GPU check: accel="t4"  (prints the CUDA device name when a free T4 is available)

Self-contained (stdlib only, no deps) -> also runs via ephemeral `colab run`.
"""
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor


def _busy(n: int) -> int:
    """Tiny load to demonstrate CPU-core parallelism."""
    s = 0
    for i in range(2_000_000):
        s += (i * n) % 7
    return s


def detect_gpu() -> dict:
    info = {"cuda": False, "device": None, "how": None}
    try:
        import torch  # noqa
        if torch.cuda.is_available():
            info.update(cuda=True, device=torch.cuda.get_device_name(0), how="torch")
            return info
    except Exception:
        pass
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20)
        if out.returncode == 0 and out.stdout.strip():
            info.update(cuda=True, device=out.stdout.strip().splitlines()[0], how="nvidia-smi")
    except Exception:
        pass
    return info


def main() -> int:
    ncpu = os.cpu_count() or 1
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=ncpu) as ex:
        results = list(ex.map(_busy, range(ncpu * 2)))
    par_secs = round(time.time() - t0, 2)

    report = {
        "ok": True,
        "argv": sys.argv,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": ncpu,
        "parallel_tasks": len(results),
        "parallel_secs": par_secs,
        "gpu": detect_gpu(),
    }
    try:
        import psutil  # preinstalled on Colab
        report["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        pass

    print(json.dumps(report, ensure_ascii=False, indent=2))
    out = "/content/selftest.json"
    try:
        with open(out, "w") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"[selftest] wrote {out}")
    except Exception as e:
        print(f"[selftest] write skipped: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
