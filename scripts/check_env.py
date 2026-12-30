"""Check that the Python environment is ready for the project.

Run from the repo root:  .venv\\Scripts\\python scripts\\check_env.py
Exit code 0 means everything needed is in place.
"""
from __future__ import annotations

import importlib
import platform
import shutil
import subprocess
import sys

PACKAGES = [
    "numpy", "pandas", "polars", "pyarrow", "yaml", "tqdm", "requests", "holidays",
    "pygeohash", "scipy", "sklearn", "lightgbm", "matplotlib", "folium", "osmnx",
    "geopandas", "shapely", "networkx", "pytest", "streamlit",
]

problems: list[str] = []


def ok(label: str, value: str) -> None:
    print(f"[OK]   {label:<22} {value}")


def bad(label: str, value: str) -> None:
    print(f"[HATA] {label:<22} {value}")
    problems.append(label)


def check_mps(torch) -> None:  # noqa: ANN001
    """Apple Silicon has no CUDA: PyTorch uses the GPU through Metal (MPS)."""
    ok("torch", f"{torch.__version__} (macOS, MPS)")
    if not torch.backends.mps.is_available():
        bad("mps", "torch.backends.mps.is_available() = False")
        return
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                          capture_output=True, text=True).stdout.strip() or platform.machine()
    rec = getattr(torch.mps, "recommended_max_memory", lambda: 0)() / 1024**3
    ok("gpu", f"{chip} (MPS), onerilen bellek siniri {rec:.1f} GB")
    x = torch.randn(2048, 2048, device="mps")
    y = (x @ x).sum().item()
    torch.mps.synchronize()
    ok("gpu matmul (mps)", f"calisti ({y:.1f})")


def main() -> int:
    print("Python ve sistem")
    v = sys.version_info
    (ok if (v.major, v.minor) == (3, 12) else bad)("python", platform.python_version())
    (ok if sys.prefix != sys.base_prefix else bad)("virtualenv", sys.prefix)

    if shutil.which("git"):
        out = subprocess.run(["git", "--version"], capture_output=True, text=True).stdout.strip()
        ok("git", out)
    else:
        bad("git", "bulunamadi")

    if shutil.which("nvidia-smi"):
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True,
        ).stdout.strip()
        ok("nvidia-smi", q)
    elif sys.platform == "darwin":
        ok("nvidia-smi", "macOS: gerekmiyor (Apple GPU, MPS)")
    else:
        bad("nvidia-smi", "bulunamadi: NVIDIA surucusunu kur")

    print("\nPaketler")
    for name in PACKAGES:
        try:
            mod = importlib.import_module(name)
            ok(name, getattr(mod, "__version__", "?"))
        except Exception as exc:  # noqa: BLE001
            bad(name, f"import edilemedi: {exc}")

    print("\nPyTorch ve GPU")
    try:
        import torch

        if sys.platform == "darwin":
            check_mps(torch)
        else:
            ok("torch", f"{torch.__version__} (CUDA build {torch.version.cuda})")
            if not torch.cuda.is_available():
                bad("cuda", "torch.cuda.is_available() = False (CPU surumu kurulmus olabilir)")
            else:
                name = torch.cuda.get_device_name(0)
                cap = torch.cuda.get_device_capability(0)
                mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
                ok("gpu", f"{name}, capability {cap[0]}.{cap[1]}, {mem:.1f} GB")
                arch = torch.cuda.get_arch_list()
                if cap >= (12, 0) and not any(a.startswith("sm_12") for a in arch):
                    bad("arch", f"bu torch surumu sm_120 icermiyor: {arch}. CUDA 12.8+ surumunu kur")
                x = torch.randn(2048, 2048, device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = (x @ x).float().sum().item()
                torch.cuda.synchronize()
                ok("gpu matmul + amp", f"calisti ({y:.1f})")
    except ImportError:
        bad("torch", "kurulu degil")
    except Exception as exc:  # noqa: BLE001
        bad("gpu test", str(exc))

    print()
    if problems:
        print(f"{len(problems)} sorun var: {', '.join(problems)}")
        return 1
    print("Her sey hazir.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
