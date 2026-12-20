"""What this computer has: memory, chip, graphics card and free disk. Used by the setup to pick models."""

from __future__ import annotations

import ctypes
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

GB = 1024 ** 3


@dataclass
class Hardware:
    system: str              # "Darwin", "Linux", "Windows"
    chip: str                # "Apple M2", "AMD Ryzen 7 5800X", …
    memory: int              # bytes of RAM (unified memory on Apple Silicon)
    gpu: str = ""            # a separate graphics card, if one was found
    gpu_memory: int = 0      # its memory in bytes
    disk_free: int = 0       # free bytes where models are stored

    @property
    def apple_silicon(self) -> bool:
        return self.system == "Darwin" and platform.machine() == "arm64"

    def model_memory(self) -> int:
        """Bytes a model may use and still leave the computer usable.

        Apple Silicon and plain CPUs share the RAM with everything else, so a quarter of it
        (at least 4 GB) stays free for the system and other apps. A separate NVIDIA card is
        used on its own, minus about 1 GB for the screen and the cache."""
        if self.gpu_memory:
            return max(0, self.gpu_memory - GB)
        return max(0, self.memory - max(4 * GB, self.memory // 4))

    def summary(self) -> str:
        parts = [self.chip or platform.machine(), f"{self.memory / GB:.0f} GB memory"]
        if self.gpu:
            parts.append(f"{self.gpu} ({self.gpu_memory / GB:.0f} GB)")
        if self.disk_free:
            parts.append(f"{self.disk_free / GB:.0f} GB free on disk")
        return " · ".join(parts)


def _run(*command: str) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _memory() -> int:
    system = platform.system()
    if system == "Darwin":
        value = _run("sysctl", "-n", "hw.memsize")
        return int(value) if value.isdigit() else 0
    if system == "Linux":
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
        except (OSError, ValueError):
            return 0
    if system == "Windows":
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                        ("avail", ctypes.c_ulonglong), ("page_total", ctypes.c_ulonglong),
                        ("page_avail", ctypes.c_ulonglong), ("virt_total", ctypes.c_ulonglong),
                        ("virt_avail", ctypes.c_ulonglong), ("ext", ctypes.c_ulonglong)]
        status = Status()
        status.length = ctypes.sizeof(Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
            return int(status.total)
    return 0


def _chip() -> str:
    system = platform.system()
    if system == "Darwin":
        return _run("sysctl", "-n", "machdep.cpu.brand_string")
    if system == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor()


def _nvidia() -> tuple[str, int]:
    if not shutil.which("nvidia-smi"):
        return "", 0
    line = _run("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits").splitlines()
    if not line:
        return "", 0
    try:
        name, mib = [part.strip() for part in line[0].split(",")]
        return name, int(float(mib)) * 1024 * 1024
    except ValueError:
        return "", 0


def detect(models_dir: Optional[Path] = None) -> Hardware:
    gpu, gpu_memory = ("", 0) if platform.system() == "Darwin" else _nvidia()
    where = models_dir if models_dir and models_dir.exists() else Path.home()
    try:
        free = shutil.disk_usage(where).free
    except OSError:
        free = 0
    return Hardware(system=platform.system(), chip=_chip(), memory=_memory(), gpu=gpu,
                    gpu_memory=gpu_memory, disk_free=free)
