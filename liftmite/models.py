"""Models the setup can download, which ones fit this computer, and the download itself.

Every entry is a Q4_K_M GGUF file from Hugging Face. The sizes are the exact file sizes, so a
finished download can be checked. Only Qwen3 4B has been tested with liftmite so far
(see evals/); the others are offered because they are good small models in December 2026.
"""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .hardware import GB, Hardware

USER_AGENT = "liftmite-setup/0.1"


@dataclass(frozen=True)
class ModelChoice:
    key: str
    name: str
    repo: str
    file: str
    size: int            # bytes of the .gguf file
    note: str            # one line shown in the list
    tested: bool = False
    overhead: int = int(1.5 * GB)   # memory beyond the file: context cache and buffers at 16k tokens

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/main/{self.file}?download=true"

    @property
    def memory_needed(self) -> int:
        return self.size + self.overhead


CATALOG: list[ModelChoice] = [
    ModelChoice("qwen3-4b", "Qwen3 4B", "unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf", 2_497_281_312,
                "tested with liftmite · fast · good with tools", tested=True),
    ModelChoice("qwen3.5-4b", "Qwen3.5 4B", "unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf", 2_740_937_888,
                "newer Qwen at the same size · not tested with liftmite yet"),
    ModelChoice("qwen3.5-2b", "Qwen3.5 2B", "unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-Q4_K_M.gguf", 1_280_835_840,
                "smallest · for 8 GB computers · weaker at multi-step tasks"),
    ModelChoice("qwen3-8b", "Qwen3 8B", "unsloth/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf", 5_027_784_512,
                "smarter · about half the speed of 4B"),
    ModelChoice("qwen3.5-9b", "Qwen3.5 9B", "unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf", 5_680_522_464,
                "newer and smarter · about half the speed of 4B"),
    ModelChoice("gemma-4-e4b", "Gemma 4 E4B", "unsloth/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q4_K_M.gguf",
                4_977_171_584, "Google's small model · not tested with liftmite yet"),
    ModelChoice("qwen3.5-35b-a3b", "Qwen3.5 35B-A3B", "unsloth/Qwen3.5-35B-A3B-GGUF", "Qwen3.5-35B-A3B-Q4_K_M.gguf",
                22_016_023_168, "large but quick (only 3B active) · for 32 GB or more",
                overhead=int(2.5 * GB)),
]


@dataclass
class Option:
    model: ModelChoice
    fits: bool
    recommended: bool
    reason: str          # why it does not fit, or empty


def options(hw: Hardware) -> list[Option]:
    """Every catalog model, marked as fitting or not, with one recommended."""
    budget = hw.model_memory()
    result = []
    for model in CATALOG:
        reason = ""
        if model.memory_needed > budget:
            reason = f"needs about {model.memory_needed / GB:.0f} GB of free memory"
        elif hw.disk_free and model.size + GB > hw.disk_free:
            reason = f"needs {model.size / GB:.1f} GB of free disk"
        result.append(Option(model, fits=not reason, recommended=False, reason=reason))
    fitting = [o for o in result if o.fits]
    if fitting:
        # The tested model is the default; on a small computer the largest model that fits.
        pick = next((o for o in fitting if o.model.tested), None) or max(fitting, key=lambda o: o.model.size)
        pick.recommended = True
    return result


def human(size: float) -> str:
    return f"{size / GB:.1f} GB" if size >= GB / 10 else f"{size / 1024 / 1024:.0f} MB"


@dataclass
class Progress:
    done: int
    total: int
    speed: float         # bytes per second over the last few seconds

    @property
    def fraction(self) -> float:
        return self.done / self.total if self.total else 0.0

    @property
    def eta(self) -> str:
        if self.speed <= 0:
            return ""
        seconds = (self.total - self.done) / self.speed
        return f"{seconds / 60:.0f} min left" if seconds >= 90 else f"{seconds:.0f} s left"


class DownloadError(Exception):
    pass


def download(model: ModelChoice, folder: Path, on_progress: Callable[[Progress], None],
             should_stop: Callable[[], bool], opener: Optional[Callable] = None) -> Path:
    """Download the model into folder, resuming a .part file left by an earlier try.

    Returns the finished file. Raises DownloadError when it fails or is stopped; the .part file
    stays, so the next try continues where this one ended."""
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / model.file
    if target.is_file() and target.stat().st_size == model.size:
        on_progress(Progress(model.size, model.size, 0))
        return target
    part = folder / (model.file + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > model.size:
        part.unlink()
        have = 0
    request = urllib.request.Request(model.url, headers={"User-Agent": USER_AGENT})
    if have:
        request.add_header("Range", f"bytes={have}-")
    open_url = opener or urllib.request.urlopen
    try:
        response = open_url(request, timeout=30)
    except Exception as error:  # network errors come in many types
        raise DownloadError(f"could not reach Hugging Face: {error}") from error
    with response:
        if have and getattr(response, "status", 200) != 206:
            have = 0  # the server ignored the range request: start over
        mode = "ab" if have else "wb"
        done = have
        window: list[tuple[float, int]] = [(time.monotonic(), done)]
        last_report = 0.0
        with open(part, mode) as out:
            while True:
                if should_stop():
                    raise DownloadError("stopped; the next try continues where this one ended")
                try:
                    chunk = response.read(1024 * 1024)
                except Exception as error:
                    raise DownloadError(f"the download broke off: {error}") from error
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                now = time.monotonic()
                if now - last_report > 0.25:
                    window.append((now, done))
                    window = [w for w in window if now - w[0] <= 5] or window[-1:]
                    span = now - window[0][0]
                    speed = (done - window[0][1]) / span if span > 0 else 0.0
                    on_progress(Progress(done, model.size, speed))
                    last_report = now
    if done != model.size:
        raise DownloadError(f"the file is {human(done)} but should be {human(model.size)}; try again")
    part.replace(target)
    on_progress(Progress(model.size, model.size, 0))
    return target
