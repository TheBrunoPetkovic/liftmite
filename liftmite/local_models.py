"""Finds the models already on this computer, for /model.

llama-server runs GGUF files, so those are what can be picked: loose .gguf files in the usual
folders (liftmite's own, Hugging Face, llama.cpp, LM Studio) and models pulled with Ollama, which
are GGUF files under another name. MLX models and Strata packs are listed too, but only to say why
they cannot be used.
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Optional

from .config import Config
from .hardware import GB

NOT_CHAT_NAMES = ("embed", "rerank", "mmproj", "engram", "ngram", "-ple-", "mtp-")   # helper files, not models to chat with
NOT_CHAT_ARCHS = ("bert", "clip", "t5encoder")
OVERHEAD = int(1.5 * GB)        # context cache and buffers at 16k tokens
# Qwen4 has a large n-gram table that llama-server reads from disk when told to (see server.plan),
# so that part of the file does not count as memory. About 11.5 GB in the common GGUF files.
ON_DISK = {"qwen4": 11_500_000_000}

_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}  # GGUF value types


@dataclass
class LocalModel:
    path: Path
    name: str
    size: int                # bytes, all parts of a split model together
    source: str              # where it was found, e.g. "LM Studio"
    arch: str = ""
    problem: str = ""        # set when llama-server cannot run it
    experts: int = 0         # more than 0 for mixture-of-experts models

    @property
    def memory_needed(self) -> int:
        on_disk = next((n for prefix, n in ON_DISK.items() if self.arch.startswith(prefix)), 0)
        return max(self.size - on_disk, self.size // 3) + OVERHEAD


def _string(f: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", f.read(8))
    if length > 1_000_000:
        raise ValueError("not a GGUF string")
    return f.read(length).decode("utf-8", "replace")


def _skip(f: BinaryIO, kind: int) -> None:
    if kind == 8:
        _string(f)
    elif kind == 9:
        inner, count = struct.unpack("<IQ", f.read(12))
        if inner in _SIZES:
            f.seek(_SIZES[inner] * count, 1)
        else:
            for _ in range(count):
                _skip(f, inner)
    else:
        f.seek(_SIZES[kind], 1)


def gguf_header(path: Path) -> Optional[tuple[str, int]]:
    """(architecture, number of experts) from a GGUF file; None when it is not a readable GGUF."""
    arch, experts = "", 0
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            _, _, count = struct.unpack("<IQQ", f.read(20))
            for _ in range(min(count, 200)):
                key = _string(f)
                (kind,) = struct.unpack("<I", f.read(4))
                if key == "general.architecture" and kind == 8:
                    arch = _string(f)
                elif arch and key == f"{arch}.expert_count" and kind == 4:
                    (experts,) = struct.unpack("<I", f.read(4))
                    break
                elif key.startswith("tokenizer."):
                    break  # the model's own settings come before the (long) tokenizer lists
                else:
                    _skip(f, kind)
            return arch, experts
    except (OSError, ValueError, KeyError, struct.error):
        return None


def _source(path: Path) -> str:
    text = str(path)
    if ".lmstudio" in text or "lm-studio" in text:
        return "LM Studio"
    if "huggingface" in text:
        return "Hugging Face"
    if "llama.cpp" in text:
        return "llama.cpp"
    folder = path.parent
    for part in path.parents:  # models--org--name/snapshots/<hash>/file: name the folder above it
        if part.name.startswith("models--"):
            folder = part.parent
    home = Path.home()
    return "~/" + str(folder.relative_to(home)) if folder.is_relative_to(home) else str(folder)


def _size(path: Path) -> int:
    """File size; for name-00001-of-00003.gguf, of all the parts."""
    match = re.search(r"-00001-of-(\d{5})\.gguf$", path.name)
    parts = [path]
    if match:
        parts = list(path.parent.glob(path.name.replace("-00001-of-", "-*-of-")))
    return sum(p.stat().st_size for p in parts)


def describe(path: Path, source: str = "", name: str = "") -> LocalModel:
    header = gguf_header(path)
    clean = re.sub(r"(-00001-of-\d{5})?\.gguf$", "", path.name, flags=re.IGNORECASE)
    return LocalModel(path, name or clean, _size(path), source or _source(path), header[0] if header else "",
                      "" if header else "not a readable GGUF file", header[1] if header else 0)


def _gguf_files(folder: Path) -> list[LocalModel]:
    found = []
    for path in sorted(folder.rglob("*.gguf")):
        name = path.name.lower()
        if any(word in name for word in NOT_CHAT_NAMES) or ("-of-" in name and "-00001-of-" not in name):
            continue
        if path.is_file():
            model = describe(path)
            if "Strata" in path.parts and "metal" in path.parts and not model.problem:
                continue  # the half of a Strata model its setup converts; the .strata file stands for it
            found.append(model)
    return found


def _ollama(root: Path) -> list[LocalModel]:
    found = []
    manifests = root / "manifests"
    for manifest in sorted(p for p in manifests.rglob("*") if p.is_file()):
        try:
            layers = json.loads(manifest.read_text(encoding="utf-8")).get("layers") or []
        except (OSError, ValueError, AttributeError):
            continue
        for layer in layers:
            if layer.get("mediaType") != "application/vnd.ollama.image.model":
                continue
            blob = root / "blobs" / str(layer.get("digest", "")).replace(":", "-")
            name = f"{manifest.parent.name}:{manifest.name}"
            if blob.is_file() and not any(word in name for word in NOT_CHAT_NAMES):
                found.append(describe(blob, "Ollama", name))
    return found


def _mlx(folder: Path) -> list[LocalModel]:
    found = {}
    for path in folder.rglob("*.safetensors"):
        if "mlx" not in str(path).lower() or not path.is_file():
            continue
        name = path.parent.name
        for part in path.parents:
            if part.name.startswith("models--"):
                name = part.name.split("--")[-1]
        model = found.setdefault(path.parent, LocalModel(path.parent, name, 0, _source(path), "",
                                                         "MLX format; llama-server needs GGUF"))
        model.size += path.stat().st_size
    return list(found.values())


def _strata(folder: Path) -> list[LocalModel]:
    return [LocalModel(p, p.stem, p.stat().st_size, "Strata", "", "runs in Strata: type /backend")
            for p in sorted(folder.rglob("*.strata")) if p.is_file()]


def find_all(folders: list[Path]) -> list[LocalModel]:
    """Every model found, usable ones first, each file once."""
    models: list[LocalModel] = []
    for folder in folders:
        if folder.is_dir():
            for finder in (_gguf_files, _mlx, _strata):
                try:
                    models += finder(folder)
                except OSError:
                    pass
    ollama = Path.home() / ".ollama" / "models"
    if ollama.is_dir():
        try:
            models += _ollama(ollama)
        except OSError:
            pass
    unique, seen = [], set()
    for model in models:
        real = model.path.resolve()
        if real not in seen and not any(word in model.arch for word in NOT_CHAT_ARCHS):
            seen.add(real)
            unique.append(model)
    return sorted(unique, key=lambda m: (bool(m.problem), m.size))
