"""Checks each ddgs search engine on its own and writes what came back to out/diag_search.txt."""
import json, time, traceback
from pathlib import Path
import ddgs
from ddgs import DDGS
out = Path(__file__).parent / "out" / "diag_search.txt"
lines = [f"ddgs {getattr(ddgs, '__version__', '?')}"]
for backend in ["auto", "bing", "brave", "duckduckgo", "google", "mojeek", "yahoo", "yandex", "wikipedia"]:
    t = time.time()
    try:
        raw = DDGS(timeout=10).text("python latest version", max_results=5, backend=backend)
        first = raw[0] if raw else None
        lines.append(f"{backend}: {len(raw or [])} results in {time.time()-t:.1f}s; keys={list(first.keys()) if first else None}; first={json.dumps(first)[:200] if first else None}")
    except Exception as e:
        lines.append(f"{backend}: ERROR {type(e).__name__}: {str(e)[:200]} ({time.time()-t:.1f}s)")
out.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
