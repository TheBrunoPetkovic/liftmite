"""Turns the model's answer (light Markdown) into styled terminal text."""

from __future__ import annotations

import re
from urllib.parse import urlparse

from rich.style import Style
from rich.text import Text

from . import theme as C

_MD_LINK = r"\[[^\]\n]+\]\(https?://[^\s)]+\)"
_URL = r"https?://[^\s)<>\]\"']+"
_INLINE = re.compile(rf"({_MD_LINK}|\*\*[^*\n]+\*\*|`[^`\n]+`|{_URL})")
_MD_PARTS = re.compile(r"^\[([^\]\n]+)\]\((https?://[^\s)]+)\)$")


def link_style(url: str) -> Style:
    """Teal, underlined and clickable: a click opens the address in the default browser.
    A full-screen app takes the mouse, so the terminal's own link detection does not work here."""
    safe = url.replace("'", "%27").replace("\\", "%5C")
    return Style(color=C.TEAL, underline=True, meta={"@click": f"app.open_link('{safe}')"})


def _link(text: str, url: str) -> Text:
    out = Text()
    out.append(text, style=link_style(url))
    host = urlparse(url).hostname or ""
    if text.strip() != url and host and host not in text:
        out.append(f" ({host.removeprefix('www.')})", style=C.DIM)
    return out


def _inline(line: str, base: str) -> Text:
    out = Text()
    for part in _INLINE.split(line):
        if not part:
            continue
        md = _MD_PARTS.match(part)
        if md:
            out.append_text(_link(md.group(1), md.group(2)))
        elif part.startswith("http://") or part.startswith("https://"):
            url = part.rstrip(".,;:!?")  # a full stop after an address is not part of it
            out.append_text(_link(url, url))
            if len(url) < len(part):
                out.append(part[len(url):], style=base)
        elif part.startswith("**") and part.endswith("**") and len(part) > 4:
            out.append(part[2:-2], style=f"bold {base}")
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            out.append(part[1:-1], style=C.CODE)
        else:
            out.append(part, style=base)
    return out


def render_text(text: str, base: str = C.STRONG) -> Text:
    """Bold for **text**, tan for `code`, bold headings, bullets for list items, clickable links."""
    lines = []
    in_code = False
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            lines.append(Text("  " + line, style=C.CODE))
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading:
            lines.append(_inline(heading.group(2), f"bold {base}"))
            continue
        bullet = re.match(r"^(\s*)[-*]\s+(.*)$", line)
        if bullet:
            indent = " " * len(bullet.group(1))
            lines.append(Text(indent + "• ", style=C.GRAY) + _inline(bullet.group(2), base))
            continue
        lines.append(_inline(line, base))
    return Text("\n").join(lines)
