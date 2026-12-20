"""Startup screen: the liftmite mascot and wordmark."""

from __future__ import annotations

from rich.text import Text

from . import theme as C

# Pixel art of the mascot: a teal mite carrying three boxes. One character per pixel;
# "." is empty. Two pixel rows become one terminal row using half-block characters.
MASCOT = [
    ".......OOOOtOOOOq.....",
    ".......ooootooooq.....",
    ".......ooootooooq.....",
    ".......ooootooooq.....",
    ".......ooootooooq.....",
    ".......ooootooooq.....",
    ".......ooootooooq.....",
    ".....OOOOOtOOOOq......",
    ".....oooootooooq......",
    ".....oooootooooq......",
    ".....oooootooooq......",
    ".....oooootooooq......",
    ".....oooootooooq......",
    ".....oooootooooq......",
    "......OOOOOtOOOOOq....",
    "......oooootoooooq....",
    "......oooootoooooq....",
    "......oooootoooooq....",
    "......oooootoooooq....",
    "......oooootoooooq....",
    "......oooootoooooq....",
    "......g.........g.....",
    ".......g.llllL.g......",
    ".......lWWlLWWLL......",
    ".......lWKLLKWLL......",
    "......lLLLLLLLLgg.....",
    ".......LLLmmLggg......",
    "......gLgLLLggggg.....",
    ".....g..gLggggg..g....",
    "....g..g.......g..g...",
]
PALETTE = {
    "o": "#c49a6c", "O": "#e0bf94", "q": "#9a7348", "t": "#e8d3b0",  # boxes
    "l": "#9fe1cb", "L": "#1d9e75", "g": "#085041",                  # mite
    "W": "#ffffff", "K": "#000000", "m": "#04342c",                  # eyes, mouth
}

WORDMARK = [
    "██╗     ██╗███████╗████████╗███╗   ███╗██╗████████╗███████╗",
    "██║     ██║██╔════╝╚══██╔══╝████╗ ████║██║╚══██╔══╝██╔════╝",
    "██║     ██║█████╗     ██║   ██╔████╔██║██║   ██║   █████╗  ",
    "██║     ██║██╔══╝     ██║   ██║╚██╔╝██║██║   ██║   ██╔══╝  ",
    "███████╗██║██║        ██║   ██║ ╚═╝ ██║██║   ██║   ███████╗",
    "╚══════╝╚═╝╚═╝        ╚═╝   ╚═╝     ╚═╝╚═╝   ╚═╝   ╚══════╝",
]
WORD_GRADIENT = ("#1d9e75", "#9fe1cb")
SHADOW_GRADIENT = ("#085041", "#0f6e56")
WIDTH = len(WORDMARK[0])


def _mix(a: str, b: str, t: float) -> str:
    ca = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    cb = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(ca, cb))


def _centered(line: Text) -> Text:
    pad = max(0, (WIDTH - line.cell_len) // 2)
    return Text(" " * pad) + line


def mascot_lines() -> list[Text]:
    rows = MASCOT + (["." * len(MASCOT[0])] if len(MASCOT) % 2 else [])
    lines = []
    for y in range(0, len(rows), 2):
        line = Text()
        for top, bottom in zip(rows[y], rows[y + 1]):
            if top == "." and bottom == ".":
                line.append(" ")
            elif bottom == ".":
                line.append("▀", style=PALETTE[top])
            elif top == ".":
                line.append("▄", style=PALETTE[bottom])
            elif top == bottom:
                line.append("█", style=PALETTE[top])
            else:
                line.append("▀", style=f"{PALETTE[top]} on {PALETTE[bottom]}")
        lines.append(_centered(line))
    return lines


def wordmark_lines() -> list[Text]:
    lines = []
    for row in WORDMARK:
        line = Text()
        for x, ch in enumerate(row):
            t = x / (WIDTH - 1)
            if ch == " ":
                line.append(" ")
            elif ch == "█":
                line.append(ch, style=_mix(*WORD_GRADIENT, t))
            else:
                line.append(ch, style=_mix(*SHADOW_GRADIENT, t))
        lines.append(line)
    return lines


def banner_text(version: str, model: str, status: str, online: bool | None) -> Text:
    """The whole startup screen as one block of text, WIDTH columns wide."""
    status_color = C.GRAY if online is None else (C.ACCENT if online else C.WARN)
    info = Text.assemble((f"v{version} · {model} · ", C.GRAY), (status, status_color))
    tips = Text("/help for commands · ctrl+c to stop · ctrl+d to quit", style=C.DIM)
    lines = mascot_lines() + [Text("")] + wordmark_lines() + [Text(""), _centered(info), _centered(tips)]
    out = Text("\n").join(lines)
    out.no_wrap = True
    out.overflow = "crop"
    return out
