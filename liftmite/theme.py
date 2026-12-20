"""Colors of the default "Mascot" palette and small text helpers shared by the UI."""

from __future__ import annotations

from rich.text import Text

BG = "#0d1117"          # screen background
TEXT = "#c9d1d9"        # normal text
STRONG = "#e6edf3"      # message text
DIM = "#484f58"         # hints, separators, placeholders
GRAY = "#8b949e"        # secondary text, model name
USER_BORDER = "#6b5d48"
USER_PILL = "#e0bf94"   # tan, from the mascot's boxes
AGENT_BORDER = "#25604f"
AGENT_PILL = "#9fe1cb"  # teal, from the mascot
ACCENT = "#5dcaa5"      # checkmarks, cursor prompt
TEAL = "#1d9e75"
CODE = "#e0bf94"        # file names and inline code
INPUT_BORDER = "#3d8f78"
BAR_BG = "#161b22"
TRACK = "#30363d"
WARN = "#e0a94a"
DANGER = "#f0857a"
MENU_SELECTED = "#123a30"

NERD_LEFT = "\ue0b6"    # rounded pill ends from Nerd Fonts (Powerline extra symbols)
NERD_RIGHT = "\ue0b4"


def pill(label: str, color: str, caps: str = "flat", fg: str = BG) -> Text:
    """A colored label like "you" or "liftmite" drawn as a pill."""
    if caps == "nerd":
        return Text.assemble(
            (NERD_LEFT, color),
            (label, f"bold {fg} on {color}"),
            (NERD_RIGHT, color),
        )
    return Text.assemble((f" {label} ", f"bold {fg} on {color}"))
