"""Compact page snapshot: what the model sees of a web page.

Instead of HTML (hundreds of thousands of characters on big sites), the model gets the page
title, its address, a numbered list of the elements it can click or type into, and the main text
cut into parts:

    Page: FER - Kvantna računala
    URL: https://www.fer.unizg.hr/predmet/kvr
    Elements (use the number with click or type_text):
    [1] link "Pravila polaganja"
    [2] search box "Pretraži"
    Text (part 1 of 3):
    Predmet se održava u zimskom semestru ...

Each element gets a data-lm attribute in the page, so click(1) finds exactly that element again.
"""

from __future__ import annotations

from dataclasses import dataclass, field

MAX_ELEMENTS = 60     # elements shown per part
TEXT_PART = 1500      # characters of page text per part

SNAPSHOT_JS = r"""
() => {
  const visible = e => { try { return e.checkVisibility ? e.checkVisibility() : true; } catch (_) { return true; } };
  const clean = s => (s || "").replace(/\s+/g, " ").trim();
  document.querySelectorAll("[data-lm]").forEach(e => e.removeAttribute("data-lm"));
  const selector = 'a[href], button, input:not([type=hidden]), select, textarea, summary, [contenteditable="true"], ' +
                   '[role=button], [role=link], [role=tab], [role=menuitem], [role=checkbox], [role=option], [role=searchbox]';
  const inputKinds = {search: "search box", checkbox: "checkbox", radio: "radio button", submit: "button",
                      button: "button", email: "email box", password: "password box", number: "number box",
                      tel: "phone box", url: "address box", date: "date box", file: "file picker"};
  const items = [];
  const seen = new Set();
  let n = 0;
  for (const e of document.querySelectorAll(selector)) {
    if (!visible(e)) continue;
    const tag = e.tagName.toLowerCase();
    const role = e.getAttribute("role");
    let kind = tag === "a" ? "link" : tag === "select" ? "dropdown" : tag === "textarea" ? "text box"
             : tag === "input" ? (inputKinds[(e.type || "").toLowerCase()] || "text box")
             : role === "searchbox" ? "search box" : (role || "button");
    if (tag === "input" && (e.name === "q" || e.name === "search" || e.name === "search_query")) kind = "search box";
    let label = clean(e.getAttribute("aria-label")) || clean(e.innerText) || clean(e.value) ||
                clean(e.placeholder) || clean(e.title) || clean(e.alt);
    if (!label && tag === "a") { const img = e.querySelector("img"); if (img) label = clean(img.alt); }
    if (!label && tag === "input") label = clean(e.name) || "unnamed";
    if (!label) continue;
    const href = tag === "a" ? e.href : null;
    const key = kind + "|" + label + "|" + (href || "");
    if (seen.has(key)) continue;
    seen.add(key);
    n += 1;
    e.setAttribute("data-lm", String(n));
    const inForm = !!e.closest("form");
    items.push({n, kind, label: label.slice(0, 80), href,
                value: (tag === "input" || tag === "textarea") ? clean(e.value).slice(0, 60) : null,
                submits: (kind === "button" && inForm && (e.type === "submit" || tag === "button"))});
  }
  const root = document.querySelector("main, article, [role=main]") || document.body;
  let text = root ? (root.innerText || "") : "";
  text = text.replace(/[ \t]+/g, " ").replace(/\n\s*\n\s*\n+/g, "\n\n").trim();
  return {title: clean(document.title), url: location.href, items, text};
}
"""


BOT_CHECK_PHRASES = (
    "bots use duckduckgo", "select all squares", "verify you are human", "verify you are a human",
    "are you a robot", "i'm not a robot", "unusual traffic", "complete the security check",
    "checking your browser", "just a moment...", "enable javascript and cookies to continue",
    "press and hold", "captcha",
)


@dataclass
class Snapshot:
    title: str
    url: str
    items: list = field(default_factory=list)
    text: str = ""

    @property
    def text_parts(self) -> int:
        return max(1, -(-len(self.text) // TEXT_PART))

    @property
    def element_parts(self) -> int:
        return max(1, -(-len(self.items) // MAX_ELEMENTS))

    @property
    def is_bot_check(self) -> bool:
        """True for CAPTCHA and "are you human" pages. liftmite never tries to solve these."""
        sample = (self.title + " " + self.text[:3000]).lower()
        return any(phrase in sample for phrase in BOT_CHECK_PHRASES)

    def item(self, n: int):
        for item in self.items:
            if item["n"] == n:
                return item
        return None

    def render(self, part: int = 1) -> str:
        """The page as the model sees it. part=2, 3, ... shows the next elements and text."""
        lines = [f"Page: {self.title or '(no title)'}", f"URL: {self.url}"]
        chunk = self.items[(part - 1) * MAX_ELEMENTS: part * MAX_ELEMENTS]
        if chunk:
            lines.append("Elements (use the number with click or type_text):")
            for item in chunk:
                extra = f' (contains "{item["value"]}")' if item.get("value") else ""
                lines.append(f'[{item["n"]}] {item["kind"]} "{item["label"]}"{extra}')
            if part < self.element_parts:
                lines.append(f"... {len(self.items) - part * MAX_ELEMENTS} more elements: read_page(part={part + 1})")
        elif part == 1:
            lines.append("No clickable elements found.")
        text = self.text[(part - 1) * TEXT_PART: part * TEXT_PART].strip()
        if text:
            lines.append(f"Text (part {part} of {self.text_parts}):")
            lines.append(text)
            if part < self.text_parts:
                lines.append(f"[... more text: read_page(part={part + 1})]")
        elif part > 1 and not chunk:
            lines.append(f"There is no part {part}; the page has {max(self.text_parts, self.element_parts)} part(s).")
        return "\n".join(lines)

    def summary(self) -> str:
        return f'"{self.title[:50]}" · {len(self.items)} elements'
