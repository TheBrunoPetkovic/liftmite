"""Tool router: show the model only the tools a request is likely to need.

Small models choose better between 4 options than between 14, and every tool description costs
tokens on every step. The router is deliberately simple and deterministic: a few core tools are
always offered, and other groups are added when the request contains words that point to them
(English and Croatian stems). If the model still needs something else, it can choose
"more_tools" and gets every tool for the rest of the task.

Optional second layer (/tool_embeddings): an embedding model compares the request with each
tool's description and example requests, and adds the tools whose meaning is close, even when no
keyword matched ("očisti desktop od starih slika" -> delete_file, move_file). Keywords stay as the
first layer; embeddings only add tools, never remove them.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Optional

from .base import REGISTRY, Tool

CORE = ["list_files", "read_file", "find_files"]

GROUPS: dict[str, list[str]] = {
    "search": ["search_text", "file_info", "folder_size", "folder_tree"],
    "write": ["edit_file", "write_file", "make_folder"],
    "manage": ["move_file", "copy_file", "delete_file", "make_folder"],
    "web": ["web_search", "open_page", "read_page", "click", "type_text", "go_back", "login"],
}

# Lowercase stems; a group is offered when any of them appears in the request.
KEYWORDS: dict[str, list[str]] = {
    "search": [
        "search", "grep", "contain", "mention", "occur", "where is the word", "size", "how big", "space",
        "larg", "biggest", "tree", "structure", "lines", "words", "count", "info", "modified", "changed",
        "traž", "traz", "pretraž", "pretraz", "sadrž", "sadrz", "spominj", "pojavlj", "velič", "velic",
        "koliko", "mjesta", "prostor", "najveć", "najvec", "struktur", "stablo", "redak", "redaka", "red ", "riječ",
        "rijec", "promijenjen", "izmijenjen",
    ],
    "write": [
        "write", "create", "make", "save", "new file", "add to", "append", "note down", "edit", "change ", "replace", "update", "correct ", "fix", "insert", "rewrite",
        "napravi", "napiš", "napis", "kreir", "stvori", "spremi", "zapiš", "zapis", "dodaj", "uredi",
        "promijeni", "izmijeni", "zamijeni", "ažurir", "azurir", "ispravi", "popravi", "ubaci", "dopiš", "dopis", "prepravi", "novi file", "nova datoteka", "novu datoteku",
    ],
    "manage": [
        "delete", "remove", "trash", "move", "rename", "copy", "duplicate", "organize", "organise", "clean",
        "obriš", "obris", "izbriš", "izbris", "makni", "ukloni", "premjest", "preseli", "preimen", "kopir",
        "dupli", "organiz", "posloži", "slozi", "počisti", "pocisti", "smeće", "smece",
    ],
    "web": [
        "http", "www.", ".com", ".hr", ".org", ".net", ".io", "web", "internet", "online", "google", "website",
        "site", "page", "link", "url", "youtube", "video", "news", "weather", "wikipedia", "github", "reddit",
        "look up", "browse", "price of", "latest", "today", "log in", "login", "sign in",
        "stranic", "na netu", "internetu", "pretraži internet", "potraži na", "vijesti", "prognoz", "cijena",
        "fer", "faks", "fakultet", "predmet", "studomat", "merlin", "prijavi se", "ulogiraj", "danas", "najnovij",
    ],
}


# Example requests per tool, for the embedding router (English and Croatian).
EXAMPLES: dict[str, list[str]] = {
    "edit_file": ["change the title in my notes", "add milk to the shopping list", "fix the typo in this file",
                  "promijeni datum u bilješkama", "dodaj kruh na popis", "ispravi grešku u datoteci"],
    "write_file": ["write a file with this text", "create a new note", "save this to a file",
                   "napiši ovo u datoteku", "napravi novi dokument s popisom", "spremi bilješku"],
    "make_folder": ["create a new folder", "make a directory for the project", "napravi novu mapu",
                    "stvori folder za slike"],
    "move_file": ["move this file into that folder", "rename the report", "put the photos in one folder",
                  "premjesti datoteku u drugu mapu", "preimenuj dokument", "posloži slike u mapu"],
    "copy_file": ["make a copy of this file", "duplicate the folder", "back up the document",
                  "kopiraj datoteku", "napravi kopiju mape"],
    "delete_file": ["delete this file", "remove old screenshots", "clean up the desktop", "throw away the duplicates",
                    "obriši datoteku", "očisti desktop od starih slika", "makni nepotrebne fileove"],
    "search_text": ["which files mention this word", "find where this text appears", "search inside my notes",
                    "u kojim datotekama se spominje", "pronađi tekst u dokumentima", "gdje piše ova riječ"],
    "file_info": ["how many lines does this file have", "when was the file last changed", "how big is this file",
                  "koliko redaka ima datoteka", "kad je datoteka zadnji put mijenjana", "koliko je velik ovaj file"],
    "folder_size": ["how much space does this folder use", "what takes up the most space", "biggest files",
                    "koliko mjesta zauzima mapa", "što zauzima najviše prostora", "najveće datoteke"],
    "folder_tree": ["show the structure of this project", "what is inside these folders", "overview of the folder",
                    "pokaži strukturu mape", "kako izgleda organizacija foldera", "pregled podmapa"],
}

QUERY_INSTRUCTION = "Instruct: Given a user request to a file assistant, retrieve the tools needed to do it\nQuery:"


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class EmbeddingRouter:
    """Scores tools by meaning. Tool texts are embedded once per session and kept in memory."""

    def __init__(self, server_url: str, threshold: float = 0.5, top_k: int = 4) -> None:
        self.server_url = server_url
        self.threshold = threshold
        self.top_k = top_k
        self._index: dict[str, list[list[float]]] = {}

    def _texts(self, tool: Tool) -> list[str]:
        return [f"{tool.name}: {tool.description}"] + EXAMPLES.get(tool.name, [])

    def ensure_index(self) -> None:
        from ..llm import embed

        missing = [t for n, t in list(REGISTRY.items()) if n not in CORE and n not in self._index]
        if not missing:
            return
        texts, owners = [], []
        for tool in missing:
            for text in self._texts(tool):
                texts.append(text)
                owners.append(tool.name)
        vectors = embed(self.server_url, texts)
        for name, vector in zip(owners, vectors):
            self._index.setdefault(name, []).append(vector)

    def scores(self, request: str) -> dict[str, float]:
        from ..llm import embed

        self.ensure_index()
        query = embed(self.server_url, [f"{QUERY_INSTRUCTION} {request}"])[0]
        return {name: max(_cosine(query, v) for v in vectors) for name, vectors in self._index.items()}

    def pick(self, scores: dict[str, float]) -> list[str]:
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return [name for name, score in ranked[: self.top_k] if score >= self.threshold]


@dataclass
class Route:
    tools: list[Tool]
    keyword_tools: list[str]
    embedding_tools: list[str] = field(default_factory=list)
    scores: dict = field(default_factory=dict)
    error: Optional[str] = None

    def as_log(self) -> dict:
        return {"tools": [t.name for t in self.tools], "keywords": self.keyword_tools,
                "embeddings": self.embedding_tools,
                "scores": {k: round(v, 3) for k, v in sorted(self.scores.items(), key=lambda kv: -kv[1])},
                "error": self.error}


def route(request: str, embedder: Optional[EmbeddingRouter] = None, also_apps: tuple[str, ...] = ()) -> Route:
    """Keywords first; with an embedder, tools that are close in meaning are added on top."""
    keyword = select_tools(request, also_apps)
    names = {t.name for t in keyword}
    result = Route(keyword, [t.name for t in keyword if t.name not in CORE])
    if embedder is None:
        return result
    try:
        result.scores = embedder.scores(request)
    except Exception as error:  # the embedding server is optional; fall back to keywords
        result.error = str(error)
        return result
    result.embedding_tools = [n for n in embedder.pick(result.scores) if n not in names]
    names.update(result.embedding_tools)
    result.tools = [tool for name, tool in list(REGISTRY.items()) if name in names]
    return result


def _matches(stem: str, text: str) -> bool:
    """Short word stems must start a word ("fer" matches "FER" and "ferweb", not "prefer")."""
    if len(stem) <= 4 and stem.isalnum():
        return re.search(r"\b" + re.escape(stem), text) is not None
    return stem in text


# An app (MCP server) can bring dozens of tools. A small model chooses badly from a long list, and
# every tool costs prompt tokens on every step, so a big app offers only the tools that fit the request.
MAX_APP_TOOLS = 6
STOPWORDS = {"the", "and", "for", "with", "what", "how", "many", "much", "show", "tell", "give", "look", "find",
             "get", "list", "all", "my", "me", "is", "are", "was", "this", "that", "from", "into", "about", "can",
             "you", "please", "current", "now", "today", "in", "of", "to", "a", "an", "do", "i", "it", "at", "on"}


def _stems(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9čćžšđ]+", text.lower())
    return {w[:5] for w in words if len(w) >= 3 and w not in STOPWORDS}


def narrow_app_tools(request: str, group: str) -> list[str]:
    """The few tools of a big app that fit the request, plus the list tools that supply the ids
    they need (a tool taking project_id gets the tool that lists projects)."""
    names = GROUPS.get(group, [])
    tools = [REGISTRY[n] for n in names if n in REGISTRY]
    if len(tools) <= MAX_APP_TOOLS:
        return [t.name for t in tools]
    server = group.split(":", 1)[1]
    server_word = re.sub(r"[^a-z0-9]+", "", server.lower())
    # The app's own name says which app, not which tool ("revenuecat" must not count as "revenue").
    request_words = [w for w in re.findall(r"[a-z0-9čćžšđ]+", request.lower()) if not w.startswith(server_word)]
    wanted = _stems(" ".join(request_words))
    scored = []
    for index, tool in enumerate(tools):
        short = tool.name.removeprefix(re.sub(r"[^a-z0-9_]+", "_", server.lower()) + "_")
        name_stems = _stems(short.replace("_", " "))
        description = re.sub(r"^\[[^\]]*\]\s*", "", tool.description)[:300]
        description = re.sub(re.escape(server), " ", description, flags=re.IGNORECASE)
        score = 3 * len(wanted & name_stems) + len(wanted & _stems(description))
        scored.append((score, index, tool))
    picked = [t for score, _, t in sorted(scored, key=lambda x: (-x[0], x[1])) if score > 0][:MAX_APP_TOOLS]

    def lister(param: str):
        thing = param[:-3] if param.endswith("_id") else param
        for tool in tools:
            short = tool.name.split("_", 1)[-1] if "_" in tool.name else tool.name
            if re.fullmatch(rf"(.*_)?list_{re.escape(thing)}s?", tool.name) or short in (f"list_{thing}s", f"list_{thing}"):
                return tool
        return None

    if not picked:  # nothing matched: offer the tools that list things, a good place to start
        picked = [t for t in tools if "list" in t.name and not t.required][:MAX_APP_TOOLS]
    for tool in list(picked):
        for param in tool.required:
            if param.endswith("_id"):
                helper = lister(param)
                if helper and helper not in picked:
                    picked.append(helper)
    return [t.name for t in picked]


def select_tools(request: str, also_apps: tuple[str, ...] = ()) -> list[Tool]:
    """The tools to offer for this request, in registry order. also_apps: MCP servers to offer
    even if the request does not name them (the app used in the previous request)."""
    text = f" {request.lower()} "
    names = set(CORE)
    for group, stems in list(KEYWORDS.items()):  # a copy: MCP servers add groups while liftmite runs
        if any(_matches(stem, text) for stem in stems) or group in {f"mcp:{a}" for a in also_apps}:
            if group.startswith("mcp:"):
                names.update(narrow_app_tools(request, group))
            else:
                names.update(GROUPS.get(group, []))
    return [tool for name, tool in list(REGISTRY.items()) if name in names]


def hidden_app_tools(offered: list[Tool]) -> dict[str, list[str]]:
    """For each big app with some tools offered: its other tools, by name. The model sees these
    names and can ask for any of them with pick_tools, so narrowing never hides a tool for good."""
    shown = {t.name for t in offered}
    apps = {getattr(t, "mcp_server", None) for t in offered} - {None}
    hidden = {}
    for app in apps:
        rest = [n for n in GROUPS.get(f"mcp:{app}", []) if n not in shown and n in REGISTRY]
        if rest:
            hidden[app] = rest
    return hidden


def all_tools() -> list[Tool]:
    return list(list(REGISTRY.values()))
