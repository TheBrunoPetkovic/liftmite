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
    "write": ["write_file", "make_folder"],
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
        "write", "create", "make", "save", "new file", "add to", "append", "note down", "edit", "change the",
        "napravi", "napiš", "napis", "kreir", "stvori", "spremi", "zapiš", "zapis", "dodaj", "uredi",
        "promijeni", "izmijeni", "novi file", "nova datoteka", "novu datoteku",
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

        missing = [t for n, t in REGISTRY.items() if n not in CORE and n not in self._index]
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


def route(request: str, embedder: Optional[EmbeddingRouter] = None) -> Route:
    """Keywords first; with an embedder, tools that are close in meaning are added on top."""
    keyword = select_tools(request)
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
    result.tools = [tool for name, tool in REGISTRY.items() if name in names]
    return result


def _matches(stem: str, text: str) -> bool:
    """Short word stems must start a word ("fer" matches "FER" and "ferweb", not "prefer")."""
    if len(stem) <= 4 and stem.isalnum():
        return re.search(r"\b" + re.escape(stem), text) is not None
    return stem in text


def select_tools(request: str) -> list[Tool]:
    """The tools to offer for this request, in registry order."""
    text = f" {request.lower()} "
    names = set(CORE)
    for group, stems in KEYWORDS.items():
        if any(_matches(stem, text) for stem in stems):
            names.update(GROUPS[group])
    return [tool for name, tool in REGISTRY.items() if name in names]


def all_tools() -> list[Tool]:
    return list(REGISTRY.values())
