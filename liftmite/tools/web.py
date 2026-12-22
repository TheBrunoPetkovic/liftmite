"""Tools for the web: search, open pages, read them, click, type, go back, and log in.

Pages are shown to the model as a compact snapshot (web/snapshot.py), never as HTML."""

from __future__ import annotations

from ..web.browser import BrowserError, get_browser
from ..web.search import SearchError, web_search as _search
from .base import READ_ONLY, WRITES, ToolResult, Workspace, tool

ENGINE = {"name": "auto"}  # set from the config at startup


def _browser():
    return get_browser(ENGINE["name"])


BOT_CHECK = ("This page is a bot check (a CAPTCHA or \"are you human\" test) at {url}. liftmite does not "
             "solve these, so do not click anything on it. Try a different site, or tell the user.")


def _page_result(snap, verb: str = "Opened") -> ToolResult:
    if snap.is_bot_check:
        return ToolResult(False, BOT_CHECK.format(url=snap.url), "bot check")
    return ToolResult(True, snap.render(1), snap.summary())


def _item(n: int):
    snap = _browser().snapshot
    return snap.item(n) if snap else None


@tool(risk=READ_ONLY, group="web", limits={"query": {"maxLength": 200}})
def web_search(ws: Workspace, query: str) -> ToolResult:
    """Search the web. Returns titles, addresses and short descriptions of the top results; open one with open_page."""
    try:
        results = _search(query)
    except SearchError as error:
        return ToolResult(False, f"Error: web search did not work right now ({error}). Do not retry the same "
                                 "search; open a site you know with open_page instead, or tell the user.",
                          "search failed")
    lines = [f'Results for "{query}":']
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {r['title']}\n   {r['url']}" + (f"\n   {r['snippet'][:200]}" if r["snippet"] else ""))
    return ToolResult(True, "\n".join(lines), f"{len(results)} results")


@tool(risk=READ_ONLY, group="web", limits={"url": {"maxLength": 500}})
def open_page(ws: Workspace, url: str) -> ToolResult:
    """Open a web page by its address. For YouTube searches open https://www.youtube.com/results?search_query=WORDS."""
    try:
        snap = _browser().open(url)
    except BrowserError as error:
        return ToolResult(False, f"Error: {error}.", "could not open")
    return _page_result(snap)


@tool(risk=READ_ONLY, group="web", main_arg="part", limits={"part": {"minimum": 1, "maximum": 50}})
def read_page(ws: Workspace, part: int = 1) -> ToolResult:
    """Show the current page again, or its next part (more text and elements) with part=2, 3, ..."""
    try:
        snap = _browser().current()
    except BrowserError as error:
        return ToolResult(False, f"Error: {error}.", "no page")
    return ToolResult(True, snap.render(part), f"part {part} of {max(snap.text_parts, snap.element_parts)}")


def _click_risk(ws: Workspace, element: int) -> str:
    item = _item(element)
    return WRITES if item and item.get("submits") else READ_ONLY


def _click_describe(ws: Workspace, element: int) -> str:
    item = _item(element)
    snap = _browser().snapshot
    if not item:
        return f"Clicks element [{element}]."
    where = f' on "{snap.title[:50]}"' if snap else ""
    return f'Clicks the {item["kind"]} "{item["label"]}"{where}. This may send a form.'


def _click_display(element: int) -> str:
    item = _item(element)
    return f'[{element}] "{item["label"][:40]}"' if item else f"[{element}]"


@tool(risk=READ_ONLY, group="web", risk_for=_click_risk, describe_risk=_click_describe, display=_click_display)
def click(ws: Workspace, element: int) -> ToolResult:
    """Click a link or button on the current page by its number."""
    try:
        snap = _browser().click(element)
    except BrowserError as error:
        return ToolResult(False, f"Error: {error}.", "could not click")
    except Exception as error:
        return ToolResult(False, f"Error: clicking [{element}] did not work: {str(error).splitlines()[0]}.", "could not click")
    return _page_result(snap)


def _type_risk(ws: Workspace, element: int, text: str, submit: bool = False) -> str:
    item = _item(element)
    if not submit or (item and item["kind"] == "search box"):
        return READ_ONLY
    return WRITES


def _type_describe(ws: Workspace, element: int, text: str, submit: bool = False) -> str:
    item = _item(element)
    name = f'{item["kind"]} "{item["label"]}"' if item else f"element [{element}]"
    return f'Types "{text[:60]}" into the {name}' + (" and submits it." if submit else ".")


def _type_display(element: int, text: str, submit: bool = False) -> str:
    return f'[{element}] "{text[:40]}"' + (" ⏎" if submit else "")


@tool(risk=READ_ONLY, group="web", risk_for=_type_risk, describe_risk=_type_describe, display=_type_display,
      limits={"text": {"maxLength": 500}})
def type_text(ws: Workspace, element: int, text: str, submit: bool = False) -> ToolResult:
    """Type text into a box on the current page by its number; submit=true presses Enter afterwards (for searching)."""
    item = _item(element)
    if item and item["kind"] == "password box":
        return ToolResult(False, "Error: never type passwords. Use login so the user types it themselves.", "refused")
    try:
        snap = _browser().type_text(element, text, submit)
    except BrowserError as error:
        return ToolResult(False, f"Error: {error}.", "could not type")
    except Exception as error:
        return ToolResult(False, f"Error: typing into [{element}] did not work: {str(error).splitlines()[0]}.", "could not type")
    return _page_result(snap)


@tool(risk=READ_ONLY, group="web")
def go_back(ws: Workspace) -> ToolResult:
    """Go back to the previous page."""
    try:
        snap = _browser().back()
    except BrowserError as error:
        return ToolResult(False, f"Error: {error}.", "cannot go back")
    return _page_result(snap)


@tool(risk=WRITES, group="web", limits={"url": {"maxLength": 500}},
      describe_risk=lambda ws, url: f"Opens a browser window at {url} so you can log in yourself. liftmite never sees your password.")
def login(ws: Workspace, url: str) -> ToolResult:
    """Open a visible browser window so the user can log in to a site themselves; afterwards the agent can use the site."""
    browser = _browser()
    try:
        browser.start_login(url)
    except BrowserError as error:
        return ToolResult(False, f"Error: {error}.", "could not open the login window")
    reply = ws.ask(f"I opened a browser window at {url}. Log in there, then come back here.",
                   ["Done, I am logged in", "Cancel"]) if ws.ask else "done"
    if reply is None or reply.strip().lower() in ("", "cancel", "no", "ne", "stop"):
        try:
            browser.finish_login()
        except Exception:
            pass
        return ToolResult(False, "The user did not log in.", "login cancelled")
    try:
        snap = browser.finish_login()
    except BrowserError as error:
        return ToolResult(False, f"Error: {error}.", "login failed")
    if snap is None:
        return ToolResult(False, "Error: the login window was closed before the page loaded.", "login failed")
    return ToolResult(True, "The user logged in. The site now opens with their login.\n" + snap.render(1), "logged in")
