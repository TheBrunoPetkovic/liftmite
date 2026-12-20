"""The browser the agent uses, in a thread of its own.

Engines:
  lightpanda  a headless browser built for agents: megabytes of memory instead of gigabytes,
              no window. Used by default.
  chromium    a real Chromium (from Playwright) with a profile in ~/.liftmite/browser-profile
              that remembers logins. Used when Lightpanda cannot load a page, for sites you
              logged in to, and for the visible login window.

Playwright's objects may only be used from the thread that created them, while every agent task
runs in a new worker thread. So all browser work happens in one dedicated thread, and the tools
send it jobs.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import urllib.parse
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Callable, Optional

from .snapshot import SNAPSHOT_JS, Snapshot

PROFILE_DIR = Path.home() / ".liftmite" / "browser-profile"
LOGINS_FILE = Path.home() / ".liftmite" / "browser-logins.json"
REPO_BROWSERS = Path(__file__).resolve().parents[2] / ".browsers"  # where install.sh puts Chromium

LOAD_TIMEOUT = 20000   # ms for a page to load
SETTLE_TIMEOUT = 2500  # ms to wait for the network to calm down after loading

os.environ.setdefault("LIGHTPANDA_DISABLE_TELEMETRY", "true")
if REPO_BROWSERS.is_dir():
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(REPO_BROWSERS))


class BrowserError(Exception):
    pass


def _domain(url: str) -> str:
    host = urllib.parse.urlparse(url).hostname or ""
    return host[4:] if host.startswith("www.") else host


class BrowserService:
    def __init__(self, engine: str = "auto") -> None:
        self.engine_setting = engine          # auto | lightpanda | chromium
        self._jobs: "queue.Queue[tuple[Callable, Future]]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        # Everything below lives in the browser thread.
        self._pw = None
        self._lp_server = None
        self._lp_browser = None
        self._lp_context = None
        self._cr_context = None
        self.page = None
        self.engine = None                    # the engine of the current page
        self.snapshot: Optional[Snapshot] = None
        self.history: list[str] = []
        self.logins: set[str] = set()
        try:
            self.logins = set(json.loads(LOGINS_FILE.read_text()))
        except (OSError, ValueError):
            pass

    # --- thread plumbing

    def _run(self) -> None:
        while True:
            job, future = self._jobs.get()
            if job is None:
                break
            try:
                future.set_result(job())
            except BaseException as exc:  # handed back to the caller
                future.set_exception(exc)
        self._shutdown()

    def call(self, job: Callable[[], Any], timeout: float = 120) -> Any:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run, name="liftmite-browser", daemon=True)
            self._thread.start()
        future: Future = Future()
        self._jobs.put((job, future))
        return future.result(timeout=timeout)

    def close(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            future: Future = Future()
            self._jobs.put((None, future))
            self._thread.join(timeout=10)

    # --- engines (browser thread only)

    def _playwright(self):
        if self._pw is None:
            try:
                from playwright.sync_api import sync_playwright
            except ImportError as exc:
                raise BrowserError("Playwright is not installed; run install.sh again") from exc
            self._pw = sync_playwright().start()
        return self._pw

    def _lightpanda_page(self):
        if self._lp_context is None:
            try:
                from lightpanda import CDPServer
            except ImportError as exc:
                raise BrowserError("Lightpanda is not installed; run install.sh again") from exc
            self._lp_server = CDPServer()
            self._lp_browser = self._playwright().chromium.connect_over_cdp(self._lp_server.ws_endpoint)
            self._lp_context = self._lp_browser.new_context()
        return self._lp_context.new_page()

    def _chromium_context(self, headless: bool = True):
        if self._cr_context is None:
            PROFILE_DIR.mkdir(parents=True, exist_ok=True)
            try:
                self._cr_context = self._playwright().chromium.launch_persistent_context(
                    str(PROFILE_DIR), headless=headless, viewport={"width": 1280, "height": 900})
            except Exception as exc:
                raise BrowserError("Chromium is not available (run install.sh to download it): "
                                   f"{str(exc).splitlines()[0]}") from exc
        return self._cr_context

    def _chromium_page(self, headless: bool = True):
        context = self._chromium_context(headless)
        return context.pages[0] if context.pages else context.new_page()

    def _close_page(self) -> None:
        if self.page is not None and self.engine == "lightpanda":
            try:
                self.page.close()
            except Exception:
                pass
        self.page = None

    def _choose_engine(self, url: str) -> str:
        if self.engine_setting in ("lightpanda", "chromium"):
            return self.engine_setting
        return "chromium" if _domain(url) in self.logins else "lightpanda"

    def _load(self, url: str, engine: str) -> Snapshot:
        page = self._lightpanda_page() if engine == "lightpanda" else self._chromium_page()
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=LOAD_TIMEOUT)
            try:
                page.wait_for_load_state("networkidle", timeout=SETTLE_TIMEOUT)
            except Exception:
                pass
            snap = self._take(page)
        except Exception:
            if engine == "lightpanda":
                try:
                    page.close()
                except Exception:
                    pass
            raise
        if self.page is not None and self.page is not page:
            self._close_page()
        self.page, self.engine = page, engine
        return snap

    def _take(self, page) -> Snapshot:
        data = page.evaluate(SNAPSHOT_JS)
        snap = Snapshot(data.get("title", ""), data.get("url", page.url), data.get("items", []), data.get("text", ""))
        self.snapshot = snap
        return snap

    def _refresh_after_action(self) -> Snapshot:
        try:
            self.page.wait_for_load_state("domcontentloaded", timeout=LOAD_TIMEOUT)
            self.page.wait_for_load_state("networkidle", timeout=SETTLE_TIMEOUT)
        except Exception:
            pass
        return self._take(self.page)

    # --- what the tools call

    def open(self, url: str) -> Snapshot:
        if not urllib.parse.urlparse(url).scheme:
            url = "https://" + url
        def job():
            engine = self._choose_engine(url)
            try:
                snap = self._load(url, engine)
                # A page with no text and nothing to click usually means Lightpanda could not run it.
                if engine == "lightpanda" and self.engine_setting == "auto" and not snap.text and not snap.items:
                    raise BrowserError("empty page")
            except Exception as exc:
                first = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
                network = any(m in first for m in ("net::ERR", "ERR_NAME", "ERR_CONNECTION", "Connection refused",
                                                   "CouldntConnect", "CouldntResolve", "UnknownHost"))
                if engine != "lightpanda" or self.engine_setting != "auto" or network:
                    raise BrowserError(f"could not open {url}: {first}") from exc
                try:
                    snap = self._load(url, "chromium")
                except Exception as exc2:
                    second = str(exc2).splitlines()[0]
                    if isinstance(exc2, BrowserError) and "not available" in second:
                        raise BrowserError(f"could not open {url}: {first} (the Chromium fallback is not installed)") from exc
                    raise BrowserError(f"could not open {url}: {second}") from exc2
            self.history.append(snap.url)
            return snap
        return self.call(job)

    def click(self, n: int) -> Snapshot:
        def job():
            self._need_page()
            item = self.snapshot.item(n) if self.snapshot else None
            if item is None:
                raise BrowserError(f"there is no element [{n}] on this page")
            href = item.get("href") or ""
            if item["kind"] == "link" and href.startswith("http"):
                return self._follow(href)
            locator = self.page.locator(f'[data-lm="{n}"]')
            try:
                locator.click(timeout=5000)
            except Exception:
                self.page.evaluate(f'() => document.querySelector(\'[data-lm="{n}"]\').click()')
            snap = self._refresh_after_action()
            if not self.history or self.history[-1] != snap.url:
                self.history.append(snap.url)
            return snap
        return self.call(job)

    def _follow(self, href: str) -> Snapshot:
        engine = self._choose_engine(href) if self.engine_setting == "auto" and self.engine == "lightpanda" else self.engine
        snap = self._load(href, engine)
        self.history.append(snap.url)
        return snap

    def type_text(self, n: int, text: str, submit: bool) -> Snapshot:
        def job():
            self._need_page()
            item = self.snapshot.item(n) if self.snapshot else None
            if item is None:
                raise BrowserError(f"there is no element [{n}] on this page")
            locator = self.page.locator(f'[data-lm="{n}"]')
            locator.fill(text, timeout=5000)
            if submit:
                locator.press("Enter")
            snap = self._refresh_after_action()
            if submit and (not self.history or self.history[-1] != snap.url):
                self.history.append(snap.url)
            return snap
        return self.call(job)

    def back(self) -> Snapshot:
        def job():
            self._need_page()
            if len(self.history) < 2:
                raise BrowserError("there is no earlier page to go back to")
            self.history.pop()
            previous = self.history.pop()
            snap = self._load(previous, self.engine or "lightpanda")
            self.history.append(snap.url)
            return snap
        return self.call(job)

    def current(self) -> Snapshot:
        def job():
            self._need_page()
            return self.snapshot
        return self.call(job)

    def _need_page(self) -> None:
        if self.page is None or self.snapshot is None:
            raise BrowserError("no page is open yet; use open_page first")

    # --- login in a visible window

    def start_login(self, url: str) -> None:
        def job():
            if self._cr_context is not None:
                self._cr_context.close()
                self._cr_context = None
            if self.engine == "chromium":
                self.page = None
            page = self._chromium_page(headless=False)
            page.goto(url if urllib.parse.urlparse(url).scheme else "https://" + url, timeout=LOAD_TIMEOUT)
            return None
        self.call(job)

    def finish_login(self) -> Snapshot:
        def job():
            context = self._cr_context
            page = context.pages[0] if context and context.pages else None
            url = page.url if page else ""
            if context is not None:
                context.close()  # the profile keeps the cookies
            self._cr_context = None
            if url:
                self.logins.add(_domain(url))
                try:
                    LOGINS_FILE.write_text(json.dumps(sorted(self.logins)))
                except OSError:
                    pass
            self.page = None
            snap = self._load(url, "chromium") if url else None
            if snap:
                self.history.append(snap.url)
            return snap
        return self.call(job)

    def _shutdown(self) -> None:
        for close in (lambda: self._cr_context and self._cr_context.close(),
                      lambda: self._lp_browser and self._lp_browser.close(),
                      lambda: self._lp_server and self._lp_server.close(),
                      lambda: self._pw and self._pw.stop()):
            try:
                close()
            except Exception:
                pass


_SERVICE: Optional[BrowserService] = None


def get_browser(engine: str = "auto") -> BrowserService:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = BrowserService(engine)
    return _SERVICE


def shutdown_browser() -> None:
    if _SERVICE is not None:
        _SERVICE.close()
