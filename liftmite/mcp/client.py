"""A small MCP client: JSON-RPC 2.0 over stdio (a local program) or streamable HTTP (a URL).

Only what liftmite needs: initialize, list tools (with paging), call a tool, and answering the
few requests a server may send back (ping, roots/list). Synchronous on purpose: the agent loop
runs in a worker thread and calls tools one at a time.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

PROTOCOL_VERSION = "2025-06-18"
CLIENT_INFO = {"name": "liftmite", "version": "0.1.0"}
# Sent with every HTTP request. Without it urllib says "Python-urllib/3.x", which Cloudflare and
# similar firewalls often block (error 1010) before the server ever sees the token.
USER_AGENT = "liftmite/0.1.0 (MCP client; +https://github.com/TheBrunoPetkovic/liftmite)"


class MCPError(Exception):
    pass


class Transport:
    """Sends requests and notifications; subclasses handle the wire."""

    on_notification: Optional[Callable[[str, dict], None]] = None

    def request(self, method: str, params: Optional[dict], timeout: float) -> Any:
        raise NotImplementedError

    def notify(self, method: str, params: Optional[dict] = None) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass


class StdioTransport(Transport):
    """A server started as a child process; one JSON message per line on stdin and stdout."""

    def __init__(self, command: str, args: list[str], env: dict[str, str], cwd: Path, log_file: Path,
                 roots: list[dict]) -> None:
        self.roots = roots
        log_file.parent.mkdir(parents=True, exist_ok=True)
        self.log = open(log_file, "a", encoding="utf-8")
        try:
            self.process = subprocess.Popen(
                [command, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                env={**os.environ, **env}, cwd=str(cwd), text=True, encoding="utf-8", bufsize=1,
                start_new_session=True)
        except OSError as error:
            raise MCPError(f"could not start {command}: {error}") from error
        self.ids = itertools.count(1)
        self.pending: dict[int, tuple[threading.Event, dict]] = {}
        self.lock = threading.Lock()
        self.reader = threading.Thread(target=self._read, daemon=True, name="mcp-reader")
        self.reader.start()

    def _send(self, message: dict) -> None:
        line = json.dumps(message, ensure_ascii=False) + "\n"
        with self.lock:
            if self.process.poll() is not None:
                raise MCPError(f"the server stopped (exit code {self.process.returncode})")
            try:
                self.process.stdin.write(line)
                self.process.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as error:  # ValueError: the pipe was closed
                raise MCPError(f"the server stopped: {error}") from error

    def _read(self) -> None:
        for line in self.process.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except ValueError:
                self.log.write(f"[liftmite] not JSON on stdout: {line[:200]}\n")
                continue
            self._dispatch(message)
        for event, box in list(self.pending.values()):  # the server exited: wake everyone waiting
            box["error"] = {"message": "the server stopped"}
            event.set()

    def _dispatch(self, message: dict) -> None:
        if "method" in message and "id" in message:  # a request from the server
            self._answer(message)
        elif "method" in message:  # a notification
            if self.on_notification:
                self.on_notification(message["method"], message.get("params") or {})
        elif "id" in message:
            waiting = self.pending.pop(message["id"], None)
            if waiting:
                event, box = waiting
                box.update(message)
                event.set()

    def _answer(self, message: dict) -> None:
        method = message["method"]
        if method == "ping":
            reply = {"jsonrpc": "2.0", "id": message["id"], "result": {}}
        elif method == "roots/list":
            reply = {"jsonrpc": "2.0", "id": message["id"], "result": {"roots": self.roots}}
        else:
            reply = {"jsonrpc": "2.0", "id": message["id"],
                     "error": {"code": -32601, "message": f"liftmite does not support {method}"}}
        try:
            self._send(reply)
        except MCPError:
            pass

    def request(self, method: str, params: Optional[dict], timeout: float) -> Any:
        request_id = next(self.ids)
        event, box = threading.Event(), {}
        self.pending[request_id] = (event, box)
        message = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            message["params"] = params
        self._send(message)
        if not event.wait(timeout):
            self.pending.pop(request_id, None)
            try:
                self.notify("notifications/cancelled", {"requestId": request_id, "reason": "timeout"})
            except MCPError:
                pass
            raise MCPError(f"no answer to {method} within {timeout:.0f} s")
        if "error" in box:
            raise MCPError(box["error"].get("message", "error"))
        return box.get("result")

    def notify(self, method: str, params: Optional[dict] = None) -> None:
        message = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        self._send(message)

    def close(self) -> None:
        try:
            if self.process.poll() is None:
                self.process.stdin.close()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
        except OSError:
            pass
        self.log.close()


class HttpTransport(Transport):
    """A remote server over streamable HTTP: each message is a POST; the answer is JSON or an
    event stream (SSE) that carries it."""

    def __init__(self, url: str, headers: dict[str, str]) -> None:
        self.url = url
        self.headers = headers
        self.session: Optional[str] = None
        self.protocol: Optional[str] = None
        self.ids = itertools.count(1)

    def _post(self, message: dict, timeout: float):
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
                   "User-Agent": USER_AGENT, **self.headers}
        if self.session:
            headers["Mcp-Session-Id"] = self.session
        if self.protocol:
            headers["MCP-Protocol-Version"] = self.protocol
        request = urllib.request.Request(self.url, data=json.dumps(message).encode(), headers=headers,
                                         method="POST")
        try:
            return urllib.request.urlopen(request, timeout=timeout)
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", "replace")
            try:  # firewalls and many servers answer with JSON that has a readable title
                data = json.loads(body)
                detail = " ".join(str(data.get(k, "")) for k in ("title", "detail", "error", "message") if data.get(k))
            except (ValueError, AttributeError):
                detail = ""
            raise MCPError(f"HTTP {error.code} from {self.url}: {(detail or body)[:200]}") from error
        except OSError as error:
            raise MCPError(f"could not reach {self.url}: {error}") from error

    def request(self, method: str, params: Optional[dict], timeout: float) -> Any:
        request_id = next(self.ids)
        message = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            message["params"] = params
        with self._post(message, timeout) as response:
            session = response.headers.get("Mcp-Session-Id")
            if session:
                self.session = session
            kind = response.headers.get("Content-Type", "")
            if "text/event-stream" in kind:
                reply = self._from_stream(response, request_id)
            else:
                reply = json.loads(response.read().decode("utf-8") or "{}")
        if "error" in reply:
            raise MCPError(reply["error"].get("message", "error"))
        return reply.get("result")

    def _from_stream(self, response, request_id: int) -> dict:
        data: list[str] = []
        for raw in response:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if line.startswith("data:"):
                data.append(line[5:].lstrip())
            elif not line and data:
                try:
                    message = json.loads("\n".join(data))
                except ValueError:
                    message = {}
                data = []
                if message.get("id") == request_id and "method" not in message:
                    return message
                if "method" in message and "id" not in message and self.on_notification:
                    self.on_notification(message["method"], message.get("params") or {})
        raise MCPError("the server closed the stream without an answer")

    def notify(self, method: str, params: Optional[dict] = None) -> None:
        message = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        with self._post(message, 30):
            pass

    def close(self) -> None:
        if not self.session:
            return
        request = urllib.request.Request(self.url, method="DELETE",
                                         headers={"Mcp-Session-Id": self.session, "User-Agent": USER_AGENT,
                                                  **self.headers})
        try:
            urllib.request.urlopen(request, timeout=5).close()
        except OSError:
            pass


class MCPClient:
    """One connected server: its name, what it calls itself, and its tools."""

    def __init__(self, name: str, transport: Transport, timeout: float) -> None:
        self.name = name
        self.transport = transport
        self.timeout = timeout
        self.server_info: dict = {}
        self.instructions = ""
        self.tools_changed = False
        transport.on_notification = self._notification

    def _notification(self, method: str, params: dict) -> None:
        if method == "notifications/tools/list_changed":
            self.tools_changed = True

    def initialize(self, timeout: float) -> None:
        result = self.transport.request("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"roots": {"listChanged": False}},
            "clientInfo": CLIENT_INFO,
        }, timeout) or {}
        self.server_info = result.get("serverInfo") or {}
        self.instructions = result.get("instructions") or ""
        if isinstance(self.transport, HttpTransport):
            self.transport.protocol = result.get("protocolVersion") or PROTOCOL_VERSION
        self.transport.notify("notifications/initialized")

    def list_tools(self) -> list[dict]:
        tools, cursor = [], None
        for _ in range(50):  # paging, with a limit in case a server keeps returning a cursor
            result = self.transport.request("tools/list", {"cursor": cursor} if cursor else {}, self.timeout) or {}
            tools.extend(result.get("tools") or [])
            cursor = result.get("nextCursor")
            if not cursor:
                break
        self.tools_changed = False
        return tools

    def call_tool(self, name: str, arguments: dict) -> dict:
        return self.transport.request("tools/call", {"name": name, "arguments": arguments}, self.timeout) or {}

    def close(self) -> None:
        self.transport.close()
