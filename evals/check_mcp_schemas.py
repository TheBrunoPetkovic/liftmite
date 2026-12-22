"""Checks that llama-server accepts the JSON schemas of real MCP tools as a grammar.

liftmite forces every step into a JSON schema built from the offered tools. MCP servers bring
their own argument schemas (arrays, nested objects, enums), and if llama.cpp cannot turn one into
a grammar the whole step fails. This sends one step request per tool, using the schemas of the
official "everything" and "filesystem" reference servers saved in mcp_schema_samples.json, and
then one request with all of them together. Results go to out/mcp_schemas.txt.

    .venv/bin/python evals/check_mcp_schemas.py
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from liftmite.agent import action_schema  # noqa: E402
from liftmite.config import load_config  # noqa: E402
from liftmite.tools.base import Tool, ToolResult  # noqa: E402


def step(url: str, model: str, schema: dict) -> str:
    body = {"model": model, "max_tokens": 400, "temperature": 0,
            "messages": [{"role": "user", "content": "Pick any tool. Reply with the JSON action."}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "action", "schema": schema}},
            "chat_template_kwargs": {"enable_thinking": False}}
    request = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            reply = json.loads(response.read())
        text = reply["choices"][0]["message"]["content"]
        try:
            json.loads(text)
            return "ok"
        except ValueError:
            return "grammar accepted (reply cut short)"
    except urllib.error.HTTPError as error:
        return f"HTTP {error.code}: {error.read().decode('utf-8', 'replace')[:160]}"
    except Exception as error:
        return f"error: {error}"


def main() -> None:
    config = load_config()
    samples = json.loads((HERE / "mcp_schema_samples.json").read_text())
    tools = [Tool(name=n, description=s["description"], func=lambda ws, **a: ToolResult(True, "", ""),
                  risk="read-only", group="mcp", params=s["params"], required=s["required"])
             for n, s in samples.items()]
    lines = []
    for tool in tools:
        result = step(config.server_url, config.model, action_schema([tool]))
        lines.append(f"{tool.name}: {result}")
        print(lines[-1], flush=True)
    together = step(config.server_url, config.model, action_schema(tools, more_tools=True))
    lines.append(f"ALL {len(tools)} TOGETHER: {together}")
    print(lines[-1])
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    (out / "mcp_schemas.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
