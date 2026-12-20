<p align="center">
  <img src="assets/logo.svg" alt="liftmite" width="520">
</p>

<p align="center">
  A local-first agent harness that helps small LLMs (4–8B, running on your own computer)<br>
  reliably handle everyday tasks: working with files, searching and reading the web.
</p>

<p align="center">
  <img src="assets/demo.gif" alt="liftmite reading a file, writing one after asking, and searching the web with Qwen3 4B" width="760">
</p>

> **Status: early alpha (v0.1.0).** It works end to end and is tested on macOS (Apple Silicon)
> with Qwen3 4B. Linux should work but is not tested yet. Expect rough edges; see
> [Known limitations](#known-limitations).

## Install

You need [uv](https://docs.astral.sh/uv/) and [llama.cpp](https://github.com/ggml-org/llama.cpp)
(liftmite can install llama.cpp with Homebrew for you on macOS).

```bash
git clone https://github.com/TheBrunoPetkovic/liftmite.git
cd liftmite
bash install.sh
```

This creates `.venv/` in the folder, installs liftmite into it in editable mode, downloads
Chromium into `.browsers/` for the browser fallback, and links the `liftmite` command into a
folder on your PATH.

## First run

```bash
liftmite
```

When no model is set up yet, liftmite opens a short setup. It looks at your computer (memory,
chip, graphics card, free disk), lists models that fit, and marks one as recommended. Pick one and
liftmite downloads it from Hugging Face, saves it as `model_file` in `~/.liftmite/config.toml` and
starts `llama-server` in the background. Run the setup again any time with `/setup` or
`liftmite setup`.

| Model | Download | Notes |
| --- | --- | --- |
| Qwen3 4B | 2.5 GB | the default; the only model tested with liftmite so far |
| Qwen3.5 4B | 2.7 GB | newer Qwen at the same size |
| Qwen3.5 2B | 1.3 GB | for 8 GB computers; weaker at multi-step tasks |
| Qwen3 8B | 5.0 GB | smarter, about half the speed of 4B |
| Qwen3.5 9B | 5.7 GB | newer and smarter, about half the speed of 4B |
| Gemma 4 E4B | 5.0 GB | Google's small model |
| Qwen3.5 35B-A3B | 22.0 GB | large but quick (3B active); for 32 GB or more |

All are Q4_K_M GGUF files. Already have a model? Set `model_file = "/path/to/model.gguf"` in
`~/.liftmite/config.toml`. When the model server is not running, liftmite offers to start it
(`Y/n`); it keeps running after you quit, so the next start is instant.

## Use

liftmite works in the folder you start it from: it can find, read, search, write, move, copy and
delete files there (deleting moves them to the Trash), and never reaches outside that folder.

It can also search the web and browse pages. Pages are opened in Lightpanda, a lightweight
headless browser made for agents; when a page needs a full browser, or after you log in to a site
(the `login` tool opens a visible window where you log in yourself), Chromium is used instead.
Links in answers can be clicked to open them in your browser.

Type `/` for commands (`/clear`, `/compact`, `/thinking`, `/tool_embeddings`, `/permissions`,
`/setup`, `/trace`, `/help`, `/exit`). `ctrl+c` stops an answer, `ctrl+d` quits. When liftmite
wants to change something, it asks first: `y` allow, `a` always allow for this session, `n` deny.
Click a tool line to see its full result.

## Settings and data

liftmite keeps its settings and data in `~/.liftmite/`:

- `config.toml`: server address, model file, models folder, context budget, permissions and more
  (created on first run, with a comment on every setting)
- `models/`: models downloaded by the setup (change with `models_dir`)
- `sessions/`: one append-only event log per chat session (what was said)
- `chat_traces/`: one line per model call with the exact prompt, reply and reasoning (what the
  model saw); replay a call with `liftmite replay`
- `llama-server.log`: output of the model server when liftmite started it

The demo above is a real run with Qwen3 4B on a MacBook Air, recorded with `evals/demo.py` and
turned into a GIF with `evals/render_gif.py`; waiting and typing are sped up.

## Evals

`evals/` runs the real UI on autopilot: it types 31 scenarios into liftmite (reading and writing
files, memory across turns, safety, the web), answers its questions and permission cards like a
person, and checks the results. On macOS double-click `evals/run_evals.command`, or run
`cd evals/sandbox && ../../.venv/bin/python ../autopilot.py`. Results go to `evals/out/`.

## Known limitations

From the first eval run (21 of 31 scenarios passed with Qwen3 4B):

- Tools are offered by keyword, and common verbs ("add", "sort") are still missed, so some writes
  and file moves are not attempted.
- Changing part of a file means rewriting all of it, which can damage structured files (JSON).
- The model sometimes looks on the web for files that are in the working folder, and is unreliable
  at arithmetic.
- It can overstate what it can do (it cannot run shell commands).

## Layout

```
liftmite/
  cli.py          full-screen terminal app (Textual)
  agent.py        the agent loop: one JSON action per step, then a streamed answer
  tools/          tools the agent can use: files.py (list, read, write), search.py (find, search
                  text, file info, folder size, tree), manage.py (make folder, move, copy, delete
                  to Trash), web.py (web search, open page, read page, click, type, go back, login)
  web/            browser in its own thread (Lightpanda, Chromium fallback), page snapshots, search
  setup_screen.py first-run setup: pick, download and start a model
  hardware.py     memory, chip, graphics card and disk of this computer
  models.py       models the setup offers and the download
  server.py       starting llama-server in the background
  system_prompt.py  liftmite's own instructions to the model
  conversation.py chat history as an append-only event log
  prompt.py       builds the prompt for each call from the log, within the context budget
  compaction.py   summarizes older turns when the context nears its budget
  tracing.py      chat traces
  replay.py       liftmite replay
  llm.py          talking to llama-server
  config.py       settings in ~/.liftmite
  banner.py       startup screen
  markup.py       styling of the model's answers, clickable links
  theme.py        colors
evals/            autopilot scenarios that run the real UI and check the results, and the demo recorder
assets/           logo, mascot and the demo GIF
```

## License

Apache-2.0
