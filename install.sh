#!/usr/bin/env bash
# Installs liftmite from this folder and makes the `liftmite` command available.
#
# It creates .venv/ here with liftmite installed in editable mode (code changes apply right away),
# downloads Chromium into .browsers/ for the browser fallback, and links `liftmite` into a folder
# on your PATH. Models are not downloaded here: the first time you run liftmite it shows models
# that fit your computer and downloads the one you pick.
#
# Needs uv (https://docs.astral.sh/uv/). Local overrides, such as where uv keeps its cache, can go
# in install.local.sh next to this file; it is read first if it exists and is not part of the repo.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$HERE/install.local.sh" ]; then
  # shellcheck source=/dev/null
  source "$HERE/install.local.sh"
fi

UV="${UV:-$(command -v uv || true)}"
if [ -z "$UV" ] || [ ! -x "$UV" ]; then
  echo "liftmite needs uv to install. Get it with one of:" >&2
  echo "  brew install uv" >&2
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  echo "then run this script again." >&2
  exit 1
fi

cd "$HERE"
rm -rf .venv
"$UV" venv --python ">=3.10" .venv
"$UV" pip install --python .venv/bin/python -e .

# Chromium for pages the lightweight browser (Lightpanda) cannot handle and for logins.
# Downloaded into .browsers/ here (about 300 MB), not into your Library.
echo "Downloading Chromium for the browser fallback ..."
PLAYWRIGHT_BROWSERS_PATH="$HERE/.browsers" .venv/bin/python -m playwright install chromium || \
  echo "Chromium download failed; liftmite still works with Lightpanda only."

BIN_DIR=""
for dir in /opt/homebrew/bin /usr/local/bin "$HOME/.local/bin"; do
  if [ -d "$dir" ] && [ -w "$dir" ]; then BIN_DIR="$dir"; break; fi
done
if [ -z "$BIN_DIR" ]; then
  BIN_DIR="$HOME/.local/bin"
  mkdir -p "$BIN_DIR"
fi
ln -sf "$HERE/.venv/bin/liftmite" "$BIN_DIR/liftmite"
echo
echo "Done. Type 'liftmite' in a terminal (link: $BIN_DIR/liftmite)."
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) echo "Note: $BIN_DIR is not on your PATH yet. Add it, or run $HERE/.venv/bin/liftmite" ;;
esac
echo "The first run shows models that fit this computer and sets one up."
