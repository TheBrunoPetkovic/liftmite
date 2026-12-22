"""Tools the agent can use. Importing a tools module registers its tools in REGISTRY.

  files.py   list_files, read_file, write_file
  edit.py    edit_file, and the backups behind /undo
  search.py  find_files, search_text, file_info, folder_size, folder_tree   (find, grep, wc, du, tree)
  manage.py  make_folder, move_file, copy_file, delete_file                (mkdir, mv, cp, rm)
  web.py     web_search, open_page, read_page, click, type_text, go_back, login
"""

from . import files, edit, search, manage, web  # noqa: F401,I001  (registers the tools; reading tools first)
from .base import DESTRUCTIVE, READ_ONLY, REGISTRY, RUNS_CODE, WRITES, Tool, ToolResult, Workspace

__all__ = ["REGISTRY", "Tool", "ToolResult", "Workspace", "READ_ONLY", "WRITES", "DESTRUCTIVE", "RUNS_CODE"]
