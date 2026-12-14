"""Shared helpers for Python extractors."""

from __future__ import annotations

import ast
from pathlib import Path

from desloppify.base.discovery.paths import get_project_root


def read_file(filepath: str) -> str | None:
    """Read a file, returning None on error."""
    path = Path(filepath) if Path(filepath).is_absolute() else get_project_root() / filepath
    try:
        return path.read_text()
    except (OSError, UnicodeDecodeError):
        return None


def import_specs(content: str) -> list[str]:
    """Collect real import targets, including possible package submodules."""
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return []

    specs: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            specs.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            package = "." * node.level + (node.module or "")
            if node.module:
                specs.append(package)
            prefix = package + "." if node.module else package
            specs.extend(prefix + alias.name for alias in node.names if alias.name != "*")
    return specs


def find_block_end(
    lines: list[str],
    start: int,
    base_indent: int,
    limit: int | None = None,
) -> int:
    """Find end of an indented block (first line at or below base indent)."""
    end = limit if limit is not None else len(lines)
    index = start
    while index < end:
        if lines[index].strip() == "":
            index += 1
            continue
        if len(lines[index]) - len(lines[index].lstrip()) <= base_indent:
            break
        index += 1
    return index


def extract_py_params(param_str: str) -> list[str]:
    """Extract parameter names from a Python function signature."""
    params = []
    for token in " ".join(param_str.split()).split(","):
        token = token.strip()
        if not token or token in ("self", "cls"):
            continue
        name = token.lstrip("*").split(":")[0].split("=")[0].strip()
        if name and name.isidentifier():
            params.append(name)
    return params


def is_type_checking_guard(node: ast.If) -> bool:
    """Return True if an ``if`` node tests ``TYPE_CHECKING`` or ``typing.TYPE_CHECKING``."""
    test = node.test
    # Plain: if TYPE_CHECKING:
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    # Qualified: if typing.TYPE_CHECKING:
    if (
        isinstance(test, ast.Attribute)
        and test.attr == "TYPE_CHECKING"
        and isinstance(test.value, ast.Name)
        and test.value.id == "typing"
    ):
        return True
    return False


__all__ = ["extract_py_params", "find_block_end", "is_type_checking_guard", "read_file"]
