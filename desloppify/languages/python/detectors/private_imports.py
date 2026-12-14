"""Cross-module private import detection for Python."""

from __future__ import annotations

import ast
import logging
import os
from pathlib import Path

from desloppify.base.discovery.file_paths import rel
from desloppify.base.discovery.source import read_file_text
from desloppify.engine.policy.zones import EXCLUDED_ZONES, Zone

logger = logging.getLogger(__name__)


def _is_dunder(name: str) -> bool:
    """True for __dunder__ names (legitimate cross-module access)."""
    return name.startswith("__") and name.endswith("__")


def _exports_translation_alias(filepath: str) -> bool:
    """Recognize gettext and local translation wrappers exported as _."""
    content = read_file_text(filepath)
    if not content:
        return False
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return False
    translators = {
        alias.asname or alias.name
        for node in tree.body if isinstance(node, ast.ImportFrom)
        for alias in node.names if alias.name in {"gettext", "lazy_gettext"}
    }
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and any(
            isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
            and child.func.id in translators for child in ast.walk(node)
        ):
            translators.add(node.name)
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "_" for target in node.targets
        ):
            return isinstance(node.value, ast.Name) and node.value.id in translators
    return "_" in translators


def _module_of(filepath: str) -> str:
    """Return the immediate parent package (directory) of a file."""
    return os.path.dirname(filepath)


def _same_package(file_a: str, file_b: str) -> bool:
    """True if two files share the same immediate parent directory."""
    return _module_of(file_a) == _module_of(file_b)


def _is_conftest_import(source_file: str, target_file: str) -> bool:
    """True if a test file imports from conftest (legitimate)."""
    return os.path.basename(target_file) == "conftest.py"


def _is_test_file(filepath: str) -> bool:
    """True when a file path clearly points to test code."""
    normalized = filepath.replace("\\", "/")
    basename = os.path.basename(normalized)
    if basename.startswith("test_") or basename.endswith("_test.py"):
        return True
    markers = ("/tests/", "/test/", "/__tests__/", "/fixtures/")
    padded = f"/{normalized}/"
    return any(marker in padded for marker in markers)


def detect_private_imports(
    dep_graph: dict,
    zone_map=None,
    file_finder=None,
    path: Path | None = None,
) -> tuple[list[dict], int]:
    """Find _private symbols imported across module boundaries."""
    del file_finder, path
    entries: list[dict] = []
    files_checked = 0
    translation_modules: dict[str, bool] = {}
    project_files = set(dep_graph.keys()) if dep_graph else set()

    for filepath in dep_graph:
        if not filepath.endswith(".py"):
            continue
        if _is_test_file(filepath):
            continue

        basename = os.path.basename(filepath)
        is_test = basename.startswith("test_") or basename.endswith("_test.py")

        if zone_map is not None:
            zone = zone_map.get(filepath)
            if zone == Zone.PRODUCTION:
                zone = zone_map.get(rel(filepath))
            if zone in EXCLUDED_ZONES:
                continue

        content = read_file_text(filepath)
        if content is None:
            continue

        files_checked += 1

        try:
            tree = ast.parse(content, filename=filepath)
        except SyntaxError as exc:
            logger.debug(
                "Skipping unparseable python file %s in private-import detector: %s",
                filepath,
                exc,
            )
            continue

        for ast_node in ast.walk(tree):
            if isinstance(ast_node, ast.ImportFrom):
                if ast_node.module is None or ast_node.names is None:
                    continue

                target_files = _resolve_import_target(
                    filepath,
                    ast_node.module,
                    project_files,
                    dep_graph,
                )

                for alias in ast_node.names:
                    name = alias.name
                    if not name.startswith("_") or _is_dunder(name):
                        continue

                    for target in target_files:
                        if _same_package(filepath, target):
                            continue
                        if is_test and _is_conftest_import(filepath, target):
                            continue

                        if name == "_":
                            if target not in translation_modules:
                                translation_modules[target] = _exports_translation_alias(target)
                            if translation_modules[target]:
                                continue

                        rfile = rel(filepath)
                        rtarget = rel(target)
                        entries.append(
                            {
                                "file": rfile,
                                "name": f"{name}::from::{rtarget}",
                                "tier": 3,
                                "confidence": "medium",
                                "summary": (
                                    f"Cross-module private import: `{name}` "
                                    f"from {rtarget}"
                                ),
                                "detail": {
                                    "symbol": name,
                                    "source_file": rfile,
                                    "target_file": rtarget,
                                    "source_module": ast_node.module,
                                },
                            }
                        )

    return entries, files_checked


def _resolve_import_target(
    source_file: str,
    module_path: str,
    project_files: set[str] | None,
    dep_graph: dict,
) -> list[str]:
    """Resolve a dotted import path to project file(s)."""
    source_imports = dep_graph.get(source_file, {}).get("imports", set())
    if not source_imports:
        return []

    module = module_path.replace(".", "/")
    suffixes = (f"/{module}.py", f"/{module}/__init__.py")
    matches = [
        target for target in source_imports
        if (project_files is None or target in project_files)
        and ("/" + target.replace("\\", "/")).endswith(suffixes)
    ]
    return matches if len(matches) == 1 else []
