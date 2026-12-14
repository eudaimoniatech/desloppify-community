"""Regression cases for scoped application scans."""

import ast
from types import SimpleNamespace

from desloppify.languages._framework.base.shared_phases_helpers import (
    _find_external_test_files,
)
from desloppify.languages.python.detectors.bandit_adapter import _to_security_entry
from desloppify.languages.python.detectors.dict_keys.visitor import DictKeyVisitor
from desloppify.languages.python.detectors.private_imports import _resolve_import_target
from desloppify.languages.python.detectors.smells_ast._node_detectors_basic import (
    _detect_dead_functions,
)


def test_private_import_resolves_full_module_only():
    targets = {"src/api/users.py", "src/domain/users.py", "src/api/users_extra.py"}
    graph = {"main.py": {"imports": targets}}
    assert _resolve_import_target("main.py", "api.users", targets, graph) == [
        "src/api/users.py"
    ]


def test_context_only_tests_are_opt_in(tmp_path):
    app = tmp_path / "service"
    tests = app / "tests"
    tests.mkdir(parents=True)
    file = tests / "test_api.py"
    file.touch()
    lang = SimpleNamespace(
        external_test_dirs=["tests"],
        extensions=[".py"],
        test_file_extensions=[".py"],
        runtime_option=lambda *_: False,
    )
    assert not _find_external_test_files(
        app, lang, get_project_root_fn=lambda: tmp_path
    )
    lang.runtime_option = lambda *_: True
    assert _find_external_test_files(
        app, lang, get_project_root_fn=lambda: tmp_path
    ) == {str(file)}


def test_dict_escape_rebinding_and_early_return():
    visitor = DictKeyVisitor("service.py")
    visitor.visit(
        ast.parse("""
def build(out, empty):
    data = {"x": 1, "y": 2, "z": 3}
    out["items"] = [{"nested": data}]
    item = {}
    if not empty:
        item = fetch()
    result = {"rows": []}
    if empty:
        return result
    result["rows"] = item["rows"]
    result["rows"] = [1]
    return result
""")
    )
    assert [(i["kind"], i["key"]) for i in visitor._issues] == [
        ("overwritten_key", "rows")
    ]


def test_documented_noop_method_and_real_stub():
    tree = ast.parse(
        'class Proxy:\n    def close(self):\n        """Keep resource alive."""\n        return\n    def save(self): pass'
    )
    close, save = tree.body[0].body
    assert not _detect_dead_functions("proxy.py", close, tree)
    assert _detect_dead_functions("proxy.py", save, tree)


def test_cleanup_still_reported_with_operation(tmp_path):
    file = tmp_path / "api.py"
    file.write_text("try:\n    conn.rollback()\nexcept Exception:\n    pass\n")
    entry = _to_security_entry(
        {"filename": str(file), "line_number": 3, "test_id": "B110"}, None
    )
    assert entry["detail"]["cleanup_operation"] == "rollback"


def test_schema_optional_fields_and_misspellings(tmp_path):
    from desloppify.languages.python.detectors.dict_keys.schema import (
        detect_schema_drift,
    )

    file = tmp_path / "options.py"
    base = dict.fromkeys(
        ("name", "city", "code", "label", "title", "price", "owner", "color", "count"),
        1,
    )
    typo = base.copy()
    typo["coutn"] = typo.pop("count")
    file.write_text(
        f"base = {base!r}\n" * 4
        + f"extra = {dict(base, opt=1)!r}\nbad = {typo!r}\nextra.get('opt')\n"
    )
    entries, _ = detect_schema_drift(tmp_path)
    assert [entry["key"] for entry in entries] == ["coutn"]
