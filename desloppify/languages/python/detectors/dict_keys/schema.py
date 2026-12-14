"""Schema-drift clustering for Python dict literals."""

from __future__ import annotations

import ast
import logging
from collections import Counter, defaultdict
from math import ceil, nextafter
from pathlib import Path

from desloppify.base.discovery.paths import get_project_root
from desloppify.base.discovery.source import find_py_files

from .shared import _is_singular_plural, _levenshtein

logger = logging.getLogger(__name__)

_SCHEMA_CONSTRUCTOR_SCOPE_CORRECTION_RULE = (
    "python.dict_keys.schema_drift.schema_constructor_scope.v1"
)


def _jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _read_python_file(filepath: str) -> str | None:
    try:
        file_path = (
            Path(filepath) if Path(filepath).is_absolute() else get_project_root() / filepath
        )
        return file_path.read_text()
    except (OSError, UnicodeDecodeError) as exc:
        logger.debug(
            "Skipping unreadable python file %s in schema-drift pass: %s",
            filepath,
            exc,
        )
        return None


def _parse_python_ast(source: str, *, filepath: str) -> ast.AST | None:
    try:
        return ast.parse(source, filename=filepath)
    except SyntaxError as exc:
        logger.debug(
            "Skipping unparseable python file %s in schema-drift pass: %s",
            filepath,
            exc,
        )
        return None


def _extract_literal_keyset(node: ast.Dict) -> frozenset[str] | None:
    if len(node.keys) < 3:
        return None
    if any(key is None for key in node.keys):
        return None
    literal_keys: list[str] = []
    for key in node.keys:
        if key is None:
            continue
        if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
            return None
        literal_keys.append(key.value)
    return frozenset(literal_keys)


def _call_context_name(node: ast.Call) -> str:
    """Return a stable callee label for a call containing a dict literal."""

    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return "<dynamic>"


def _literal_comparison_scope(node: ast.Dict, parents: dict[ast.AST, ast.AST]) -> str:
    """Return the drift-comparison scope for a dict literal.

    A dict passed to a named ``*Schema`` constructor declares a validation
    contract, whereas ordinary dict literals commonly carry runtime payloads.
    Keep each schema constructor family out of the generic payload cluster;
    preserve the detector's historical global comparison for every other
    literal.
    """

    parent = parents.get(node)
    if isinstance(parent, ast.Call):
        callee_name = _call_context_name(parent)
        if callee_name.endswith("Schema"):
            return f"schema-constructor:{callee_name}"
    return "generic"


def _collect_schema_literals(files: list[str]) -> list[dict]:
    literals: list[dict] = []
    for filepath in files:
        source = _read_python_file(filepath)
        if source is None:
            continue
        tree = _parse_python_ast(source, filepath=filepath)
        if tree is None:
            continue
        optional_keys = {
            call.args[0].value
            for call in ast.walk(tree)
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
            and call.func.attr == "get" and call.args
            and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str)
        }
        parents = {
            child: parent
            for parent in ast.walk(tree)
            for child in ast.iter_child_nodes(parent)
        }

        for node in ast.walk(tree):
            if not isinstance(node, ast.Dict):
                continue
            keyset = _extract_literal_keyset(node)
            if keyset is None:
                continue
            literals.append(
                {
                    "file": filepath,
                    "line": node.lineno,
                    "keys": keyset,
                    "optional_keys": optional_keys,
                    "comparison_scope": _literal_comparison_scope(node, parents),
                }
            )
    return literals


def _cluster_by_jaccard(
    literals: list[dict],
    *,
    threshold: float = 0.8,
    respect_comparison_scope: bool = True,
) -> list[list[dict]]:
    """Greedy single-linkage clustering by Jaccard similarity threshold."""
    if not 0 < threshold <= 1:
        if threshold <= 0:
            grouped: dict[str, list[dict]] = defaultdict(list)
            for literal in literals:
                scope = literal.get("comparison_scope", "generic") if respect_comparison_scope else ""
                grouped[scope].append(literal)
            return list(grouped.values())
        return [[literal] for literal in literals]

    frequencies = Counter(key for literal in literals for key in literal["keys"])
    clusters: list[list[dict]] = []
    postings: dict[tuple[str, str], list[frozenset[str]]] = defaultdict(list)
    assigned: dict[tuple[str, frozenset[str]], int] = {}
    for literal in literals:
        scope = literal.get("comparison_scope", "generic") if respect_comparison_scope else ""
        keys = frozenset(literal["keys"])
        identity = scope, keys

        # Above the threshold, two sets must share a key in their ordered prefixes.
        required = ceil(nextafter(threshold * len(keys), 0.0))
        prefix = sorted(keys, key=lambda key: (frequencies[key], key))[:len(keys) - required + 1]
        candidates = set().union(*(postings[scope, key] for key in prefix))
        best = min(
            (assigned[scope, prior] for prior in candidates if _jaccard(prior, keys) >= threshold),
            default=len(clusters),
        )
        if identity in assigned:
            best = min(best, assigned[identity])
        else:
            for key in prefix:
                postings[scope, key].append(keys)
        if best == len(clusters):
            clusters.append([])
        clusters[best].append(literal)
        assigned[identity] = best

    return clusters


def _cluster_key_frequency(cluster: list[dict]) -> dict[str, int]:
    freq: dict[str, int] = defaultdict(int)
    for member in cluster:
        for key in member["keys"]:
            freq[key] += 1
    return freq


def _closest_consensus_key(outlier_key: str, consensus: set[str]) -> str | None:
    for consensus_key in consensus:
        distance = _levenshtein(outlier_key, consensus_key)
        if distance <= 2 or _is_singular_plural(outlier_key, consensus_key):
            return consensus_key
    return None


def _build_schema_drift_issues(clusters: list[list[dict]]) -> list[dict]:
    issues: list[dict] = []
    for cluster in clusters:
        if len(cluster) < 3:
            continue

        key_freq = _cluster_key_frequency(cluster)
        threshold = 0.3 * len(cluster)
        consensus = {key for key, count in key_freq.items() if count >= threshold}

        for member in cluster:
            outlier_keys = member["keys"] - consensus
            for outlier_key in outlier_keys:
                missing = consensus - member["keys"]
                if not missing and outlier_key in member.get("optional_keys", ()):
                    continue
                close_match = _closest_consensus_key(outlier_key, missing)
                present = key_freq[outlier_key]
                tier = 2 if close_match and len(cluster) >= 5 else 3
                confidence = "medium" if close_match else "low"
                suggestion = f' Did you mean "{close_match}"?' if close_match else ""
                issues.append(
                    {
                        "file": member["file"],
                        "kind": "schema_drift",
                        "key": outlier_key,
                        "line": member["line"],
                        "tier": tier,
                        "confidence": confidence,
                        "summary": (
                            f'Schema drift: "{outlier_key}" occurs in {present}/{len(cluster)} similar '
                            f'dict literals at {member["file"]}:{member["line"]}.{suggestion}'
                        ),
                        "detail": (
                            f'Cluster of {len(cluster)} similar dict literals. Key "{outlier_key}" appears in '
                            f"only {present}. Consensus keys: {sorted(consensus)}"
                        ),
                    }
                )
    return issues


def _issue_locator(issue: dict) -> tuple[str, int, str]:
    """Return the stable locator shared by schema-drift findings and literals."""

    return str(issue["file"]), int(issue["line"]), str(issue["key"])


def _semantic_correction_entries(
    literals: list[dict],
    scoped_issues: list[dict],
) -> list[dict]:
    """Identify legacy-only findings invalidated by schema-constructor scope.

    Recreate only direct cross-scope clusters rooted at schema constructors.
    That proves the legacy global comparison would have joined the literals
    without repeating a second quadratic cluster pass over every generic
    runtime payload in the repository.
    """

    scoped_locators = {_issue_locator(issue) for issue in scoped_issues}
    corrections: list[dict] = []

    for literal in literals:
        comparison_scope = literal.get("comparison_scope", "generic")
        if not comparison_scope.startswith("schema-constructor:"):
            continue
        cross_scope_cluster = [
            literal,
            *[
                candidate
                for candidate in literals
                if candidate is not literal
                and candidate.get("comparison_scope", "generic") != comparison_scope
                and _jaccard(literal["keys"], candidate["keys"]) >= 0.8
            ],
        ]
        for issue in _build_schema_drift_issues([cross_scope_cluster]):
            locator = _issue_locator(issue)
            if locator in scoped_locators:
                continue
            if (
                locator[0] != literal["file"]
                or locator[1] != literal["line"]
                or locator[2] not in literal["keys"]
            ):
                continue
            corrections.append(
                {
                    "file": locator[0],
                    "line": locator[1],
                    "key": locator[2],
                    "tier": issue["tier"],
                    "confidence": issue["confidence"],
                    "summary": issue["summary"],
                    "comparison_scope": comparison_scope,
                    "rule": _SCHEMA_CONSTRUCTOR_SCOPE_CORRECTION_RULE,
                }
            )

    return corrections


def detect_schema_drift_with_semantic_corrections(
    path: Path,
) -> tuple[list[dict], int, list[dict]]:
    """Detect drift and return proven legacy-only schema-scope corrections."""
    files = find_py_files(path)
    all_literals = _collect_schema_literals(files)
    if len(all_literals) < 3:
        return [], len(all_literals), []

    clusters = _cluster_by_jaccard(all_literals, threshold=0.8)
    issues = _build_schema_drift_issues(clusters)
    corrections = _semantic_correction_entries(all_literals, issues)
    return issues, len(all_literals), corrections


def detect_schema_drift(path: Path) -> tuple[list[dict], int]:
    """Cluster dict literals by key similarity and report outlier keys."""

    issues, checked, _corrections = detect_schema_drift_with_semantic_corrections(path)
    return issues, checked
