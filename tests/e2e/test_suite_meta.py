"""Pre-M5 E2E Test Suite Self-Validation Meta Tests (`@pytest.mark.meta`).

Runnable right now under `/opt/pipx/bin/pytest --strict-markers -W error tests/e2e/test_suite_meta.py -v`
with zero `.venv` or unpublished M1-M5 dependencies.
"""

from __future__ import annotations

import ast
import collections
import copy
import enum
import http.client
import json
import math
import os
import pathlib
import re
import socket
import struct
import subprocess
import sys
import threading
import time
import types
import xml.etree.ElementTree as ET
import zlib
from typing import Any

import pytest

from tests.e2e.harness import (
    ALL_FEATURE_IDS,
    DENSE_FEATURE_NAMES,
    OVERSIZED_CANARY_TOKEN,
    REPO_ROOT,
    ROUTER_CLASSES,
    SSRF_CANARY_TOKEN,
    AndroidSourceContractInspector,
    ApkInspector,
    EvalCliRunner,
    HttpSseClient,
    MockOpenAIServer,
    MockSearchAndSsrfServer,
    aba_mod10_valid,
    cli_help_has_flag,
    extract_concrete_repo_paths,
    extract_inline_code_spans,
    extract_markdown_headings,
    extract_markdown_links,
    github_heading_slug,
    iban_mod97_valid,
    is_gitignored_or_build_generated_path,
    luhn_valid,
    oracle_compute_router_probabilities,
    oracle_extract_dense_features,
    oracle_word_trigram_jaccard,
    parse_junit_xml_dir,
    parse_markdown_fences,
    ssn_ssa_valid,
    strip_config_comments,
    strip_kotlin_comments,
    strip_markdown_code,
    to_plain_data,
    validate_png_file,
    validate_svg_file,
)

E2E_DIR: pathlib.Path = REPO_ROOT / "tests" / "e2e"
KNOWN_MARKERS: frozenset[str] = frozenset(
    {"tier1", "tier2", "tier3", "tier4", "feature", "live_network", "meta"}
)
SUT_ROOT_PACKAGES: frozenset[str] = frozenset(
    {"router_core", "research_backend", "router_evals"}
)
FORBIDDEN_EAGER_MODULES: frozenset[str] = frozenset(
    {
        "router_core",
        "research_backend",
        "router_evals",
        "fastapi",
        "httpx",
        "uvicorn",
        "jsonschema",
        "numpy",
        "matplotlib",
        "pydantic",
        "sklearn",
        "scipy",
        "respx",
        "pytest_asyncio",
        "trafilatura",
        "bs4",
    }
)


def _iter_e2e_py_files() -> list[pathlib.Path]:
    return sorted(E2E_DIR.rglob("*.py"))


def _iter_tier_test_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for subdir in ("tier1_features", "tier2_boundaries", "tier3_pairwise", "tier4_scenarios"):
        d = E2E_DIR / subdir
        if d.is_dir():
            files.extend(sorted(d.glob("test_*.py")))
    return files


def _is_type_checking_guard(node: ast.If) -> bool:
    test = node.test
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
        return True
    return False


def _resolve_attr_root_name(expr: ast.AST) -> str | None:
    """Resolve the root `ast.Name.id` of an arbitrarily nested `ast.Attribute` chain."""
    cur: ast.AST = expr
    while isinstance(cur, ast.Attribute):
        cur = cur.value
    if isinstance(cur, ast.Name):
        return cur.id
    return None


def _collect_import_helper_aliases(tree: ast.AST) -> dict[str, set[str]]:
    """Track module and symbol aliases for `importlib`, `import_module`, `builtins`, and `__import__`."""
    aliases: dict[str, set[str]] = {
        "importlib": {"importlib"},
        "import_module": {"import_module"},
        "builtins": {"builtins", "__builtins__"},
        "dunder_import": {"__import__"},
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if alias.name == "importlib":
                    aliases["importlib"].add(bound)
                elif alias.name == "builtins":
                    aliases["builtins"].add(bound)
        elif isinstance(node, ast.ImportFrom):
            if node.module == "importlib":
                for alias in node.names:
                    if alias.name == "import_module":
                        aliases["import_module"].add(alias.asname or alias.name)
            elif node.module == "builtins":
                for alias in node.names:
                    if alias.name == "__import__":
                        aliases["dunder_import"].add(alias.asname or alias.name)
    # Also catch simple rebinding assignments like `im = il.import_module` or `imp = __import__`
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        val = node.value
        target_names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if not target_names:
            continue
        if isinstance(val, ast.Name):
            for key in ("importlib", "import_module", "builtins", "dunder_import"):
                if val.id in aliases[key]:
                    aliases[key].update(target_names)
        elif isinstance(val, ast.Attribute) and isinstance(val.value, ast.Name):
            if val.value.id in aliases["importlib"] and val.attr == "import_module":
                aliases["import_module"].update(target_names)
            elif val.value.id in aliases["builtins"] and val.attr == "__import__":
                aliases["dunder_import"].update(target_names)
    return aliases


def _extract_dynamic_import_arg(
    call: ast.Call,
    helper_aliases: dict[str, set[str]] | None = None,
) -> str | None:
    """Return constant module name for dynamic import calls (including aliased importlib/builtins)."""
    al = helper_aliases or {
        "importlib": {"importlib"},
        "import_module": {"import_module"},
        "builtins": {"builtins", "__builtins__"},
        "dunder_import": {"__import__"},
    }
    fn = call.func
    is_dyn = False
    if isinstance(fn, ast.Name) and (
        fn.id in al["import_module"] or fn.id in al["dunder_import"]
    ):
        is_dyn = True
    elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
        if fn.value.id in al["importlib"] and fn.attr == "import_module":
            is_dyn = True
        elif fn.value.id in al["builtins"] and fn.attr == "__import__":
            is_dyn = True
    if not is_dyn:
        return None
    if call.args:
        first = call.args[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            return first.value
    for kw in call.keywords:
        if kw.arg == "name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            return kw.value.value
    return None


def _collect_top_level_imports(tree: ast.Module) -> list[tuple[int, str, int]]:
    """Collect module-level & eagerly evaluated imports (including class bodies, decorators & defaults)."""
    found: list[tuple[int, str, int]] = []
    helper_aliases = _collect_import_helper_aliases(tree)
    trystar_type = getattr(ast, "TryStar", None)
    match_type = getattr(ast, "Match", None)

    def _scan_expr_for_dynamic_imports(node: ast.AST, *, enter_lambdas: bool = False) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(node, ast.Lambda) and not enter_lambdas:
            return
        if isinstance(node, ast.Call):
            mod_name = _extract_dynamic_import_arg(node, helper_aliases)
            if mod_name:
                found.append((node.lineno, mod_name.split(".")[0], 0))
            if isinstance(node.func, ast.Lambda):
                _scan_expr_for_dynamic_imports(node.func.body, enter_lambdas=True)
        for child in ast.iter_child_nodes(node):
            _scan_expr_for_dynamic_imports(child, enter_lambdas=enter_lambdas)

    def _visit_stmts(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Decorators and default arguments evaluate eagerly at import/collection time!
                for dec in stmt.decorator_list:
                    _scan_expr_for_dynamic_imports(dec, enter_lambdas=True)
                for default in stmt.args.defaults:
                    _scan_expr_for_dynamic_imports(default)
                for kw_default in stmt.args.kw_defaults:
                    if kw_default is not None:
                        _scan_expr_for_dynamic_imports(kw_default)
                continue
            if isinstance(stmt, ast.ClassDef):
                # Class decorators, bases, keywords, AND class body execute eagerly at import time!
                for dec in stmt.decorator_list:
                    _scan_expr_for_dynamic_imports(dec, enter_lambdas=True)
                for base in stmt.bases:
                    _scan_expr_for_dynamic_imports(base)
                for kw in stmt.keywords:
                    _scan_expr_for_dynamic_imports(kw.value)
                _visit_stmts(stmt.body)
                continue
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    found.append((stmt.lineno, alias.name.split(".")[0], 0))
            elif isinstance(stmt, ast.ImportFrom):
                root = (stmt.module or "").split(".")[0]
                found.append((stmt.lineno, root, stmt.level))
            elif isinstance(stmt, ast.If):
                if _is_type_checking_guard(stmt):
                    continue
                _scan_expr_for_dynamic_imports(stmt.test)
                _visit_stmts(stmt.body)
                _visit_stmts(stmt.orelse)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                _scan_expr_for_dynamic_imports(stmt.iter)
                _visit_stmts(stmt.body)
                _visit_stmts(stmt.orelse)
            elif isinstance(stmt, ast.While):
                _scan_expr_for_dynamic_imports(stmt.test)
                _visit_stmts(stmt.body)
                _visit_stmts(stmt.orelse)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    _scan_expr_for_dynamic_imports(item.context_expr)
                _visit_stmts(stmt.body)
            elif isinstance(stmt, ast.Try) or (
                trystar_type is not None and isinstance(stmt, trystar_type)
            ):
                _visit_stmts(stmt.body)
                for h in getattr(stmt, "handlers", []):
                    _visit_stmts(h.body)
                _visit_stmts(getattr(stmt, "orelse", []))
                _visit_stmts(getattr(stmt, "finalbody", []))
            elif match_type is not None and isinstance(stmt, match_type):
                _scan_expr_for_dynamic_imports(stmt.subject)
                for case in stmt.cases:
                    _visit_stmts(case.body)
            else:
                _scan_expr_for_dynamic_imports(stmt)

    _visit_stmts(tree.body)
    return found


def _extract_pytest_mark_calls(
    decorator: ast.expr,
    pytest_aliases: set[str] | None = None,
    mark_aliases: set[str] | None = None,
) -> tuple[str | None, list[Any]]:
    """Extract marker name & constant string args from `@pytest.mark.<name>(...)` or aliased forms."""
    p_aliases = pytest_aliases or {"pytest"}
    m_aliases = mark_aliases or set()
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    args: list[Any] = []
    if isinstance(decorator, ast.Call):
        for arg in decorator.args:
            if isinstance(arg, ast.Constant):
                args.append(arg.value)
    if (
        isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Attribute)
        and target.value.attr == "mark"
        and isinstance(target.value.value, ast.Name)
        and target.value.value.id in p_aliases
    ):
        return target.attr, args
    if (
        isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id in m_aliases
    ):
        return target.attr, args
    return None, []


def _eval_constant_expr(expr: ast.expr) -> tuple[bool, Any]:
    """Pure-AST constant expression evaluator to catch trivial constant assertions."""
    if isinstance(expr, ast.Constant):
        return True, expr.value
    if isinstance(expr, ast.UnaryOp):
        ok, val = _eval_constant_expr(expr.operand)
        if not ok:
            return False, None
        try:
            if isinstance(expr.op, ast.Not):
                return True, (not val)
            if isinstance(expr.op, ast.UAdd):
                return True, (+val)
            if isinstance(expr.op, ast.USub):
                return True, (-val)
            if isinstance(expr.op, ast.Invert):
                return True, (~val)
        except Exception:
            return False, None
        return False, None
    if isinstance(expr, ast.BoolOp):
        vals = []
        for v in expr.values:
            ok, ev = _eval_constant_expr(v)
            if not ok:
                return False, None
            vals.append(ev)
        if isinstance(expr.op, ast.And):
            res = vals[0]
            for item in vals[1:]:
                res = res and item
            return True, res
        if isinstance(expr.op, ast.Or):
            res = vals[0]
            for item in vals[1:]:
                res = res or item
            return True, res
        return False, None
    if isinstance(expr, ast.BinOp):
        ok_l, lv = _eval_constant_expr(expr.left)
        ok_r, rv = _eval_constant_expr(expr.right)
        if not (ok_l and ok_r):
            return False, None
        try:
            if isinstance(expr.op, ast.Add):
                return True, lv + rv
            if isinstance(expr.op, ast.Sub):
                return True, lv - rv
            if isinstance(expr.op, ast.Mult):
                return True, lv * rv
            if isinstance(expr.op, ast.Div):
                return True, lv / rv
            if isinstance(expr.op, ast.FloorDiv):
                return True, lv // rv
            if isinstance(expr.op, ast.Mod):
                return True, lv % rv
            if isinstance(expr.op, ast.Pow):
                if isinstance(rv, (int, float)) and abs(rv) <= 100:
                    return True, lv ** rv
                return False, None
        except Exception:
            return False, None
        return False, None
    if isinstance(expr, ast.Compare):
        ok_l, cur = _eval_constant_expr(expr.left)
        if not ok_l:
            return False, None
        for op, comp in zip(expr.ops, expr.comparators):
            ok_r, rhs = _eval_constant_expr(comp)
            if not ok_r:
                return False, None
            try:
                if isinstance(op, ast.Eq):
                    passed = cur == rhs
                elif isinstance(op, ast.NotEq):
                    passed = cur != rhs
                elif isinstance(op, ast.Lt):
                    passed = cur < rhs
                elif isinstance(op, ast.LtE):
                    passed = cur <= rhs
                elif isinstance(op, ast.Gt):
                    passed = cur > rhs
                elif isinstance(op, ast.GtE):
                    passed = cur >= rhs
                elif isinstance(op, ast.Is):
                    passed = cur is rhs
                elif isinstance(op, ast.IsNot):
                    passed = cur is not rhs
                elif isinstance(op, ast.In):
                    passed = cur in rhs
                elif isinstance(op, ast.NotIn):
                    passed = cur not in rhs
                else:
                    return False, None
            except Exception:
                return False, None
            if not passed:
                return True, False
            cur = rhs
        return True, True
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
        items = []
        for elt in expr.elts:
            ok, val = _eval_constant_expr(elt)
            if not ok:
                return False, None
            items.append(val)
        if isinstance(expr, ast.Tuple):
            return True, tuple(items)
        if isinstance(expr, ast.List):
            return True, list(items)
        try:
            return True, set(items)
        except TypeError:
            return False, None
    if isinstance(expr, ast.Dict):
        out: dict[Any, Any] = {}
        for k_node, v_node in zip(expr.keys, expr.values):
            if k_node is None:
                return False, None
            ok_k, kv = _eval_constant_expr(k_node)
            ok_v, vv = _eval_constant_expr(v_node)
            if not (ok_k and ok_v):
                return False, None
            try:
                out[kv] = vv
            except TypeError:
                return False, None
        return True, out
    if isinstance(expr, ast.IfExp):
        ok_t, tv = _eval_constant_expr(expr.test)
        if not ok_t:
            return False, None
        return _eval_constant_expr(expr.body if tv else expr.orelse)
    return False, None


@pytest.mark.meta
def test_meta_all_e2e_python_files_parse_cleanly() -> None:
    files = _iter_e2e_py_files()
    assert len(files) >= 23, f"Expected >= 23 Python files under tests/e2e/, found {len(files)}"
    for path in files:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        compile(tree, filename=str(path), mode="exec")


@pytest.mark.meta
def test_meta_zero_eager_non_stdlib_imports_at_module_top_level() -> None:
    allowed_roots = set(sys.stdlib_module_names) | {"pytest", "tests", "e2e"}
    violations: list[str] = []
    for path in _iter_e2e_py_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for lineno, root, level in _collect_top_level_imports(tree):
            if level > 0:
                continue
            if root in FORBIDDEN_EAGER_MODULES or root not in allowed_roots:
                violations.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: eager import `{root}`")
    assert not violations, (
        "Forbidden eager non-stdlib/SUT imports found at module top level:\n"
        + "\n".join(violations)
    )


@pytest.mark.meta
def test_meta_zero_private_sut_imports() -> None:
    violations: list[str] = []
    for path in _iter_e2e_py_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        helper_aliases = _collect_import_helper_aliases(tree)
        sut_aliases: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    if parts[0] in SUT_ROOT_PACKAGES:
                        bound = alias.asname or parts[0]
                        sut_aliases.add(bound)
                        if any(p.startswith("_") for p in parts):
                            violations.append(f"{path}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                parts = node.module.split(".")
                if parts[0] in SUT_ROOT_PACKAGES:
                    if any(p.startswith("_") for p in parts):
                        violations.append(f"{path}:{node.lineno}: from {node.module} import ...")
                    for alias in node.names:
                        bound = alias.asname or alias.name
                        sut_aliases.add(bound)
                        if alias.name.startswith("_"):
                            violations.append(
                                f"{path}:{node.lineno}: from {node.module} import {alias.name}"
                            )
            elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                dyn_mod = _extract_dynamic_import_arg(node.value, helper_aliases)
                if dyn_mod and dyn_mod.split(".")[0] in SUT_ROOT_PACKAGES:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            sut_aliases.add(tgt.id)

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                dyn_mod = _extract_dynamic_import_arg(node, helper_aliases)
                if dyn_mod:
                    parts = dyn_mod.split(".")
                    if parts[0] in SUT_ROOT_PACKAGES and any(p.startswith("_") for p in parts):
                        violations.append(
                            f"{path}:{node.lineno}: dynamic private SUT import `{dyn_mod}`"
                        )
                if (
                    isinstance(node.func, ast.Name)
                    and node.func.id == "getattr"
                    and len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)
                    and isinstance(node.args[1].value, str)
                    and node.args[1].value.startswith("_")
                    and not (
                        node.args[1].value.startswith("__") and node.args[1].value.endswith("__")
                    )
                ):
                    root_name = _resolve_attr_root_name(node.args[0])
                    if root_name in sut_aliases:
                        violations.append(
                            f"{path}:{node.lineno}: getattr({root_name}..., {node.args[1].value!r})"
                        )
            elif isinstance(node, ast.Attribute):
                if (
                    node.attr.startswith("_")
                    and not (node.attr.startswith("__") and node.attr.endswith("__"))
                ):
                    root_name = _resolve_attr_root_name(node.value)
                    if root_name in sut_aliases:
                        violations.append(
                            f"{path}:{node.lineno}: private SUT attribute `{root_name}...{node.attr}`"
                        )
    assert not violations, "Private `_*` SUT imports/accesses are strictly forbidden:\n" + "\n".join(
        violations
    )


@pytest.mark.meta
def test_meta_zero_stub_trivial_or_skipped_tests() -> None:
    for subdir in ("tier1_features", "tier2_boundaries", "tier3_pairwise", "tier4_scenarios"):
        assert (E2E_DIR / subdir).is_dir(), f"Missing mandatory E2E tier directory {subdir}"
    tier_files = _iter_tier_test_files()
    assert len(tier_files) >= 19, f"Expected >= 19 tier test modules across Tiers 1-4, found {len(tier_files)}"
    violations: list[str] = []
    banned_marks = frozenset({"skip", "skipif", "xfail", "asyncio"})
    banned_unittest_attrs = frozenset({"SkipTest", "skip", "skipIf", "skipUnless", "expectedFailure"})

    for path in tier_files:
        rel = path.relative_to(REPO_ROOT)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

        pytest_aliases: set[str] = {"pytest"}
        mark_aliases: set[str] = set()
        skip_fn_aliases: set[str] = set()
        unittest_aliases: set[str] = {"unittest"}
        skip_exc_aliases: set[str] = {"SkipTest"}

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "pytest":
                        pytest_aliases.add(alias.asname or "pytest")
                    elif alias.name == "unittest":
                        unittest_aliases.add(alias.asname or "unittest")
            elif isinstance(node, ast.ImportFrom) and node.module == "pytest":
                for alias in node.names:
                    bound = alias.asname or alias.name
                    if alias.name in ("skip", "xfail"):
                        skip_fn_aliases.add(bound)
                        violations.append(
                            f"{rel}:{node.lineno}: banned `from pytest import {alias.name}`"
                        )
                    elif alias.name == "mark":
                        mark_aliases.add(bound)
            elif isinstance(node, ast.ImportFrom) and node.module in ("unittest", "unittest.case"):
                for alias in node.names:
                    bound = alias.asname or alias.name
                    if alias.name in banned_unittest_attrs:
                        skip_exc_aliases.add(bound)
                        violations.append(
                            f"{rel}:{node.lineno}: banned `from {node.module} import {alias.name}`"
                        )

        # File-wide scan catches pytestmark = pytest.mark.skip(...), class decorators,
        # unittest.SkipTest, getattr(pytest, 'skip'), and aliased calls
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                if (
                    node.attr in banned_marks
                    and isinstance(node.value, ast.Attribute)
                    and node.value.attr == "mark"
                    and isinstance(node.value.value, ast.Name)
                    and node.value.value.id in pytest_aliases
                ):
                    violations.append(
                        f"{rel}:{node.lineno}: banned marker `{node.value.value.id}.mark.{node.attr}`"
                    )
                elif (
                    node.attr in banned_marks
                    and isinstance(node.value, ast.Name)
                    and node.value.id in mark_aliases
                ):
                    violations.append(
                        f"{rel}:{node.lineno}: banned aliased marker `{node.value.id}.{node.attr}`"
                    )
                elif (
                    node.attr in banned_unittest_attrs
                    and _resolve_attr_root_name(node.value) in unittest_aliases
                ):
                    violations.append(
                        f"{rel}:{node.lineno}: banned unittest skip/xfail `{node.attr}`"
                    )
            elif isinstance(node, ast.Name) and node.id in skip_exc_aliases:
                violations.append(
                    f"{rel}:{node.lineno}: banned `SkipTest` reference `{node.id}`"
                )
            elif isinstance(node, ast.Call):
                fn = node.func
                if (
                    isinstance(fn, ast.Attribute)
                    and isinstance(fn.value, ast.Name)
                    and fn.value.id in pytest_aliases
                    and fn.attr in ("skip", "xfail")
                ):
                    violations.append(
                        f"{rel}:{node.lineno}: banned `{fn.value.id}.{fn.attr}()` call"
                    )
                elif isinstance(fn, ast.Name) and fn.id in skip_fn_aliases:
                    violations.append(
                        f"{rel}:{node.lineno}: banned imported `{fn.id}()` skip/xfail call"
                    )
                elif (
                    isinstance(fn, ast.Name)
                    and fn.id == "getattr"
                    and len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)
                    and isinstance(node.args[1].value, str)
                ):
                    attr_str = node.args[1].value
                    target_expr = node.args[0]
                    if (
                        isinstance(target_expr, ast.Name)
                        and target_expr.id in pytest_aliases
                        and attr_str in ("skip", "xfail")
                    ) or (
                        isinstance(target_expr, ast.Name)
                        and target_expr.id in mark_aliases
                        and attr_str in banned_marks
                    ) or (
                        isinstance(target_expr, ast.Attribute)
                        and target_expr.attr == "mark"
                        and isinstance(target_expr.value, ast.Name)
                        and target_expr.value.id in pytest_aliases
                        and attr_str in banned_marks
                    ) or (
                        _resolve_attr_root_name(target_expr) in unittest_aliases
                        and attr_str in banned_unittest_attrs
                    ):
                        violations.append(
                            f"{rel}:{node.lineno}: banned dynamic getattr skip/xfail `{attr_str}`"
                        )

        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not node.name.startswith("test_"):
                continue

            # Filter out leading docstring
            body_stmts = list(node.body)
            if (
                body_stmts
                and isinstance(body_stmts[0], ast.Expr)
                and isinstance(body_stmts[0].value, ast.Constant)
                and isinstance(body_stmts[0].value.value, str)
            ):
                body_stmts = body_stmts[1:]

            if not body_stmts or all(
                isinstance(s, ast.Pass)
                or (
                    isinstance(s, ast.Expr)
                    and isinstance(s.value, ast.Constant)
                    and s.value.value is Ellipsis
                )
                for s in body_stmts
            ):
                violations.append(f"{rel}:{node.lineno} {node.name}: empty/stub/pass-only body")
                continue

            has_real_assertion = False
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assert):
                    is_const, const_val = _eval_constant_expr(sub.test)
                    if is_const and bool(const_val):
                        violations.append(
                            f"{rel}:{sub.lineno} {node.name}: trivial constant truthy assert"
                        )
                    else:
                        has_real_assertion = True
                elif isinstance(sub, ast.Call):
                    fn = sub.func
                    if (
                        isinstance(fn, ast.Attribute)
                        and isinstance(fn.value, ast.Name)
                        and fn.value.id in pytest_aliases
                        and fn.attr == "raises"
                    ):
                        has_real_assertion = True
                    if isinstance(fn, ast.Name) and (
                        fn.id.startswith("assert_")
                        or fn.id
                        in (
                            "require_path",
                            "validate_json_with_schema",
                            "validate_svg_file",
                            "validate_png_file",
                        )
                    ):
                        has_real_assertion = True
                    if isinstance(fn, ast.Attribute) and (
                        fn.attr.startswith("assert_")
                        or fn.attr
                        in (
                            "check_settings_gradle_repo_order",
                            "ensure_full_android_verification",
                        )
                    ):
                        has_real_assertion = True

            if not has_real_assertion:
                violations.append(f"{rel}:{node.lineno} {node.name}: missing substantive assertion")

    assert not violations, "Integrity violations in Tier test modules:\n" + "\n".join(violations)


_ZERO_ARG_INSPECTORS: frozenset[str] = frozenset(
    {
        "find_hilt_references",
        "find_fake_llm_patterns_in_main",
        "parse_uses_native_libraries",
        "parse_sdk_versions",
        "parse_permissions",
        "find_bundled_weight_files",
        "check_assets_model_weights",
        "run_gradle_conformance_tests",
        "check_toolchain_versions",
        "check_settings_gradle_repo_order",
        "find_android_imports_in_router_core",
        "find_dead_trim_memory_usage",
        "check_litert_dependency_pin",
    }
)


def _iter_test_functions_in_module(
    tree: ast.Module,
) -> list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
    """Collect module-level `test_*` functions AND `test_*` methods inside `class Test*:`."""
    out: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            out.append((node.name, node))
        elif isinstance(node, ast.ClassDef):
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name.startswith(
                    "test_"
                ):
                    out.append((f"{node.name}::{member.name}", member))
    return out


def _normalize_test_body_for_dup_check(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[str, set[str]]:
    """Strip docstring/assert msgs, normalize local variable names & malformed-JSON raw stdin.

    - Layer 1 (`full_dump`): function-wide local variable alpha-renaming (`v0`, `v1`, ...).
    - Layer 2 (`stmt_dumps`): per-statement local variable alpha-renaming (so prepending a
      statement cannot shift `v0 -> v1` and evade subset detection).
    """
    stmts = list(fn.body)
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        stmts = stmts[1:]

    fixture_names = {a.arg for a in fn.args.args if a.arg not in ("self", "cls")}
    all_fn_locals: set[str] = set()
    for s in stmts:
        for sub in ast.walk(s):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                if sub.id not in fixture_names and sub.id not in ("self", "cls"):
                    all_fn_locals.add(sub.id)

    def _make_normalizer(
        local_map: dict[str, str],
        *,
        allowed_locals: set[str] | None = None,
    ) -> ast.NodeTransformer:
        class _Normalizer(ast.NodeTransformer):
            def _bind_name(self, name: str) -> str:
                if name in fixture_names or name in ("self", "cls"):
                    return name
                if allowed_locals is not None and name not in allowed_locals:
                    return name
                if name not in local_map:
                    local_map[name] = f"v{len(local_map)}"
                return local_map[name]

            def visit_Assert(self, node: ast.Assert) -> ast.AST:
                node = self.generic_visit(node)  # type: ignore[assignment]
                node.msg = None
                return node

            def visit_Name(self, node: ast.Name) -> ast.AST:
                if isinstance(node.ctx, ast.Store):
                    node.id = self._bind_name(node.id)
                elif allowed_locals is not None:
                    if node.id in allowed_locals:
                        node.id = self._bind_name(node.id)
                elif node.id in local_map:
                    node.id = local_map[node.id]
                return node

            def visit_Call(self, node: ast.Call) -> ast.AST:
                node = self.generic_visit(node)  # type: ignore[assignment]
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "run_raw_stdin"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    try:
                        json.loads(node.args[0].value)
                    except Exception:
                        node.args[0] = ast.Constant(value="<MALFORMED_JSON>")
                return node

        return _Normalizer()

    fn_local_map: dict[str, str] = {}
    fn_normalizer = _make_normalizer(fn_local_map)
    norm_stmts: list[ast.stmt] = []
    stmt_dumps: set[str] = set()

    for s in stmts:
        # Layer 1: function-wide normalized AST
        cloned_fn = copy.deepcopy(s)
        normed_fn = fn_normalizer.visit(cloned_fn)
        norm_stmts.append(normed_fn)

        # Ignore bare setup call `gradle_runner.ensure_full_android_verification()` in subset comparison
        if (
            isinstance(normed_fn, ast.Expr)
            and isinstance(normed_fn.value, ast.Call)
            and isinstance(normed_fn.value.func, ast.Attribute)
            and normed_fn.value.func.attr == "ensure_full_android_verification"
        ):
            continue

        # Layer 2: per-statement local normalization so leading statements cannot shift v0 -> v1
        cloned_stmt = copy.deepcopy(s)
        per_stmt_norm = _make_normalizer({}, allowed_locals=all_fn_locals).visit(cloned_stmt)
        stmt_dumps.add(ast.dump(per_stmt_norm, include_attributes=False))

    full_dump = ast.dump(ast.Module(body=norm_stmts, type_ignores=[]), include_attributes=False)
    return full_dump, stmt_dumps


@pytest.mark.meta
def test_meta_zero_duplicate_or_subset_tests() -> None:
    """3-layer AST anti-duplicate & subset guard across ALL 4 E2E tiers."""
    records: list[tuple[str, str, set[str], set[str] | None]] = []

    for subdir in ("tier1_features", "tier2_boundaries", "tier3_pairwise", "tier4_scenarios"):
        folder = E2E_DIR / subdir
        assert folder.is_dir(), f"Missing mandatory E2E tier folder {folder}"
        for path in sorted(folder.glob("test_*.py")):
            rel = str(path.relative_to(REPO_ROOT))
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for fn_qual, node in _iter_test_functions_in_module(tree):
                qual = f"{rel}::{fn_qual}"
                full_dump, stmt_set = _normalize_test_body_for_dup_check(node)

                # Layer 3: Check if fixture calls consist EXCLUSIVELY of zero-arg inspectors
                fixture_params = {a.arg for a in node.args.args if a.arg not in ("self", "cls")}
                fixture_calls: set[str] = set()
                has_non_inspector_call = False
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id in fixture_params
                    ):
                        attr = sub.func.attr
                        if attr in ("ensure_full_android_verification", "resolve_apk"):
                            continue
                        if attr in _ZERO_ARG_INSPECTORS:
                            fixture_calls.add(attr)
                        else:
                            has_non_inspector_call = True
                pure_inspectors: set[str] | None = (
                    fixture_calls if (fixture_calls and not has_non_inspector_call) else None
                )
                records.append((qual, full_dump, stmt_set, pure_inspectors))

    violations: list[str] = []
    # Layer 1: Exact normalized body duplicates
    by_body: dict[str, list[str]] = collections.defaultdict(list)
    for qual, full_dump, _, _ in records:
        by_body[full_dump].append(qual)
    for quals in by_body.values():
        if len(quals) > 1:
            violations.append(f"Layer 1 exact normalized body duplicate: {quals}")

    # Layer 2: Normalized statement-set subset
    for i, (q_a, _, stmts_a, _) in enumerate(records):
        if not stmts_a:
            continue
        for j, (q_b, _, stmts_b, _) in enumerate(records):
            if i == j or not stmts_b:
                continue
            if stmts_a <= stmts_b:
                violations.append(f"Layer 2 statement-set subset: {q_a} <= {q_b}")

    # Layer 3: Zero-arg static/APK/Gradle inspector subset
    pure_records = [(q, insp) for q, _, _, insp in records if insp is not None]
    for i, (q_a, insp_a) in enumerate(pure_records):
        for j, (q_b, insp_b) in enumerate(pure_records):
            if i == j:
                continue
            if insp_a <= insp_b:
                violations.append(
                    f"Layer 3 pure zero-arg inspector subset: {q_a} ({sorted(insp_a)}) <= {q_b} ({sorted(insp_b)})"
                )

    assert not violations, "Duplicate or subset tests detected:\n" + "\n".join(violations)


def _iter_test_functions_with_decorators(
    tree: ast.Module,
) -> list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, list[ast.expr]]]:
    """Collect module-level `test_*` functions & `class Test*` methods with combined decorators."""
    out: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, list[ast.expr]]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            out.append((node.name, node, list(node.decorator_list)))
        elif isinstance(node, ast.ClassDef):
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name.startswith(
                    "test_"
                ):
                    out.append(
                        (
                            f"{node.name}::{member.name}",
                            member,
                            list(node.decorator_list) + list(member.decorator_list),
                        )
                    )
    return out


def _collect_suite_tier_stats() -> dict[str, Any]:
    """Scan all 4 E2E tiers + test_suite_meta.py and collect counts, per-feature coverage, and errors."""
    tier_specs = (
        ("tier1", "tier1_features"),
        ("tier2", "tier2_boundaries"),
        ("tier3", "tier3_pairwise"),
        ("tier4", "tier4_scenarios"),
    )
    tier_marker_set = frozenset({"tier1", "tier2", "tier3", "tier4"})
    counts: dict[str, int] = {"tier1": 0, "tier2": 0, "tier3": 0, "tier4": 0}
    offline_counts: dict[str, int] = {"tier1": 0, "tier2": 0, "tier3": 0, "tier4": 0}
    module_counts: dict[str, int] = {}
    feature_counts: dict[str, collections.Counter[str]] = {
        t: collections.Counter() for t, _ in tier_specs
    }
    errors: list[str] = []

    for expected_tier, subdir in tier_specs:
        folder = E2E_DIR / subdir
        if not folder.is_dir():
            errors.append(f"Missing expected tier directory {folder}")
            module_counts[expected_tier] = 0
            continue
        files = sorted(folder.glob("test_*.py"))
        module_counts[expected_tier] = len(files)
        for path in files:
            rel = path.relative_to(REPO_ROOT)
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            seen_names: set[str] = set()
            for qual_name, node, decorators in _iter_test_functions_with_decorators(tree):
                if qual_name in seen_names:
                    errors.append(f"{rel}: duplicate test name {qual_name}")
                seen_names.add(qual_name)

                marks: list[tuple[str, list[Any]]] = []
                for dec in decorators:
                    mname, margs = _extract_pytest_mark_calls(dec)
                    if mname is not None:
                        marks.append((mname, margs))
                        if mname not in KNOWN_MARKERS:
                            errors.append(
                                f"{rel}:{node.lineno} {qual_name}: unregistered marker @{mname}"
                            )

                mark_names = {m for m, _ in marks}
                if "meta" in mark_names:
                    errors.append(
                        f"{rel}:{node.lineno} {qual_name}: tier test must not carry @pytest.mark.meta"
                    )

                tier_marks = mark_names & tier_marker_set
                if tier_marks != {expected_tier}:
                    errors.append(
                        f"{rel}:{node.lineno} {qual_name}: expected exact tier marker "
                        f"{{{expected_tier!r}}}, got {sorted(tier_marks)}"
                    )

                raw_feature_ids: list[str] = []
                for m, margs in marks:
                    if m != "feature":
                        continue
                    str_args = [a for a in margs if isinstance(a, str) and a.strip()]
                    if not str_args:
                        errors.append(
                            f"{rel}:{node.lineno} {qual_name}: empty/non-string @pytest.mark.feature(...) call"
                        )
                    raw_feature_ids.extend(str_args)

                if len(raw_feature_ids) != len(set(raw_feature_ids)):
                    errors.append(
                        f"{rel}:{node.lineno} {qual_name}: duplicate feature IDs in decorators {raw_feature_ids}"
                    )

                valid_fids: list[str] = []
                for fid in raw_feature_ids:
                    if fid not in ALL_FEATURE_IDS:
                        errors.append(
                            f"{rel}:{node.lineno} {qual_name}: invalid feature ID {fid!r}"
                        )
                    else:
                        valid_fids.append(fid)

                if expected_tier in ("tier1", "tier2"):
                    if len(valid_fids) != 1:
                        errors.append(
                            f"{rel}:{node.lineno} {qual_name}: {expected_tier} test must carry "
                            f"exact single @pytest.mark.feature('F<N>'), got {valid_fids}"
                        )
                else:
                    if len(set(valid_fids)) < 2:
                        errors.append(
                            f"{rel}:{node.lineno} {qual_name}: {expected_tier} test must carry "
                            f">= 2 distinct valid @pytest.mark.feature('F<N>') tags, got {valid_fids}"
                        )

                is_live = "live_network" in mark_names
                counts[expected_tier] += 1
                if not is_live:
                    offline_counts[expected_tier] += 1
                    for fid in set(valid_fids):
                        feature_counts[expected_tier][fid] += 1

    meta_tree = ast.parse(
        (E2E_DIR / "test_suite_meta.py").read_text(encoding="utf-8"),
        filename=str(E2E_DIR / "test_suite_meta.py"),
    )
    meta_count = len(_iter_test_functions_with_decorators(meta_tree))

    e2e_total = sum(counts.values())
    e2e_offline_total = sum(offline_counts.values())
    counts["e2e_total"] = e2e_total
    counts["meta"] = meta_count
    counts["grand_total"] = e2e_total + meta_count
    offline_counts["e2e_total"] = e2e_offline_total
    offline_counts["meta"] = meta_count
    offline_counts["grand_total"] = e2e_offline_total + meta_count

    return {
        "counts": counts,
        "offline_counts": offline_counts,
        "module_counts": module_counts,
        "feature_counts": feature_counts,
        "errors": errors,
    }


@pytest.mark.meta
def test_meta_all_four_tiers_feature_coverage_and_marker_hygiene() -> None:
    stats = _collect_suite_tier_stats()
    assert not stats["errors"], "Marker / feature hygiene errors:\n" + "\n".join(stats["errors"])

    mods = stats["module_counts"]
    assert mods["tier1"] >= 6, f"Expected >= 6 Tier 1 modules (incl. test_f22_learning_guide.py), got {mods['tier1']}"
    assert (E2E_DIR / "tier1_features" / "test_f22_learning_guide.py").is_file()
    assert mods["tier2"] >= 6, f"Expected >= 6 Tier 2 modules (incl. test_f22_boundaries.py), got {mods['tier2']}"
    assert (E2E_DIR / "tier2_boundaries" / "test_f22_boundaries.py").is_file()
    assert mods["tier3"] >= 2, f"Expected >= 2 Tier 3 modules, got {mods['tier3']}"
    assert mods["tier4"] >= 5, f"Expected >= 5 Tier 4 modules, got {mods['tier4']}"

    off = stats["offline_counts"]
    assert off["tier1"] >= 110, f"Expected >= 110 offline Tier 1 tests, got {off['tier1']}"
    assert off["tier2"] >= 110, f"Expected >= 110 offline Tier 2 tests, got {off['tier2']}"
    assert off["tier3"] >= 25, f"Expected >= 25 offline Tier 3 tests, got {off['tier3']}"
    assert off["tier4"] >= 12, f"Expected >= 12 offline Tier 4 tests, got {off['tier4']}"
    assert off["e2e_total"] >= 257, f"Expected >= 257 offline Tier 1-4 E2E tests, got {off['e2e_total']}"

    fc = stats["feature_counts"]
    for fid in ALL_FEATURE_IDS:
        assert fc["tier1"][fid] >= 5, f"Feature {fid} has only {fc['tier1'][fid]} Tier 1 tests (< 5)"
        assert fc["tier2"][fid] >= 5, f"Feature {fid} has only {fc['tier2'][fid]} Tier 2 tests (< 5)"
        assert fc["tier3"][fid] >= 1, f"Feature {fid} has 0 Tier 3 pairwise tests"
        assert fc["tier4"][fid] >= 1, f"Feature {fid} has 0 Tier 4 scenario tests"


@pytest.mark.meta
def test_meta_pytest_collect_only_zero_errors_and_warnings() -> None:
    import importlib.util

    stats = _collect_suite_tier_stats()
    base_cmd = [
        sys.executable,
        "-m",
        "pytest",
        "--strict-markers",
        "-W",
        "error",
    ]
    if importlib.util.find_spec("pytest_asyncio") is not None:
        base_cmd.extend(["-o", "asyncio_default_fixture_loop_scope=function"])

    def _run_collect(marker_expr: str | None = None) -> int:
        cmd = [*base_cmd, "--collect-only", "-q", str(E2E_DIR)]
        if marker_expr is not None:
            cmd.extend(["-m", marker_expr])
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, (
            f"pytest --collect-only (m={marker_expr!r}) failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        m = re.search(r"(\d+)(?:/\d+)?\s+tests?\s+collected", proc.stdout)
        assert m is not None, f"Could not parse collected test count (m={marker_expr!r}) from:\n{proc.stdout}"
        return int(m.group(1))

    has_tier5 = any(p.is_dir() and p.name.startswith("tier5") for p in E2E_DIR.iterdir())
    collected_all = _run_collect()
    assert collected_all >= 273, f"Expected >= 273 collected tests across Tiers 1-4 + Meta, got {collected_all}"
    expected_grand = stats["counts"]["e2e_total"] + stats["counts"]["meta"]
    if has_tier5:
        assert collected_all >= expected_grand
    else:
        assert collected_all == expected_grand, (
            f"Collected count {collected_all} != AST count {expected_grand}"
        )

    selector_expectations = (
        ("tier1 and not live_network", 110, stats["offline_counts"]["tier1"]),
        ("tier2 and not live_network", 110, stats["offline_counts"]["tier2"]),
        ("tier3 and not live_network", 25, stats["offline_counts"]["tier3"]),
        ("tier4 and not live_network", 12, stats["offline_counts"]["tier4"]),
    )
    for expr, min_count, ast_exact in selector_expectations:
        sel_count = _run_collect(expr)
        assert sel_count >= min_count, f"Selector {expr!r} collected {sel_count} < {min_count}"
        assert sel_count == ast_exact, f"Selector {expr!r} collected {sel_count} != AST {ast_exact}"

    offline_all = _run_collect("not live_network")
    assert offline_all >= 273, f"Selector 'not live_network' collected {offline_all} < 273"


@pytest.mark.meta
def test_meta_mock_openai_server_live_json_sse_and_faults(
    mock_openai_server: MockOpenAIServer,
    http_client: HttpSseClient,
) -> None:
    # 1. Non-streaming JSON mode with usage
    mock_openai_server.config.prompt_tokens = 111
    mock_openai_server.config.completion_tokens = 22
    r_json = http_client.request_json(
        "POST",
        f"{mock_openai_server.base_url}/chat/completions",
        body={
            "model": "openai/gpt-4o-mini",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": False,
        },
        headers={"Authorization": "Bearer sk-meta-test"},
    )
    assert r_json.status == 200
    assert r_json.json_body["choices"][0]["message"]["content"]
    assert r_json.json_body["usage"] == {
        "prompt_tokens": 111,
        "completion_tokens": 22,
        "total_tokens": 133,
    }
    assert len(mock_openai_server.captured_requests) == 1
    assert mock_openai_server.captured_requests[0].headers["authorization"] == "Bearer sk-meta-test"

    # 2. Streaming SSE mode with usage + [DONE]
    mock_openai_server.config.custom_chunks = ["Chunk A ", "Chunk B ", "Chunk C [1]."]
    mock_openai_server.config.openrouter_noise_mode = True
    r_sse = http_client.stream_sse(
        "POST",
        f"{mock_openai_server.base_url}/chat/completions",
        body={
            "model": "openai/gpt-4o-mini",
            "messages": [{"role": "user", "content": "Stream me"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    assert r_sse.status == 200
    assert r_sse.headers["content-type"].startswith("text/event-stream")
    assert r_sse.ttft_ms is not None and r_sse.ttft_ms >= 0.0
    assert r_sse.events[-1].data_raw == "[DONE]"
    content_frames = [
        e.data_json["choices"][0]["delta"]["content"]
        for e in r_sse.events
        if isinstance(e.data_json, dict)
        and e.data_json.get("choices")
        and e.data_json["choices"][0].get("delta", {}).get("content")
    ]
    assert len(content_frames) == 3
    usage_frames = [
        e.data_json["usage"]
        for e in r_sse.events
        if isinstance(e.data_json, dict) and e.data_json.get("usage")
    ]
    assert len(usage_frames) == 1 and usage_frames[0]["total_tokens"] == 133

    # 3. include_usage=False + hallucinated_citation_mode=True
    mock_openai_server.reset()
    mock_openai_server.config.include_usage = False
    mock_openai_server.config.hallucinated_citation_mode = True
    r_no_usage = http_client.request_json(
        "POST",
        f"{mock_openai_server.base_url}/chat/completions",
        body={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}], "stream": False},
    )
    assert r_no_usage.status == 200
    assert "usage" not in r_no_usage.json_body
    assert "[99]" in r_no_usage.json_body["choices"][0]["message"]["content"]

    # 4. mid_stream_error=True drops before [DONE] and triggers stream_aborted even with custom_chunks=[]
    mock_openai_server.reset()
    mock_openai_server.config.mid_stream_error = True
    r_drop = http_client.stream_sse(
        "POST",
        f"{mock_openai_server.base_url}/chat/completions",
        body={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "Drop"}], "stream": True},
    )
    assert r_drop.status == 200
    assert r_drop.stream_aborted is True
    assert not any(e.data_raw == "[DONE]" for e in r_drop.events)

    mock_openai_server.reset()
    mock_openai_server.config.mid_stream_error = True
    mock_openai_server.config.custom_chunks = []
    r_drop_empty = http_client.stream_sse(
        "POST",
        f"{mock_openai_server.base_url}/chat/completions",
        body={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "Drop empty"}], "stream": True},
    )
    assert r_drop_empty.status == 200
    assert r_drop_empty.stream_aborted is True
    assert not any(e.data_raw == "[DONE]" for e in r_drop_empty.events)

    # 5. JSON planner MUST preserve [REDACTED_*] tokens verbatim and NEVER fabricate benign fallback queries
    mock_openai_server.reset()
    r_plan = http_client.request_json(
        "POST",
        f"{mock_openai_server.base_url}/chat/completions",
        body={
            "model": "openai/gpt-4o-mini",
            "messages": [{"role": "user", "content": "Check status for [REDACTED_EMAIL_1] [REDACTED_SSN_1]"}],
            "response_format": {"type": "json_object"},
            "stream": False,
        },
    )
    assert r_plan.status == 200
    plan_content = r_plan.json_body["choices"][0]["message"]["content"]
    assert "[REDACTED_EMAIL_1]" in plan_content and "[REDACTED_SSN_1]" in plan_content

    r_plan_only = http_client.request_json(
        "POST",
        f"{mock_openai_server.base_url}/chat/completions",
        body={
            "model": "openai/gpt-4o-mini",
            "messages": [{"role": "user", "content": "[REDACTED_EMAIL_1]"}],
            "response_format": {"type": "json_object"},
            "stream": False,
        },
    )
    assert r_plan_only.status == 200
    plan_only_content = r_plan_only.json_body["choices"][0]["message"]["content"]
    assert "mobile hybrid ai benchmark" not in plan_only_content.lower()
    assert "[REDACTED_EMAIL_1]" in plan_only_content

    # 5b. Long >15-word wrapped planner prompt MUST preserve ALL trailing [REDACTED_*] tokens (D1 regression)
    r_plan_long = http_client.request_json(
        "POST",
        f"{mock_openai_server.base_url}/chat/completions",
        body={
            "model": "openai/gpt-4o-mini",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Decompose the following multi-step mobile hardware research question into concise web "
                        "search sub-queries comparing edge accelerators for account [REDACTED_EMAIL_1] "
                        "using credential [REDACTED_API_KEY_1] and identifier [REDACTED_SSN_1]"
                    ),
                }
            ],
            "response_format": {"type": "json_object"},
            "stream": False,
        },
    )
    assert r_plan_long.status == 200
    plan_long_parsed = json.loads(r_plan_long.json_body["choices"][0]["message"]["content"])
    assert len(plan_long_parsed["sub_queries"]) >= 1
    first_sub_q = plan_long_parsed["sub_queries"][0]
    assert "[REDACTED_EMAIL_1]" in first_sub_q
    assert "[REDACTED_API_KEY_1]" in first_sub_q
    assert "[REDACTED_SSN_1]" in first_sub_q

    # 6. hallucinated_citation_mode=True still appends [99]/[42] when custom_chunks is set
    mock_openai_server.reset()
    mock_openai_server.config.custom_chunks = ["Clean [1]."]
    mock_openai_server.config.hallucinated_citation_mode = True
    r_halluc = http_client.stream_sse(
        "POST",
        f"{mock_openai_server.base_url}/chat/completions",
        body={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "Halluc"}], "stream": True},
    )
    joined_halluc = "".join(
        e.data_json["choices"][0]["delta"]["content"]
        for e in r_halluc.events
        if isinstance(e.data_json, dict)
        and e.data_json.get("choices")
        and e.data_json["choices"][0].get("delta", {}).get("content")
    )
    assert "[99]" in joined_halluc and "[42]" in joined_halluc

    # 7. malformed_sse_chunk=True emits non-JSON data frame before valid deltas
    mock_openai_server.reset()
    mock_openai_server.config.malformed_sse_chunk = True
    mock_openai_server.config.custom_chunks = ["Valid delta."]
    r_mal = http_client.stream_sse(
        "POST",
        f"{mock_openai_server.base_url}/chat/completions",
        body={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "Mal"}], "stream": True},
    )
    assert any(e.data_json is None and "malformed" in e.data_raw for e in r_mal.events)
    assert any(
        isinstance(e.data_json, dict)
        and e.data_json.get("choices")
        and e.data_json["choices"][0].get("delta", {}).get("content") == "Valid delta."
        for e in r_mal.events
    )

    # 8. Transfer-Encoding: chunked POST body, negative chunk rejection (D5) & non-UTF8 POST body
    mock_openai_server.reset()
    chunked_payload = b'{"model":"openai/gpt-4o-mini","messages":[{"role":"user","content":"Chunked hi"}],"stream":false}'
    conn = http.client.HTTPConnection("127.0.0.1", mock_openai_server.port, timeout=10.0)
    try:
        conn.putrequest("POST", "/v1/chat/completions")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Transfer-Encoding", "chunked")
        conn.endheaders()
        conn.send(f"{len(chunked_payload):x}\r\n".encode("ascii") + chunked_payload + b"\r\n0\r\n\r\n")
        resp_c = conn.getresponse()
        assert resp_c.status == 200
        resp_c.read()
    finally:
        conn.close()
    assert mock_openai_server.captured_requests[-1].json_body["messages"][0]["content"] == "Chunked hi"

    conn_neg = http.client.HTTPConnection("127.0.0.1", mock_openai_server.port, timeout=10.0)
    try:
        conn_neg.putrequest("POST", "/v1/chat/completions")
        conn_neg.putheader("Content-Type", "application/json")
        conn_neg.putheader("Transfer-Encoding", "chunked")
        conn_neg.endheaders()
        conn_neg.send(b"-5\r\nhello\r\n0\r\n\r\n")
        resp_neg = conn_neg.getresponse()
        assert resp_neg.status == 400
        resp_neg.read()
    finally:
        conn_neg.close()

    r_non_utf8 = http_client.request_raw(
        "POST",
        f"{mock_openai_server.base_url}/chat/completions",
        raw_body=b"\xff\xfe\xfd",
        headers={"Content-Type": "application/json"},
    )
    assert r_non_utf8.status == 200

    # 9. stop() then start() clears _stop_event so delays work after restart
    mock_openai_server.stop()
    mock_openai_server.start()
    mock_openai_server.config.delay_before_headers_s = 0.12
    t0 = time.monotonic()
    r_delay = http_client.request_json(
        "POST",
        f"{mock_openai_server.base_url}/chat/completions",
        body={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "Delay"}], "stream": False},
    )
    elapsed_s = time.monotonic() - t0
    assert r_delay.status == 200 and elapsed_s >= 0.08

    # 10. force_http_status=503
    mock_openai_server.reset()
    mock_openai_server.config.force_http_status = 503
    r_503 = http_client.request_json(
        "POST",
        f"{mock_openai_server.base_url}/chat/completions",
        body={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "Fail"}]},
    )
    assert r_503.status == 503
    assert "error" in r_503.json_body


@pytest.mark.meta
def test_meta_mock_search_and_ssrf_server_live_loopback(
    mock_search_server: MockSearchAndSsrfServer,
    http_client: HttpSseClient,
) -> None:
    base = mock_search_server.base_url

    # 1. All 5 search wire schemas
    r_tavily = http_client.request_json("POST", f"{base}/search", body={"query": "tavily query"})
    assert r_tavily.status == 200 and len(r_tavily.json_body["results"]) == 2

    r_brave = http_client.request_json("GET", f"{base}/res/v1/web/search?q=brave+query")
    assert r_brave.status == 200 and len(r_brave.json_body["web"]["results"]) == 2

    r_wiki = http_client.request_json("GET", f"{base}/w/api.php?srsearch=wiki+query")
    assert r_wiki.status == 200 and len(r_wiki.json_body["query"]["search"]) == 2

    r_hn = http_client.request_json("GET", f"{base}/api/v1/search?query=hn+query")
    assert r_hn.status == 200 and len(r_hn.json_body["hits"]) == 2

    r_arxiv = http_client.request_raw("GET", f"{base}/api/query?search_query=arxiv+query")
    assert r_arxiv.status == 200
    atom_root = ET.fromstring(r_arxiv.raw_body.decode("utf-8"))
    assert atom_root.tag.endswith("feed")

    queries = mock_search_server.captured_search_queries()
    assert {"tavily query", "brave query", "wiki query", "hn query", "arxiv query"}.issubset(
        set(queries)
    )

    # 1b. >= 12 mock results on /api/query produces valid zero-padded ISO-8601 date
    mock_search_server.config.results = [
        {"title": f"Paper {i}", "url": f"https://arxiv.org/abs/2601.{i:05d}", "snippet": f"Snippet {i}"}
        for i in range(12)
    ]
    r_arxiv12 = http_client.request_raw("GET", f"{base}/api/query?search_query=twelve")
    assert r_arxiv12.status == 200
    arxiv_text = r_arxiv12.raw_body.decode("utf-8")
    assert "2026-01-12T00:00:00Z" in arxiv_text
    assert "2026-01-012T00:00:00Z" not in arxiv_text

    # 2. SSRF redirects & /secret canary accounting
    assert len(mock_search_server.secret_hits) == 0
    r_red_lb = http_client.request_raw("GET", f"{base}/redirect/loopback")
    assert r_red_lb.status == 302
    assert r_red_lb.headers["location"] == f"http://127.0.0.1:{mock_search_server.port}/secret"

    r_red_meta = http_client.request_raw("GET", f"{base}/redirect/metadata")
    assert r_red_meta.status == 302
    assert "169.254.169.254" in r_red_meta.headers["location"]

    assert len(mock_search_server.secret_hits) == 0
    r_sec = http_client.request_raw("GET", f"{base}/secret")
    assert r_sec.status == 200 and r_sec.raw_body.decode("utf-8") == SSRF_CANARY_TOKEN
    assert len(mock_search_server.secret_hits) == 1

    # 3. Oversized endpoint guarantees OVERSIZED_CANARY_TOKEN even at oversized_bytes=1_600_100
    mock_search_server.config.oversized_bytes = 1_600_100
    r_big = http_client.request_raw("GET", f"{base}/oversized", timeout=15.0)
    assert r_big.status == 200
    assert len(r_big.raw_body) > 1_600_000
    assert OVERSIZED_CANARY_TOKEN.encode("utf-8") in r_big.raw_body

    # Also verify early client abort does not crash server
    conn = http.client.HTTPConnection("127.0.0.1", mock_search_server.port, timeout=10.0)
    conn.request("GET", "/oversized")
    resp = conn.getresponse()
    assert resp.status == 200
    first_chunk = resp.read(4096)
    assert len(first_chunk) == 4096
    conn.close()

    # 4. Global search fault override
    mock_search_server.config.force_http_status = 503
    r_503 = http_client.request_json("POST", f"{base}/search", body={"query": "degraded"})
    assert r_503.status == 503


@pytest.mark.meta
def test_meta_reference_oracles_math_leakage_and_checksums() -> None:
    # 1. Synthetic 4-class router probability oracle
    synthetic_model = {
        "classes": list(ROUTER_CLASSES),
        "calibration": {"temperature": 1.25},
        "tfidf_vocab": {
            "w:summarize": {"index": 0, "idf": 2.0, "weights": [2.5, -0.5, -1.0, -1.0]},
            "w:latest": {"index": 1, "idf": 2.5, "weights": [-1.2, -0.8, 2.8, 0.2]},
            "c: sum": {"index": 2, "idf": 1.5, "weights": [1.5, 0.0, -0.7, -0.8]},
        },
        "dense_features": [
            {
                "name": fname,
                "mean": 0.0,
                "std": 1.0,
                "weights": [0.1, 0.0, 0.0, 0.0] if fname == "local_transform_prefix" else [0.0, 0.0, 0.0, 0.0],
            }
            for fname in DENSE_FEATURE_NAMES
        ],
        "intercepts": [0.1, 0.0, -0.1, 0.0],
    }
    dense = oracle_extract_dense_features("Summarize this note today?")
    assert len(dense) == 18 and dense["local_transform_prefix"] == 1.0 and dense["question_mark_count"] == 1.0

    # Oracle dense feature edge-case parity checks (PROJECT.md § 5.1)
    assert oracle_extract_dense_features("Check benchmarks from ２０２６.")["recent_year_count"] == 1.0
    assert (
        oracle_extract_dense_features(
            "Visit https://example.com/a/very/long/path/that/exceeds/sixty/characters/in/total/length"
        )["embedded_block_indicator"]
        == 0.0
    )
    # Parenthesized URL followed by real colon + >=60 chars MUST still trigger embedded_block_indicator (D2)
    assert (
        oracle_extract_dense_features(
            "Review vector indexing benchmarks (https://example.com/path): "
            "How does StreamingDiskANN handle concurrent real-time deletes and upserts without stalls?"
        )["embedded_block_indicator"]
        == 1.0
    )
    assert (
        oracle_extract_dense_features(
            "Explain Kepler's second law about a planet's orbital sweep speed clearly."
        )["embedded_block_indicator"]
        == 0.0
    )
    assert oracle_extract_dense_features("Summarize, please, this short draft.")["local_transform_prefix"] == 1.0
    assert oracle_extract_dense_features("- space bullet item\n1. numbered item")["list_item_count"] == 2.0
    assert oracle_extract_dense_features("-\ttab after dash")["list_item_count"] == 0.0

    out_local = oracle_compute_router_probabilities(synthetic_model, "Summarize this paragraph cleanly.")
    out_cloud = oracle_compute_router_probabilities(synthetic_model, "What is the latest news?")
    for out in (out_local, out_cloud):
        assert abs(sum(out["probabilities"].values()) - 1.0) <= 1e-12
        assert abs(
            out["p_cloud"] - (out["probabilities"]["CLOUD_FRESHNESS"] + out["probabilities"]["CLOUD_COMPLEX_RESEARCH"])
        ) <= 1e-12
        assert 0.0 <= out["normalized_entropy"] <= 1.0
    assert out_local["p_cloud"] < out_cloud["p_cloud"]

    # Zero std must NOT raise ZeroDivisionError; non-positive/non-finite temperature MUST raise ValueError (D3)
    zero_std_model = dict(
        synthetic_model,
        dense_features=[
            dict(f, std=0.0 if f["name"] == "url_count" else f["std"])
            for f in synthetic_model["dense_features"]
        ],
    )
    out_zstd = oracle_compute_router_probabilities(zero_std_model, "Summarize this note.")
    assert abs(sum(out_zstd["probabilities"].values()) - 1.0) <= 1e-12

    for bad_temp in (0.0, -1.5, float("nan"), float("inf"), float("-inf")):
        bad_temp_model = dict(synthetic_model, calibration={"temperature": bad_temp})
        with pytest.raises(ValueError):
            oracle_compute_router_probabilities(bad_temp_model, "Summarize this note.")

    # Temperature scaling monotonicity: higher T increases entropy
    hot_model = dict(synthetic_model, calibration={"temperature": 4.0})
    out_hot = oracle_compute_router_probabilities(hot_model, "Summarize this paragraph cleanly.")
    assert out_hot["normalized_entropy"] > out_local["normalized_entropy"]

    # 2. Trigram Jaccard oracle exact boundaries
    assert oracle_word_trigram_jaccard("alpha beta gamma delta", "alpha beta gamma delta") == pytest.approx(1.0)
    assert oracle_word_trigram_jaccard("alpha beta gamma", "one two three") == pytest.approx(0.0)
    a49 = " ".join(f"w{i}" for i in range(1, 52))
    b49 = a49 + " " + " ".join(f"b{i}" for i in range(1, 52))
    assert oracle_word_trigram_jaccard(a49, b49) == pytest.approx(0.49, abs=1e-12)
    a50 = " ".join(f"w{i}" for i in range(1, 8))
    b50 = a50 + " " + " ".join(f"b{i}" for i in range(1, 6))
    assert oracle_word_trigram_jaccard(a50, b50) == pytest.approx(0.50, abs=1e-12)

    # 3. Checksum validators
    assert luhn_valid("4532-0151-1283-0366") and luhn_valid("3782-822463-10005")
    assert not luhn_valid("4532-0151-1283-0367") and not luhn_valid("4111-1111-1111-1112")
    assert iban_mod97_valid("DE89 3704 0044 0532 0130 00") and iban_mod97_valid("GB82 WEST 1234 5698 7654 32")
    assert not iban_mod97_valid("DE89 3704 0044 0532 0130 01")
    assert aba_mod10_valid("021000021") and aba_mod10_valid("121000358")
    assert not aba_mod10_valid("021000022")
    assert ssn_ssa_valid("123-45-6789") and ssn_ssa_valid("665-99-9999") and ssn_ssa_valid("899-99-9999")
    assert not ssn_ssa_valid("000-45-6789") and not ssn_ssa_valid("666-45-6789")
    assert not ssn_ssa_valid("900-45-6789") and not ssn_ssa_valid("123-00-6789") and not ssn_ssa_valid("123-45-0000")


@pytest.mark.meta
def test_meta_harness_parsers_comments_and_validators_regressions(tmp_path: pathlib.Path) -> None:
    # 1. ApkInspector.parse_uses_native_libraries_from_xmltree (no 0x0101028e false match)
    sample_xmltree = """\
    E: application (line=10)
      E: uses-native-library (line=11)
        A: android:name(0x01010003)="libOpenCL.so" (Raw: "libOpenCL.so")
        A: android:required(0x0101028e)=(type 0x12)0xffffffff
      E: uses-native-library (line=12)
        A: android:name(0x01010003)="libvndksupport.so" (Raw: "libvndksupport.so")
        A: android:required(0x0101028e)=(type 0x12)0x0
      E: uses-native-library (line=13)
        A: http://schemas.android.com/apk/res/android:name(0x01010003)="libFoo.so"
        A: http://schemas.android.com/apk/res/android:required(0x0101028e)=true
      E: uses-native-library (line=14)
        A: http://schemas.android.com/apk/res/android:name(0x01010003)="libBar.so"
        A: http://schemas.android.com/apk/res/android:required(0x0101028e)=false
    """
    parsed_libs = ApkInspector.parse_uses_native_libraries_from_xmltree(sample_xmltree)
    assert parsed_libs == {
        "libOpenCL.so": True,
        "libvndksupport.so": False,
        "libFoo.so": True,
        "libBar.so": False,
    }

    # 1b. ApkInspector.parse_sdk_versions_from_badging supports BOTH aapt2 35.0.0 minSdkVersion & legacy sdkVersion (R2-B1)
    badging_35 = (
        "package: name='com.example.router' versionCode='1' compileSdkVersion='35'\n"
        "minSdkVersion:'24'\n"
        "targetSdkVersion:'35'\n"
    )
    assert ApkInspector.parse_sdk_versions_from_badging(badging_35) == {
        "minSdk": 24,
        "targetSdk": 35,
        "compileSdk": 35,
    }
    badging_legacy = (
        "package: name='com.example.router' versionCode='1' compileSdkVersion='35'\n"
        "sdkVersion:'24'\n"
        "targetSdkVersion:'35'\n"
    )
    assert ApkInspector.parse_sdk_versions_from_badging(badging_legacy) == {
        "minSdk": 24,
        "targetSdk": 35,
        "compileSdk": 35,
    }

    # 2. to_plain_data on Python 3.12 (str, Enum) & MappingProxyType
    class _StrEnum(str, enum.Enum):
        LOCAL = "LOCAL"
        EMAIL = "EMAIL"

    plain_val = to_plain_data(_StrEnum.LOCAL)
    assert plain_val == "LOCAL" and type(plain_val) is str
    plain_map = to_plain_data(types.MappingProxyType({_StrEnum.EMAIL: [_StrEnum.LOCAL]}))
    assert plain_map == {"EMAIL": ["LOCAL"]}

    # 3. strip_kotlin_comments (including backtick identifiers with apostrophes) & strip_config_comments
    kt_src = (
        '// mavenCentral() before google()\n'
        '/* outer /* nested mavenCentral() */ still commented */\n'
        'val url = "https://maven-central.storage-download.googleapis.com/maven2/"\n'
        'fun `don\'t crash on apostrophe`() { // TRIM_MEMORY_RUNNING_LOW\n}\n'
    )
    cleaned_kt = strip_kotlin_comments(kt_src)
    assert "mavenCentral()" not in cleaned_kt
    assert "TRIM_MEMORY_RUNNING_LOW" not in cleaned_kt
    assert "`don't crash on apostrophe`" in cleaned_kt
    assert '"https://maven-central.storage-download.googleapis.com/maven2/"' in cleaned_kt
    assert "secret" not in strip_config_comments('key = "val" # secret\n', ".toml")
    assert "hidden" not in strip_config_comments("<root><!-- hidden --><a/></root>", ".xml")

    # 4. AndroidSourceContractInspector fail-fast when android/ missing/empty, comment-only rejection & string-brace safety (D7)
    empty_inspector = AndroidSourceContractInspector(tmp_path)
    with pytest.raises(AssertionError):
        empty_inspector.find_fake_llm_patterns_in_main()
    with pytest.raises(AssertionError):
        empty_inspector.check_assets_model_weights()
    with pytest.raises(AssertionError):
        empty_inspector.find_hilt_references()

    empty_android_root = tmp_path / "empty_android_repo"
    (empty_android_root / "android").mkdir(parents=True)
    with pytest.raises(AssertionError):
        AndroidSourceContractInspector(empty_android_root).find_hilt_references()

    tel_dir = tmp_path / "android" / "telemetry" / "src" / "main"
    tel_dir.mkdir(parents=True)
    (tel_dir / "Dummy.kt").write_text(
        "// TODO: BATTERY_PROPERTY_CAPACITY getThermalHeadroom isNaN()\nclass Dummy\n",
        encoding="utf-8",
    )
    guards = AndroidSourceContractInspector(tmp_path).check_telemetry_api_guards()
    assert guards["battery_property_capacity"] is False
    assert guards["get_thermal_headroom"] is False
    assert guards["headroom_nan_guard"] is False

    (tmp_path / "android" / "settings.gradle.kts").write_text(
        'pluginManagement {\n'
        '    val braceLiteral = "}"\n'
        '    repositories {\n'
        '        google()\n'
        '        maven("https://maven-central.storage-download.googleapis.com/maven2/")\n'
        '        mavenCentral()\n'
        '    }\n'
        '}\n'
        'dependencyResolutionManagement {\n'
        '    repositories {\n'
        '        google()\n'
        '        maven("https://maven-central.storage-download.googleapis.com/maven2/")\n'
        '        mavenCentral()\n'
        '    }\n'
        '}\n',
        encoding="utf-8",
    )
    repo_order = AndroidSourceContractInspector(tmp_path).check_settings_gradle_repo_order()
    assert repo_order["pluginManagement"]["google_pos"] < repo_order["pluginManagement"]["mirror_pos"]

    # 5. validate_svg_file rejects <fakesvg>, accepts valid <svg>
    fake_svg = tmp_path / "fake.svg"
    fake_svg.write_text("<fakesvg>" + ("<rect/>" * 200) + "</fakesvg>", encoding="utf-8")
    with pytest.raises(AssertionError):
        validate_svg_file(fake_svg)

    good_svg = tmp_path / "good.svg"
    good_svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">' + ('<rect width="10" height="10"/>' * 60) + "</svg>",
        encoding="utf-8",
    )
    svg_info = validate_svg_file(good_svg)
    assert svg_info["counts"]["rect"] == 60

    # 6. validate_png_file rejects truncated & chunkless PNGs, accepts valid PNG
    trunc_png = tmp_path / "trunc.png"
    trunc_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 8)
    with pytest.raises(AssertionError):
        validate_png_file(trunc_png, min_bytes=10, min_width=1, min_height=1)

    no_idat_png = tmp_path / "no_idat.png"
    no_idat_png.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + struct.pack(">II", 500, 400)
        + b"\x00" * 6000
    )
    with pytest.raises(AssertionError):
        validate_png_file(no_idat_png, min_bytes=100, min_width=400, min_height=300)

    def _png_chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    ihdr_data = struct.pack(">IIBBBBB", 500, 400, 8, 2, 0, 0, 0)
    valid_png = tmp_path / "valid.png"
    valid_png.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr_data)
        + _png_chunk(b"IDAT", zlib.compress(b"\x00" * 512))
        + _png_chunk(b"IEND", b"")
    )
    png_info = validate_png_file(valid_png, min_bytes=50, min_width=400, min_height=300)
    assert png_info["width"] == 500 and png_info["height"] == 400

    # 7. parse_junit_xml_dir respects suite-level attributes even with 0 <testcase> children
    junit_dir = tmp_path / "junit"
    junit_dir.mkdir()
    (junit_dir / "TEST-SuiteError.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<testsuite name="BrokenSuite" tests="3" failures="0" errors="1" skipped="2" />',
        encoding="utf-8",
    )
    summary = parse_junit_xml_dir(junit_dir, feature="F2")
    assert summary.total_tests == 3
    assert summary.failures == 0
    assert summary.errors == 1
    assert summary.skipped == 2

    # 8. HttpSseClient.stream_sse distinguishes valid 0\r\n\r\n chunked empty stream vs zero-chunk abrupt EOF (D4)
    def _run_raw_chunked_response(raw_wire: bytes) -> Any:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]

        def _serve_one() -> None:
            try:
                conn, _ = srv.accept()
                try:
                    conn.settimeout(2.0)
                    conn.recv(4096)
                    conn.sendall(raw_wire)
                finally:
                    conn.close()
            finally:
                srv.close()

        th = threading.Thread(target=_serve_one, daemon=True)
        th.start()
        try:
            return HttpSseClient().stream_sse(
                "GET", f"http://127.0.0.1:{port}/stream", timeout=5.0
            )
        finally:
            th.join(timeout=3.0)

    clean_empty = _run_raw_chunked_response(
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: text/event-stream\r\n"
        b"Transfer-Encoding: chunked\r\n\r\n"
        b"0\r\n\r\n"
    )
    assert clean_empty.status == 200
    assert clean_empty.events == []
    assert clean_empty.stream_aborted is False

    abrupt_zero_chunk = _run_raw_chunked_response(
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: text/event-stream\r\n"
        b"Transfer-Encoding: chunked\r\n\r\n"
    )
    assert abrupt_zero_chunk.status == 200
    assert abrupt_zero_chunk.events == []
    assert abrupt_zero_chunk.stream_aborted is True


def validate_test_ready_md(
    text: str, *, actual_counts: dict[str, int] | None = None
) -> list[str]:
    """Validate `TEST_READY.md` schema, required commands, F1-F22 coverage, Gate B sign-off, and Tier 1-4 counts."""
    errors: list[str] = []
    if len(text.strip()) < 800:
        errors.append(f"TEST_READY.md too short ({len(text.strip())} < 800 chars).")

    fence_info = parse_markdown_fences(text)
    if not fence_info["balanced"]:
        errors.append(
            f"Unclosed Markdown code fence in TEST_READY.md at line {fence_info['unclosed_line']}."
        )

    placeholder_rx = re.compile(
        r"\b(?:TODO|TBD|FIXME|XXX)\b|<count>|<date>|<T[34]>|<T_E2E>|<T_META>|<T_GRAND>|\[\s*placeholder\s*\]",
        re.IGNORECASE,
    )
    ph_hits = sorted({m.group(0) for m in placeholder_rx.finditer(text)})
    if ph_hits:
        errors.append(f"Unresolved placeholder token(s) in TEST_READY.md: {ph_hits}")

    # Mandatory runner command tokens
    if "--strict-markers" not in text:
        errors.append("Missing `--strict-markers` flag in TEST_READY.md commands.")
    if "tests/e2e" not in text:
        errors.append("Missing `tests/e2e` target path in TEST_READY.md commands.")
    for tier_num in (1, 2, 3, 4):
        if f'-m "tier{tier_num}' not in text and f"-m tier{tier_num}" not in text:
            errors.append(f"Missing canonical `-m \"tier{tier_num}...\"` command in TEST_READY.md.")
    if '-m "not live_network"' not in text:
        errors.append('Missing canonical `-m "not live_network"` command in TEST_READY.md.')

    # Feature coverage F1-F22
    missing_fids = [fid for fid in ALL_FEATURE_IDS if not re.search(rf"\b{fid}\b", text)]
    if missing_fids:
        errors.append(f"Missing feature ID(s) in TEST_READY.md: {missing_fids}")

    # Gate B pass sign-off & TEST_INFRA.md link
    if not re.search(r"\bGate\s+B\b", text, re.IGNORECASE):
        errors.append("Missing Gate B sign-off reference in TEST_READY.md.")
    if re.search(
        r"\bGate\s+B\b[^\n]{0,30}\b(?:FAIL(?:ED)?|NOT\s+PASS(?:ED)?|PENDING|BLOCKED)\b",
        text,
        re.IGNORECASE,
    ):
        errors.append(
            "TEST_READY.md contains a negated/unpassed Gate B status (FAILED/NOT PASSED/PENDING/BLOCKED)."
        )
    elif not re.search(r"\bGate\s+B\b[^\n]{0,40}\bPASS(?:ED)?\b", text, re.IGNORECASE):
        errors.append("Missing positive Gate B PASS/PASSED proximity sign-off in TEST_READY.md.")
    if "TEST_INFRA.md" not in text:
        errors.append("Missing reference to TEST_INFRA.md in TEST_READY.md.")

    # Parse Tier 1, Tier 2, Tier 3, Tier 4, and E2E Total counts from pipe tables or key-value lines
    parsed: dict[str, int] = {}
    row_patterns: dict[str, tuple[re.Pattern[str], re.Pattern[str]]] = {
        "tier1": (
            re.compile(r"^\|\s*\*?\*?Tier\s*1\*?\*?\s*\|[^|]*\|\s*\*?\*?(\d+)\*?\*?\s*\|", re.IGNORECASE),
            re.compile(r"^\s*[-*]?\s*\*?\*?Tier\s*1\*?\*?\s*:\s*\*?\*?(\d+)\*?\*?", re.IGNORECASE),
        ),
        "tier2": (
            re.compile(r"^\|\s*\*?\*?Tier\s*2\*?\*?\s*\|[^|]*\|\s*\*?\*?(\d+)\*?\*?\s*\|", re.IGNORECASE),
            re.compile(r"^\s*[-*]?\s*\*?\*?Tier\s*2\*?\*?\s*:\s*\*?\*?(\d+)\*?\*?", re.IGNORECASE),
        ),
        "tier3": (
            re.compile(r"^\|\s*\*?\*?Tier\s*3\*?\*?\s*\|[^|]*\|\s*\*?\*?(\d+)\*?\*?\s*\|", re.IGNORECASE),
            re.compile(r"^\s*[-*]?\s*\*?\*?Tier\s*3\*?\*?\s*:\s*\*?\*?(\d+)\*?\*?", re.IGNORECASE),
        ),
        "tier4": (
            re.compile(r"^\|\s*\*?\*?Tier\s*4\*?\*?\s*\|[^|]*\|\s*\*?\*?(\d+)\*?\*?\s*\|", re.IGNORECASE),
            re.compile(r"^\s*[-*]?\s*\*?\*?Tier\s*4\*?\*?\s*:\s*\*?\*?(\d+)\*?\*?", re.IGNORECASE),
        ),
        "e2e_total": (
            re.compile(
                r"^\|\s*\*?\*?(?:Total\s+E2E(?:\s*\(Tier\s*1[–-]4\))?|E2E\s+Total(?:\s*\(Tier\s*1[–-]4\))?)\*?\*?\s*\|[^|]*\|\s*\*?\*?(\d+)\*?\*?\s*\|",
                re.IGNORECASE,
            ),
            re.compile(
                r"^\s*[-*]?\s*\*?\*?(?:Total\s+E2E(?:\s*\(Tier\s*1[–-]4\))?|E2E\s+Total)\*?\*?\s*:\s*\*?\*?(\d+)\*?\*?",
                re.IGNORECASE,
            ),
        ),
    }

    for _, line in fence_info["prose_lines"]:
        stripped = line.strip()
        for key, (table_rx, kv_rx) in row_patterns.items():
            if key in parsed:
                continue
            m = table_rx.match(stripped) or kv_rx.match(stripped)
            if m:
                parsed[key] = int(m.group(1))

    min_thresholds = {
        "tier1": 110,
        "tier2": 110,
        "tier3": 25,
        "tier4": 12,
        "e2e_total": 257,
    }
    for key, min_val in min_thresholds.items():
        if key not in parsed:
            errors.append(f"Could not parse `{key}` count from TEST_READY.md summary table/lines.")
        elif parsed[key] < min_val:
            errors.append(f"TEST_READY.md `{key}` count {parsed[key]} < required minimum {min_val}.")

    if all(k in parsed for k in ("tier1", "tier2", "tier3", "tier4", "e2e_total")):
        tier_sum = parsed["tier1"] + parsed["tier2"] + parsed["tier3"] + parsed["tier4"]
        if parsed["e2e_total"] != tier_sum:
            errors.append(
                f"TEST_READY.md `e2e_total` ({parsed['e2e_total']}) != sum(Tier 1..4) ({tier_sum})."
            )

    if actual_counts is not None:
        for key in ("tier1", "tier2", "tier3", "tier4", "e2e_total"):
            if key in parsed and key in actual_counts and parsed[key] != actual_counts[key]:
                errors.append(
                    f"TEST_READY.md `{key}` count ({parsed[key]}) != live suite count ({actual_counts[key]})."
                )

    return errors


@pytest.mark.meta
def test_meta_test_infra_md_sections_and_f01_f22_traceability() -> None:
    infra_path = REPO_ROOT / "TEST_INFRA.md"
    assert infra_path.is_file(), "TEST_INFRA.md missing at repo root"
    content = infra_path.read_text(encoding="utf-8")
    assert len(content) > 2_500

    for section_keyword in (
        "Purpose",
        "Progressive Testability",
        "Interface Channels",
        "4-Tier",
        "Runner Commands",
        "Traceability Matrix",
        "Integrity",
    ):
        assert section_keyword.lower() in content.lower(), (
            f"TEST_INFRA.md missing mandatory section/concept `{section_keyword}`"
        )
    assert "--collect-only" in content
    for tier_n in (1, 2, 3, 4):
        assert f'-m "tier{tier_n}' in content or f"-m tier{tier_n}" in content, (
            f"TEST_INFRA.md missing canonical tier{tier_n} runner command"
        )
    assert '-m "not live_network"' in content

    for fid in ALL_FEATURE_IDS:
        assert re.search(rf"\b{fid}\b", content), f"TEST_INFRA.md missing traceability row for {fid}"

    for required_ref in (
        "docs/LEARNING_GUIDE.md",
        "test_f22_learning_guide.py",
        "test_f22_boundaries.py",
        "tier3_pairwise",
        "tier4_scenarios",
    ):
        assert required_ref in content, f"TEST_INFRA.md missing required Sub-Step B reference `{required_ref}`"

    # Reject stale F1-F21 / 21-feature references
    stale_hits = re.findall(r"21\s+features|F1`?[–-]`?F21", content, re.IGNORECASE)
    assert not stale_hits, f"TEST_INFRA.md still contains stale 21-feature references: {stale_hits}"


@pytest.mark.meta
def test_meta_zero_tests_init_py_and_clean_e2e_ownership() -> None:
    assert not (REPO_ROOT / "tests" / "__init__.py").exists(), (
        "Forbidden `tests/__init__.py` exists; E2E track owns `tests/e2e/**` only."
    )
    ready_path = REPO_ROOT / "TEST_READY.md"
    if ready_path.exists():
        for subdir in ("tier1_features", "tier2_boundaries", "tier3_pairwise", "tier4_scenarios"):
            assert (E2E_DIR / subdir).is_dir(), f"TEST_READY.md published before {subdir} exists."
        stats = _collect_suite_tier_stats()
        errors = validate_test_ready_md(
            ready_path.read_text(encoding="utf-8"),
            actual_counts=stats["counts"],
        )
        assert not errors, "TEST_READY.md schema validation failed:\n" + "\n".join(errors)


@pytest.mark.meta
def test_meta_validate_test_ready_md_schema_validator() -> None:
    feature_rows = "\n".join(f"| {fid} | Feature {fid} | M1 | 5 | 5 | 2 | 1 |" for fid in ALL_FEATURE_IDS)
    valid_md = f"""# E2E Test Suite Ready (`TEST_READY.md`)

> **Status**: **READY — Gate B PASSED**
> **Specification**: [TEST_INFRA.md](TEST_INFRA.md)
> **Feature Coverage**: All 22 features (`F1`–`F22`)

## 1. Verified Collected Test Counts

| Tier | Directory | Verified Count | Required Minimum |
|---|---|---|---|
| Tier 1 | `tests/e2e/tier1_features/` | 116 | >= 110 |
| Tier 2 | `tests/e2e/tier2_boundaries/` | 118 | >= 110 |
| Tier 3 | `tests/e2e/tier3_pairwise/` | 30 | >= 25 |
| Tier 4 | `tests/e2e/tier4_scenarios/` | 15 | >= 12 |
| Total E2E (Tier 1–4) | `tests/e2e/tier*/` | 279 | >= 257 |
| Meta | `tests/e2e/test_suite_meta.py` | 16 | >= 16 |

## 2. Canonical Verification Commands

```bash
.venv/bin/pytest --strict-markers tests/e2e -m "tier1 and not live_network" -v
.venv/bin/pytest --strict-markers tests/e2e -m "tier2 and not live_network" -v
.venv/bin/pytest --strict-markers tests/e2e -m "tier3 and not live_network" -v
.venv/bin/pytest --strict-markers tests/e2e -m "tier4 and not live_network" -v
.venv/bin/pytest --strict-markers tests/e2e -m "not live_network" -v
```

## 3. Feature Coverage Summary

| Feature | Summary | Milestones | T1 | T2 | T3 | T4 |
|---|---|---|---|---|---|---|
{feature_rows}
"""
    exact_counts = {"tier1": 116, "tier2": 118, "tier3": 30, "tier4": 15, "e2e_total": 279}
    assert validate_test_ready_md(valid_md) == []
    assert validate_test_ready_md(valid_md, actual_counts=exact_counts) == []

    # Negative cases: every single mutation MUST be caught
    assert validate_test_ready_md(valid_md.replace('-m "tier4 and not live_network"', ""))
    assert validate_test_ready_md(valid_md.replace('-m "not live_network"', ""))
    assert validate_test_ready_md(valid_md.replace("F22", "F21"))
    assert validate_test_ready_md(valid_md.replace("| Tier 3 | `tests/e2e/tier3_pairwise/` | 30 |", "| Tier 3 | `tests/e2e/tier3_pairwise/` | 12 |"))
    assert validate_test_ready_md(valid_md.replace("| 279 |", "| 280 |"))
    assert validate_test_ready_md(valid_md, actual_counts=dict(exact_counts, tier3=31))
    assert validate_test_ready_md(valid_md.replace("Gate B PASSED", "Draft"))
    assert validate_test_ready_md(
        valid_md.replace("Gate B PASSED", "Gate B FAILED (other checks passed)")
    )
    assert validate_test_ready_md(valid_md.replace("Gate B PASSED", "Gate B NOT PASSED"))
    assert validate_test_ready_md(
        valid_md.replace("Gate B PASSED", "Gate B PENDING\nNote: smoke tests passed")
    )
    assert validate_test_ready_md(
        valid_md.replace("Gate B PASSED", "Gate B BLOCKED\nNote: smoke tests passed")
    )
    assert validate_test_ready_md(
        valid_md.replace("Gate B PASSED", "Gate B review\nUnrelated check PASSED")
    )
    assert validate_test_ready_md(valid_md + "\n```bash\necho unclosed\n")
    assert validate_test_ready_md(valid_md + "\nTBD note\n")


@pytest.mark.meta
def test_meta_harness_probe_protocol_exclusion_guard(tmp_path: pathlib.Path) -> None:
    """Regression test proving EvalCliRunner probes skip typing.Protocol classes in Python 3.12."""
    assert "_is_protocol" in EvalCliRunner.BACKEND_FETCHER_PROBE_SCRIPT
    assert "_is_protocol" in EvalCliRunner.SEARCH_ADAPTERS_PROBE_SCRIPT

    # Minimal pure-stdlib httpx shim so subprocess probes execute cleanly without .venv
    (tmp_path / "httpx.py").write_text(
        """
class Request:
    def __init__(self, method, url):
        self.method = method
        self.url = url

class Response:
    def __init__(self, status_code=200, text="", content=None, json=None, headers=None, stream=None):
        self.status_code = status_code
        self.text = text
        self.content = content if content is not None else text.encode("utf-8")
        self._json = json
        self.headers = headers or {}
        self.stream = stream
    def json(self):
        return self._json

class TimeoutException(Exception):
    pass

class ConnectTimeout(TimeoutException):
    pass

class ReadTimeout(TimeoutException):
    pass

class HTTPStatusError(Exception):
    def __init__(self, message, request=None, response=None):
        super().__init__(message)
        self.request = request
        self.response = response

class AsyncByteStream:
    pass

class MockTransport:
    def __init__(self, handler):
        self.handler = handler

class AsyncClient:
    def __init__(self, transport=None, follow_redirects=False):
        self.transport = transport
        self.follow_redirects = follow_redirects
    async def __aenter__(self):
        return self
    async def __aexit__(self, exc_type, exc, tb):
        return False
    async def get(self, url):
        return self.transport.handler(Request("GET", url))
""",
        encoding="utf-8",
    )

    pkg_dir = tmp_path / "research_backend"
    search_dir = pkg_dir / "search"
    search_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (search_dir / "__init__.py").write_text("", encoding="utf-8")

    # 1. Fetcher module where PageFetcher(Protocol) sorts alphabetically BEFORE SsrfSafeFetcher
    (pkg_dir / "fetcher.py").write_text(
        """
from typing import Protocol, runtime_checkable

@runtime_checkable
class PageFetcher(Protocol):
    async def fetch(self, url: str) -> dict: ...

class SsrfSafeFetcher:
    def __init__(self, client=None):
        self.client = client
    async def fetch(self, url: str) -> dict:
        if "127.0.0.1" in url:
            raise ValueError("SSRF blocked")
        resp = await self.client.get(url)
        return {"ok": True, "text": resp.text}
""",
        encoding="utf-8",
    )

    # 2. Search module where CompositeSearchProtocol(Protocol) sorts BEFORE CompositeSearchProvider
    (search_dir / "composite.py").write_text(
        """
from typing import Protocol, runtime_checkable

@runtime_checkable
class CompositeSearchProtocol(Protocol):
    async def search(self, query: str) -> list: ...

class CompositeSearchProvider:
    def __init__(self, providers):
        self.providers = list(providers)
    async def search(self, query: str) -> list:
        out = []
        for p in self.providers:
            try:
                out.extend(await p.search(query))
            except Exception:
                pass
        return out
""",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(tmp_path)

    # Run real BACKEND_FETCHER_PROBE_SCRIPT
    p_fetch = subprocess.run(
        [
            sys.executable,
            "-c",
            EvalCliRunner.BACKEND_FETCHER_PROBE_SCRIPT,
            "ssrf_matrix",
            json.dumps({"urls": ["http://127.0.0.1/secret"]}),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_fetch.returncode == 0, f"Fetcher probe failed: {p_fetch.stderr}"
    fetch_data = json.loads(p_fetch.stdout)
    assert fetch_data["positive_control"]["ok"] is True
    assert fetch_data["results"]["http://127.0.0.1/secret"]["blocked"] is True

    # Run real SEARCH_ADAPTERS_PROBE_SCRIPT
    p_search = subprocess.run(
        [
            sys.executable,
            "-c",
            EvalCliRunner.SEARCH_ADAPTERS_PROBE_SCRIPT,
            "circuit_breaker",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_search.returncode == 0, f"Search probe failed: {p_search.stderr}"
    search_data = json.loads(p_search.stdout)
    assert search_data["calls"]["healthy"] == 6
    assert len(search_data["outcomes"]) == 6

    # 3. Verify concrete subclass of a Protocol IS selected (_is_protocol is False for subclasses!)
    (pkg_dir / "fetcher.py").write_text(
        """
from typing import Protocol, runtime_checkable

@runtime_checkable
class PageFetcher(Protocol):
    async def fetch(self, url: str) -> dict: ...

class ConcreteSubFetcher(PageFetcher):
    def __init__(self, client=None):
        self.client = client
    async def fetch(self, url: str) -> dict:
        if "127.0.0.1" in url:
            raise ValueError("SSRF blocked")
        resp = await self.client.get(url)
        return {"ok": True, "text": resp.text}
""",
        encoding="utf-8",
    )
    p_sub = subprocess.run(
        [
            sys.executable,
            "-c",
            EvalCliRunner.BACKEND_FETCHER_PROBE_SCRIPT,
            "ssrf_matrix",
            json.dumps({"urls": ["http://127.0.0.1/secret"]}),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_sub.returncode == 0, f"ConcreteSubFetcher probe failed: {p_sub.stderr}"
    sub_data = json.loads(p_sub.stdout)
    assert sub_data["positive_control"]["ok"] is True
    assert sub_data["results"]["http://127.0.0.1/secret"]["blocked"] is True

    # 4. Verify `http_client=` parameter name injection in BACKEND_FETCHER_PROBE_SCRIPT (Defect 4)
    (pkg_dir / "fetcher.py").write_text(
        """
from typing import Protocol, runtime_checkable

@runtime_checkable
class PageFetcher(Protocol):
    async def fetch(self, url: str) -> dict: ...

class HttpClientNamedFetcher(PageFetcher):
    def __init__(self, http_client=None):
        if http_client is None:
            raise RuntimeError("http_client was not injected!")
        self.http_client = http_client
    async def fetch(self, url: str) -> dict:
        if "127.0.0.1" in url:
            raise ValueError("SSRF blocked")
        resp = await self.http_client.get(url)
        return {"ok": True, "text": resp.text}
""",
        encoding="utf-8",
    )
    p_http_client = subprocess.run(
        [
            sys.executable,
            "-c",
            EvalCliRunner.BACKEND_FETCHER_PROBE_SCRIPT,
            "ssrf_matrix",
            json.dumps({"urls": ["http://127.0.0.1/secret"]}),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_http_client.returncode == 0, (
        f"HttpClientNamedFetcher probe failed (http_client= not injected): {p_http_client.stderr}"
    )
    http_client_data = json.loads(p_http_client.stdout)
    assert http_client_data["positive_control"]["ok"] is True
    assert http_client_data["results"]["http://127.0.0.1/secret"]["blocked"] is True


@pytest.mark.meta
def test_meta_markdown_contract_helpers_regressions() -> None:
    """Unit-test all 6 stdlib Markdown contract helpers added to tests/e2e/harness.py."""
    # 1. parse_markdown_fences: balanced, unclosed, nested 4-backtick, tilde, comments in code
    nested_md = (
        "# Title\n"
        "````markdown\n"
        "# not a heading inside outer fence\n"
        "```python\n"
        "# still inside fence\n"
        "```\n"
        "````\n"
        "~~~bash\n"
        "# tilde fence comment\n"
        "~~~\n"
        "Real prose line.\n"
    )
    f_ok = parse_markdown_fences(nested_md)
    assert f_ok["balanced"] is True and f_ok["fence_count"] == 2 and f_ok["unclosed_line"] is None
    assert "not a heading" not in f_ok["prose_text"]
    assert "tilde fence comment" not in f_ok["prose_text"]
    assert "Real prose line." in f_ok["prose_text"]

    f_bad = parse_markdown_fences("Intro\n```python\nx = 1\n")
    assert f_bad["balanced"] is False and f_bad["unclosed_line"] == 2

    # 2. github_heading_slug & extract_markdown_headings
    assert github_heading_slug("A & B") == "a--b"
    assert github_heading_slug("`router_core` Parity & Calibration") == "router_core-parity--calibration"

    headings_md = (
        "# Top Title\n"
        "Intro text.\n"
        "```python\n"
        "# Fake Heading Inside Code\n"
        "```\n"
        "##   \n"
        "## Empty Section\n\n"
        "## Parent Section\n"
        "### Child Section\n"
        "Child body text.\n"
        "## Cmd Section\n\n"
        "```bash\n"
        "echo ok\n"
        "```\n"
        "## Topic\nBody 1\n"
        "## Topic\nBody 2\n"
        '<a id="custom-anchor"></a>\n'
    )
    h_info = extract_markdown_headings(headings_md)
    titles = [h["title"] for h in h_info["headings"]]
    assert "Fake Heading Inside Code" not in titles
    assert h_info["empty_headings"] == [6]
    empty_titles = [h["title"] for h in h_info["empty_sections"]]
    assert empty_titles == ["Empty Section"]
    assert "topic" in h_info["slugs"] and "topic-1" in h_info["slugs"]
    assert "custom-anchor" in h_info["html_anchors"] and "custom-anchor" in h_info["all_anchors"]

    # 3. extract_markdown_links: ignores inline code & code fences, parses titles/fragments/parens/kinds
    links_md = (
        "Ignore `[code](broken.md)` and ``[double](also_broken.md)``.\n"
        "```\n[fenced](never_parsed.md)\n```\n"
        "See [Ext](https://example.com/a?x=1), [Anc](#custom-anchor), "
        "[Abs1](/home/user/file.md), [Abs2](file:///tmp/x.md), "
        "[Rel](../shared/router_model/router_model_v1.json?v=1#top \"Title\"), "
        "[Parens](docs/guide_(v1).md), and ![Img](evals/results/pareto_frontier.png).\n"
    )
    links = extract_markdown_links(links_md)
    targets = [lk["raw_target"] for lk in links]
    assert "broken.md" not in targets and "also_broken.md" not in targets and "never_parsed.md" not in targets
    by_label = {lk["label"]: lk for lk in links}
    assert by_label["Ext"]["kind"] == "external"
    assert by_label["Anc"]["kind"] == "anchor" and by_label["Anc"]["fragment"] == "custom-anchor"
    assert by_label["Abs1"]["kind"] == "absolute_local"
    assert by_label["Abs2"]["kind"] == "absolute_local"
    assert by_label["Rel"]["kind"] == "relative"
    assert by_label["Rel"]["clean_target"] == "../shared/router_model/router_model_v1.json"
    assert by_label["Rel"]["fragment"] == "top"
    assert by_label["Parens"]["clean_target"] == "docs/guide_(v1).md"
    assert by_label["Img"]["is_image"] is True and by_label["Img"]["kind"] == "relative"

    # 4. extract_inline_code_spans & extract_concrete_repo_paths
    paths_md = (
        "Check `shared/router_model/router_model_v1.json`, `router_core/src/router_core/policy.py:42`, "
        "`./README.md`, `router_core/src/*.py`, `shared/router_model/{a,b}.json`, "
        "`android/<module>/build.gradle.kts`, and `pytest router_core/tests`.\n"
        "```bash\n`backend/src/not_extracted.py`\n```\n"
    )
    spans = [sp for _, sp in extract_inline_code_spans(paths_md)]
    assert "shared/router_model/router_model_v1.json" in spans
    assert "backend/src/not_extracted.py" not in spans

    concrete = [p for _, p in extract_concrete_repo_paths(paths_md)]
    assert concrete == [
        "shared/router_model/router_model_v1.json",
        "router_core/src/router_core/policy.py",
        "README.md",
    ]

    # 5. Regressions for 1A (:symbol, ::test, :line:col), 1C (blockquote inside top-level fence),
    #    1D (apostrophe URL, Windows C:\..., <..._(1.md>), 1E (tab-indented comment),
    #    D-C2-5 (cli_help_has_flag), and D-C2-9 (gitignored/build-generated path filter)
    bq_inside_fence = "```markdown\n> ```\nstill code\n```\nAfter fence.\n"
    f_bq = parse_markdown_fences(bq_inside_fence)
    assert f_bq["balanced"] is True and f_bq["fence_count"] == 1 and f_bq["unclosed_line"] is None
    assert "still code" not in f_bq["prose_text"]
    assert "After fence." in f_bq["prose_text"]

    tab_md = "# Real Heading\nBody line.\n\t# Tab Indented Code Comment\n"
    tab_h = extract_markdown_headings(tab_md)
    assert [h["title"] for h in tab_h["headings"]] == ["Real Heading"]

    edge_links_md = (
        "See [Doc](docs/don't.md), "
        "[Bayes](https://en.wikipedia.org/wiki/Bayes'_theorem) and [Tip](docs/ok.md 'tip'), "
        r"[Win](C:\foo\bar.md), [WinEsc](C:\_dir\file.md), "
        "and [UB](<docs/path_(1.md> \"Title ) here\").\n"
    )
    edge_links = {lk["label"]: lk for lk in extract_markdown_links(edge_links_md)}
    assert edge_links["Doc"]["kind"] == "relative" and edge_links["Doc"]["clean_target"] == "docs/don't.md"
    assert edge_links["Bayes"]["kind"] == "external"
    assert edge_links["Bayes"]["raw_target"] == "https://en.wikipedia.org/wiki/Bayes'_theorem"
    assert edge_links["Tip"]["kind"] == "relative" and edge_links["Tip"]["clean_target"] == "docs/ok.md"
    assert edge_links["Win"]["kind"] == "absolute_local" and edge_links["Win"]["raw_target"] == r"C:\foo\bar.md"
    assert edge_links["WinEsc"]["kind"] == "absolute_local"
    assert edge_links["UB"]["kind"] == "relative" and edge_links["UB"]["clean_target"] == "docs/path_(1.md"

    sym_md = (
        "Refs: `backend/src/research_backend/main.py:app`, "
        "`router_core/tests/test_policy.py::test_x`, "
        "`router_core/src/router_core/policy.py:42:10`.\n"
    )
    assert [p for _, p in extract_concrete_repo_paths(sym_md)] == [
        "backend/src/research_backend/main.py",
        "router_core/tests/test_policy.py",
        "router_core/src/router_core/policy.py",
    ]

    masked_prose = strip_markdown_code("Safe `XXX-XX-XXXX` and `sk-xxx`.\n```\nXXX\n```\nReal XXX marker.\n")
    assert "XXX-XX-XXXX" not in masked_prose and "sk-xxx" not in masked_prose
    assert "Real XXX marker." in masked_prose

    help_sample = (
        "usage: tool [-h] [--session-id ID] [--read-only] [--output-dir DIR] input_jsonl\n"
        "options:\n"
        "  --session-id ID   Session identifier\n"
        "  --model-id ID     Model identifier\n"
        "  --read-only       Read-only mode\n"
        "  --no-output       Suppress file output\n"
        "  --output-dir DIR  Output directory\n"
    )
    assert cli_help_has_flag(help_sample, "-i") is False
    assert cli_help_has_flag(help_sample, "-o") is False
    assert cli_help_has_flag(help_sample, "--output") is False
    assert cli_help_has_flag(help_sample, "--output-dir") is True
    assert cli_help_has_flag("  -i INPUT, --input=INPUT\n  -o, --output OUT", "-i") is True
    assert cli_help_has_flag("  -i INPUT, --input=INPUT\n  -o, --output OUT", "-o") is True
    assert cli_help_has_flag("  -i INPUT, --input=INPUT\n  -o, --output OUT", "--input") is True
    assert cli_help_has_flag("usage: tool [-i FILE] [-o/--output FILE]", "-i") is True
    assert cli_help_has_flag("usage: tool [-i FILE] [-o/--output FILE]", "-o") is True

    assert is_gitignored_or_build_generated_path("backend/.env") is True
    assert is_gitignored_or_build_generated_path("backend/.env.example") is False
    assert is_gitignored_or_build_generated_path("android/app/build/outputs/apk/debug/app-debug.apk") is True
    assert is_gitignored_or_build_generated_path("android/router-core/build/libs/router-core.jar") is True
    assert is_gitignored_or_build_generated_path("android/app/build.gradle.kts") is False
    assert is_gitignored_or_build_generated_path("router_core/src/router_core/policy.py") is False


