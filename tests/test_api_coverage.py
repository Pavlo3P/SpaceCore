"""Coverage obligations for public SpaceCore operations. Run pytest --check-api-coverage tests/."""

from functools import cached_property
import ast
import inspect
import os
from pathlib import Path
import subprocess

import spacecore as sc
from spacecore import backend, contextual, functional, linalg, linop, mapping, space
from spacecore.space.concrete._stacked import _STACKED_REGISTRY
from spacecore.space.concrete._tree_space import _TREE_REGISTRY
from spacecore.backend._optional import _OPTIONAL_OPS


BACKLOG = Path(__file__).with_name("api_coverage_backlog.txt")
# Operators are callable public interfaces even though their Python names start with "_".
OPERATORS = {
    "__add__", "__call__", "__contains__", "__eq__", "__getitem__", "__hash__", "__iter__", "__len__",
    "__matmul__", "__mul__", "__ne__", "__neg__", "__radd__", "__rmatmul__", "__rmul__",
    "__rsub__", "__rtruediv__", "__setitem__", "__sub__", "__truediv__",
}


EXPORTS = {name: getattr(module, name)
           for module in (sc, space, linop, functional, linalg, backend, contextual, mapping)
           for name in module.__all__}


def parameterized_targets(names, params):
    """Bind a shared contract assertion to the concrete provider or generated object in this case."""
    family_names = {"numpy": "NumpyOps", "jax": "JaxOps", "torch": "TorchOps", "cupy": "CuPyOps"}
    backend_name = family_names.get(params.get("backend_family"))
    subject = getattr(params.get("case"), "obj", None)
    targets = set()
    for name in names:
        owner, dot, member = name.partition(".")
        if backend_name and owner == "BackendOps" and dot:
            targets.add(f"{backend_name}.{member}")
        elif subject is not None:
            base = EXPORTS.get(owner)
            if isinstance(base, type) and isinstance(subject, base):
                for cls in type(subject).__mro__:
                    if EXPORTS.get(cls.__name__) is not cls:
                        continue
                    # Product factories expose the actual capabilities of this concrete instance.
                    if issubclass(cls, base) or (dot and cls in (sc.TreeSpace, sc.StackedSpace)):
                        targets.add(f"{cls.__name__}.{member}" if dot else cls.__name__)
    return targets.difference(names)


def public_members(cls):
    for name, member in inspect.getmembers_static(cls):
        if name.startswith("_") and name not in OPERATORS:
            continue
        if isinstance(member, (staticmethod, classmethod)):
            member = member.__func__
        elif isinstance(member, property):
            member = member.fget
        elif isinstance(member, cached_property):
            member = member.func
        if inspect.isroutine(member) and (getattr(member, "__module__", "") or "").startswith("spacecore."):
            yield name


def public_api():
    """Include inherited wrappers and the capabilities offered by concrete product spaces."""
    exports = EXPORTS
    variants = {sc.TreeSpace: _TREE_REGISTRY.values(), sc.StackedSpace: _STACKED_REGISTRY.values()}
    targets = set()
    for name, obj in exports.items():
        if not (getattr(obj, "__module__", "") or "").startswith("spacecore."):
            continue
        if inspect.isroutine(obj) or inspect.isclass(obj):
            targets.add(name)
        if inspect.isclass(obj):
            for cls in variants.get(obj, (obj,)):
                targets.update(f"{name}.{member}" for member in public_members(cls))
    # Optional adapters import their numerical library at class definition time. Inventory
    # their declarations from the shipped source even on machines without that library.
    for module, name, _ in _OPTIONAL_OPS:
        if hasattr(sc, name):
            continue
        source = Path(sc.__file__).parent / "backend" / module.lstrip(".") / "_ops.py"
        cls = next(node for node in ast.parse(source.read_text()).body
                   if isinstance(node, ast.ClassDef) and node.name == name)
        base_names = {node.id for base in cls.bases for node in ast.walk(base)
                      if isinstance(node, ast.Name)}
        inherited = {member for base in base_names if inspect.isclass(exports.get(base))
                     for member in public_members(exports[base])}
        declared = {item.name for item in cls.body if isinstance(item, ast.FunctionDef)
                    and (not item.name.startswith("_") or item.name in OPERATORS)}
        targets.add(name)
        targets.update(f"{name}.{attr}" for attr in inherited | declared)
    return targets


def backlog_names(text):
    return {line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")}


def coverage_gaps(targets, declared, passed, backlog):
    """Disjoint diagnostics keep a missing test distinct from a collected test that skipped."""
    return {
        "Public API without a unit test or backlog entry": targets - declared - backlog,
        "Unit coverage markers with no public target": declared - targets,
        "Declared targets with no passing unit test": declared - passed,
        "Remove covered or obsolete backlog entries": backlog & passed | backlog - targets,
    }


def check_session(session, passed):
    targets = public_api()
    declared = {
        name for item in session.items for mark in item.iter_markers("covers") for name in mark.args
    }
    backlog = backlog_names(BACKLOG.read_text())
    # The minimal installation and GPU-free jobs have different optional exports.
    absent = {name for _, name, _ in _OPTIONAL_OPS if not hasattr(sc, name)}
    inactive = {target for target in targets if target.split(".", 1)[0] in absent}
    # Hardware-dependent tests can be absent from collection on this machine.
    gaps = coverage_gaps(targets - inactive, declared - inactive, passed - inactive, backlog - inactive)
    # Compare names, not just counts: swapping out one debt for another is still new debt.
    base = os.environ.get("SPACECORE_COVERAGE_BASE")
    if base and base.strip("0"):
        root = BACKLOG.parents[1]
        path = BACKLOG.relative_to(root).as_posix()
        exists = subprocess.check_output(["git", "ls-tree", base, "--", path], cwd=root, text=True)
        if exists:
            old = subprocess.check_output(["git", "show", f"{base}:{path}"], cwd=root, text=True)
            gaps["Entries added to the coverage backlog"] = backlog - backlog_names(old)
    return {label: sorted(names) for label, names in gaps.items() if names}


def test_coverage_gaps_identify_missing_skipped_stale_and_unknown():
    targets = {"fresh", "skipped", "known", "done"}
    declared = {"skipped", "done", "typo"}
    passed = {"done", "typo"}
    gaps = coverage_gaps(targets, declared, passed, {"known", "done", "obsolete"})
    assert list(gaps.values()) == [{"fresh"}, {"typo"}, {"skipped"}, {"done", "obsolete"}]


def test_inventory_includes_inherited_operations_properties_and_solvers():
    assert {"DenseCoordinateSpace.add", "HermitianSpace.scale", "LinOp.H", "Element.__add__",
            "TreeSpace.inner", "StackedSpace.spectrum", "BackendOps.vmap", "NumpyOps.vmap",
            "Functional.prox", "cg", "Factors", "Space.element", "HermitianSpace.densify"} <= public_api()
    assert not {"DenseElement", "LowRankElement", "TreeElement"} & public_api()


def test_shared_assertions_only_credit_the_exercised_subject():
    from types import SimpleNamespace

    X = sc.DenseCoordinateSpace((1,), sc.Context(sc.NumpyOps()))
    case = SimpleNamespace(obj=sc.IdentityLinOp(X))
    assert parameterized_targets(("LinOp.apply",), {"case": case}) == {"IdentityLinOp.apply"}
    assert parameterized_targets(("Functional.grad",), {"case": case}) == set()
    assert parameterized_targets(("LinOp",), {"case": case}) == {"IdentityLinOp"}
    product = SimpleNamespace(obj=sc.StackedSpace(X, 2))
    assert "StackedSpace.inner" in parameterized_targets(("InnerProductSpace.inner",), {"case": product})
    assert not parameterized_targets(("JordanAlgebraSpace.trace",), {"case": product})
    assert parameterized_targets(("BackendOps.sqrt",), {"backend_family": "torch"}) == {"TorchOps.sqrt"}
