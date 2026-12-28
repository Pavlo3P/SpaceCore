"""Everything compiles under ``jax.jit`` and ``torch.compile(fullgraph=True)``, at any check level.

Checks are not a compilation target: while a backend traces, each object checks at the
lower of its own level and ``get_traced_check_level()``, which defaults to ``"none"``.
Each case is compiled and compared with its eager result, so a graph break or a wrong
trace fails.
"""
import numpy as np
import pytest

import spacecore as sc
from spacecore._checks import CHECK_LEVELS


def _backend(name):
    if name == "jax":
        jax = pytest.importorskip("jax")
        return sc.Context(sc.JaxOps(), dtype=jax.numpy.float32), jax.jit
    torch = pytest.importorskip("torch")
    torch._dynamo.reset()
    return sc.Context(sc.TorchOps(), dtype=torch.float32), lambda f: torch.compile(f, fullgraph=True)


def _objects(ctx, level="none"):
    with sc.use_check_level(level):
        H = sc.HermitianSpace(3, ctx=ctx)
        A = sc.DenseLinOp(ctx.asarray(np.arange(81.0).reshape(3, 3, 3, 3) / 81.0), H, H, ctx)
        return H, A, sc.SquaredL2NormFunctional(H)


@pytest.fixture
def traced_level():
    """Restore the process-wide traced cap after a test changes it."""
    yield sc.set_traced_check_level
    sc.set_traced_check_level(None)


CASES = {
    "space operation": lambda H, A, F: lambda a: H.add(H.element(a), 2.0 * H.element(a)).value,
    "element arithmetic": lambda H, A, F: lambda a: (2.0 * sc.Element(H, a) - sc.Element(H, a)).value,
    "lazy operator algebra built in the trace": lambda H, A, F: lambda a: (A + 2.0 * A).apply(H.element(a)).value,
    "lazy functional algebra, value and gradient": lambda H, A, F: lambda a: (
        (F + 2.0 * F)(H.element(a)), F.grad(H.element(a)).value),
    "operator applied to an element": lambda H, A, F: lambda a: (A @ sc.Element(H, a)).value,
    "cg solve with rescaled right-hand side": lambda H, A, F: lambda a: sc.cg(
        2.0 * sc.IdentityLinOp(H), H.element(a), maxiter=3).x.value,
    "exponential action with time-scaled Lanczos": lambda H, A, F: lambda a: sc.expm_multiply(
        2.0 * sc.IdentityLinOp(H), H.element(a), t=0.25, max_iter=3).x.value,
}

def _torch_version() -> tuple[int, int]:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return tuple(int(p) for p in version("torch").split("+")[0].split(".")[:2])  # type: ignore[return-value]
    except PackageNotFoundError:
        return (0, 0)


# torch 2.11 Dynamo cannot trace the builtin `@` between two user-defined objects
# (`A.__matmul__(x)` compiles); 2.14 can. 2.12-2.13 are untested, hence not strict.
TORCH_MATMUL = pytest.mark.xfail(
    _torch_version() < (2, 14),
    strict=False,
    reason="torch < 2.14 Dynamo cannot trace the builtin `@` between two user-defined objects.",
)


def _known_torch_gap(backend, case):
    if backend != "torch":
        return ()
    if case == "operator applied to an element":
        return TORCH_MATMUL
    return ()


@pytest.mark.parametrize("level", CHECK_LEVELS)
@pytest.mark.parametrize(
    "backend, case",
    [
        pytest.param(b, c, marks=_known_torch_gap(b, c))
        for b in ("jax", "torch")
        for c in CASES
    ],
)
def test_compiles_and_matches_eager(backend, case, level):
    ctx, compile_ = _backend(backend)
    run = CASES[case](*_objects(ctx, level))
    a = ctx.asarray(np.eye(3))
    got, want = compile_(run)(a), run(a)
    for g, w in zip(got if isinstance(got, tuple) else (got,), want if isinstance(want, tuple) else (want,)):
        np.testing.assert_allclose(np.asarray(g), np.asarray(w), rtol=1e-5)


def test_traced_level_defaults_to_none_and_resets(traced_level):
    assert sc.get_traced_check_level() == "none"
    traced_level("cheap")
    assert sc.get_traced_check_level() == "cheap"
    traced_level(None)
    assert sc.get_traced_check_level() == "none"
    with pytest.raises(ValueError, match="Unknown check_level"):
        traced_level("loud")


def test_eager_checks_ignore_the_traced_level(traced_level):
    ctx, _ = _backend("jax")
    H, _, _ = _objects(ctx, "standard")
    traced_level("none")
    with pytest.raises(sc.SpaceValidationError, match="not Hermitian"):
        H.element(ctx.asarray(np.triu(np.ones((3, 3)))))
    with pytest.raises(sc.SpaceValidationError, match="Expected an element"):
        H.add(ctx.asarray(np.eye(3)), ctx.asarray(np.eye(3)))


@pytest.mark.parametrize(
    "backend, case",
    [
        pytest.param(b, c, marks=_known_torch_gap(b, c))
        for b in ("jax", "torch")
        for c in CASES
    ],
)
def test_traced_cheap_compiles_and_matches_eager(backend, case, traced_level):
    ctx, compile_ = _backend(backend)
    run = CASES[case](*_objects(ctx, "standard"))
    traced_level("cheap")
    a = ctx.asarray(np.eye(3))
    got, want = compile_(run)(a), run(a)
    for g, w in zip(got if isinstance(got, tuple) else (got,), want if isinstance(want, tuple) else (want,)):
        np.testing.assert_allclose(np.asarray(g), np.asarray(w), rtol=1e-5)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_traced_cheap_keeps_shape_checks_and_skips_value_checks(backend, traced_level):
    ctx, compile_ = _backend(backend)
    H, _, _ = _objects(ctx, "standard")
    traced_level("cheap")
    add = compile_(lambda a, b: H.add(H.element(a), H.element(b)).value)
    # Value check skipped under the trace: a non-Hermitian input passes.
    add(ctx.asarray(np.triu(np.ones((3, 3)))), ctx.asarray(np.eye(3)))
    # Shape check kept, raised once at trace time. Under fullgraph=True, Dynamo cannot keep a
    # `raise` in the graph, so it reports the SpaceValidationError as Unsupported.
    if backend == "torch":
        import torch._dynamo.exc

        expected = pytest.raises(torch._dynamo.exc.Unsupported, match="SpaceValidationError")
    else:
        expected = pytest.raises(sc.SpaceValidationError)
    with expected:
        add(ctx.asarray(np.ones((2, 2))), ctx.asarray(np.eye(2)))


def test_traced_none_skips_shape_checks_too(traced_level):
    ctx, jit = _backend("jax")
    H, _, _ = _objects(ctx, "standard")
    jit(lambda a, b: H.add(H.element(a), H.element(b)).value)(ctx.asarray(np.ones((2, 2))), ctx.asarray(np.eye(2)))


@pytest.mark.regression("torch-compile-dict-tree-spaces")
@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("op", ["value", "grad", "prox", "conjugate_prox"])
def test_functionals_on_a_dict_tree_space_compile(backend, op):
    # Dynamo's optree polyfill can neither compare nor unflatten dict specs built outside
    # the trace; TreeSpace must still flatten and rebuild dict members under torch.compile.
    ctx, compile_ = _backend(backend)
    X = sc.DenseCoordinateSpace((3,), ctx)
    T = sc.TreeSpace.from_template({"a": 0, "b": 0}, (X, X))
    f = sc.L1NormFunctional(T)
    call = {"value": lambda v: f.value(v), "grad": lambda v: f.grad(v),
            "prox": lambda v: f.prox(v, 0.5), "conjugate_prox": lambda v: f.conjugate_prox(v, 0.5)}[op]
    x = T.unflatten(ctx.asarray(np.array([-1.5, 0.2, 0.7, -0.1, 2.0, -3.0])))
    eager, compiled = call(x), compile_(call)(x)
    flat = (lambda v: np.asarray(T.flatten(v))) if op != "value" else np.asarray
    np.testing.assert_allclose(flat(compiled), flat(eager), rtol=1e-6)


@pytest.mark.regression("torch-tree-dictionary-compile")
@pytest.mark.parametrize("wrong", ["keys", "singleton", "missing-container"])
def test_torch_trace_rejects_same_size_wrong_tree(wrong):
    # Equal leaf counts do not establish that a dictionary has the expected keys and nesting.
    ctx, compile_ = _backend("torch")
    X = sc.DenseCoordinateSpace((1,), ctx)
    T = sc.TreeSpace.from_template({"a": 0, "b": (0,)}, (X, X), ctx=ctx)
    a, b = ctx.asarray([1.0]), ctx.asarray([2.0])
    value = {"keys": {"c": a, "d": (b,)}, "singleton": {"a": (a,), "b": (b,)},
             "missing-container": {"a": a, "b": b}}[wrong]
    np.testing.assert_allclose(np.asarray(compile_(lambda x: T._flatten_core(x))({"b": (b,), "a": a})), [1.0, 2.0])
    import torch
    torch._dynamo.reset()
    with pytest.raises(Exception):
        compile_(lambda x: T._flatten_core(x))(value)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_independent_tree_layouts_compare_inside_a_trace(backend):
    from collections import OrderedDict
    from dataclasses import replace

    ctx, compile_ = _backend(backend)
    leaf = sc.ElementwiseJordanSpace((2,), ctx)

    def space(template):
        return sc.TreeSpace.from_template(template, (leaf,))

    left = space({"x": 0, "empty": ()})
    right = space({"empty": (), "x": 0})
    wrong_empty = space({"empty": [], "x": 0})
    wrong_kind = space(OrderedDict((("empty", ()), ("x", 0))))

    def compare(x):
        tree = {"empty": (), "x": x}
        a = left.spectral_decompose(left.element(tree))
        b = right.spectral_decompose(right.element(tree))
        matches = left == right and left != wrong_empty and left != wrong_kind
        manual = sc.TreeSpectralDecomposition(a.eigvals, a.frames, left.treedef)
        return a.to_tree()["x"] + matches, (a == b) & (a == manual) & (manual == a)

    x = ctx.asarray([1., 2.])
    values, equal_spectra = compile_(compare)(x)
    np.testing.assert_allclose(np.asarray(values), [2., 3.])
    assert bool(equal_spectra)
    spectrum = left.spectral_decompose(left.element({"empty": (), "x": x}))
    assert not bool(spectrum == replace(spectrum, treedef=wrong_empty.treedef))


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_registered_tree_node_preserves_its_value_and_tag(backend):
    from dataclasses import dataclass
    import optree

    @dataclass
    class Block:
        value: object
        tag: str

    namespace = "test_spacecore_block"
    optree.register_pytree_node(Block, lambda b: ((b.value,), b.tag),
                                lambda tag, children: Block(children[0], tag), namespace=namespace)
    try:
        ctx, compile_ = _backend(backend)
        leaf = sc.DenseCoordinateSpace((2,), ctx)
        layout = optree.tree_structure(Block(0, "left"), namespace=namespace)
        space = sc.TreeSpace.from_template(layout, (leaf,))
        nested = sc.TreeSpace.from_template(layout, (sc.TreeSpace.from_template((0,), (leaf,)),))

        def round_trip(x):
            (value,) = space.flatten_tree(Block(x, "left"))
            (subtree,) = nested.flatten_tree(Block((x,), "left"))
            rebuilt = space.unflatten_tree((value,))
            try:
                space.flatten_tree(Block(x, "right"))
            except TypeError:
                return rebuilt.value + subtree[0]
            raise AssertionError("A different static tag must be rejected.")

        x = ctx.asarray([2., 3.])
        np.testing.assert_array_equal(np.asarray(compile_(round_trip)(x)), [4., 6.])
    finally:
        optree.unregister_pytree_node(Block, namespace=namespace)


@pytest.mark.regression("compiled-loop-adjoint-and-captured-carry")
@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_user_loop_with_adjoint_and_captured_start_compiles(backend):
    # A user's PDHG loop: A.H is first built inside the loop body (its cache write broke
    # torch.compile), and the start x0 = y is also captured by the body (aliasing).
    ctx, compile_ = _backend(backend)
    X, Z = sc.DenseCoordinateSpace((5,), ctx), sc.DenseCoordinateSpace((4,), ctx)
    D = sc.DenseLinOp(ctx.asarray(np.diff(np.eye(5), axis=0)), X, Z, ctx)
    F = 0.3 * sc.L1NormFunctional(Z)

    def solve(y):
        def step(_, state):
            x, p = state
            x_new = (x - 0.45 * D.H(p) + 0.45 * y) / 1.45
            return x_new, F.conjugate_prox(p + 0.45 * D(2 * x_new - x), 0.45)
        return ctx.ops.fori_loop(0, 20, step, (y, Z.zeros()))[0]

    y = X.element(ctx.asarray(np.array([0.0, 1.0, 0.2, 1.1, 0.0])))
    np.testing.assert_allclose(np.asarray(compile_(solve)(y).value), np.asarray(solve(y).value), rtol=1e-5, atol=1e-6)


@pytest.mark.regression("torch-tensor-functional-scaling")
@pytest.mark.parametrize("order", ["left", "right", "multiply", "in-loop"])
def test_traced_tensor_scales_a_functional(order):
    torch = pytest.importorskip("torch")
    # Dynamo handled ``tensor * f`` itself; Algebraic.__torch_function__ routes it to the
    # rule table, and the 0/1 shortcuts skip reading the traced scalar.
    ctx, compile_ = _backend("torch")
    X = sc.DenseCoordinateSpace((2,), ctx)
    f = sc.SquaredL2NormFunctional(X)
    call = {"left": lambda x, w: (w * f)(x), "right": lambda x, w: (f * w)(x),
            "multiply": lambda x, w: torch.multiply(w, f)(x),
            "in-loop": lambda x, w: ctx.ops.fori_loop(0, 3, lambda i, s: s + (w * f)(x), x.value.sum() * 0)}[order]
    x, w = X.element(ctx.asarray([1.0, -2.0])), ctx.asarray(3.0)
    np.testing.assert_allclose(np.asarray(compile_(call)(x, w)), np.asarray(call(x, w)))


def test_eager_zero_tensor_gives_zero_outside_the_indicator_domain():
    torch = pytest.importorskip("torch")
    ctx = sc.Context(sc.TorchOps(), dtype=torch.float64)
    X = sc.DenseCoordinateSpace((2,), ctx)
    indicator = sc.IndicatorFunctional(sc.NonnegativeOrthant(X))
    assert float((ctx.asarray(0.0) * indicator)(X.element(ctx.asarray([-1.0, 2.0])))) == 0.0


@pytest.mark.regression("torch-tensor-functional-scaling")
def test_nested_scaling_by_a_traced_tensor_compiles():
    # The runtime coefficient stays live when a numeric factor surrounds it.
    ctx, compile_ = _backend("torch")
    f = sc.SquaredL2NormFunctional(sc.DenseCoordinateSpace((2,), ctx))
    def call(x, w):
        return (2 * (w * f))(x)
    x, w = f.domain.element(ctx.asarray([1.0, -2.0])), ctx.asarray(3.0)
    np.testing.assert_allclose(np.asarray(compile_(call)(x, w)), np.asarray(call(x, w)))


@pytest.mark.regression("nested-tensor-scaling-reuses-graph")
@pytest.mark.regression("trainable-functional-offset")
def test_reused_tensor_coefficients_keep_their_values_and_gradients():
    torch = pytest.importorskip("torch")
    ctx, compile_ = _backend("torch")
    with sc.use_check_level("none"):
        X = sc.DenseCoordinateSpace((2,), ctx)
        f = sc.SquaredL2NormFunctional(X)
        w = ctx.asarray(0.).requires_grad_()
        A = 3 * (w * sc.IdentityLinOp(X))
        F = w * (3 * f)
        shifted = f + w
        difference = f - w
        constant = sc.make_constant_functional(X, w)

    def evaluate(x):
        return A.apply(x).value, F(x), shifted(x), difference(x), constant(x)

    raw = ctx.asarray([1., 2.])
    x = X.element(raw)
    compiled = compile_(evaluate)
    for value in (0., 2., 3.):
        with torch.no_grad():
            w.fill_(value)
        expected = (3 * value * raw, 3 * value * f(x), f(x) + value,
                    f(x) - value, ctx.asarray(value))
        for run in (evaluate, compiled):
            result = run(x)
            torch.testing.assert_close(result, expected)
            ax, scaled, plus, minus, offset = result
            loss = ax.sum() + scaled + plus - minus + offset
            grad, = torch.autograd.grad(loss, w)
            torch.testing.assert_close(grad, 3 * (raw.sum() + f(x)) + 3)


@pytest.mark.regression("trainable-functional-offset")
@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_traced_offset_in_either_order(backend):
    ctx, compile_ = _backend(backend)
    X = sc.DenseCoordinateSpace((2,), ctx)
    f = sc.SquaredL2NormFunctional(X)

    def evaluate(x, b):
        return (f + b)(x), (b + f)(x), (f - b)(x), (b - f)(x), sc.make_constant_functional(X, b)(x)

    run = compile_(evaluate)
    x = X.element(ctx.asarray([1., 2.]))
    for value in (0., 3.):
        b = ctx.asarray(value)
        expected = [2.5 + value, 2.5 + value, 2.5 - value, value - 2.5, value]
        np.testing.assert_allclose(np.asarray(run(x, b)), expected)


@pytest.mark.parametrize("weight", [0.0, 1.0])
def test_differentiable_weight_is_not_folded(weight):
    torch = pytest.importorskip("torch")
    ctx = sc.Context(sc.TorchOps(), dtype=torch.float64)
    f = sc.SquaredL2NormFunctional(sc.DenseCoordinateSpace((2,), ctx))
    w = torch.tensor(weight, dtype=torch.float64, requires_grad=True)
    (grad,) = torch.autograd.grad((w * f)(f.domain.element(ctx.asarray([1.0, -2.0]))), w)
    assert float(grad) == 2.5  # d/dw of w * ||x||^2 / 2


@pytest.mark.regression("scaled-linop-traced-hermiticity")
@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("kind", ["scaled identity", "dense", "diagonal"])
def test_quadratic_constructor_compiles_with_runtime_coefficients(backend, kind):
    ctx, compile_ = _backend(backend)
    X = sc.DenseCoordinateSpace((2,), ctx, check_level="none")
    identity = sc.IdentityLinOp(X, check_level="none")

    def objective(x, weight):
        if kind == "scaled identity":
            Q = weight * identity
        elif kind == "dense":
            Q = sc.DenseLinOp(weight * ctx.ops.eye(2, dtype=ctx.dtype), X, X, check_level="none")
        else:
            Q = sc.DiagonalLinOp(weight * ctx.ops.ones((2,), dtype=ctx.dtype), X, check_level="none")
        return sc.LinOpQuadraticForm(Q, check_level="none").value_and_grad(x)

    x = X.element(ctx.asarray([2., -1.]))
    compiled = compile_(objective)
    for weight in (2., 0.):
        value, grad = compiled(x, ctx.asarray(weight))
        np.testing.assert_allclose(np.asarray(value), 2.5 * weight)
        np.testing.assert_allclose(np.asarray(grad.value), np.array([2., -1.]) * weight)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_insertion_ordered_tree_keeps_its_leaf_order_when_compiled(backend):
    # jax.jit rebuilds dicts in sorted key order and Dynamo cannot trace optree's dict metadata;
    # both used to break a spec that keeps insertion order ("z" before "a").
    import optree

    ctx, compile_ = _backend(backend)
    value = {"z": ctx.asarray([2.0]), "a": ctx.asarray([7.0, 8.0])}
    with optree.dict_insertion_ordered(True, namespace="test-insertion"):
        spec = optree.tree_structure(value, namespace="test-insertion")
    T = sc.TreeSpace.from_template(spec, (sc.DenseCoordinateSpace((1,), ctx), sc.DenseCoordinateSpace((2,), ctx)), ctx=ctx)
    flat = compile_(T.flatten)(T.element(value))
    np.testing.assert_array_equal(np.asarray(flat), [2.0, 7.0, 8.0])
    restored = T.unflatten(flat)
    np.testing.assert_array_equal(np.asarray(restored["z"]), [2.0])
def test_insertion_ordered_and_sorted_layouts_differ():
    # Same keys, same leaf spaces, but "z" first in one spec and "a" first in the other.
    import optree

    ctx = sc.Context(sc.NumpyOps(), np.float64)
    leaf = sc.DenseCoordinateSpace((1,), ctx)
    value = {"z": 0, "a": 0}
    with optree.dict_insertion_ordered(True, namespace="test-insertion"):
        inserted = sc.TreeSpace.from_template(optree.tree_structure(value, namespace="test-insertion"), (leaf, leaf), ctx=ctx)
    ordered = sc.TreeSpace.from_template(optree.tree_structure(value, namespace="test-insertion"), (leaf, leaf), ctx=ctx)
    assert inserted != ordered
    assert inserted == sc.TreeSpace.from_template(inserted.treedef, (leaf, leaf), ctx=ctx)


@pytest.mark.regression("compiled-gram-equality")
@pytest.mark.parametrize("backend", ["jax", "torch"])
@sc.use_check_level("none")
def test_quadratic_gram_with_runtime_matrix(backend):
    ctx, compile_ = _backend(backend)
    X = sc.DenseCoordinateSpace((2,), ctx)

    def loss(matrix, x):
        A = sc.DenseLinOp(matrix, X, X, ctx)
        # Explicit composition also works on Torch versions before 2.14.
        return sc.LinOpQuadraticForm(A.H.__matmul__(A)).value_and_grad(x)

    run = compile_(loss)
    for scale in (1., 2.):
        matrix = ctx.asarray([[1., scale], [0., 2.]])
        x = X.element(ctx.asarray([2., -1.]))
        value, grad = run(matrix, x)
        residual = np.asarray(matrix) @ np.asarray(x.value)
        np.testing.assert_allclose(np.asarray(value), residual @ residual / 2)
        np.testing.assert_allclose(np.asarray(grad.value), np.asarray(matrix).T @ residual)
