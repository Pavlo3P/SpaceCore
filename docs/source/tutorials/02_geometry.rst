Geometry: the noise model is a metric
=====================================

Deblur a signal whose measurements get noisier from left to right. Each
measurement is weighted by its precision :math:`1/\sigma_i^2`, and in SpaceCore
that weight is the inner product of the data space. The operator's adjoint,
the gradient and the conjugate gradient solver all follow that inner product,
so the solver code never mentions the weights.

State the objective
-------------------

For a blur :math:`A:X\to Y`, the forward difference :math:`D:X\to Z` and a
positive :math:`\lambda`, solve

.. math::

   \min_{x\in X}\ \tfrac12\|Ax-b\|_Y^2+\tfrac\lambda2\|Dx\|_Z^2,
   \qquad
   \langle u,v\rangle_Y=\sum_i \frac{u_iv_i}{\sigma_i^2}.

The first term is the negative log-likelihood of Gaussian noise with standard
deviations :math:`\sigma_i`. The second term favours smooth signals.

.. code:: python

    import numpy as np
    import spacecore as sc

    ctx = sc.Context(sc.NumpyOps(), np.float64)
    n = 100
    grid = np.arange(n)
    x_true = np.exp(-((grid - 30) / 6) ** 2 / 2) + 0.7 * np.exp(-((grid - 65) / 3) ** 2 / 2)
    blur = np.exp(-((grid[:, None] - grid) / 3) ** 2 / 2)
    blur /= blur.sum(axis=1, keepdims=True)
    sigma = 0.01 * 30 ** (grid / (n - 1))  # noise grows thirtyfold across the signal
    b = blur @ x_true + sigma * np.random.default_rng(0).standard_normal(n)

    X = sc.DenseCoordinateSpace((n,), ctx)
    Y = sc.DenseCoordinateSpace((n,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray(1 / sigma**2)))
    Z = sc.DenseCoordinateSpace((n - 1,), ctx)
    A = sc.DenseLinOp(ctx.asarray(blur), X, Y, ctx)
    diff = np.diff(np.eye(n), axis=0)  # (Dx)_i = x_{i+1} - x_i
    D = sc.DenseLinOp(ctx.asarray(diff), X, Z, ctx)

    u = ctx.asarray(np.ones(n))
    np.testing.assert_allclose(Y.inner(u, u), np.sum(1 / sigma**2))

Solve the normal equations
--------------------------

The minimiser solves :math:`(A^\#A+\lambda D^\#D)\,x=A^\#b`. The adjoint
:math:`A^\#` is defined by :math:`\langle Ax,y\rangle_Y=\langle x,A^\#y\rangle_X`,
so it is :math:`A^\top\operatorname{diag}(1/\sigma^2)` here, not the transpose.
``A.H`` builds it from the two spaces.

.. code:: python

    def solve(A, D, lam):
        normal = A.H @ A + lam * D.H @ D
        return sc.cg(normal, A.H(b), tol=1e-10, maxiter=10 * n).x

    lam = 100.0
    x = solve(A, D, lam)

    # The defining identity of the adjoint, and the dense normal equations.
    rng = np.random.default_rng(1)
    v, w = rng.standard_normal(n), rng.standard_normal(n)
    np.testing.assert_allclose(Y.inner(A(v), w), X.inner(v, A.H(w)))
    G = np.diag(1 / sigma**2)
    dense = np.linalg.solve(blur.T @ G @ blur + lam * diff.T @ diff, blur.T @ G @ b)
    np.testing.assert_allclose(x, dense, rtol=1e-7, atol=1e-9)

Change the metric
-----------------

Replace the weighted :math:`Y` by a Euclidean one and solve again with the same
function. Each metric gets its best :math:`\lambda` from the same grid, so the
comparison is between noise models, not between regularisation strengths.

.. code:: python

    Y_flat = sc.DenseCoordinateSpace((n,), ctx)
    A_flat = sc.DenseLinOp(ctx.asarray(blur), X, Y_flat, ctx)

    lams = np.geomspace(1e-1, 1e4, 26)
    error = lambda x: np.linalg.norm(x - x_true) / np.linalg.norm(x_true)
    curves = {
        "weighted": [error(solve(A, D, lam)) for lam in lams],
        "Euclidean": [error(solve(A_flat, D, lam * np.mean(sigma**2))) for lam in lams],
    }
    best = {name: min(curve) for name, curve in curves.items()}
    print({name: round(value, 3) for name, value in best.items()})
    assert best["weighted"] < 0.8 * best["Euclidean"]

The Euclidean :math:`\lambda` is multiplied by the mean noise variance: with
equal weights :math:`1/\sigma^2`, the weighted objective is the Euclidean one
divided by :math:`\sigma^2`, so both grids then cover the same strengths.

Read the answer
---------------

.. code:: python

    import matplotlib.pyplot as plt

    k_w, k_e = np.argmin(curves["weighted"]), np.argmin(curves["Euclidean"])
    fig, (ax, bx) = plt.subplots(1, 2, layout="constrained")
    ax.plot(grid, b, ".", color=".6", markersize=3, label="Measurements $b$")
    ax.plot(grid, x_true, color="k", linewidth=1, label=r"Truth")
    ax.plot(grid, solve(A, D, lams[k_w]), color="C0", label="Weighted $Y$")
    ax.plot(grid, solve(A_flat, D, lams[k_e] * np.mean(sigma**2)), color="C1", label="Euclidean $Y$")
    ax.set(xlabel=r"Position $i$", ylabel=r"Signal $x_i$", ylim=(-0.6, 1.6))
    ax.legend(loc="upper right")
    for name, color in (("weighted", "C0"), ("Euclidean", "C1")):
        bx.loglog(lams, curves[name], color=color, label=name)
    bx.set(xlabel=r"Regularisation $\lambda$", ylabel=r"Relative error $\|x-x_{\rm true}\|/\|x_{\rm true}\|$")
    bx.legend()
    plt.show()

.. figure:: _figures/geometry.png
   :alt: The weighted fit follows the truth more closely on the noisy right side, and its error curve lies below the Euclidean one at every regularisation strength on the grid.

   The Euclidean fit lets the noisy measurements on the right pull the
   second peak around. Weighting by precision trusts the quiet left half more,
   and its best error is lower.

Change the noise growth from 30 to 3 and rerun. The weights then vary less
across the signal, and the two best errors come within about 15 % of each
other instead of about 40 %.

Compare backends
----------------

The weighted solve depends on the backend only through the context. Build it
once per context, compile it where a compiler is installed, and check that
every backend returns the NumPy answer.
Checks are off in the timed runs: each backend builds its objects inside
``sc.use_check_level("none")``, so the times measure only the arithmetic.

.. code:: python

    import importlib.util
    import time

    def weighted_deblur(ctx):
        X = sc.DenseCoordinateSpace((n,), ctx)
        Y = sc.DenseCoordinateSpace((n,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray(1 / sigma**2)))
        Z = sc.DenseCoordinateSpace((n - 1,), ctx)
        A = sc.DenseLinOp(ctx.asarray(blur), X, Y, ctx)
        D = sc.DenseLinOp(ctx.asarray(diff), X, Z, ctx)
        normal = A.H @ A + 100.0 * D.H @ D
        return lambda b: sc.cg(normal, A.H(b), tol=1e-10, maxiter=10 * n).x

    backends = {"NumPy": (sc.Context(sc.NumpyOps(), np.float64), lambda f: f, lambda a: a)}
    if importlib.util.find_spec("jax"):
        import jax
        jax.config.update("jax_enable_x64", True)
        backends["JAX"] = (sc.Context(sc.JaxOps(), np.float64), jax.jit, jax.block_until_ready)
    if importlib.util.find_spec("torch"):
        import torch
        torch_ctx = sc.Context(sc.TorchOps(), torch.float64)
        backends["PyTorch, compiled"] = (torch_ctx, lambda f: torch.compile(f, fullgraph=True), lambda a: a)
        backends["PyTorch, eager"] = (torch_ctx, lambda f: f, lambda a: a)  # on CPU, eager can win

    timing = {}
    for name, (bctx, compile_, sync) in backends.items():
        with sc.use_check_level("none"):  # objects built here skip all checks
            solve_b = compile_(weighted_deblur(bctx))
        data = bctx.asarray(b)
        np.testing.assert_allclose(np.asarray(sync(solve_b(data))), solve(A, D, 100.0), rtol=1e-6, atol=1e-8)
        runs = []
        for _ in range(5):
            start = time.perf_counter()
            sync(solve_b(data))
            runs.append(time.perf_counter() - start)
        timing[name] = np.median(runs)
    print({name: f"{1e3 * t:.2f} ms" for name, t in timing.items()})

The first call of a compiled solve traces and compiles it; the times above
are later calls. They depend on the machine, so the page asserts only that
the answers agree.

.. code:: python

    fig, ax = plt.subplots(figsize=(5, 1.8), layout="constrained")
    bars = ax.barh(list(timing), [1e3 * t for t in timing.values()], color="C0")
    ax.bar_label(bars, fmt=lambda v: f"{v:.3g} ms", padding=3)
    ax.margins(x=0.3)  # room for the labels
    ax.set_xscale("log")  # the backends differ by orders of magnitude
    ax.invert_yaxis()  # first backend on top
    ax.set(xlabel="Time for the weighted CG solve (ms)")
    plt.show()

.. figure:: _figures/geometry_backends.png
   :alt: Median time per solve on each installed backend.

   Median of five warm solves on the machine that built these pages; expect
   some variation between runs.
