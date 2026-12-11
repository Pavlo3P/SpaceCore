Compiled on any backend
=======================

Write a primal-dual solver once and run it on NumPy, under ``jax.jit`` and
under ``torch.compile``. The solver takes a context and nothing else
backend-specific, and the whole loop compiles into one program. Install JAX
or PyTorch (``python -m pip install -e ".[jax,torch]"``) to run those parts;
the page skips a backend that is missing.

State the problem
-----------------

Denoise a piecewise-constant signal :math:`y\in\mathbb R^n` by total variation:

.. math::

   \min_{x}\ \tfrac12\|x-y\|^2+\lambda\|Dx\|_1,

with :math:`D` the forward difference. The primal-dual hybrid gradient method
alternates

.. math::

   x^{k+1}=\frac{x^k-\tau D^\#p^k+\tau y}{1+\tau},\qquad
   p^{k+1}=\operatorname{prox}_{\sigma(\lambda\|\cdot\|_1)^*}\bigl(p^k+\sigma D(2x^{k+1}-x^k)\bigr),

and converges when :math:`\tau\sigma\|D\|^2<1`. Since :math:`\|D\|\le 2`,
:math:`\tau=\sigma=0.99/2` is enough.

Write the solver once
---------------------

The loop runs through ``ctx.ops.fori_loop``. On NumPy that is a Python loop;
under a compiler it is the compiler's own loop, so the program does not grow
with the number of iterations.

.. code:: python

    import importlib.util
    import numpy as np
    import spacecore as sc

    n, lam, iters = 400, 0.6, 300
    s = np.arange(n) / n
    clean = np.floor(5 * s) % 2 + 0.5 * (s > 0.75)
    y_data = clean + 0.25 * np.random.default_rng(0).standard_normal(n)

    def tv_denoiser(ctx):
        X, Z = sc.DenseCoordinateSpace((n,), ctx), sc.DenseCoordinateSpace((n - 1,), ctx)
        D = sc.DenseLinOp(ctx.asarray(np.diff(np.eye(n), axis=0)), X, Z, ctx)
        F = lam * sc.L1NormFunctional(Z)
        tau = sigma = 0.99 / 2

        def solve(y):
            def step(_, state):
                x, p = state
                x_new = (x - tau * D.H(p) + tau * y) / (1 + tau)
                return x_new, F.conjugate_prox(p + sigma * D(2 * x_new - x), sigma)
            return ctx.ops.fori_loop(0, iters, step, (y, Z.zeros()))[0]
        return solve

Run it everywhere
-----------------

Each backend gets its own context and compiler. ``jax.jit`` and
``torch.compile(fullgraph=True)`` trace ``solve`` once and reject any Python
fallback, so a passing run means the whole loop compiled.

.. code:: python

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

    solvers, results = {}, {}
    for name, (ctx, compile_, _) in backends.items():
        with sc.use_check_level("none"):  # objects built here skip all checks
            solvers[name] = compile_(tv_denoiser(ctx))
        results[name] = np.asarray(solvers[name](ctx.asarray(y_data)))

    for name, x in results.items():
        np.testing.assert_allclose(x, results["NumPy"], atol=1e-10)
    x = results["NumPy"]
    assert np.linalg.norm(x - clean) < 0.4 * np.linalg.norm(y_data - clean)

Measure the cost
----------------

A fair baseline is the same loop written with plain arrays and the same
compiler. Spaces, operators and checks run while the compiler traces, so the
compiled program contains only the array operations, and the two should take
about the same time.

.. code:: python

    import time

    def seconds(f, y, sync):
        sync(f(y))  # the first call compiles
        runs = []
        for _ in range(7):
            start = time.perf_counter()
            sync(f(y))
            runs.append(time.perf_counter() - start)
        return np.median(runs)

    timing = {name: seconds(solvers[name], ctx.asarray(y_data), sync)
              for name, (ctx, _, sync) in backends.items()}

    if "JAX" in backends:
        import jax.numpy as jnp

        Dm = jnp.asarray(np.diff(np.eye(n), axis=0))

        @jax.jit
        def raw_solve(y):
            def step(_, state):
                x, p = state
                x_new = (x - 0.495 * (Dm.T @ p) + 0.495 * y) / 1.495
                return x_new, jnp.clip(p + 0.495 * (Dm @ (2 * x_new - x)), -lam, lam)
            return jax.lax.fori_loop(0, iters, step, (y, jnp.zeros(n - 1)))[0]

        np.testing.assert_allclose(raw_solve(jnp.asarray(y_data)), results["JAX"], atol=1e-10)
        timing["JAX, plain arrays"] = seconds(raw_solve, jnp.asarray(y_data), jax.block_until_ready)

    print({name: f"{1e3 * t:.1f} ms" for name, t in timing.items()})

The conjugate prox of :math:`\lambda\|\cdot\|_1` is the clip to
:math:`[-\lambda,\lambda]`, which is what the plain version writes by hand.

Read the answer
---------------

.. code:: python

    import matplotlib.pyplot as plt

    fig, (ax, bx) = plt.subplots(1, 2, layout="constrained", width_ratios=(3, 2))
    ax.plot(s, y_data, ".", color=".6", markersize=2, label="Data $y$")
    ax.plot(s, clean, color="k", linewidth=1, label="Clean signal")
    ax.plot(s, x, color="C0", label="Denoised $x$")
    ax.set(xlabel=r"Position $s$", ylabel="Signal")
    ax.legend(loc="upper left")
    names = list(timing)
    bars = bx.barh(names, [1e3 * timing[k] for k in names], color=["C0"] * len(backends) + ["C1"] * (len(names) - len(backends)))
    bx.bar_label(bars, fmt=lambda v: f"{v:.3g} ms", padding=3)
    bx.margins(x=0.3)  # room for the labels
    bx.invert_yaxis()
    bx.set(xlabel=f"Time for {iters} iterations (ms)")
    plt.show()

.. figure:: _figures/compiled.png
   :alt: The denoised signal recovers the steps of the clean signal; compiled JAX is no slower than the plain-array JAX loop.

   Left: the same answer from every backend. Right: time per solve on the
   machine that built these pages; expect some variation between runs.
   Compiled JAX is no slower than the loop written with plain arrays. Every
   backend runs with checks off, so eager NumPy's extra time is Python call
   overhead. On a CPU, the loop that ``torch.compile`` builds gets slower as
   PyTorch uses more threads, while the eager loop does not; rerun after
   ``torch.set_num_threads(1)`` to see the compiled time drop.
