Getting started with a sparse signal
====================================

Recover a vector from eight noisy observations. The model charges a penalty
for each coefficient's magnitude, so a small observation can give a fitted
coefficient of zero. The context selects NumPy and a dtype. The space owns
the inner product, the operator predicts the observations, and the functional
supplies the proximal step.

State the objective
-------------------

For a real diagonal map :math:`A:\mathbb R^8\to\mathbb R^8`, data
:math:`b\in\mathbb R^8` and a positive penalty :math:`\lambda`, solve

.. math::

   \min_{x\in\mathbb R^8}
   F(x)=\tfrac12\|Ax-b\|_2^2+\lambda\|x\|_1.

The first term fits the data. The second lets a fitted coefficient vanish
exactly.

Build the observations with ``X.element(data)``. The result records its space
in ``b.space`` and exposes the array through ``b.value``. Operators and proximal
maps act on elements. NumPy checks and plots use their arrays.

.. code:: python

    import numpy as np
    import spacecore as sc

    ctx = sc.Context(sc.NumpyOps(), np.float64)
    a = ctx.asarray([.7, .8, .9, 1., 1.2, 1.4, 1.6, 1.8])
    data = ctx.asarray([.04, -.92, .22, 1.10, -.70, .05, .78, -.18])
    X = sc.DenseCoordinateSpace(data.shape, ctx)
    b = X.element(data)
    A = sc.DiagonalLinOp(a, X)
    loss = sc.SquaredL2NormFunctional(X)
    lam = .16
    penalty = lam * sc.L1NormFunctional(X)

    def objective(x):
        return loss(A(x) - b) + penalty(x)

    np.testing.assert_allclose(objective(X.zeros()), np.dot(data, data) / 2)

Write the update
----------------

The smooth gradient is :math:`A^\#(Ax-b)`. A proximal-gradient step of length
:math:`t` is

.. math::

   x^{k+1}=\operatorname{prox}_{t\lambda\|\cdot\|_1}
            \bigl(x^k-t A^\#(Ax^k-b)\bigr).

Here *t* is the reciprocal of the largest squared diagonal entry. The gradient
step moves toward the observations and the prox soft-thresholds the result.

.. code:: python

    t = float(1 / np.max(a**2))
    def update(A, penalty, x, data):
        return penalty.prox(x - t * A.H(A(x) - data), t)

    x = X.zeros()
    values = [objective(x)]
    for _ in range(140):
        x = update(A, penalty, x, b)
        values.append(objective(x))

    # The diagonal instance separates into eight scalar minimizations.
    ab = a * data
    exact = np.sign(ab) * np.maximum(np.abs(ab) - lam, 0) / a**2
    np.testing.assert_allclose(x.value, exact, atol=1e-9)
    np.testing.assert_array_equal(x.value == 0, exact == 0)

Read the answer
---------------

The diagonal formula gives an independent objective minimum and identifies
the zero coefficients. The left panel stops at floating-point resolution.
On the right, the circles give the scalar solutions against which the loop
was checked.

.. code:: python

    import matplotlib.pyplot as plt

    gap = np.asarray(values) - objective(X.element(exact))
    resolved = gap > 10 * np.finfo(float).eps * max(1, abs(values[0]))
    fig, (ax, bx) = plt.subplots(1, 2, layout="constrained")
    ax.semilogy(np.flatnonzero(resolved), gap[resolved], color="C0")
    ax.set(xlabel=r"Iteration $k$", ylabel=r"Objective gap $F(x^k)-F_\star$")
    bx.bar(np.arange(X.size), x.value, color="C0", width=.55, label="Computed")
    bx.plot(exact, "o", color="C1", fillstyle="none", label="Scalar solution")
    bx.axhline(0, color=".5", linewidth=.7)
    bx.set(xlabel=r"Coefficient $i$", ylabel=r"Signal amplitude $x_i$")
    bx.legend(frameon=False)
    plt.show()

.. figure:: _figures/getting_started.png
   :alt: The objective gap falls to numerical precision and the computed coefficients match the scalar solutions.

   The optimizer suppresses two coordinates entirely. The separated solution
   checks both their positions and the amplitudes of the remaining coefficients.

Change the penalty to 0.30 and rerun the example. A coordinate vanishes
as soon as :math:`|a_i b_i|\leq\lambda`. A dense design matrix uses the
same loop and a step chosen from that matrix's spectral norm.

Compare backends
----------------

Time the same 140 proximal-gradient steps on each installed backend. The scalar
solution checks the returned vector, including the coordinates that vanish.
Building the spaces inside ``sc.use_check_level("none")`` skips validation
in the timed runs. The solver still passes elements between operations.

.. code:: python

    import importlib.util
    from timeit import repeat

    # NumPy runs eagerly. Warm each compiler before starting the clock.
    backends = {"NumPy": (sc.Context(sc.NumpyOps(), np.float64), lambda f: f, lambda x: x)}
    if importlib.util.find_spec("jax"):
        import jax
        jax.config.update("jax_enable_x64", True)
        backends["JAX, compiled"] = (sc.Context(sc.JaxOps(), np.float64), jax.jit, jax.block_until_ready)
    if importlib.util.find_spec("torch"):
        import torch
        torch_ctx = sc.Context(sc.TorchOps(), torch.float64)
        backends["PyTorch, compiled"] = (torch_ctx, lambda f: torch.compile(f, fullgraph=True), lambda x: x.cpu())
        backends["PyTorch, eager"] = (torch_ctx, lambda f: f, lambda x: x.cpu())  # on CPU, eager can win

    def make(ctx):
        X = sc.DenseCoordinateSpace(a.shape, ctx)
        operator, shrink = sc.DiagonalLinOp(ctx.asarray(a), X), lam * sc.L1NormFunctional(X)

        def solve(data):
            observations = X.element(data)
            def step(_, x):
                return update(operator, shrink, x, observations)
            return ctx.ops.fori_loop(0, 140, step, X.zeros()).value
        return solve

    answers, timing = {}, {}
    for name, (context, compile_, synchronize) in backends.items():
        with sc.use_check_level("none"):  # objects built here skip all checks
            solve = compile_(make(context))
        data = context.asarray(b.value)
        answers[name] = np.asarray(synchronize(solve(data)))
        np.testing.assert_allclose(answers[name], answers["NumPy"], rtol=1e-9, atol=1e-9)
        times = repeat(lambda: synchronize(solve(data)), number=1, repeat=5)
        timing[name] = np.median(times)
        print(f"{name}: {1e3 * np.median(times):.2f} ms")
    np.testing.assert_allclose(answers["NumPy"], exact, rtol=1e-9, atol=1e-9)

Each line is the median of five warm solves. The timed loop omits the objective
history used for the plot.

.. code:: python

    fig, ax = plt.subplots(figsize=(5, 1.8), layout="constrained")
    bars = ax.barh(list(timing), [1e3 * t for t in timing.values()], color="C0")
    ax.bar_label(bars, fmt=lambda v: f"{v:.3g} ms", padding=3)
    ax.margins(x=0.3)  # room for the labels
    ax.set_xscale("log")  # the backends differ by orders of magnitude
    ax.invert_yaxis()  # first backend on top
    ax.set(xlabel="Time for 140 proximal-gradient steps (ms)")
    plt.show()

.. figure:: _figures/getting_started_backends.png
   :alt: Median time per solve on each installed backend.

   Median of five warm solves on the machine that built these pages; expect
   some variation between runs.
