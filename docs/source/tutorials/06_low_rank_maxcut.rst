Low rank: MaxCut through a factored matrix
==========================================

Bound the maximum cut of a graph with a semidefinite relaxation, and solve the
relaxation for a factor :math:`V` of the matrix :math:`X=VV^\top` instead of
for :math:`X`. The Hermitian space stores :math:`X` as a factor
and a vector of weights. The loop updates the :math:`n\times r` factor
and keeps the :math:`r` weights fixed. A dual matrix certifies the answer.
A brute-force search over all cuts checks the bound.

State the problem
-----------------

For a graph with Laplacian :math:`L`, a cut is a sign vector :math:`s` and cuts
:math:`\tfrac14 s^\top L s` edges. Replacing :math:`ss^\top` by any positive
semidefinite :math:`X` with unit diagonal gives an upper bound:

.. math::

   \max_s\ \tfrac14 s^\top L s\ \le\
   -\min_{X\succeq 0,\ X_{ii}=1}\ \langle C, X\rangle,
   \qquad C=-\tfrac14 L .

Write :math:`X=VV^\top` with :math:`V\in\mathbb{R}^{n\times r}`. Then
:math:`X\succeq 0` holds automatically, and :math:`X_{ii}=1` says each row of
:math:`V` has unit length.

.. code:: python

    import itertools
    import numpy as np
    import spacecore as sc

    rng = np.random.default_rng(1)
    n, r = 16, 6
    edges = np.triu(rng.random((n, n)) < 0.5, 1)
    adjacency = (edges | edges.T).astype(float)
    laplacian = np.diag(adjacency.sum(axis=1)) - adjacency

    ctx = sc.Context(sc.NumpyOps(), np.float64)
    H = sc.HermitianSpace(n, ctx=ctx)
    C = H.element(ctx.asarray(-laplacian / 4))
    cost = sc.InnerProductFunctional(C, H)
    weights = ctx.asarray(np.ones(r))

    V0 = rng.standard_normal((n, r))
    V0 /= np.linalg.norm(V0, axis=1, keepdims=True)
    X0 = H.element((ctx.asarray(V0), weights))
    assert isinstance(X0.value, sc.Factors)
    np.testing.assert_allclose(cost(X0), np.sum(-laplacian / 4 * (V0 @ V0.T)))

``cost`` is the linear functional :math:`X\mapsto\langle C,X\rangle` on the
Hermitian matrices. ``X0.value.U`` and ``X0.value.d`` hold the factor and
the weights. The objective uses both directly. Only the independent
check above forms ``V0 @ V0.T``. To obtain a dense element explicitly,
call ``H.densify(X0)``.

Descend on the factor
---------------------

The gradient of :math:`V\mapsto\langle C,VV^\top\rangle` is :math:`2\nabla
f(X)\,V`, where :math:`\nabla f(X)=C` is the functional's gradient. Take a
gradient step, then rescale every row back to unit length:

.. math::

   W=V_k-2\eta\,\nabla f(V_kV_k^\top)\,V_k,\qquad
   (V_{k+1})_i=\frac{W_i}{\|W_i\|},\qquad
   \eta=\frac{1}{2\|C\|_2}.

.. code:: python

    def update(cost, eta, X):
        V, weights = X.value
        W = V - eta * 2 * (cost.grad(X).value @ V)  # chain rule through X = V V^T
        V_next = W / cost.ops.norm(W, axis=1, keepdims=True)
        return cost.domain.element((V_next, weights))

    eta = 1 / (2 * np.linalg.norm(laplacian / 4, 2))
    X, values = X0, []
    for _ in range(1000):
        values.append(cost(X))
        X = update(cost, eta, X)
    assert isinstance(X.value, sc.Factors)
    relaxed = -float(cost(X))
    print(f"relaxation value: {relaxed:.6f}")

The loop keeps :math:`X` factored. ``cost.grad(X).value`` is the stored
cost matrix :math:`C`, and the product with :math:`V` costs
:math:`O(n^2r)`.

Certify the answer
------------------

At a fixed point each row of :math:`CV` is parallel to the same row of
:math:`V`: :math:`(CV)_i=y_iv_i` with :math:`y_i=(CX)_{ii}`. Put
:math:`S=C-\operatorname{Diag}(y)`. For any feasible :math:`Z`, unit
diagonal gives :math:`\langle\operatorname{Diag}(y),Z\rangle=\sum_iy_i`, so

.. math::

   \langle C,Z\rangle=\langle S,Z\rangle+\sum_i y_i\ \ge\ \sum_i y_i
   =\langle C,X\rangle
   \qquad\text{whenever } S\succeq 0 .

The last equality is the trace of :math:`CX`. So :math:`S\succeq 0` proves
that :math:`X` solves the relaxation, whatever rank :math:`r` was used.

A computed :math:`S` is positive semidefinite only up to rounding. Shift the
dual variables down by :math:`\mu\ge\max(0,-\lambda_{\min}(S))`: the slack
becomes :math:`S+\mu I\succeq 0`, the argument above applies to
:math:`y-\mu\mathbf 1`, and every cut is at most

.. math::

   \text{bound}=-\sum_i y_i+n\mu .

.. code:: python

    Vd = np.asarray(X.value.U)
    y = np.einsum("ij,ij->i", -laplacian / 4 @ Vd, Vd)  # y_i = (C X)_ii
    S = -laplacian / 4 - np.diag(y)
    np.testing.assert_allclose(np.linalg.norm(Vd, axis=1), 1.0)
    np.testing.assert_allclose(y.sum(), cost(X), rtol=1e-12)
    scale = np.linalg.norm(laplacian / 4, 2)
    mu = max(0.0, -np.linalg.eigvalsh(S).min()) + 1e-12 * scale  # margin for the eigenvalue solve
    bound = -(y.sum() - n * mu)
    assert 0 <= bound - relaxed < 1e-9 * scale  # the certified bound meets the factored value
    print(f"certified bound: {bound:.6f}")

The certificate uses a dense eigenvalue solve because :math:`n` is small; it
checks the answer and is not part of the method.

Round to a cut
--------------

A random hyperplane through the origin splits the rows of :math:`V` into two
sides, and the signs of :math:`Vg` form a cut. Every cut is at most the
bound. Here :math:`n` is small enough to try all :math:`2^n` sign vectors.

.. code:: python

    signs = np.sign(Vd @ rng.standard_normal((r, 1000)))
    rounded = 0.25 * np.einsum("ik,ij,jk->k", signs, laplacian, signs)
    every = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    max_cut = 0.25 * np.einsum("ki,ij,kj->k", every, laplacian, every).max()

    assert rounded.max() <= max_cut <= bound + 1e-9
    assert rounded.max() == max_cut
    print(f"maximum cut {max_cut:.0f}, best rounded {rounded.max():.0f}, mean rounded {rounded.mean():.2f}")

The best of the rounded cuts reaches the maximum here. The bound is about
3 % above it, so no cut can do much better than the rounding found.

Read the answer
---------------

.. code:: python

    import matplotlib.pyplot as plt

    gap = np.asarray(values) - float(cost(X))
    shown = gap > 1e-13
    fig, (ax, bx) = plt.subplots(1, 2, layout="constrained")
    ax.semilogy(np.flatnonzero(shown), gap[shown], color="C0")
    ax.set(xlabel=r"Iteration $k$", ylabel=r"$\langle C, V_kV_k^\top\rangle - \langle C, X\rangle$")
    bx.hist(rounded, bins=np.arange(rounded.min() - .5, bound + 1), color="C0")
    bx.axvline(max_cut, color="C1", label="Maximum cut")
    bx.axvline(bound, color="k", linestyle="--", label="SDP bound")
    bx.set(xlabel="Edges cut by a rounded vector", ylabel="Count of 1000 roundings")
    bx.legend(frameon=False, loc="upper left")
    plt.show()

.. figure:: _figures/low_rank_maxcut.png
   :alt: The objective gap falls linearly on a log scale; the rounded cuts lie below the maximum cut, which lies below the SDP bound.

   Left: in this run the objective gap falls at a steady rate on the log
   scale. Right: cuts from 1000
   random hyperplanes, the maximum cut found by brute force, and the bound.

Compare backends
----------------

Run the 1000 factor updates on each installed backend and compare the matrix
:math:`VV^\top`; the factor itself is only determined up to a rotation.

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
        space = sc.HermitianSpace(n, ctx=ctx)
        functional = sc.InnerProductFunctional(space.element(ctx.asarray(-laplacian / 4)), space)
        ones = ctx.asarray(np.ones(r))

        def solve(V):
            def step(_, X):
                return update(functional, eta, X)
            start = space.element((V, ones))
            return ctx.ops.fori_loop(0, 1000, step, start).value.U
        return solve

    answers, timing = {}, {}
    for name, (context, compile_, synchronize) in backends.items():
        with sc.use_check_level("none"):  # objects built here skip all checks
            solve = compile_(make(context))
        start = context.asarray(V0)
        factor = np.asarray(synchronize(solve(start)))
        answers[name] = factor @ factor.T
        np.testing.assert_allclose(answers[name], answers["NumPy"], atol=1e-8)
        times = repeat(lambda: synchronize(solve(start)), number=1, repeat=5)
        timing[name] = np.median(times)
        print(f"{name}: {1e3 * np.median(times):.2f} ms")
    np.testing.assert_allclose(answers["NumPy"], Vd @ Vd.T, atol=1e-12)

.. code:: python

    fig, ax = plt.subplots(figsize=(5, 1.8), layout="constrained")
    bars = ax.barh(list(timing), [1e3 * t for t in timing.values()], color="C0")
    ax.bar_label(bars, fmt=lambda v: f"{v:.3g} ms", padding=3)
    ax.margins(x=0.3)  # room for the labels
    ax.set_xscale("log")  # the backends differ by orders of magnitude
    ax.invert_yaxis()  # first backend on top
    ax.set(xlabel="Time for 1000 factor updates (ms)")
    plt.show()

.. figure:: _figures/low_rank_maxcut_backends.png
   :alt: Median time per solve on each installed backend.

   Median of five warm solves on the machine that built these pages; expect
   some variation between runs.

Check your understanding
------------------------

* Set ``r = 1``. The factor is then a single column and each row a sign.
  Which assertion fails, and what does the certificate report?
* Double ``eta``. Does the certificate still pass after 1000 steps?
* Replace :math:`C` by :math:`+\tfrac14L` to look for the minimum cut
  instead. Why is that bound useless?
