Structured unknowns and block operators
=======================================

Solve a system in which one unknown has three entries and the other has two.
Keep their names throughout the calculation. A dense matrix assembled at the
end checks the answer.

Build the block operator
------------------------

Let :math:`u\in\mathbb R^3` and :math:`p\in\mathbb R^2`. For square
positive-definite blocks :math:`A,D` and :math:`B:\mathbb R^3\to\mathbb R^2`,
the block equations have the form

.. math::

   K(u,p)=(Au+B^\#p,\,Bu+Dp)=(f,g).

A named row chooses the output and a named column chooses the input.
The top-left block below is itself a sum.

.. code:: python

    from typing import NamedTuple
    import numpy as np
    import spacecore as sc

    class State(NamedTuple):
        u: object
        p: object

    ctx = sc.Context(sc.NumpyOps(), np.float64)
    U = sc.DenseCoordinateSpace((3,), ctx)
    P = sc.DenseCoordinateSpace((2,), ctx)
    A0 = sc.DenseLinOp(ctx.asarray([[3., 1., 0.], [1., 2., 1.], [0., 1., 1.]]), U, U)
    A1 = sc.DenseLinOp(ctx.asarray(np.eye(3)), U, U)
    A = A0 + A1
    B = sc.DenseLinOp(ctx.asarray([[1., 0., 1.], [0., 1., -1.]]), U, P)
    D = sc.DiagonalLinOp(ctx.asarray([5., 4.]), P)
    K = sc.BlockMatrixLinOp(State(State(A, B.H), State(B, D)))
    T = K.domain
    b = State(ctx.asarray([1., 2., -1.]), ctx.asarray([0., 1.]))
    T.check_member(b)

Fuse repeated dense work
------------------------

The lazy sum applies both matrices each time it is called. Fusing this block
adds the two stored matrices once. The outer block operator still accepts and
returns a ``State``.

.. code:: python

    fused = K.fuse()
    fast_A = A.fuse()
    assert isinstance(fast_A, sc.DenseLinOp)
    assert isinstance(fused(b), State)
    np.testing.assert_allclose(T.flatten(fused(b)), T.flatten(K(b)))
    np.testing.assert_allclose(T.inner(K(b), b), T.inner(b, K.H(b)))

Update one named block at a time
--------------------------------

A block Gauss–Seidel sweep solves one equation with the other block fixed.

.. math::

   u^{k+1}=A^{-1}(f-B^\#p^k),\qquad
   p^{k+1}=D^{-1}(g-Bu^{k+1}).

The second solve uses the new first block. Separate residuals show which
equation remains unsatisfied after each sweep.

.. code:: python

    def sweep(A, B, D, rhs, x):
        u = sc.cg(A, rhs.u - B.H(x.p), maxiter=3, check_every=1, tol=1e-13).x
        p = sc.cg(D, rhs.p - B(u), maxiter=2, check_every=1, tol=1e-13).x
        return State(u, p)

    x = T.zeros()
    residuals = []
    for _ in range(90):
        r = fused(x)
        residuals.append((U.norm(r.u - b.u), P.norm(r.p - b.p)))
        if max(residuals[-1]) <= 1e-11:
            break
        x = sweep(fast_A, B, D, b, x)

    K_ref = np.block([[A0.A + A1.A, B.A.T], [B.A, np.diag([5., 4.])]])
    assert np.linalg.eigvalsh(K_ref).min() > 0
    probe = State(ctx.asarray([-2., 1., 3.]), ctx.asarray([1., -1.]))
    np.testing.assert_allclose(T.flatten(K(b)), K_ref @ T.flatten(b))
    np.testing.assert_allclose(T.flatten(fused.H(probe)), K_ref.T @ T.flatten(probe))
    reference = np.linalg.solve(K_ref, np.r_[b.u, b.p])
    np.testing.assert_allclose(T.flatten(x), reference, atol=5e-10)
    assert max(residuals[-1]) <= 1e-11

.. code:: python

    import matplotlib.pyplot as plt

    history = np.asarray(residuals)
    fig, ax = plt.subplots(layout="constrained")
    for j, (label, color) in enumerate((("First block", "C0"), ("Second block", "C1"))):
        # Exact zeros lie below the plotting floor for a logarithmic axis.
        ax.semilogy(np.maximum(history[:, j], 1e-16), label=label, color=color)
    ax.set(xlabel=r"Completed sweeps $k$", ylabel=r"Block residual norm $\|r_k\|_2$")
    ax.legend(frameon=False)
    plt.show()

.. figure:: _figures/structured_unknowns.png
   :alt: After one sweep the second block residual is at roundoff while the first falls over successive sweeps.

   The second equation is solved last, so its residual stays at roundoff.
   Its new solution perturbs the first equation until both blocks settle.

Try reversing the update order. The block solved last should now be the one
with a residual at roundoff.

Compare backends
----------------

Run the number of completed block sweeps from the convergence plot. Supply the
two right-hand sides as separate named blocks. Each sweep uses the same two
CG solves, and flattening the answer makes it comparable to the dense reference.
Checks are off in the timed runs: each backend builds its objects inside
``sc.use_check_level("none")``, so the times measure only the arithmetic.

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

    sweeps = len(residuals) - 1

    def make(ctx):
        u_space, p_space = sc.DenseCoordinateSpace((3,), ctx), sc.DenseCoordinateSpace((2,), ctx)
        Au = sc.DenseLinOp(ctx.asarray(np.asarray(fast_A.A)), u_space, u_space)
        coupling = sc.DenseLinOp(ctx.asarray(np.asarray(B.A)), u_space, p_space)
        Dp = sc.DiagonalLinOp(ctx.asarray(np.asarray(D.diagonal)), p_space)
        space = sc.BlockMatrixLinOp(State(State(Au, coupling.H), State(coupling, Dp))).domain

        def solve(rhs):
            def step(_, x):
                return sweep(Au, coupling, Dp, rhs, x)
            x = ctx.ops.fori_loop(0, sweeps, step, space.zeros())
            return space.flatten(x)
        return solve

    answers, timing = {}, {}
    for name, (context, compile_, synchronize) in backends.items():
        with sc.use_check_level("none"):  # objects built here skip all checks
            solve = compile_(make(context))
        data = State(context.asarray(b.u), context.asarray(b.p))
        answers[name] = np.asarray(synchronize(solve(data)))
        np.testing.assert_allclose(answers[name], answers["NumPy"], rtol=1e-9, atol=5e-10)
        times = repeat(lambda: synchronize(solve(data)), number=1, repeat=5)
        timing[name] = np.median(times)
        print(f"{name}: {1e3 * np.median(times):.2f} ms")
    np.testing.assert_allclose(answers["NumPy"], reference, rtol=1e-9, atol=5e-10)

The median includes both block solves at every sweep. The dense reference
solve and the residual history are outside the timed region.

.. code:: python

    fig, ax = plt.subplots(figsize=(5, 1.8), layout="constrained")
    bars = ax.barh(list(timing), [1e3 * t for t in timing.values()], color="C0")
    ax.bar_label(bars, fmt=lambda v: f"{v:.3g} ms", padding=3)
    ax.margins(x=0.3)  # room for the labels
    ax.set_xscale("log")  # the backends differ by orders of magnitude
    ax.invert_yaxis()  # first backend on top
    ax.set(xlabel="Time for all block sweeps (ms)")
    plt.show()

.. figure:: _figures/structured_unknowns_backends.png
   :alt: Median time per solve on each installed backend.

   Median of five warm solves on the machine that built these pages; expect
   some variation between runs.
