Duality and constraints in optimal transport
============================================

Ship mass from three sources to four destinations. Solve the transport
linear program with a primal–dual loop, then add entropy and build its dual
from functionals. Both models use exactly the same marginal operator.

Specify the constraints
-----------------------

Write :math:`P\in\mathbb R^{n\times m}` for the plan, :math:`C` for its
cost matrix and :math:`r=(a,b)\in\mathbb R^n\times\mathbb R^m` for the prescribed masses.
The transport problem is

.. math::

   \min_{P\geq0}\ \langle C,P\rangle
   \quad\text{subject to}\quad A(P)=(P\mathbf1,P^\top\mathbf1)=r.

The adjoint adds a source price and a destination price for each route.
A tree element keeps those two sets of prices in named blocks. The two
``MatrixFreeLinOp`` callbacks work directly with the plan array and the
dictionary of price arrays. The operator binds their results to ``Y`` and
``X`` respectively. A dot-product check exercises both directions.

.. code:: python

    import numpy as np
    import spacecore as sc
    from scipy.optimize import linprog

    a, b = np.array([.25, .45, .30]), np.array([.20, .15, .40, .25])
    n, m = a.size, b.size
    source = np.array([0., .42, 1.])
    target = np.array([.05, .27, .65, .92])
    C = (source[:, None] - target[None, :])**2
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    X = sc.DenseCoordinateSpace(C.shape, ctx)
    c = X.element(C)
    U, V = sc.DenseCoordinateSpace(a.shape, ctx), sc.DenseCoordinateSpace(b.shape, ctx)
    Y = sc.TreeSpace.from_template({"source": 0, "target": 0}, (U, V))
    r = Y.element({"source": a, "target": b})

    def marginals(p):
        return {"source": p.sum(axis=1), "target": p.sum(axis=0)}

    def prices(y):
        return y["source"][:, None] + y["target"][None, :]

    A = sc.MatrixFreeLinOp(marginals, prices, X, Y)
    cone = sc.NonnegativeOrthant(X)
    np.testing.assert_allclose(Y.inner(A(c), r), X.inner(c, A.H(r)))

Write a primal–dual loop
------------------------

Use :math:`L(P,y)=\langle C,P\rangle+\langle y,r-A(P)\rangle`. Descent
in the plan projects onto the nonnegative cone. Ascent in the prices uses
the marginal residual at the extrapolated plan.

.. math::

   P^+=\Pi_+\bigl(P-\tau(C-A^\#y)\bigr),\qquad
   y^+=y+\sigma\{r-A(2P^+-P)\}.

The steps satisfy :math:`\tau\sigma\|A\|^2<1`. The finite-dimensional
saddle-point convergence result is Chambolle and Pock, “A First-Order
Primal-Dual Algorithm for Convex Problems with Applications to Imaging”
(2011), Theorem 1. Starting with the current prices, the loop takes the
primal line of Algorithm 1, extrapolates the plan and then takes the next
dual line. The stopping test uses primal feasibility, dual feasibility
and the objective difference.

.. code:: python

    cost = sc.InnerProductFunctional(c, X)
    mass = sc.InnerProductFunctional(r, Y)
    tau = sigma = float(.95 / np.sqrt(n + m))
    def pdhg_step(A, cone, c, r, p, y):
        next_p = cone.project(p - tau * (c - A.H(y)))
        return next_p, y + sigma * (r - A(2*next_p - p))

    p, y = X.zeros(), Y.zeros()
    errors = []
    for _ in range(6000):
        p, y = pdhg_step(A, cone, c, r, p, y)
        violation = max(Y.norm(A(p) - r), np.maximum((A.H(y) - c).value, 0).max(),
                        abs(cost(p) - mass(y)))
        errors.append(violation)
        if violation < 1e-9:
            break

    basis = np.eye(n*m).reshape(n*m, n, m)
    matrix = np.column_stack([Y.flatten(A(X.element(e))) for e in basis])
    assert tau*sigma*np.linalg.norm(matrix, 2)**2 < 1
    reference = linprog(C.ravel(), A_eq=matrix, b_eq=Y.flatten(r), bounds=(0, None))
    assert isinstance(y, sc.Element) and y.space == Y
    assert reference.success and errors[-1] < 1e-9
    np.testing.assert_allclose(cost(p), reference.fun, atol=3e-9)

Add entropy and assemble the dual
----------------------------------

With :math:`\varepsilon>0`, add :math:`\varepsilon\sum P_{ij}(\log P_{ij}-1)`
to the objective, taking the contribution at zero to be zero. Maximizing

.. math::

   D(z)=\langle r,z\rangle-E(A^\#z),\qquad
   E(q)=\varepsilon\sum_{ij}\exp((q_{ij}-C_{ij})/\varepsilon)

gives prices :math:`z\in\mathbb R^n\times\mathbb R^m` for the regularized problem.
The dual gradient is the mismatch between the prescribed marginals and
those of the Gibbs plan. The gradient core takes the price array and
returns the plan array. The public ``E.grad`` binds its output to ``X``.

.. code:: python

    class GibbsEnergy(sc.Functional):
        _fields = ("dom", "cost", "epsilon")
        _dynamic = ("cost",)

        def __init__(self, dom, cost, epsilon):
            super().__init__(dom)
            self.cost, self.epsilon = cost, epsilon

        def _grad_core(self, q):
            return self.ops.exp((q - self.cost) / self.epsilon)

        def _value_core(self, q):
            return self.epsilon * self.ops.sum(self._grad_core(q))

    epsilon = .09
    E = GibbsEnergy(X, C, epsilon)
    dual = mass - (E @ A.H)
    np.testing.assert_allclose(Y.flatten(dual.grad(Y.zeros())), Y.flatten(r - A(E.grad(X.zeros()))))

Compute the optimal prices by alternating row and column scaling. The
positive kernel is small enough to represent directly in this example.

.. code:: python

    kernel = np.exp(-C/epsilon)
    v = np.ones(m)
    for _ in range(300):
        u = a / (kernel @ v)
        v = b / (kernel.T @ u)
    z = Y.element({"source": epsilon*np.log(u), "target": epsilon*np.log(v)})
    regularized = E.grad(A.H(z))
    np.testing.assert_allclose(Y.flatten(A(regularized)), Y.flatten(r), atol=1e-10)
    plan = regularized.value
    primal = cost(regularized) + epsilon * np.sum(plan * (np.log(plan) - 1))
    np.testing.assert_allclose(primal, dual(z), atol=2e-10)

.. code:: python

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, layout="constrained")
    axes[0].semilogy(np.arange(1, len(errors)+1), errors, color="C0")
    axes[0].set(xlabel=r"PDHG iteration $k$", ylabel="Largest KKT violation")
    vmax = max(p.value.max(), regularized.value.max())
    for ax, plan, title in zip(axes[1:], (p.value, regularized.value), ("Linear program", "With entropy")):
        ax.grid(False)  # Route masses occupy whole cells.
        im = ax.imshow(plan, vmin=0, vmax=vmax, cmap="viridis", aspect="auto")
        ax.set(title=title, xlabel=r"Destination $j$", ylabel=r"Source $i$",
               xticks=range(m), yticks=range(n))
    fig.colorbar(im, ax=axes[1:], label="Mass on route", shrink=.8)
    plt.show()

.. figure:: _figures/duality_and_constraints.png
   :alt: The residual declines and heatmaps with a shared scale show the two feasible transport plans.

   Both plans have the same prescribed marginals. The entropy penalty
   distributes mass across additional routes. The shared color scale compares the shipped mass route by route.

Reduce the entropy parameter and check the marginals again. Compare the linear
transport cost of the new plan with the linear-program value.

Compare backends
----------------

Compare the linear-program PDHG solve using the number of updates needed for
the certificate above. Construct the marginal map with the target backend's
price space so that its named elements belong to that space.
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

    steps = len(errors)

    def make(ctx):
        plans = sc.DenseCoordinateSpace(C.shape, ctx)
        parts = (sc.DenseCoordinateSpace(a.shape, ctx), sc.DenseCoordinateSpace(b.shape, ctx))
        duals = sc.TreeSpace.from_template({"source": 0, "target": 0}, parts)
        rhs = duals.element({"source": ctx.asarray(a), "target": ctx.asarray(b)})

        operator = sc.MatrixFreeLinOp(marginals, prices, plans, duals)
        nonnegative = sc.NonnegativeOrthant(plans)

        def solve(data):
            c = plans.element(data)
            def step(_, state):
                return pdhg_step(operator, nonnegative, c, rhs, *state)
            start = (plans.zeros(), duals.zeros())
            return ctx.ops.fori_loop(0, steps, step, start)[0].value
        return solve

    answers, timing = {}, {}
    for name, (context, compile_, synchronize) in backends.items():
        with sc.use_check_level("none"):  # objects built here skip all checks
            solve = compile_(make(context))
        data = context.asarray(C)
        answers[name] = np.asarray(synchronize(solve(data)))
        np.testing.assert_allclose(answers[name], answers["NumPy"], rtol=1e-7, atol=3e-8)
        times = repeat(lambda: synchronize(solve(data)), number=1, repeat=5)
        timing[name] = np.median(times)
        print(f"{name}: {1e3 * np.median(times):.2f} ms")
    np.testing.assert_allclose(answers["NumPy"], reference.x.reshape(n, m), rtol=1e-7, atol=3e-8)

The five runs time only PDHG. The certificate, SciPy reference solve and
entropy-regularized comparison are outside the timed region.

.. code:: python

    fig, ax = plt.subplots(figsize=(5, 1.8), layout="constrained")
    bars = ax.barh(list(timing), [1e3 * t for t in timing.values()], color="C0")
    ax.bar_label(bars, fmt=lambda v: f"{v:.3g} ms", padding=3)
    ax.margins(x=0.3)  # room for the labels
    ax.set_xscale("log")  # the backends differ by orders of magnitude
    ax.invert_yaxis()  # first backend on top
    ax.set(xlabel="Time for the PDHG solve (ms)")
    plt.show()

.. figure:: _figures/duality_and_constraints_backends.png
   :alt: Median time per solve on each installed backend.

   Median of five warm solves on the machine that built these pages; expect
   some variation between runs.
