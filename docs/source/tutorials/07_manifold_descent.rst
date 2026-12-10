7 · Gradient descent on a manifold with non-Euclidean geometry
==============================================================

Minimize a quadratic on the unit sphere of a metric M. Build the tangent
projector and use it in a Riemannian gradient step, then compare the result
with the smallest generalized eigenpair of (A, M).

Start with :doc:`03_functionals` and :doc:`06_optimal_transport`. Follow
:doc:`index` for setup and run the blocks in order in a fresh session.

1 · An ambient space whose geometry is M
----------------------------------------

Fix a symmetric positive-definite matrix M on the coordinates of
:math:`\mathbb{R}^3` and give the ambient space the inner product

.. math::

   \langle x, y\rangle_M = x^\top M y .

Multiplying by M applies the Riesz map. Solving a system with M applies
its inverse. Give both operations to ``OperatorInnerProduct`` as operators
on the Euclidean coordinate space.

.. code:: python

    import numpy as np
    import scipy.linalg
    import matplotlib.pyplot as plt
    import spacecore as sc

    BLUE, PINK, CYAN, GREEN = "#2563eb", "#db2777", "#0891b2", "#059669"

    ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    ops = ctx.ops
    M = ctx.asarray([[2.0, 0.6, 0.0],
                     [0.6, 1.0, 0.0],
                     [0.0, 0.0, 1.3]])
    coords = sc.DenseVectorSpace((3,), ctx)
    metric = sc.DenseLinOp(M, coords, coords, ctx)
    inverse_metric = sc.DenseLinOp(np.linalg.inv(M), coords, coords, ctx)
    X = sc.DenseVectorSpace(
        (3,), ctx, geometry=sc.OperatorInnerProduct(metric, inverse_metric),
    )

    rng = np.random.default_rng(0)
    u, w = ctx.asarray(rng.standard_normal(3)), ctx.asarray(rng.standard_normal(3))
    np.testing.assert_allclose(X.inner(u, w), u @ M @ w)
    np.testing.assert_allclose(X.riesz(u), M @ u)
    np.testing.assert_allclose(X.riesz_inverse(X.riesz(u)), u)
    assert not X.is_euclidean

``coords`` provides the Euclidean domain that ``OperatorInnerProduct``
requires for M. Inner products, norms and gradients on ``X`` now use M.

2 · The M-sphere and its retraction
-----------------------------------

The manifold is the unit sphere of this geometry, an ellipsoid in coordinates:

.. math::

   \mathcal{S}_M=\{x:\langle x,x\rangle_M=1\},\qquad
   T_x\mathcal{S}_M=\{v:\langle x,v\rangle_M=0\},\qquad
   R(y)=y/\|y\|_M .

Differentiate the sphere constraint to obtain the M-orthogonal complement of
x as its tangent space. Normalizing a nonzero ambient vector in the space
norm retracts it to the sphere.

.. code:: python

    def retract(y):
        return X.scale(1.0 / X.norm(y), y)

    x0 = retract(ctx.asarray([0.2, -0.9, 0.3]))
    X.check_member(x0)
    np.testing.assert_allclose(X.inner(x0, x0), 1.0)
    np.testing.assert_allclose(x0 @ M @ x0, 1.0)

Normalizing by ``X.norm`` enforces unit M-norm. The Euclidean norm can differ
from one. Sphere points are ordinary members of ``X``, and retraction enforces
the extra constraint.

3 · The objective as a custom functional
----------------------------------------

Take a symmetric matrix A and the objective

.. math::

   f(x)=\tfrac12\,x^\top A x,\qquad \partial f(x)=Ax,\qquad
   \nabla_M f(x)=M^{-1}Ax .

The coordinate derivative Ax is a covector: it pairs with v as
:math:`(Ax)^\top v`. The metric gradient is the vector g with
:math:`\langle g,v\rangle_M=(Ax)^\top v`, which is ``riesz_inverse(A x)``.
On the sphere, :math:`2f(x)` is the generalized Rayleigh quotient
:math:`x^\top Ax/x^\top Mx`.

.. code:: python

    A = ctx.asarray([[3.0, 1.0, 0.0],
                     [1.0, 2.0, 0.5],
                     [0.0, 0.5, 1.0]])

    class HalfQuadratic(sc.Functional):
        """f(x) = x^T A x / 2 in coordinates, with the gradient in the space's metric."""

        _fields = ("A", "dom", "ctx")
        _dynamic = ("A",)

        def __init__(self, A, dom, ctx=None, check_level=None):
            super().__init__(dom, ctx, check_level=check_level)
            self.A = self.ctx.asarray(A)

        def _value_core(self, x):
            return 0.5 * self.ops.vdot(x, self.ops.matmul(self.A, x))

        def _grad_core(self, x):
            return self.domain.riesz_inverse(self.ops.matmul(self.A, x))

    f = HalfQuadratic(A, X)
    g = f.grad(x0)
    np.testing.assert_allclose(g, np.linalg.solve(M, A @ x0))

    h = 1e-6
    slope = (f.value(X.axpy(h, u, x0)) - f.value(X.axpy(-h, u, x0))) / (2 * h)
    np.testing.assert_allclose(slope, X.inner(g, u), rtol=1e-7)

The finite-difference slope along u agrees with
:math:`\langle\nabla_M f,u\rangle_M`. The Euclidean dot product of g and u
uses a different metric. Only the two cores require code. ``f.value`` and
``f.grad`` supply the inherited membership checks.

4 · The tangent projector as a linear operator
----------------------------------------------

For x on the sphere, the M-orthogonal projector onto the tangent space is

.. math::

   P_x v = v-\langle x,v\rangle_M\,x,\qquad
   \langle P_xv,w\rangle_M=\langle v,w\rangle_M-\langle x,v\rangle_M\langle x,w\rangle_M .

The right-hand side is symmetric in v and w, so :math:`P_x` is self-adjoint in
the M geometry and its adjoint core is the same map. The Riemannian gradient is
:math:`\operatorname{grad} f(x)=P_x\nabla_M f(x)`.

.. code:: python

    class TangentProjector(sc.LinOp):
        """v -> v - <x, v> x on a space where x has unit norm."""

        _fields = ("x", "space:domain", "ctx")
        _dynamic = ("x",)

        def __init__(self, x, space, ctx=None, check_level=None):
            super().__init__(space, space, ctx, check_level=check_level)
            self.x = x

        def _apply_core(self, v):
            return self.domain.axpy(-self.domain.inner(self.x, v), self.x, v)

        def _rapply_core(self, v):
            return self._apply_core(v)          # self-adjoint in the space's metric

    P = TangentProjector(x0, X)
    np.testing.assert_allclose(P.apply(P.apply(u)), P.apply(u))
    np.testing.assert_allclose(X.inner(P.apply(u), w), X.inner(u, P.apply(w)))
    np.testing.assert_allclose(P.H.apply(u), P.apply(u))

    rgrad = P.apply(f.grad(x0))
    assert abs(X.inner(x0, rgrad)) < 1e-12
    assert abs(x0 @ rgrad) > 1e-2

The dot tests verify idempotence and M-self-adjointness, and the adjoint
view agrees with the forward map. The projected gradient is M-orthogonal
to x. In this example the Euclidean dot product is nonzero.

5 · Check the Riemannian gradient along a retraction curve
----------------------------------------------------------

For a tangent vector v, the curve :math:`c(t)=R(x+tv)` stays on the sphere,
has :math:`c(0)=x` and :math:`c'(0)=v`. Hence

.. math::

   \tfrac{d}{dt}f(c(t))\big|_{t=0}=\langle\operatorname{grad} f(x),v\rangle_M .

.. code:: python

    v = P.apply(u)

    def along_curve(t):
        point = retract(X.axpy(t, v, x0))
        np.testing.assert_allclose(X.norm(point), 1.0)
        return f.value(point)

    curve_slope = (along_curve(h) - along_curve(-h)) / (2 * h)
    np.testing.assert_allclose(curve_slope, X.inner(rgrad, v), rtol=1e-7)

The curve stays on the sphere, so its finite difference tests the
restricted derivative. The ambient gradient ``g`` gives the same pairing on
the tangent direction because ``g - rgrad`` is a multiple of x and
:math:`\langle x_0,v\rangle_M=0`. The separate tangency test identifies ``rgrad``.

6 · Hand-written Riemannian gradient descent
--------------------------------------------

Project the metric gradient, move along the negative tangent direction and
retract the result.

.. math::

   x_{k+1}=R\bigl(x_k-\eta\,P_{x_k}\nabla_M f(x_k)\bigr).

Its fixed points satisfy :math:`M^{-1}Ax=\lambda x`, so the minimiser is the
generalized eigenvector of :math:`Ax=\lambda Mx` with the smallest eigenvalue,
and :math:`f=\lambda_{\min}/2` there. At that point the Riemannian Hessian has
eigenvalues :math:`\lambda_i-\lambda_{\min}`, so a step with
:math:`\eta(\lambda_{\max}-\lambda_{\min})<2` contracts locally.

.. code:: python

    def descend(gradient, x, eta=0.4, tol=1e-10, max_steps=500):
        path, values, norms = [np.array(x)], [f.value(x)], []
        for _ in range(max_steps):
            r = TangentProjector(x, X).apply(gradient(x))
            norms.append(X.norm(r))
            if norms[-1] < tol:
                return x, np.array(path), np.array(values), np.array(norms)
            x = retract(X.axpy(-eta, r, x))
            path.append(np.array(x)); values.append(f.value(x))
        raise RuntimeError("tangent gradient tolerance not reached")

    x_nat, path_nat, f_nat, r_nat = descend(f.grad, x0)

    lam, V = scipy.linalg.eigh(A, M)           # V.T @ M @ V = I
    assert 0.4 * (lam[-1] - lam[0]) < 2
    np.testing.assert_allclose(f.value(x_nat), lam[0] / 2, rtol=1e-12)
    np.testing.assert_allclose(abs(X.inner(x_nat, V[:, 0])), 1.0, atol=1e-9)
    np.testing.assert_allclose(f.grad(x_nat), lam[0] * x_nat, atol=1e-9)
    print("steps:", len(r_nat) - 1, " f:", f.value(x_nat), " lambda_min/2:", lam[0] / 2)

The loop stops on the M-norm of the Riemannian gradient. The final point is
the M-normalised eigenvector ``V[:, 0]`` up to sign, and the metric gradient
there is :math:`\lambda_{\min}x`, a normal vector to the sphere.

7 · What the metric changes
---------------------------

Keep the M-projector and substitute the coordinate derivative ``A @ x``.
A fixed point now satisfies :math:`Ax=cx`. The loop finds an ordinary
eigenvector of A normalized in the M-norm. For the noncommuting matrices
in this example that vector fails the generalized eigenproblem.

.. code:: python

    x_mix, path_mix, f_mix, r_mix = descend(lambda x: A @ x, x0)

    coef = (x_mix @ A @ x_mix) / (x_mix @ x_mix)
    np.testing.assert_allclose(A @ x_mix, coef * x_mix, atol=1e-8)
    np.testing.assert_allclose(X.norm(x_mix), 1.0)
    assert f.value(x_mix) - lam[0] / 2 > 1e-3

    evals, evecs = np.linalg.eigh(M)
    M_half_inv = evecs @ np.diag(evals ** -0.5) @ evecs.T
    th, ph = np.mgrid[0:np.pi:40j, 0:2 * np.pi:40j]
    ell = np.einsum("ij,jkl->ikl", M_half_inv,
                    np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]))

    fig = plt.figure(figsize=(11, 4.6))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.plot_wireframe(*ell, color=CYAN, alpha=0.18, linewidth=0.4)
    for path, color, label in [(path_mix, BLUE, "coordinate derivative"),
                               (path_nat, PINK, "metric gradient")]:
        ax.plot(*path.T, color=color, lw=2.4, label=label)
    ax.scatter(*x_nat, color=GREEN, s=140, marker="*", label="generalized eigenvector")
    ax.set_title("Descent on the $M$-unit sphere"); ax.legend(loc="upper left", fontsize=8)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.semilogy(f_mix - lam[0] / 2 + 1e-16, color=BLUE, label="coordinate derivative")
    ax2.semilogy(f_nat - lam[0] / 2 + 1e-16, color=PINK, label="metric gradient")
    ax2.set_xlabel("iteration"); ax2.set_ylabel(r"$f(x_k)-\lambda_{\min}/2$")
    ax2.legend(); plt.tight_layout(); plt.show()

.. image:: 07_manifold_descent_files/07_manifold_descent_8_0.png

Both runs remain on the ellipsoid and reduce their respective tangent
residuals below ``1e-10``. The coordinate-derivative run stops at a feasible
point with a larger objective. Comparing with the smallest generalized
eigenvalue distinguishes the minimizer.

Check your understanding
------------------------

* Set M to the identity and rerun. Both loops should now coincide, and the
  answer should be the smallest eigenvector of A.
* Why may ``_rapply_core`` reuse ``_apply_core``? The expansion in section 4
  is symmetric in v and w for the M-inner product.
* Replace ``retract`` with Euclidean normalisation ``y / np.linalg.norm(y)``.
  Which assertion fails first, and why?
* Raise ``eta`` until :math:`\eta(\lambda_{\max}-\lambda_{\min})>2`. Expect the
  loop to stop converging to the minimiser.

Continue with :doc:`8 · PDHG for a conic program <08_pdhg_conic_program>` for
operators and cones in a primal-dual saddle problem.