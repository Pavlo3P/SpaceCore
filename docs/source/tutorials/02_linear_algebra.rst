2 · Linear algebra: spaces, operators, conjugate gradients
==========================================================

Build a matrix-free Laplacian and combine it with other operators. Then
solve its linear system with a conjugate-gradient loop written using the space.

Start with :doc:`01_backend_and_context` and familiarity with dot products
and matrix multiplication. Use the setup in :doc:`index` and run the blocks
in order in a fresh session.

1 · A space carries geometry
----------------------------

``DenseVectorSpace((n,), ctx)`` takes vectors of fixed length and uses the
dot product. With ``WeightedInnerProduct(w)``, the same vectors have the
following inner product and Riesz map.

.. math::

   \langle x, y\rangle_W = \sum_i w_i\, x_i y_i, \qquad (Rx)_i = w_i x_i.

R gives the coefficients that pair with a direction. In these real
coordinates, :math:`\langle x, y\rangle_W = (Rx)^\top y`.

.. code:: python

    import numpy as np
    import spacecore as sc

    ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    ops = ctx.ops

    w = ctx.asarray([1.0, 4.0, 9.0])
    X3 = sc.DenseVectorSpace((3,), ctx)
    X3w = sc.DenseVectorSpace((3,), ctx, geometry=sc.WeightedInnerProduct(w))
    x = ctx.asarray([3.0, 4.0, 0.0])
    y = ctx.asarray([0.0, 1.0, 2.0])

    np.testing.assert_allclose(X3.inner(x, y), x @ y)
    np.testing.assert_allclose(X3w.inner(x, y), np.sum(w * x * y))
    np.testing.assert_allclose(X3w.norm(ctx.asarray([0.0, 1.0, 0.0])), 2.0)
    np.testing.assert_allclose(X3w.riesz(x), w * x)
    np.testing.assert_allclose(X3w.inner(x, y), X3w.riesz(x) @ y)
    np.testing.assert_allclose(X3w.riesz_inverse(X3w.riesz(x)), x)
    assert X3.is_euclidean and not X3w.is_euclidean

The second basis vector has weighted length 2. Its entries are the same in
both spaces. Multiplying by w gives the weighted Riesz map, and
``riesz_inverse`` undoes that multiplication.

2 · Operators are typed maps with an adjoint
--------------------------------------------

The spaces of a linear map :math:`A : X \to Y` determine its forward and
adjoint operations. Use ``A.apply`` for the forward map and ``A.H`` for the
adjoint satisfying

.. math::

   \langle A x, y\rangle_Y = \langle x, A^\# y\rangle_X
   \quad\text{for all } x \in X,\ y \in Y.

On Euclidean spaces with real arrays, :math:`A^\#` is the transpose.

.. code:: python

    M = ctx.asarray([[2.0, 1.0, 0.0],
                     [0.0, 3.0, 1.0]])
    X2 = sc.DenseVectorSpace((2,), ctx)
    A = sc.DenseLinOp(M, X3, X2, ctx)
    v = ctx.asarray([1.0, -2.0])

    np.testing.assert_allclose(A.apply(x), M @ x)
    np.testing.assert_allclose(A.H.apply(v), M.T @ v)
    np.testing.assert_allclose(X2.inner(A.apply(x), v), X3.inner(x, A.H.apply(v)))
    try:
        A.apply(v)                      # v lives in X2, not in the domain X3
    except sc.SpaceValidationError as err:
        print("rejected:", err)
    else:
        raise AssertionError("a wrong-shape input was accepted")

``A.H`` takes an ``X2`` vector back to ``X3``. Each side of the dot test uses
its own space's inner product. Passing a codomain vector to ``apply``
raises at the domain check before matrix multiplication.

3 · Build a matrix-free Laplacian
---------------------------------

The 1-D Dirichlet Laplacian on n interior grid points is the stencil

.. math::

   (Lx)_i = 2x_i - x_{i-1} - x_{i+1}, \qquad x_0 = x_{n+1} = 0.

L has diagonal entries 2 and adjacent entries -1. The matrix is symmetric and
all its eigenvalues :math:`2-2\cos(k\pi/(n+1)) > 0`, so it is positive definite.

Implement ``_apply_core`` and ``_rapply_core``. The inherited ``apply``, ``rapply``
and adjoint view ``A.H`` run the surrounding checks. In ``_fields``, the
constructor keyword ``space`` reads the attribute ``domain`` for equality,
conversion and pytree reconstruction. Use :math:`L^\# = R^{-1} L^\top R`
for the adjoint. In Euclidean geometry R is the identity, so the forward
stencil also gives the adjoint.

.. code:: python

    class Laplacian1D(sc.LinOp):
        """Dirichlet second difference on one vector space; no matrix stored."""

        _fields = ("space:domain",)

        def __init__(self, space):
            super().__init__(space, space, space.ctx)

        def _stencil(self, x):
            zero = x[:1] * 0
            left = ops.concatenate([zero, x[:-1]])      # x_{i-1}, with x_0 = 0
            right = ops.concatenate([x[1:], zero])      # x_{i+1}, with x_{n+1} = 0
            return 2.0 * x - left - right

        def _apply_core(self, x):
            return self._stencil(x)

        def _rapply_core(self, y):
            R = self.domain                             # L^# = R^{-1} L^T R, L^T = L
            return R.riesz_inverse(self._stencil(R.riesz(y)))

    n = 40
    X = sc.DenseVectorSpace((n,), ctx)
    L = Laplacian1D(X)
    L_np = 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)

    def matrix_of(op):
        """Column j is op applied to the j-th basis vector."""
        return np.column_stack([op.apply(e) for e in np.eye(op.domain.shape[0])])

    rng = np.random.default_rng(0)
    u = ctx.asarray(rng.standard_normal(n))
    z = ctx.asarray(rng.standard_normal(n))
    np.testing.assert_allclose(matrix_of(L), L_np)
    np.testing.assert_allclose(matrix_of(L.H), L_np.T)
    np.testing.assert_allclose(X.inner(L.apply(u), z), X.inner(u, L.H.apply(z)))
    assert L == Laplacian1D(X)
    lam = np.linalg.eigvalsh(L_np)
    np.testing.assert_allclose(lam, 2 - 2 * np.cos(np.arange(1, n + 1) * np.pi / (n + 1)))
    assert lam.min() > 0

``matrix_of`` reconstructs the NumPy tridiagonal matrix column by column.
``L.to_dense()`` uses batched ``vapply``, whose NumPy fallback warns unless
the class implements ``_vapply_core``. The eigenvalue and adjoint checks
agree with their formulas. Two Laplacians constructed on the same space
compare equal through ``_fields``.

4 · Assemble operators from the algebra
---------------------------------------

Sums, scalings and compositions of operators are operators. With
:math:`\sigma > 0`, the reaction-diffusion operator and the squared
Laplacian

.. math::

   S = L + \sigma I, \qquad K = L^\# L

are both symmetric positive definite: :math:`\langle Sx,x\rangle \ge \sigma\|x\|^2`
and :math:`\langle Kx,x\rangle = \|Lx\|^2 > 0` for :math:`x \ne 0`.

.. code:: python

    sigma = 2.0
    S = L + sigma * sc.IdentityLinOp(X)
    K = L.H @ L

    np.testing.assert_allclose(matrix_of(S), L_np + sigma * np.eye(n))
    np.testing.assert_allclose(matrix_of(K), L_np.T @ L_np)
    np.testing.assert_allclose(X.inner(K.apply(u), u), X.norm(L.apply(u)) ** 2)
    np.testing.assert_allclose(X.inner(S.apply(u), z), X.inner(u, S.H.apply(z)))
    print(type(S).__name__, type(K).__name__)

``S`` and ``K`` store the operator expressions. Calling ``apply`` uses the
Laplacian cores. For ``S.H``, SpaceCore combines ``L.H`` with the shift using
:math:`(L+\sigma I)^\# = L^\# + \sigma I`.

5 · Write conjugate gradients
-----------------------------

For a symmetric positive-definite A, conjugate gradients minimises
:math:`\tfrac12\langle Ax,x\rangle - \langle b,x\rangle` over growing
Krylov subspaces. From :math:`x_0 = 0,\ r_0 = p_0 = b` it repeats

.. math::

   \alpha_k = \frac{\langle r_k, r_k\rangle}{\langle p_k, Ap_k\rangle},\quad
   x_{k+1} = x_k + \alpha_k p_k,\quad
   r_{k+1} = r_k - \alpha_k Ap_k,\quad
   p_{k+1} = r_{k+1} + \frac{\langle r_{k+1}, r_{k+1}\rangle}{\langle r_k, r_k\rangle} p_k,

and stops once :math:`\|r_k\| \le \mathrm{tol}\,\|b\|`. In exact arithmetic it
terminates in at most n steps. Every operation below is a space method or ``A.apply``.

.. code:: python

    def conjugate_gradient(A, b, tol=1e-10, maxiter=1000):
        X = A.domain
        x = X.zeros()
        r = b
        p = r
        rr = X.inner(r, r)
        b_norm = X.norm(b)
        for k in range(maxiter):
            if np.sqrt(rr) <= tol * b_norm:
                return x, k
            Ap = A.apply(p)
            alpha = rr / X.inner(p, Ap)
            x = X.axpy(alpha, p, x)          # x + alpha p
            r = X.axpy(-alpha, Ap, r)        # r - alpha A p
            rr_new = X.inner(r, r)
            p = X.axpy(rr_new / rr, p, r)    # r + beta p
            rr = rr_new
        raise RuntimeError("CG did not reach the tolerance")

    b = ctx.asarray(np.ones(n))
    x_cg, iters = conjugate_gradient(L, b)

    i = np.arange(1, n + 1)
    np.testing.assert_allclose(x_cg, i * (n + 1 - i) / 2, rtol=1e-8)
    np.testing.assert_allclose(x_cg, np.linalg.solve(L_np, b), rtol=1e-8)
    np.testing.assert_allclose(x_cg, sc.cg(L, b, tol=1e-10).x, rtol=1e-8)
    assert X.norm(X.axpy(-1.0, L.apply(x_cg), b)) <= 1e-10 * X.norm(b)
    assert iters <= n
    print("CG iterations on L:", iters)

    _, iters_L = conjugate_gradient(L, z)          # random load: no symmetry to exploit
    x_s, iters_S = conjugate_gradient(S, z)
    np.testing.assert_allclose(x_s, np.linalg.solve(L_np + sigma * np.eye(n), z), rtol=1e-8)
    assert iters_S < iters_L / 2
    print("random load, iterations on L and on S:", iters_L, iters_S)

The unit load gives the discrete parabola :math:`x_i = i(n+1-i)/2`, and
the loop matches it, ``np.linalg.solve`` and ``sc.cg``. The shift in S
raises the smallest eigenvalue from about :math:`(\pi/(n+1))^2 \approx 0.006`
to above :math:`\sigma = 2`, so the condition number drops from about 700
to below 3 and CG on a random load needs less than half the iterations.

6 · Geometry lives in the space, not in the operator
----------------------------------------------------

On the weighted space, keep the forward stencil and compute its adjoint with
the weighted inner product.

.. math::

   L_W^\# = W^{-1} L^\top W \ne L^\top \quad\text{unless } w \text{ is constant}.

``_rapply_core`` already applies R and :math:`R^{-1}`. Construct the same class
on the weighted space to use those maps.

.. code:: python

    weights = ctx.asarray(np.linspace(1.0, 3.0, n))
    Xw = sc.DenseVectorSpace((n,), ctx, geometry=sc.WeightedInnerProduct(weights))
    Lw = Laplacian1D(Xw)
    W = np.diag(weights)

    np.testing.assert_allclose(matrix_of(Lw), L_np)
    np.testing.assert_allclose(matrix_of(Lw.H), np.linalg.inv(W) @ L_np.T @ W)
    np.testing.assert_allclose(Xw.inner(Lw.apply(u), z), Xw.inner(u, Lw.H.apply(z)))
    gap = abs(Xw.inner(Lw.apply(u), z) - Xw.inner(u, L_np.T @ z))
    assert gap > 1e-3
    assert Lw != L
    print("transpose misses the weighted identity by", gap)

Substituting the transpose in the weighted dot test gives a nonzero gap.
Since :math:`L_W^\# \ne L_W`, the Laplacian on ``Xw`` fails the self-adjointness
assumption required by CG.

Check your understanding
------------------------

* Delete the Riesz maps from ``_rapply_core``. Which assertion fails
  first, and on which space?
* Why does ``conjugate_gradient(S, b)`` converge faster than on L? Compare
  the extreme eigenvalues of both dense matrices.
* Show that :math:`\langle Kx,x\rangle = \|Lx\|^2` would fail on ``Xw`` if
  K were built as ``Laplacian1D(Xw) @ Laplacian1D(Xw)`` instead of ``Lw.H @ Lw``.
* With a constant load CG finishes in about n/2 steps rather than n.
  Which symmetry of the problem halves the Krylov space?

Continue with :doc:`3 · Functionals <03_functionals>` for scalar objectives,
metric gradients and gradient descent.