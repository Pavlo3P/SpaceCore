1 · Backend and context
=======================

Build a NumPy operator and use it in a power iteration. Converting the
operator lets you run the same iteration on JAX.

You need basic Python and NumPy arrays. Follow :doc:`index` for setup and
run the blocks in order in a fresh session.

A ``Context`` combines a ``BackendOps`` provider with a default ``dtype``.
The provider supplies operations such as ``matmul``, ``exp`` and ``eigh`` from
NumPy, JAX, Torch or CuPy. Each space, operator and functional belongs to
one context and sets its own ``check_level`` for public methods.

1 · A context is a backend plus a dtype
---------------------------------------

``NumpyOps`` comes with SpaceCore. Install the corresponding optional library
to use ``JaxOps``, ``TorchOps`` or ``CuPyOps``. Call ``ctx.asarray`` on Python or
NumPy data to create an array with the context's backend and dtype.

.. code:: python

    import importlib.util
    import numpy as np
    import spacecore as sc

    ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    ops = ctx.ops

    x = ctx.asarray([1, 2, 3])
    assert isinstance(x, np.ndarray) and x.dtype == np.float64
    print("backend:", ops.family, " dtype:", ctx.dtype)

The list of integers becomes a ``float64`` NumPy array. The context describes
how to make arrays. The arrays and validation policy belong to other objects.

2 · Build elements of a space
-----------------------------

Choose ``DenseVectorSpace`` for a one-dimensional vector or ``DenseCoordinateSpace``
for an array of fixed shape. Each fixes the shape, scalar field and inner
product. For the real Euclidean spaces here, the inner product and norm are

.. math::

   \langle x,y\rangle=\sum_i x_i y_i,\qquad \|x\|=\sqrt{\langle x,x\rangle}.

The space supplies both operations, so the same call works with geometry
other than the one used by ``numpy``.

.. code:: python

    X = sc.DenseVectorSpace((3,), ctx)
    Mats = sc.DenseCoordinateSpace((2, 3), ctx)

    z = X.zeros()
    y = ctx.asarray([4.0, -1.0, 0.5])
    W = Mats.zeros()
    for element, space in [(z, X), (x, X), (y, X), (W, Mats)]:
        space.check_member(element)
    assert z.shape == (3,) and W.shape == (2, 3)

    w = X.axpy(2.0, x, y)                      # 2 x + y
    np.testing.assert_allclose(w, 2 * np.array([1, 2, 3]) + np.array([4, -1, 0.5]))
    np.testing.assert_allclose(X.inner(x, y), np.dot(x, y))
    np.testing.assert_allclose(X.norm(x), np.linalg.norm(x))

``zeros`` constructs a member. For data created with ``asarray``, ``check_member``
checks whether the result belongs to the space. In the Euclidean example,
``axpy``, ``inner`` and ``norm`` give the NumPy reference values.

3 · ``check_level`` decides what is caught
------------------------------------------

Pass ``check_level=`` when constructing an object or use the ambient level
returned by ``sc.get_check_level()``. It defaults to ``"standard"``.
Change the default with ``sc.set_check_level`` or temporarily with
``with sc.use_check_level(...)``.

============ ==============================================
level        meaning
============ ==============================================
``none``     skip optional checks; invariants still apply
``cheap``    local structural checks (shape, dtype, backend)
``standard`` the default
``strict``   adds expensive probes (e.g. adjoint dot-tests)
============ ==============================================

Three wrong inputs for the real space :math:`\mathbb R^3`: a wrong shape, a
complex array, and a plain Python list.

.. code:: python

    X_checked = sc.DenseVectorSpace((3,), ctx, check_level="standard")
    X_silent = sc.DenseVectorSpace((3,), ctx, check_level="none")
    wrong = {
        "shape (4,)": np.zeros(4),
        "complex": np.array([1 + 1j, 0, 0]),
        "list": [0.0, 0.0, 0.0],
    }
    for name, bad in wrong.items():
        try:
            X_checked.check_member(bad)
        except sc.SpaceValidationError as exc:
            print(f"standard rejects {name}: {exc}")
        else:
            raise AssertionError(f"standard accepted {name}")
        X_silent.check_member(bad)             # no exception at "none"

    try:
        X_checked.scale(1j, x)
    except sc.SpaceValidationError:
        pass
    else:
        raise AssertionError("a real space accepted a complex multiplier")
    assert X_checked.ctx == X_silent.ctx

The two objects share a context. At ``standard``, each invalid input raises
``SpaceValidationError``. Scaling by ``1j`` also leaves the real vector space.
At ``none``, optional checks accept the same inputs. Constructor invariants
and backend errors still apply at ``none``.

4 · Write an operator: cores, not public methods
------------------------------------------------

Write ``_apply_core`` and ``_rapply_core`` for the ``LinOp`` subclass.
The public ``apply`` and ``rapply`` check the input before calling the core
and the output on return. Here the Euclidean adjoint of the real symmetric
matrix M is M itself.

.. math::

   \langle Mx,y\rangle=\langle x,M^\top y\rangle=\langle x,My\rangle.

Store M and list its constructor fields in ``_fields``. Section 6 uses that
declaration when ``convert`` rebuilds the operator on another backend.

.. code:: python

    class SymmetricMatVec(sc.LinOp):
        """x -> M x for a real symmetric matrix M."""

        _fields = ("M", "space:domain", "ctx")
        _dynamic = ("M",)

        def __init__(self, M, space, ctx=None, check_level=None):
            super().__init__(space, space, ctx, check_level=check_level)
            self.M = self.ctx.asarray(M)

        def _apply_core(self, x):
            return self.ops.matmul(self.M, x)

        def _rapply_core(self, y):
            return self.ops.matmul(self.M, y)     # symmetric: adjoint is M

    n = 6
    rng = np.random.default_rng(0)
    G = rng.standard_normal((n, n))
    M = (G + G.T) / 2
    V = sc.DenseVectorSpace((n,), ctx)
    A = SymmetricMatVec(M, V)

    u = ctx.asarray(rng.standard_normal(n))
    v = ctx.asarray(rng.standard_normal(n))
    np.testing.assert_allclose(V.inner(A.apply(u), v), V.inner(u, A.H.apply(v)))
    np.testing.assert_allclose(A.apply(u), sc.DenseLinOp(M, V, V, ctx).apply(u))
    try:
        A.apply(np.zeros(n + 1))
    except sc.SpaceValidationError:
        pass
    else:
        raise AssertionError("apply accepted a vector of the wrong length")

The forward result agrees with ``DenseLinOp`` and the dot test verifies the
adjoint. The public ``apply`` rejects the vector of the wrong length before
``_apply_core`` runs.

5 · Power iteration, written once against the space
---------------------------------------------------

Power iteration for a self-adjoint T repeats

.. math::

   x_{k+1}=\frac{Tx_k}{\|Tx_k\|},\qquad
   \lambda_k=\langle x_k,Tx_k\rangle,\qquad
   r_k=Tx_k-\lambda_k x_k.

With a component in a unique dominant eigendirection, the iteration finds
the eigenvalue of largest magnitude. For self-adjoint T and a unit
:math:`x_k`, an eigenvalue lies within :math:`\|r_k\|` of :math:`\lambda_k`.
Use that residual norm to stop.

.. code:: python

    eigs = np.linalg.eigvalsh(M)
    print("eigenvalues of M:", eigs)
    assert abs(eigs[0]) > abs(eigs[-1])

Here the most negative eigenvalue has the largest magnitude, so iterating
with A would find :math:`\lambda_{\min}`. Shift by
:math:`c\ge\max_i|\lambda_i|`: every eigenvalue of :math:`A+cI` is
nonnegative, the largest one is :math:`\lambda_{\max}+c`, and the shift is
undone afterwards.

.. code:: python

    def largest_eigenvalue(T, x0, tol, max_iter=2000):
        """Power iteration using only T.apply and T.domain's operations."""
        X = T.domain
        x = X.scale(1.0 / X.norm(x0), x0)
        for k in range(max_iter):
            Tx = T.apply(x)
            lam = X.inner(x, Tx)
            residual = X.norm(X.axpy(-lam, x, Tx))
            if residual <= tol * abs(lam):
                return float(lam), k
            x = X.scale(1.0 / X.norm(Tx), Tx)
        raise RuntimeError("power iteration did not converge")

    c = float(np.max(np.abs(eigs)))
    B = A + c * sc.IdentityLinOp(V)           # SumLinOp, built by the algebra
    np.testing.assert_allclose(V.inner(B.apply(u), v), V.inner(u, B.H.apply(v)))

    x0 = ctx.asarray(rng.standard_normal(n))
    lam_B, iters = largest_eigenvalue(B, x0, tol=1e-8)
    lam_np = lam_B - c
    np.testing.assert_allclose(lam_np, eigs[-1], rtol=1e-10)
    print(f"numpy: lambda_max = {lam_np:.12f} after {iters} iterations")

``largest_eigenvalue`` calls ``T.apply`` and the domain's ``scale``, ``inner``,
``norm`` and ``axpy``. Only the reference calculation uses ``numpy``. The shifted
operator ``B`` satisfies the adjoint identity, and the result agrees with
``np.linalg.eigvalsh`` to ten digits.

6 · Move the operator with ``.convert(...)``
--------------------------------------------

Pass a ``Context``, backend name or ``BackendFamily`` to ``convert``. It rebuilds
the fields and moves arrays such as ``M`` with the destination's ``asarray``.
The JAX run uses ``float32`` with 64-bit mode disabled. If JAX is unavailable,
the example uses a NumPy ``float32`` context and the same single-precision
tolerances.

.. code:: python

    HAVE_JAX = importlib.util.find_spec("jax") is not None
    if HAVE_JAX:
        import jax.numpy as jnp
        ctx32 = sc.Context(sc.JaxOps(), dtype=jnp.float32)
    else:
        ctx32 = sc.Context(sc.NumpyOps(), dtype=np.float32)

    B32 = B.convert(ctx32)
    V32 = B32.domain
    assert V.convert(ctx) is V                 # same context: no rebuild
    assert V32.ops.family == ctx32.ops.family and V32.dtype == ctx32.dtype

    u32 = ctx32.asarray(np.asarray(u))
    np.testing.assert_allclose(np.asarray(B32.apply(u32)), B.apply(u), rtol=1e-5, atol=1e-5)

    lam_B32, iters32 = largest_eigenvalue(B32, ctx32.asarray(np.asarray(x0)), tol=1e-5)
    np.testing.assert_allclose(lam_B32 - c, eigs[-1], rtol=1e-4)
    print(f"{ctx32.ops.family}: lambda_max = {lam_B32 - c:.6f} after {iters32} iterations")

    try:
        B32.apply(u)                           # float64 NumPy input
    except sc.SpaceValidationError as exc:
        print("converted operator rejects the old array:", exc)
    else:
        raise AssertionError("float32 operator accepted a float64 array")

``SymmetricMatVec`` inside the sum was rebuilt from its ``_fields`` with no
conversion code of its own. The converted operator agrees with the original
to single precision, and the unchanged ``largest_eigenvalue`` reproduces
:math:`\lambda_{\max}` to four digits. A float64 NumPy array is not a member
of the float32 space, so the converted operator rejects it at ``standard``.

7 · Set defaults once for the whole program
--------------------------------------------

To use the same ``ctx`` and ``check_level`` throughout a script, set defaults
before constructing the spaces, operators and functionals that should inherit
them.

* ``sc.set_context("jax", dtype="float32")`` specifies the default backend and dtype.
* ``sc.set_check_level("cheap")`` sets the default validation level.
* ``sc.set_traced_check_level("cheap")`` caps checks during ``jax.jit`` and
  ``torch.compile``. The default ``"none"`` skips optional checks during tracing.

``with sc.use_context(...)`` and ``with sc.use_check_level(...)`` change the
defaults only inside a block, for the current thread or task. An explicit
argument always wins over a default.

.. code:: python

    sc.set_context("numpy", dtype="float32")
    sc.set_check_level("cheap")

    W = sc.DenseCoordinateSpace((3,))                 # no ctx, no check_level
    assert W.dtype == np.float32 and W.check_level == "cheap"

    with sc.use_check_level("strict"):
        assert sc.DenseCoordinateSpace((3,)).check_level == "strict"
    assert sc.DenseCoordinateSpace((3,), check_level="none").check_level == "none"

    sc.set_context("numpy", dtype="float64")          # back to the built-in defaults
    sc.set_check_level(None)
    assert sc.get_check_level() == "standard"

An object reads the defaults at construction, so ``W`` retains ``float32`` and
``"cheap"`` after the defaults change.

Check your understanding
------------------------

* Remove the shift (call ``largest_eigenvalue(A, x0, tol=1e-8)``). Which
  eigenvalue does it return, and why?
* Rebuild ``A`` with ``check_level="none"`` and pass ``np.zeros(n + 1)`` to
  ``A.apply``. Which error appears now, and which layer raises it?
* Tighten the float32 tolerance to ``1e-8``. Predict whether the loop still
  stops, given float32 machine epsilon of about ``1.2e-7``.
* Count iterations against the ratio
  :math:`(\lambda_{n-1}+c)/(\lambda_n+c)` of the two largest eigenvalues of
  ``B``; a smaller ratio means fewer iterations.

Continue with :doc:`2 · Linear algebra <02_linear_algebra>` to build a linear
system from spaces and operators and solve it with conjugate gradients.