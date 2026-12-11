Linear algebra API
==================

The solvers take SpaceCore operators and use their domain and codomain for
square, Hermitian and positive-definite conditions. The spaces' inner products
also determine how to measure residuals.

Linear solves
-------------

.. autosummary::
   :nosignatures:

   spacecore.linalg.cg
   spacecore.linalg.LinalgResult

Every solver returns a ``LinalgResult`` with ``x``, ``converged``,
``num_iters`` and ``residual_norm``. Solvers that compute an eigenvalue or a
normal residual also set ``eigenvalue`` or ``normal_residual_norm``, respectively.

Least squares
-------------

.. autosummary::
   :nosignatures:

   spacecore.linalg.lsqr

Eigenvalue and spectral methods
-------------------------------

.. autosummary::
   :nosignatures:

   spacecore.linalg.lanczos_smallest
   spacecore.linalg.lobpcg
   spacecore.linalg.power_iteration

Pass ``lobpcg(A, X0)`` a starting block in ``A.domain.stacked(k)``. Each
dense starting vector occupies one row. For a tree or a native element,
each leaf carries the leading copy axis. The solver applies
``A.vapply`` to blocks and returns the Ritz vectors in ``result.x``.

Matrix functions
----------------

.. autosummary::
   :nosignatures:

   spacecore.linalg.expm_multiply

Native elements and JAX
-----------------------

``lanczos_smallest`` and ``expm_multiply`` work with native elements through
the operator action and the space's ``zeros``, ``add``, ``scale`` and ``inner``.
A custom space can omit coordinate shape, ``flatten`` and ``unflatten``.
Eager execution stores custom elements directly. Under JAX, register them as
pytrees and keep their structure, leaf shapes and dtypes fixed throughout the
recurrence, including for ``space.zeros()``. The static ``max_iter`` sets the
basis capacity. Built-in dense spaces use vectorized basis operations.
Linear combinations use space algebra for both single- and multiple-leaf
representations.

Lanczos needs a nonzero initial element. A zero start raises ``ValueError`` in
eager execution. During JAX tracing it returns a NaN eigenvalue, a zero
eigenvector, ``num_iters=0`` and ``converged=False``. A zero start has no
coordinate-vector fallback. For ``expm_multiply``, zero input gives zero
output, ``num_iters=0`` and a zero ``residual_norm``.

Autodoc
-------

.. autofunction:: spacecore.linalg.cg
.. autoclass:: spacecore.linalg.LinalgResult
   :members:

.. autofunction:: spacecore.linalg.lsqr

.. autofunction:: spacecore.linalg.lanczos_smallest

.. autofunction:: spacecore.linalg.lobpcg

.. autofunction:: spacecore.linalg.power_iteration

.. autofunction:: spacecore.linalg.expm_multiply
