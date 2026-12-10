Batching and vectorization
==========================

A space describes one element. Its ``v``-methods handle a batch along the
leading axis. For :math:`A : X \to Y`, ``A.vapply(xs)`` maps input of shape
``(B,) + X.shape`` to output of shape ``(B,) + Y.shape``.

.. code-block:: python

   import numpy as np
   import spacecore as sc

   ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
   X = sc.DenseCoordinateSpace((2,), ctx)
   A = sc.DiagonalLinOp(ctx.asarray([2.0, 3.0]), X, ctx)
   print(A.vapply(ctx.asarray([[1.0, 1.0], [2.0, 4.0]])))

.. code-block:: text

   [[ 2.  3.]
    [ 4. 12.]]

Batched methods
---------------

==========================  ================================================
Method                      Batched form of
==========================  ================================================
``LinOp.vapply``            ``apply``
``LinOp.rvapply``           ``rapply`` (metric adjoint)
``Functional.vvalue``       ``value``; returns shape ``(B,)``
``Functional.vgrad``        ``grad``, where the functional implements it
==========================  ================================================

* Implement ``_vapply_core`` and ``_rvapply_core`` to vectorize an
  operator. By default the base class maps ``apply`` over the batch using
  the backend's ``vmap``. JAX and Torch provide native implementations. NumPy
  uses a Python loop and emits a ``RuntimeWarning`` once per class for
  batches larger than 32.
* For data with a different batch axis, put it first with ``moveaxis``.
  All leaves of a ``TreeSpace`` batch must have the same batch size.
* Use ``StackedSpace(base,
  count)`` when one mathematical element consists of ``count`` copies of ``base``.
* Call ``cg``, ``lsqr``, ``lanczos_smallest``, ``power_iteration`` and
  ``expm_multiply`` separately for each right-hand side. A batched right-hand
  side fails the solver's membership check.