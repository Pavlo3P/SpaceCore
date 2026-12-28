Batching and vectorization
==========================

For a linear operator from ``X`` to ``Y``, ``A.vapply(xs)`` takes an element of
``X.stacked(k)`` and returns an element of ``Y.stacked(k)``. Each of the
``k`` outputs is the image of the corresponding input. With dense vectors
the arrays have shapes ``(k,) + X.shape`` and ``(k,) + Y.shape``.

.. code-block:: python

   import numpy as np
   import spacecore as sc

   ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
   X = sc.DenseCoordinateSpace((2,), ctx)
   A = sc.DiagonalLinOp(ctx.asarray([2.0, 3.0]), X, ctx)
   batch = X.stacked(2)
   xs = batch.element(ctx.asarray([[1.0, 1.0], [2.0, 4.0]]))
   ys = A.vapply(xs)
   assert ys.space == batch
   print(ys.value)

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
  operator. By default the base class maps ``_apply_core`` over the batch using
  the backend's ``vmap``. JAX and Torch provide native implementations. NumPy
  uses a Python loop and emits a ``RuntimeWarning`` once per class for
  batches larger than 32.
* For data with a different batch axis, put it first with ``moveaxis``.
  A tree keeps its keys and nested containers. A registered native element
  keeps its type. Every array leaf has the same leading length and retains
  its own trailing shape.
* ``X.stacked(k)`` works for any vector space. If ``X`` has an inner product,
  the stack sums the inner products of the corresponding copies and applies
  the Riesz map to each copy. ``StackedSpace(base, count)`` is the concrete
  stack for a single coordinate base. A second stack adds an outer copy axis. For
  a base of shape ``(3,)``, ``base.stacked(2).stacked(4)`` has shape
  ``(4, 2, 3)``. Use ``base.stacked(8)`` for one axis of eight copies.
* Call ``cg``, ``lsqr``, ``lanczos_smallest``, ``power_iteration`` and
  ``expm_multiply`` separately for each right-hand side. A batched right-hand
  side belongs to a different space from a single right-hand side.
* ``lobpcg(A, X0)`` uses one block of starting vectors in
  ``A.domain.stacked(k)``. Build it with ``X0 = A.domain.stacked(k).element(rows)``.
  The returned ``result.x`` belongs to the same stack.
  For dense vectors, stack the starts as rows. For a native element,
  stack the matching array leaves and keep the element's outer type.
