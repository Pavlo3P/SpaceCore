Capability dispatch
===================

A space's class determines which operations it supports. To check for an
involution, for example, use ``isinstance(X, sc.StarSpace)``.

===============================  ===============================================
Capability                       Adds
===============================  ===============================================
``Space``                        context, ``check_member``
``VectorSpace``                  ``add``, ``scale``, ``zeros``, ...
``CoordinateSpace``              ``shape``, ``flatten``, ``unflatten``
``InnerProductSpace``            ``inner``, ``norm``, ``riesz``,
                                 ``riesz_inverse``
``StarSpace``                    ``star`` (involution)
``JordanAlgebraSpace``           ``jordan``, ``spectrum``,
                                 ``spectral_decompose``, ``spectral_apply``
``EuclideanJordanAlgebraSpace``  marker: Jordan structure compatible with the
                                 Euclidean inner product
===============================  ===============================================

* ``DenseCoordinateSpace`` provides an inner product and lacks a star
  operation. ``DenseVectorSpace`` adds star. Jordan operations first appear
  in ``ElementwiseJordanSpace``.
* With a real dtype and Euclidean geometry, ``ElementwiseJordanSpace(shape, ctx)``
  returns an ``EuclideanElementwiseJordanSpace``. Constructing that class
  directly with another geometry raises ``TypeError``.
* A ``TreeSpace`` supports the capabilities common to all its leaves.
  A ``StackedSpace`` takes the capabilities of its base. Both select their
  capabilities again after ``convert``.
* Accessing a method for an absent capability raises ``AttributeError``.

.. code-block:: python

   import numpy as np
   import spacecore as sc

   ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
   V = sc.DenseVectorSpace((2,), ctx)
   D = sc.DenseCoordinateSpace((2,), ctx)

   assert isinstance(sc.TreeSpace.from_leaf_spaces((V, V)), sc.StarSpace)
   assert not isinstance(sc.TreeSpace.from_leaf_spaces((V, D)), sc.StarSpace)
   assert isinstance(sc.ElementwiseJordanSpace((2,), ctx),
                     sc.EuclideanElementwiseJordanSpace)

   try:
       sc.EuclideanElementwiseJordanSpace(
           (2,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray([1.0, 2.0]))
       )
   except TypeError as exc:
       print(exc)  # EuclideanElementwiseJordanSpace requires EuclideanInnerProduct.

   try:
       D.star(ctx.asarray([1.0, 2.0]))
   except AttributeError as exc:
       print(exc)  # 'DenseCoordinateSpace' object has no attribute 'star'
