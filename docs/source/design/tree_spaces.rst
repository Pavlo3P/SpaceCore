Tree-structured spaces
======================

Pass a tree of coordinate spaces to ``TreeSpace`` to form their finite
direct product. Each member is one ``Element``. Its ``value`` has the
structure of the product, with a payload at each leaf. A linear model
can keep its coefficients and bias in separate fields.

.. code-block:: python

   import numpy as np
   import spacecore as sc

   ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
   X = sc.DenseCoordinateSpace((2,), ctx)
   S = sc.DenseCoordinateSpace((1,), ctx)
   T = sc.TreeSpace({"weights": X, "bias": S})
   x = T.element({"weights": ctx.asarray([1., 2.]), "bias": ctx.asarray([3.])})
   y = 2 * x
   assert y.space == T
   np.testing.assert_array_equal(y.value["weights"], [2., 4.])
   np.testing.assert_array_equal(T.flatten(y), [6., 2., 4.])

``T.leaf_paths`` gives the order of the coordinates. Here optree sorts the
dictionary keys, so the bias comes first. ``T.flatten`` concatenates the
coordinate vectors and ``T.unflatten`` returns an element of ``T``.
For a batch, put one leading axis on every array and bind the whole
dictionary to ``T.stacked(k)``. See :doc:`batching`.

Leaf spaces and representations
-------------------------------

Each space owns a ``SpaceTree`` describing its structure. An atomic space
has one leaf. You can also pass a ``SpaceTree`` to the constructor. If you
already have a template and an ordered sequence of spaces, use
``TreeSpace.from_template(template, spaces)``.

A product takes the capabilities common to its leaves.
When each leaf has an inner product, the product inner product is their sum.
The leaves share one context. Unless specified, the product takes the least
strict check level of its leaves.

The declared structure determines where a leaf ends. For example, a
Hermitian matrix stored as a pair of factors occupies one leaf. Its space
can scale the weights without forming a matrix.

.. code-block:: python

   H = sc.HermitianSpace(2, ctx=ctx)
   P = sc.TreeSpace((X, H))
   U, d = ctx.asarray([[1.], [2.]]), ctx.asarray([-3.])
   p = P.element((ctx.asarray([1., 0.]), (U, d)))
   vector, factors = (2 * p).value
   assert isinstance(factors, sc.Factors)
   np.testing.assert_array_equal(factors.d, [-6.])

To flatten this product, first supply explicit matrix entries for that leaf.

.. code-block:: python

   matrix = H.densify(H.element(factors))
   q = P.element((vector, matrix.value))
   assert P.flatten(q).shape == (6,)

Named fields
------------

A named tuple preserves field names through ``zeros``, addition, scaling
and operator calls. Access the fields on the element's ``value``.
With checks enabled, a plain tuple in place of the declared named tuple
raises a structure error.

.. code-block:: python

   from typing import NamedTuple

   class UV(NamedTuple):
       u: object
       v: object

   V = sc.DenseCoordinateSpace((3,), ctx)
   Q = sc.TreeSpace(UV(X, V))
   z = Q.zeros()
   assert isinstance(z.value, UV)
   assert z.value.u.shape == (2,) and z.value.v.shape == (3,)

Block operators
---------------

``BlockDiagonalLinOp`` takes a tree of operators. Their domains form its
input space and their codomains form its output space. Build the input with
the operator's domain to preserve its structure.

.. code-block:: python

   A = sc.DenseLinOp(ctx.asarray(np.ones((3, 2))), X, V, ctx)
   C = sc.IdentityLinOp(X)
   diagonal = sc.BlockDiagonalLinOp((A, C))
   x0, x1 = ctx.asarray([1., 2.]), ctx.asarray([3.])
   result = diagonal.apply(diagonal.domain.element((x0, x0)))
   np.testing.assert_array_equal(result.value[0], [3., 3., 3.])
   np.testing.assert_array_equal(result.value[1], x0)

``BlockMatrixLinOp`` takes a rectangular sequence of rows. Blocks in a
row share a codomain and blocks in a column share a domain. A single
column consumes one element of its domain. A single row produces one
element of its codomain. The adjoint transposes the layout and uses
the metric adjoint of each block.

.. code-block:: python

   B = sc.DenseLinOp(ctx.asarray(np.ones((3, 1))), S, V, ctx)
   D = sc.DenseLinOp(ctx.asarray(np.zeros((2, 1))), S, X, ctx)
   M = sc.BlockMatrixLinOp(((A, B), (C, D)))
   y0, y1 = M.apply(M.domain.element((x0, x1))).value
   np.testing.assert_array_equal(y0, [6., 6., 6.])  # A x0 + B x1
   np.testing.assert_array_equal(y1, x0)            # C x0 + D x1
