Tree-structured spaces
======================

``TreeSpace(treedef, leaf_spaces, ctx=None, check_level=None)`` constructs the
finite direct product :math:`X = \prod_{\ell} X_\ell` of coordinate spaces.
An element is a Python tree with one array per leaf. Flattening concatenates
the leaf coordinates. A tensor or Kronecker product would multiply dimensions.

* ``treedef`` is an ``optree.PyTreeSpec`` or an example element (see below).
  Leaves follow optree order, so dictionary keys are sorted. ``optree`` is a
  required dependency.
* ``leaf_spaces`` must be coordinate spaces (``TypeError``), one per leaf
  (``ValueError``).
* ``TreeSpace.from_leaf_spaces((X, S), ctx)`` builds the flat tuple case.
* ``ctx`` defaults to the context resolved from the leaves; every leaf is
  converted to it, so the tree has one ``dtype`` and ``field``. ``convert``
  rebuilds every leaf and keeps the structure.
* ``check_level`` defaults to the least strict leaf level. ``"cheap"`` checks the
  tree structure and each leaf's backend, shape, field and dtype; higher levels
  add the leaves' own checks. Errors name the leaf path.
* Vector operations, ``flatten``/``unflatten`` and batching act leaf by leaf. An
  inner-product, star, Jordan or Euclidean-Jordan capability is offered only when
  every leaf has it; the inner product is the sum of the leaf inner products.
* ``T.element(value)`` wraps a tree as a ``TreeElement`` bound to ``T``;
  ``.value`` returns the plain tree. Plain trees are the normal representation.

.. code-block:: python

   import numpy as np
   import spacecore as sc

   ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
   X = sc.DenseCoordinateSpace((2,), ctx)
   S = sc.DenseCoordinateSpace((1,), ctx)

   T = sc.TreeSpace({"model": (0, {"bias": 0})}, (X, S), ctx=ctx)
   x = {"model": (ctx.asarray([1.0, 2.0]), {"bias": ctx.asarray([3.0])})}
   print(T.scale(2.0, x))
   print(T.leaf_paths)

   pair = sc.TreeSpace.from_leaf_spaces((X, S), ctx)
   pair.check_member((ctx.asarray([1.0, 2.0]), ctx.asarray([3.0])))

The template is an example element
----------------------------------

Use a tuple, dictionary, ``NamedTuple`` or a nested combination to specify the
container type. ``TreeSpace.from_template(UV(0, 0), (U, V))`` and
``TreeSpace(UV(0, 0), (U, V))`` keep the template's structure and discard
its placeholder values. Each actual leaf contains an array.

The leaf spaces supply the shape, dtype and geometry of each array.

* ``zeros``, ``add``, ``scale``, gradients and operator outputs preserve the
  ``UV`` type. Refer to its fields as ``z.u`` and ``z.v``, or use the positions
  ``z[0]`` and ``z[1]``.
* In optree order, the k-th template leaf belongs to ``leaf_spaces[k]``.
  ``T.leaf_paths`` lists the paths in that order.
* At ``"cheap"`` and above, the space checks the container before checking
  any array. A plain tuple with the right arrays still fails a ``UV`` check.

Plain trees support the usual operations. To attach the space to a value,
``T.element(value)`` returns a ``TreeElement`` bound to ``T``. This wrapper has
no arithmetic of its own. Retrieve the plain tree with ``.value``.

.. code-block:: python

   from typing import NamedTuple

   class UV(NamedTuple):
       u: object
       v: object

   U = sc.DenseCoordinateSpace((2,), ctx)
   V = sc.DenseCoordinateSpace((3,), ctx)
   P = sc.TreeSpace.from_template(UV(0, 0), (U, V), ctx=ctx)

   z = P.zeros()
   assert isinstance(z, UV) and z.u.shape == (2,) and z.v.shape == (3,)
   print(P.leaf_paths)                            # ((0,), (1,)): u, then v

   for wrong in [(z.u, z.v),                      # right arrays, wrong container
                 UV(z.v, z.u)]:                   # right container, swapped leaves
       try:
           P.check_member(wrong)
       except sc.SpaceValidationError as err:
           print(err)

Block operators
---------------

Block operators infer their domain and codomain from the blocks. Each
block must use the same context and check level.

* ``BlockDiagonalLinOp(blocks)``: ``blocks`` is a tree of ``LinOp``; the domain
  tree comes from the block domains, the codomain tree from the block codomains.
* ``BlockMatrixLinOp(block_rows)``: a nonempty rectangular sequence of rows,
  ``y_i = sum_j A_ij x_j`` for ``A_ij : X_j -> Y_i``. Blocks in a row share a
  codomain and blocks in a column share a domain (``ValueError`` otherwise). A
  side given as a one-element list or tuple is a single space, not a one-leaf
  tree: ``[[A1], [A2]]`` maps ``x -> (A1 x, A2 x)``.
* The adjoint transposes the layout and replaces each block by its ``.H``, so
  ``rapply`` uses each leaf's metric adjoint.

.. code-block:: python

   Y = sc.DenseCoordinateSpace((3,), ctx)
   A = sc.DenseLinOp(ctx.asarray(np.ones((3, 2))), X, Y, ctx)
   B = sc.DenseLinOp(ctx.asarray(np.ones((3, 1))), S, Y, ctx)
   C = sc.DenseLinOp(ctx.asarray(np.eye(2)), X, X, ctx)
   D = sc.DenseLinOp(ctx.asarray(np.zeros((2, 1))), S, X, ctx)
   x0, x1 = ctx.asarray([1.0, 2.0]), ctx.asarray([3.0])

   print(sc.BlockDiagonalLinOp((A, C)).apply((x0, x0)))   # (A x0, C x0)
   y0, y1 = sc.BlockMatrixLinOp(((A, B), (C, D))).apply((x0, x1))
   print(y0, y1)                                            # A x0 + B x1, C x0 + D x1
