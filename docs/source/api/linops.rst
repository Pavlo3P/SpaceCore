Linear operators API
====================

A linear operator has a domain and a codomain, :math:`A : X \to Y`.
Use ``apply`` for :math:`A x` and ``rapply`` for the metric adjoint
:math:`A^\sharp y`. For Euclidean spaces the metric adjoint is the
coordinate conjugate transpose. A different metric requires the adjoint
in that geometry.

``A.vapply(xs)`` maps a block in ``X.stacked(k)`` into ``Y.stacked(k)``.
``A.rvapply(ys)`` sends a block the other way using the metric adjoint.
With a native element the leading copy axis appears on each array leaf.

Matrix-backed operators
-----------------------

.. autosummary::
   :nosignatures:

   spacecore.linop.DenseLinOp
   spacecore.linop.SparseLinOp
   spacecore.linop.DiagonalLinOp

Matrix-free and canonical operators
-----------------------------------

.. autosummary::
   :nosignatures:

   spacecore.linop.LinOp
   spacecore.linop.MatrixFreeLinOp
   spacecore.linop.IdentityLinOp
   spacecore.linop.ZeroLinOp

Pass both the forward and the metric-adjoint callable to ``MatrixFreeLinOp``.
It uses each one exactly as supplied, so any Riesz correction belongs in
the callable.

Algebraic operators
-------------------

.. autosummary::
   :nosignatures:

   spacecore.linop.SumLinOp
   spacecore.linop.ComposedLinOp
   spacecore.linop.ScaledLinOp
   spacecore.linop.make_sum
   spacecore.linop.make_composed
   spacecore.linop.make_scaled

The helper constructors apply the same simplifications as the Python operator
overloads.

Tree and block operators
------------------------

.. autosummary::
   :nosignatures:

   spacecore.linop.TreeLinOp
   spacecore.linop.BlockDiagonalLinOp
   spacecore.linop.BlockMatrixLinOp

``BlockDiagonalLinOp(blocks)`` maps each tree leaf independently. Its block
domains and codomains determine the two ``TreeSpace`` endpoints.

``BlockMatrixLinOp(block_rows)`` sums each row of a rectangular matrix of
compatible blocks. The outer container describes the codomain tree. A row's
container describes the domain tree. On either side, a plain list or tuple
with one entry denotes a single space.

``BlockMatrixLinOp.stack((A1, A2))`` maps one input into a tree,
``x -> (A1 x, A2 x)``. The corresponding row operator,
``BlockMatrixLinOp.from_operators((A1, A2))``, maps a tree into one output,
``(x1, x2) -> A1 x1 + A2 x2``. Taking the adjoint exchanges these two
constructions and replaces each block by its adjoint.

Both classes act on finite direct products. Tensor and Kronecker products
require a different construction. Each ``rapply`` uses the metric adjoint of
its block. A non-Euclidean leaf metric can therefore change the result from
the coordinate conjugate transpose.

Autodoc
-------

.. autoclass:: spacecore.linop.LinOp
   :members:
   :inherited-members:

.. autoclass:: spacecore.linop.DenseLinOp
   :members:
   :inherited-members:

.. autoclass:: spacecore.linop.SparseLinOp
   :members:
   :inherited-members:

.. autoclass:: spacecore.linop.DiagonalLinOp
   :members:
   :inherited-members:

.. autoclass:: spacecore.linop.MatrixFreeLinOp
   :members:
   :inherited-members:

.. autoclass:: spacecore.linop.IdentityLinOp
   :members:
   :inherited-members:

.. autoclass:: spacecore.linop.ZeroLinOp
   :members:
   :inherited-members:

.. autoclass:: spacecore.linop.SumLinOp
   :members:
   :inherited-members:

.. autoclass:: spacecore.linop.ComposedLinOp
   :members:
   :inherited-members:

.. autoclass:: spacecore.linop.ScaledLinOp
   :members:
   :inherited-members:

.. autofunction:: spacecore.linop.make_sum
.. autofunction:: spacecore.linop.make_composed
.. autofunction:: spacecore.linop.make_scaled

.. autoclass:: spacecore.linop.TreeLinOp
   :members:
   :inherited-members:

.. autoclass:: spacecore.linop.BlockDiagonalLinOp
   :members:
   :inherited-members:

.. autoclass:: spacecore.linop.BlockMatrixLinOp
   :members:
   :inherited-members:

