Spaces API
==========

A space defines its members and their validation rules. Coordinate spaces
supply flattening and reconstruction. Inner-product spaces own their geometry.

Coordinate and vector spaces
----------------------------

.. autosummary::
   :nosignatures:

   spacecore.space.Space
   spacecore.space.VectorSpace
   spacecore.space.CoordinateSpace
   spacecore.space.DenseCoordinateSpace
   spacecore.space.DenseVectorSpace

``X.stacked(k)`` is the space of blocks of ``k`` members of a vector space
``X``. A dense block adds one leading axis. A registered native element keeps
its type and adds that axis to every array leaf. A tree stacks each component
in place. The inner product on a stack sums the component inner products.

Elements
--------

.. autosummary::
   :nosignatures:

   spacecore.space.Element
   spacecore.space.SpaceTree

Every member of a space is an :class:`~spacecore.space.Element`: the space and
the data that space works on. ``X.element(data)`` checks membership and returns
one. Public methods of spaces, operators, functionals and solvers take elements
and return elements, and a method tests only that each input belongs to the
right space. Scalars, coordinates from ``flatten`` and covectors from ``riesz``
are plain backend values. The cores a subclass implements receive the data
itself, never the element.

A member of a ``HermitianSpace`` may be stored as its
:class:`~spacecore.space.Factors`. Sums, scalings, inner products, norms, traces
and the membership test work on the factors. Only ``densify`` forms the matrix,
and a sum with a dense member, whose result is dense. An operator applied to a
factored element receives the factors.

.. autoclass:: spacecore.space.Element
   :members:

.. autoclass:: spacecore.space.SpaceTree
   :members:

Structured spaces
-----------------

.. autosummary::
   :nosignatures:

   spacecore.space.HermitianSpace
   spacecore.space.Factors
   spacecore.space.TreeSpace
   spacecore.space.TreeSpectralDecomposition
   spacecore.space.StackedSpace

``TreeSpace`` represents every structured finite direct product with a Python
tree. Its branches describe the storage of product components. Tensor products
have a different mathematical structure.

Inner products and geometries
-----------------------------

.. autosummary::
   :nosignatures:

   spacecore.space.InnerProduct
   spacecore.space.EuclideanInnerProduct
   spacecore.space.WeightedInnerProduct
   spacecore.space.OperatorInnerProduct
   spacecore.space.InnerProductSpace

Star and Jordan-capable spaces
------------------------------

.. autosummary::
   :nosignatures:

   spacecore.space.StarSpace
   spacecore.space.JordanAlgebraSpace
   spacecore.space.EuclideanJordanAlgebraSpace
   spacecore.space.ElementwiseJordanSpace
   spacecore.space.EuclideanElementwiseJordanSpace

Validation
----------

.. autosummary::
   :nosignatures:

   spacecore.space.SpaceCheck
   spacecore.space.SpaceValidationError
   spacecore.space.BackendCheck
   spacecore.space.ShapeCheck
   spacecore.space.FieldCheck
   spacecore.space.DTypeCheck
   spacecore.space.SquareMatrixCheck
   spacecore.space.HermitianCheck

Autodoc
-------

.. autoclass:: spacecore.space.Space
   :members:
   :inherited-members:

.. autoclass:: spacecore.space.VectorSpace
   :members:
   :inherited-members:

.. autoclass:: spacecore.space.CoordinateSpace
   :members:
   :inherited-members:

.. autoclass:: spacecore.space.InnerProduct
   :members:

.. autoclass:: spacecore.space.EuclideanInnerProduct
   :members:

.. autoclass:: spacecore.space.WeightedInnerProduct
   :members:

.. autoclass:: spacecore.space.OperatorInnerProduct
   :members:

.. autoclass:: spacecore.space.InnerProductSpace
   :members:
   :inherited-members:

.. autoclass:: spacecore.space.StarSpace
   :members:
   :inherited-members:

.. autoclass:: spacecore.space.JordanAlgebraSpace
   :members:
   :inherited-members:

.. autoclass:: spacecore.space.EuclideanJordanAlgebraSpace
   :members:
   :inherited-members:

.. autoclass:: spacecore.space.DenseCoordinateSpace
   :members:
   :inherited-members:

.. autoclass:: spacecore.space.DenseVectorSpace
   :members:
   :inherited-members:

.. autoclass:: spacecore.space.ElementwiseJordanSpace
   :members:
   :inherited-members:

.. autoclass:: spacecore.space.EuclideanElementwiseJordanSpace
   :members:
   :inherited-members:

.. autoclass:: spacecore.space.HermitianSpace
   :members:
   :inherited-members:

.. autoclass:: spacecore.space.TreeSpace
   :members:
   :inherited-members:
   :exclude-members: treedef, leaf_paths, shape

.. autoclass:: spacecore.space.Factors

.. autoclass:: spacecore.space.TreeSpectralDecomposition
   :members:

.. autoclass:: spacecore.space.StackedSpace
   :members:
   :inherited-members:

.. autoclass:: spacecore.space.SpaceValidationError

.. autoclass:: spacecore.space.SpaceCheck
   :members:

.. autoclass:: spacecore.space.BackendCheck
   :members:

.. autoclass:: spacecore.space.ShapeCheck
   :members:

.. autoclass:: spacecore.space.FieldCheck
   :members:

.. autoclass:: spacecore.space.DTypeCheck
   :members:

.. autoclass:: spacecore.space.SquareMatrixCheck
   :members:

.. autoclass:: spacecore.space.HermitianCheck
   :members:
