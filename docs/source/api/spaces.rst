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

Structured spaces
-----------------

.. autosummary::
   :nosignatures:

   spacecore.space.HermitianSpace
   spacecore.space.TreeSpace
   spacecore.space.TreeElement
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

.. autoclass:: spacecore.space.TreeElement
   :members:
   :exclude-members: space, leaves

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
