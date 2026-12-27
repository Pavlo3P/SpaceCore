"""Base space abstractions and inner-product geometry."""

from ._element import DenseElement, Element
from ._tree import SpaceTree
from ._space import Space
from ._vector import VectorSpace
from ._coordinate import CoordinateSpace
from ._inner_product import (
    EuclideanInnerProduct,
    InnerProduct,
    InnerProductSpace,
    WeightedInnerProduct,
    OperatorInnerProduct,
)
from ._field import RealField
from ._star import StarSpace
from ._jordan import JordanAlgebraSpace, EuclideanJordanAlgebraSpace

__all__ = [
    "RealField",
    "DenseElement",
    "Element",
    "Space",
    "SpaceTree",
    "VectorSpace",
    "CoordinateSpace",
    "InnerProduct",
    "EuclideanInnerProduct",
    "WeightedInnerProduct",
    "OperatorInnerProduct",
    "InnerProductSpace",
    "StarSpace",
    "JordanAlgebraSpace",
    "EuclideanJordanAlgebraSpace",
]
