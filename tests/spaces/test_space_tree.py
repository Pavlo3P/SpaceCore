"""Every space owns a SpaceTree, builds checked elements, and wraps and unwraps payloads."""
import pickle

import numpy as np
import pytest

import spacecore as sc
from spacecore.space import SpaceTree


@pytest.fixture
def spaces():
    ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    X = sc.DenseCoordinateSpace((3,), ctx)
    H = sc.HermitianSpace(2, ctx)
    return X, H, sc.TreeSpace.from_template({"m": 0, "v": 0}, (H, X), ctx=ctx)


@pytest.mark.covers("SpaceTree", "SpaceTree.is_leaf", "SpaceTree.arity", "SpaceTree.flatten",
                   "SpaceTree.unflatten", "SpaceTree.map")
def test_atomic_space_is_one_leaf_and_product_keeps_its_structure(spaces):
    X, H, T = spaces
    assert X._tree.is_leaf and X._tree.spaces == (X,)
    assert not T._tree.is_leaf and T._tree.spaces == (H, X)  # dict keys sort: m before v
    nested = SpaceTree((X, {"a": H, "b": T}))
    assert nested.arity == 3 and nested.spaces[2] is T  # a product inside is one leaf
    data = (1, {"a": (2, 3), "b": 4})
    assert nested.flatten(data) == (1, (2, 3), 4)  # a tuple payload stays whole
    assert nested.unflatten(nested.flatten(data)) == data
    assert nested.map(lambda s, v: v, (1, 2, 3)) == (1, 2, 3)
    with pytest.raises(TypeError):
        SpaceTree((X, 0))


def test_element_factory_checks_and_picks_the_representation(spaces):
    X, H, T = spaces
    a = np.ones(3)
    assert X.element(a).space is X
    assert isinstance(H.element((np.eye(2)[:, :1], np.ones(1))).payload, sc.Factors)
    assert T.element({"m": np.eye(2), "v": a}).value["v"] is a
    for space, bad in ((X, np.ones(4)), (H, np.array([[0.0, 1.0], [0.0, 0.0]])), (T, {"m": np.eye(2), "v": np.ones(4)})):
        with pytest.raises(sc.SpaceValidationError):
            space.element(bad)


def test_wrap_and_unwrap_round_trip_and_reject_foreign_values(spaces):
    X, _, T = spaces
    a = np.ones(3)
    assert X._unwrap(X._wrap(a)) is a
    assert T._unwrap(T._wrap({"m": np.eye(2), "v": a}))["v"] is a
    for bad in (a, sc.DenseCoordinateSpace((4,), X.ctx).element(np.ones(4))):
        with pytest.raises(sc.SpaceValidationError):
            X._unwrap(bad)


def test_pickled_space_keeps_its_tree(spaces):
    T = spaces[2]
    copy = pickle.loads(pickle.dumps(T))
    assert copy == T and copy._tree.spec == T._tree.spec


@pytest.mark.covers("SpaceTree.__eq__", "SpaceTree.__hash__")
def test_tree_space_from_a_structure_of_spaces_follows_the_keys_not_the_insertion_order():
    ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    X, S = sc.DenseCoordinateSpace((2,), ctx), sc.DenseCoordinateSpace((1,), ctx)
    tree = SpaceTree({"weight": S, "point": X})
    assert {tree: 1}[SpaceTree({"point": X, "weight": S})] == 1
    assert tree != SpaceTree({"point": S, "weight": X})
    T = sc.TreeSpace({"weight": S, "point": X})
    assert sc.TreeSpace(tree) == T

    assert T == sc.TreeSpace({"point": X, "weight": S}) == sc.TreeSpace.from_template({"point": 0, "weight": 0}, (X, S))
    x = T.element({"weight": ctx.asarray([3.0]), "point": ctx.asarray([1.0, 2.0])})
    np.testing.assert_array_equal(T.flatten(x), [1.0, 2.0, 3.0])
    # A space inside the structure is one leaf, also when it is a tree itself.
    assert sc.TreeSpace((T, X)).leaf_spaces == (T, X)
