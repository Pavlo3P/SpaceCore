"""Subclasses implement cores; overriding a checked public method is refused at class creation."""
import numpy as np
import pytest

import spacecore as sc


def _space():
    return sc.DenseCoordinateSpace((2,), sc.Context(sc.NumpyOps(), dtype=np.float64))


@pytest.mark.parametrize("owner, name", [(sc.VectorSpace, "add"), (sc.LinOp, "apply"), (sc.Functional, "grad")])
def test_checked_public_methods_record_their_core(owner, name):
    method = vars(owner)[name]
    assert method._spacecore_checked and method._spacecore_core == f"_{name}_core"


class _Total(sc.Functional):
    _fields = ("dom", "ctx")

    def _value_core(self, x):
        return self.ops.sum(x)


def _plain(self, x):
    return 2.0 * self._value_core(x)


def _calls_super(self, x):
    return 2.0 * super(type(self), self).value(x)


@pytest.mark.regression("undecorated-override-core-recursion")
@pytest.mark.regression("delegating-override-wrong-batch")
@pytest.mark.parametrize("body", [_plain, _calls_super])
@pytest.mark.parametrize("decorated", [False, True])
def test_overriding_a_public_method_is_refused(body, decorated):
    value = sc.checked_method(in_space="domain", out_space="codomain")(body) if decorated else body
    with pytest.raises(TypeError, match="implement _value_core"):
        type("_Doubled", (_Total,), {"value": value})


def test_overrides_are_refused_on_every_object_type():
    with pytest.raises(TypeError, match="implement _apply_core"):
        type("_Op", (sc.LinOp,), {"apply": lambda self, x: x})
    with pytest.raises(TypeError, match="implement _flatten_core"):
        type("_Space", (sc.DenseCoordinateSpace,), {"flatten": lambda self, x: x})
    with pytest.raises(TypeError, match="implement _project_core"):
        type("_Set", (sc.Set,), {"project": lambda self, x: x})


def test_assigning_the_base_method_is_not_an_override():
    class _Same(_Total):
        value = _Total.value

    X = _space()
    assert _Same(X, X.ctx).value(X.element(X.ctx.asarray([1.0, 2.0]))) == 3.0


def test_a_core_is_seen_by_direct_batched_and_composite_evaluation():
    class _Doubled(_Total):
        def _value_core(self, x):
            return 2.0 * super()._value_core(x)

    X = _space()
    f, x = _Doubled(X, X.ctx), X.element(X.ctx.asarray([1.0, 2.0]))
    assert f.value(x) == 6.0
    np.testing.assert_allclose(f.vvalue(X.stacked(2).element(X.ctx.asarray([[1.0, 2.0], [3.0, 4.0]]))), [6.0, 14.0])
    assert (2 * f)(x) == 12.0
    assert (f + f)(x) == 12.0
    assert f.compose(sc.IdentityLinOp(X))(x) == 6.0
    # Raw data is refused by the method; a non-member is refused where the element is built.
    with pytest.raises(sc.SpaceValidationError, match="Expected an element"):
        f.value(np.ones(2))
    with pytest.raises(sc.SpaceValidationError, match="Expected shape"):
        X.element(np.ones(3))
