"""Public contracts shared by generated operators and real-valued functionals."""
import numpy as np
import pytest

import spacecore as sc
from tests.generators import functional_cases, linop_cases


CASES = (*linop_cases(), *functional_cases())


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
@pytest.mark.covers("Mapping", "Mapping.domain", "Mapping.codomain", "ContextBound.ctx", "ContextBound.ops",
                   "ContextBound.dtype", "ContextBound.check_level", "ContextBound.same_math",
                   "PyTreeNode.tree_flatten", "PyTreeNode.tree_unflatten", "Mapping.__eq__")
def test_rebuilt_mapping_has_the_same_signature_and_action(case):
    obj, ref = case.obj, case.reference
    domain = ref["domain"]
    assert obj.domain is domain
    assert obj.ctx == domain.ctx
    assert obj.dtype == domain.dtype
    assert obj.ops == domain.ops
    assert obj.check_level == ref.get("check_level", "standard")
    children, aux = obj.tree_flatten()
    rebuilt = type(obj).tree_unflatten(aux, children)
    assert type(rebuilt) is type(obj)
    assert obj.same_math(rebuilt) and not obj.same_math(domain)
    assert obj == obj and obj != object()
    if isinstance(obj, sc.LinOp):
        assert obj.codomain is ref["codomain"]
        result = rebuilt.apply(domain.element(ref["x"]))
        np.testing.assert_allclose(obj.codomain.flatten(result),
                                   obj.codomain.flatten(obj.codomain.element(ref["expected_apply"])))
    else:
        assert isinstance(obj.codomain, sc.RealField)
        assert obj.codomain.dtype == obj.ops.real_dtype(domain.dtype)
        np.testing.assert_allclose(rebuilt(domain.element(ref["x"])), ref["value"])


@pytest.mark.parametrize("case", [case for case in CASES if type(case.obj).__hash__ is not None
                                  and not isinstance(case.obj, sc.IndicatorFunctional)], ids=lambda case: case.id)
@pytest.mark.covers("Mapping.__eq__", "Mapping.__hash__")
def test_equal_reconstructed_mappings_lookup_the_same_key(case):
    obj = case.obj
    children, aux = obj.tree_flatten()
    rebuilt = type(obj).tree_unflatten(aux, children)
    assert obj == rebuilt and rebuilt == obj
    assert {obj: "stored"}[rebuilt] == "stored"


@pytest.mark.parametrize("case", linop_cases(), ids=lambda case: case.id)
@pytest.mark.covers("LinOp.assert_domain", "LinOp.assert_codomain", "LinOp.to_sparse", "LinOp.A")
def test_operator_signatures_and_native_storage(case):
    op, ref = case.obj, case.reference
    op.assert_domain(op.domain.element(ref["x"]))
    op.assert_codomain(op.codomain.element(ref["y"]))
    for check, raw in ((op.assert_domain, ref["x"]), (op.assert_codomain, ref["y"])):
        for bad in (object(), raw):  # raw data is not an element
            with pytest.raises(sc.SpaceValidationError):
                check(bad)

    if isinstance(op, sc.SparseLinOp):
        np.testing.assert_allclose(op.A.toarray(), ref["reference_matrix"])
        assert op.to_sparse() is op.A
    else:
        with pytest.raises(NotImplementedError):
            op.to_sparse()
        if isinstance(op, (sc.DenseLinOp, sc.DiagonalLinOp)):
            np.testing.assert_allclose(op.A, ref["reference_matrix"])
        else:
            with pytest.raises(NotImplementedError):
                _ = op.A
