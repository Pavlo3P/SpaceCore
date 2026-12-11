"""Optional convex proximal rules in the domain's Hilbert geometry."""
from __future__ import annotations

import math
import numbers
from typing import Any

from .._checks import _call_method_body
from .._errors import CapabilityError
from ..mapping._base import _find_rule, register
from ..sets import NonnegativeOrthant
from ..space import EuclideanInnerProduct, TreeSpace, WeightedInnerProduct
from ._algebra import ConstantFunctional, ScaledFunctional, SumFunctional, ZeroFunctional
from ._base import Functional
from ._indicator import _project_indicator
from .tools._norms import LpNormFunctional, SquaredL2NormFunctional


def _soft_threshold(ops: Any, x: Any, threshold: Any) -> Any:
    """Shrink each coordinate magnitude by the threshold while keeping its phase."""
    radius = ops.abs(x)
    if ops.is_complex_dtype(ops.get_dtype(x)):
        safe = ops.where(radius > 0, radius, ops.ones_like(radius))
        phase = x / safe
    else:
        phase = ops.sign(x)
    return phase * ops.maximum(radius - threshold, ops.zeros_like(radius))


def _project_l1_dual(ops: Any, x: Any, threshold: Any) -> Any:
    """Project real coordinates onto intervals and complex coordinates onto disks."""
    if not ops.is_complex_dtype(ops.get_dtype(x)):
        return ops.clip(x, -threshold, threshold)
    # Scale Cartesian components before taking a magnitude: finite complex inputs
    # can have an unrepresentable modulus, even when their disk projection is small.
    re, im = ops.real(x), ops.imag(x)
    scale = ops.maximum(ops.abs(re), ops.abs(im))
    one = ops.ones_like(scale)
    safe = ops.where(scale > 0, scale, one)
    re, im = re / safe, im / safe
    length = ops.sqrt(re*re + im*im)
    bound = threshold / ops.where(length > 0, length, one)
    clipped = ops.minimum(scale, bound)
    return ops.where(scale <= bound, x, re * clipped + 1j * (im * clipped))


def validate_step(step: Any, owner: Any, operation: str, *, positive: bool = True) -> None:
    """Validate scalar steps eagerly; unchecked traced values remain caller-owned."""
    relation = "> 0" if positive else ">= 0"
    message = f"{operation} requires a finite real scalar step {relation}."
    if isinstance(step, numbers.Number):
        if (not isinstance(step, numbers.Real) or not math.isfinite(step)
                or (step <= 0 if positive else step < 0)):
            raise ValueError(message)
        return
    if getattr(step, "shape", None) != ():
        raise ValueError(message)
    if not owner.ops.xp.isdtype(step.dtype, ("real floating", "integral")):
        raise ValueError(message)
    # A traced step has no value to inspect; it is checked when called eagerly.
    if owner._checks_at_least("cheap") and not owner.ops.is_tracing():
        value = float(step)
        if not math.isfinite(value) or (value <= 0 if positive else value < 0):
            raise ValueError(message)


def apply_prox(functional: Any, x: Any, step: Any) -> Any:
    """Resolve an exact rule without coordinates, densification, or iteration."""
    validate_step(step, functional, "prox")
    X = functional.domain
    geometry = getattr(X, "geometry", None)
    rule = _find_rule("prox", functional, geometry)
    if rule is None:
        raise CapabilityError(
            f"prox: no closed-form rule for {type(functional).__name__} "
            f"on {type(X).__name__} with {type(geometry).__name__} geometry."
        )
    # Functional.prox checks membership at entry and exit.
    return rule(functional, geometry, x, step)


def _squared_norm(f, geometry, x, step):
    return _quadratic_resolvent(f, x, 1, step)


def _quadratic_resolvent(f, x, weight, step):
    """Scale x by weight / (weight + step), also when that ratio underflows."""
    if isinstance(weight, numbers.Real) and isinstance(step, numbers.Real):
        largest = max(weight, step)
        numerator = weight / largest
        factor = numerator / (numerator + step / largest)
        dtype = f.ops.sanitize_dtype(f.codomain.dtype)
        if factor >= f.ops.xp.finfo(dtype).tiny:
            return f.domain._scale_core(factor, x)
    # Two representable factors can give a representable final vector even when
    # the combined scalar vanishes. Each factor is at most one.
    weight, step = f.codomain.ctx.asarray(weight), f.codomain.ctx.asarray(step)
    largest = f.ops.maximum(weight, step)
    root = f.ops.sqrt(weight) / f.ops.sqrt(largest)
    denominator = weight / largest + step / largest
    return f.domain._scale_core(root / denominator, f.domain._scale_core(root, x))


def _lp(f, geometry, x, step):
    if f.p != 1:
        raise CapabilityError("prox: only p=1 has a registered coordinate Lp rule.")
    return _l1_prox(f.domain, x, step)


def _l1_prox(space, x, step, *, project=False):
    if isinstance(space, TreeSpace):
        return space._map(lambda s, v: _l1_prox(s, v, step, project=project), x)
    if isinstance(space.geometry, WeightedInnerProduct):
        step = step / space.ops.real(space.geometry.weights)
    elif not space.is_euclidean:
        raise CapabilityError("L1 prox requires Euclidean or diagonal geometry on every component.")
    return _project_l1_dual(space.ops, x, step) if project else _soft_threshold(space.ops, x, step)


def _constant(f, geometry, x, step):
    if isinstance(f, ConstantFunctional):
        # An infinite constant is not a proper convex objective; an unchecked
        # array constant may be traced, so it is not inspected.
        if not isinstance(f.constant, numbers.Number) and (
                not f._checks_at_least("cheap") or f.ops.is_tracing()):
            return x
        try:
            value = float(f.constant)
        except (TypeError, ValueError) as exc:
            raise CapabilityError("prox requires a known finite real constant.") from exc
        if not math.isfinite(value):
            raise CapabilityError("prox requires a finite real constant.")
    return x


def _scaled(f, geometry, x, step, *, conjugate=False, outer_scale=None):
    validate_step(f.scalar, f, "scaled prox", positive=False)
    weight = f.scalar if outer_scale is None else outer_scale * f.scalar

    # Form the scalar outside a native conditional so a weight view cannot alias its input.
    if not conjugate:
        step = step * weight

    def zero(p):
        # The zero functional has identity prox; its conjugate projects onto zero.
        return f.domain._scale_core(0, p) if conjugate else p

    def positive(p):
        if conjugate:
            return _conjugate(f.functional, p, step, weight)
        return _call_method_body(f.functional, "prox", p, step)

    if isinstance(weight, numbers.Number):
        return zero(x) if weight == 0 else positive(x)

    is_zero = weight == 0
    if conjugate:
        # A scalar view of x cannot also be captured by torch.cond. Only its
        # positive-branch value matters, so materialize the scalars, not a copy of x.
        weight = f.ops.where(is_zero, f.ops.ones_like(weight), weight)
        if not isinstance(step, numbers.Number):
            step = f.ops.where(is_zero, f.ops.ones_like(step), step)
    return f.ops.cond(is_zero, zero, positive, x)


def _single_prox_term(f, geometry, x, step):
    """A finite shift preserves a prox; two nonconstant terms need their own rule."""
    terms = []
    for term in f.parts:
        if isinstance(term, (ConstantFunctional, ZeroFunctional)):
            _constant(term, geometry, x, step)
        else:
            terms.append(term)
    if len(terms) > 1:
        raise CapabilityError("prox of a sum is unavailable; only finite constant shifts propagate.")
    return terms[0] if terms else None


def _sum(f, geometry, x, step):
    term = _single_prox_term(f, geometry, x, step)
    return x if term is None else _call_method_body(term, "prox", x, step)


def apply_conjugate_prox(f, x, step):
    validate_step(step, f, "conjugate_prox")
    return _conjugate(f, x, step, scale=None)


def _conjugate(f, x, step, scale):
    """Prox of the conjugate of scale*f, with a unit scale when omitted."""
    geometry = getattr(f.domain, "geometry", None)
    # An overridden prox must also change the dual. Match the resolved primal rule.
    rule = _find_rule("prox", f, geometry) if type(f).prox is Functional.prox else None
    if rule is _scaled:
        return _scaled(f, geometry, x, step, conjugate=True, outer_scale=scale)
    if rule is _sum:
        term = _single_prox_term(f, geometry, x, step)
        return f.domain._scale_core(0, x) if term is None else _conjugate(term, x, step, scale)
    if rule is _constant:
        _constant(f, geometry, x, step)
        return f.domain._scale_core(0, x)
    if rule is _squared_norm:
        return _quadratic_resolvent(f, x, 1 if scale is None else scale, step)
    if rule is _lp and f.p == 1:
        # The dual clips the weighted magnitude and is independent of the step.
        return _l1_prox(f.domain, x, 1 if scale is None else scale, project=True)
    if rule is _project_indicator and type(f.constraint) is NonnegativeOrthant:
        return f.ops.minimum(x, f.ops.zeros_like(x))  # Projection onto the polar orthant.

    # For a primal-only rule, Moreau requires its reciprocal step and scaled data.
    inverse = 1 / step
    if isinstance(inverse, numbers.Real) and not math.isfinite(inverse):
        raise CapabilityError("conjugate_prox: the reciprocal step is unrepresentable for this primal-only rule.")
    primal_step = inverse if scale is None else scale / step
    primal = _call_method_body(f, "prox", f.domain._scale_core(inverse, x), primal_step)
    # axpy could broadcast a malformed custom result back into the domain.
    if f._checks_at_least("cheap"):
        f.domain._check_member(primal)
    return f.domain._axpy_core(-step, primal, x)


register("prox", SquaredL2NormFunctional, object, _squared_norm)
register("prox", LpNormFunctional, EuclideanInnerProduct, _lp)
register("prox", LpNormFunctional, WeightedInnerProduct, _lp)
register("prox", ConstantFunctional, object, _constant)
register("prox", ZeroFunctional, object, _constant)
register("prox", ScaledFunctional, object, _scaled)
register("prox", SumFunctional, object, _sum)
