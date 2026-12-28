"""Tests for :func:`spacecore.checked_method`.

Book justification: validation paths run rarely and are easy to leave
under-tested, so each is exercised explicitly (Ousterhout, *A Philosophy of
Software Design*: exceptions add rarely-run paths that must still be tested).
The decorator is driven through a recording Test Double so the wrapper is
isolated from any real receiver (Meszaros, *xUnit Test Patterns*), and the
metadata-preservation cases pin an API-consistency contract (Myers & Stylos,
*Improving API Usability*).

The decorator wraps a method so that selected positional arguments must be
elements of an input space, the body receives their payloads, and the return
value is checked against an output space and returned as its element, gated by
the receiver's ``check_level`` policy.

Checklist section 3:

* Input/output validation tests each selected argument for ownership through
  the input space's ``_unwrap`` and the result for membership through the
  output space's ``_check_member`` (``in_space``/``out_space``/``"self"``
  targets, ``value``/``grad`` variants).
* Enable/disable: a receiver with ``check_level == "none"`` skips all validation, while
  ``"cheap"``/``"standard"``/``"strict"`` take the validated path.
* Metadata: ``functools.wraps`` preserves ``__name__``, ``__doc__``, and
  exposes ``__wrapped__``.
* Argument positions: ``arg_positions`` selects one or more positional args.
* Batched: ``in_batched``/``out_batched`` take and return elements of
  ``space.stacked(N)``; the output is checked against the stack of the input's count.
"""
from __future__ import annotations

import numpy as np
import pytest

import spacecore as sc
from spacecore import checked_method


class _RecordingSpace:
    """Stand-in space: the real ownership test and wrapping, a recorded membership check."""

    _unwrap = sc.Space._unwrap
    _wrap = sc.Space._wrap

    def __init__(self, valid):
        self.valid = valid
        self.calls = []

    def _space_descriptor(self):
        return f"recording[{self.valid}]"

    def _check_member(self, value):
        self.calls.append(value)
        if value != self.valid:
            raise ValueError(f"invalid member: {value!r}")


class _CheckedDemo:
    """Receiver whose validation follows its ``check_level``."""

    def __init__(self, check_level="standard"):
        self.check_level = check_level
        self.dom = _RecordingSpace("x")
        self.cod = _RecordingSpace("y")
        self.space = _RecordingSpace("z")
        self.apply_result = "y"
        self.rapply_result = "x"
        self.value_result = 1.0
        self.grad_result = "z"
        self.seen = None  # what the method body received

    _unwrap = sc.Space._unwrap

    @checked_method(in_space="dom", out_space="cod")
    def apply(self, x):
        """Apply docstring."""
        self.seen = x
        return self.apply_result

    @checked_method(in_space="cod", out_space="dom")
    def rapply(self, y):
        self.seen = y
        return self.rapply_result

    @checked_method(in_space="space")
    def value(self, x):
        self.seen = x
        return self.value_result

    @checked_method(in_space="space", out_space="space")
    def grad(self, x):
        self.seen = x
        return self.grad_result

    @checked_method(in_space="self", arg_positions=(0, 1))
    def combine(self, x, y):
        self.seen = (x, y)
        return "combined"


class _ModernDemo:
    """Modern receiver exposing the ``check_level`` attribute path."""

    def __init__(self, check_level):
        self.check_level = check_level
        self.dom = _RecordingSpace("x")
        self.cod = _RecordingSpace("y")
        self.apply_result = "y"

    @checked_method(in_space="dom", out_space="cod")
    def apply(self, x):
        return self.apply_result


class _BatchedDemo:
    """Receiver using real spaces so the stacked-space branch fires."""

    def __init__(self, check_level="cheap"):
        ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
        self.ctx = ctx
        self.dom = sc.DenseCoordinateSpace((3,), ctx, check_level=check_level)
        self.cod = sc.DenseCoordinateSpace((3,), ctx, check_level=check_level)
        # The decorator reads ``self.check_level`` for gating.
        self.check_level = check_level
        self.out_result = ctx.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    @checked_method(in_space="dom", out_space="cod", in_batched=True, out_batched=True)
    def vapply(self, xs):
        return self.out_result


# ===========================================================================
# Input / output validation
# ===========================================================================
class TestInputOutputValidation:
    def test_validates_apply_input_and_output(self):
        demo = _CheckedDemo()

        out = demo.apply(sc.Element(demo.dom, "x"))
        assert (out.space, out.payload, demo.seen) == (demo.cod, "y", "x")
        # The input is tested for ownership only; the output for membership.
        assert demo.dom.calls == []
        assert demo.cod.calls == ["y"]

    def test_validates_rapply_input_and_output(self):
        demo = _CheckedDemo()

        out = demo.rapply(sc.Element(demo.cod, "y"))
        assert (out.space, out.payload, demo.seen) == (demo.dom, "x", "y")
        assert demo.cod.calls == []
        assert demo.dom.calls == ["x"]

    def test_validates_value_input(self):
        demo = _CheckedDemo()

        assert demo.value(sc.Element(demo.space, "z")) == 1.0
        assert demo.seen == "z"
        assert demo.space.calls == []
        with pytest.raises(sc.SpaceValidationError, match="Expected an element"):
            demo.value("z")

    def test_validates_grad_input_and_output(self):
        demo = _CheckedDemo()

        out = demo.grad(sc.Element(demo.space, "z"))
        assert (out.space, out.payload, demo.seen) == (demo.space, "z", "z")
        assert demo.space.calls == ["z"]

    def test_invalid_input_raises_when_enabled(self):
        demo = _CheckedDemo()

        # Raw data, and an element of another space, are both refused.
        for bad in ("x", sc.Element(demo.cod, "x")):
            with pytest.raises(sc.SpaceValidationError, match="Expected an element"):
                demo.apply(bad)
        assert demo.seen is None

    @pytest.mark.covers("checked_method")
    def test_invalid_output_raises_when_enabled(self):
        demo = _CheckedDemo()
        demo.apply_result = "bad"

        with pytest.raises(ValueError, match="invalid member"):
            demo.apply(sc.Element(demo.dom, "x"))


# ===========================================================================
# Enable / disable
# ===========================================================================
class TestEnableDisable:
    @pytest.mark.parametrize("level", ["cheap", "standard", "strict"])
    def test_modern_check_level_takes_validated_path(self, level):
        demo = _ModernDemo(check_level=level)

        out = demo.apply(sc.Element(demo.dom, "x"))
        assert (out.space, out.payload) == (demo.cod, "y")
        assert demo.dom.calls == []
        assert demo.cod.calls == ["y"]

    @pytest.mark.parametrize("level", ["cheap", "standard", "strict"])
    def test_modern_check_level_raises_on_invalid(self, level):
        demo = _ModernDemo(check_level=level)

        with pytest.raises(sc.SpaceValidationError, match="Expected an element"):
            demo.apply("x")
        demo.apply_result = "bad"
        with pytest.raises(ValueError, match="invalid member"):
            demo.apply(sc.Element(demo.dom, "x"))

    def test_modern_check_level_none_skips_validation(self):
        demo = _ModernDemo(check_level="none")
        demo.apply_result = "bad"

        # Neither the owner of the input nor the membership of the output is tested.
        out = demo.apply(sc.Element(demo.cod, "bad"))
        assert (out.space, out.payload) == (demo.cod, "bad")
        assert demo.dom.calls == []
        assert demo.cod.calls == []


# ===========================================================================
# Metadata
# ===========================================================================
class TestMetadata:
    def test_preserves_metadata(self):
        assert _CheckedDemo.apply.__name__ == "apply"
        assert _CheckedDemo.apply.__doc__ == "Apply docstring."
        assert _CheckedDemo.apply.__wrapped__ is not None


# ===========================================================================
# Argument positions
# ===========================================================================
class TestArgPositions:
    def test_supports_self_target_and_multiple_input_args(self):
        demo = _CheckedDemo()

        assert demo.combine(sc.Element(demo, "z"), sc.Element(demo, "w")) == "combined"
        assert demo.seen == ("z", "w")
        for args in (("z", sc.Element(demo, "w")), (sc.Element(demo, "z"), "w")):
            with pytest.raises(sc.SpaceValidationError, match="Expected an element"):
                demo.combine(*args)

# ===========================================================================
# Batched
# ===========================================================================
class TestBatched:
    def test_batched_input_and_output_pass_for_valid_batch(self):
        demo = _BatchedDemo()

        out = demo.vapply(demo.dom.stacked(2).element(demo.ctx.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])))
        assert out.space == demo.cod.stacked(2)
        np.testing.assert_array_equal(out.value, demo.out_result)

    def test_batched_input_validation_rejects_wrong_trailing_shape(self):
        demo = _BatchedDemo()
        bad = demo.ctx.asarray([[1.0, 2.0], [3.0, 4.0]])

        # The stack refuses the batch; the method refuses raw data and an unbatched element.
        with pytest.raises(sc.SpaceValidationError, match="Expected shape"):
            demo.dom.stacked(2).element(bad)
        for not_a_batch in (bad, demo.dom.element(demo.ctx.asarray([1.0, 2.0, 3.0]))):
            with pytest.raises(sc.SpaceValidationError, match="Expected an element of a stack"):
                demo.vapply(not_a_batch)

    def test_batched_output_validation_rejects_wrong_trailing_shape(self):
        demo = _BatchedDemo()
        xs = demo.dom.stacked(2).element(demo.ctx.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))

        # A wrong trailing shape, and a row count other than the input's.
        for out_result in ([[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0, 3.0]]):
            demo.out_result = demo.ctx.asarray(out_result)
            with pytest.raises(sc.SpaceValidationError, match="Expected shape"):
                demo.vapply(xs)

    def test_batched_skipped_when_check_level_none(self):
        demo = _BatchedDemo(check_level="none")
        bad = demo.ctx.asarray([[1.0, 2.0], [3.0, 4.0]])
        demo.out_result = bad

        assert demo.vapply(sc.Element(demo.dom.stacked(2), bad)).payload is bad
