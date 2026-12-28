from __future__ import annotations

import inspect
from functools import wraps
from typing import Any, Callable, Literal, TypeVar, cast


CheckLevel = Literal["none", "cheap", "standard", "strict"]

CHECK_LEVELS: tuple[CheckLevel, ...] = ("none", "cheap", "standard", "strict")
_CHECK_LEVEL_ORDER = {level: index for index, level in enumerate(CHECK_LEVELS)}


def require_mutually_exclusive(
    name_a: str,
    value_a: object,
    name_b: str,
    value_b: object,
    *,
    verb: str = "Use",
) -> None:
    """Raise ``TypeError`` when two mutually exclusive arguments are both supplied.

    Parameters
    ----------
    name_a, name_b : str
        Public names of the two arguments, used in the error message.
    value_a, value_b : object
        Supplied values. Either being ``None`` means "not provided".
    verb : str, optional
        Leading verb of the error message (``"Use"`` or ``"Specify"``).

    Raises
    ------
    TypeError
        If both ``value_a`` and ``value_b`` are not ``None``.
    """
    if value_a is not None and value_b is not None:
        raise TypeError(f"{verb} either {name_a} or {name_b}, not both.")


def normalize_check_level(
    check_level: CheckLevel | str | None = None,
    *,
    default: CheckLevel = "standard",
) -> CheckLevel:
    """Return ``check_level`` (or ``default`` when ``None``), validated against the known levels."""
    level = default if check_level is None else check_level
    if level not in _CHECK_LEVEL_ORDER:
        allowed = ", ".join(repr(item) for item in CHECK_LEVELS)
        raise ValueError(f"Unknown check_level {level!r}. Expected one of: {allowed}.")
    return level  # type: ignore[return-value]


def check_level_at_least(actual: CheckLevel, required: CheckLevel) -> bool:
    """Return whether ``actual`` includes checks assigned to ``required``."""
    return _CHECK_LEVEL_ORDER[actual] >= _CHECK_LEVEL_ORDER[required]


def minimum_check_level(levels: tuple[CheckLevel, ...]) -> CheckLevel:
    """Return the least expensive policy shared by all supplied levels."""
    return min(levels, key=_CHECK_LEVEL_ORDER.__getitem__, default="none")


# Cap on every object's check level while a backend traces (jit, vmap, compile).
# Value checks cannot run on a tracer, so the default turns checks off under tracing.
_traced_check_level: CheckLevel = "none"


def set_traced_check_level(level: CheckLevel | None) -> None:
    """
    Set the process-wide cap on check levels while a backend is tracing.

    Inside ``jax.jit``, ``jax.vmap`` or ``torch.compile`` an object checks at the lower of
    its own level and this cap. ``"cheap"`` keeps shape and dtype checks, which run once at
    trace time and cost nothing in the compiled program; ``"standard"`` and above compare
    values, which a tracer cannot do.

    Parameters
    ----------
    level : {"none", "cheap", "standard", "strict"} or None
        New cap. ``None`` restores the default, ``"none"``.
    """
    global _traced_check_level
    _traced_check_level = normalize_check_level(level, default="none")


def get_traced_check_level() -> CheckLevel:
    """
    Return the process-wide cap on check levels while a backend is tracing.

    Returns
    -------
    CheckLevel
        The cap set by :func:`set_traced_check_level`; ``"none"`` by default.
    """
    return _traced_check_level


def effective_check_level(level: CheckLevel, ops: Any) -> CheckLevel:
    """Return ``level``, capped by :func:`get_traced_check_level` when ``ops`` is tracing."""
    if level == "none" or ops is None or not ops.is_tracing():
        return level
    return minimum_check_level((level, _traced_check_level))


_Method = TypeVar("_Method", bound=Callable[..., Any])

# Sentinel: the core of a checked method defaults to ``_<name>_core``.
_DEFAULT_CORE = object()


def checked_method(
    *,
    in_space: str | None = None,
    out_space: str | None = None,
    arg_positions: int | tuple[int, ...] | None = None,
    in_batched: bool = False,
    out_batched: bool = False,
    out_batched_scalar: bool = False,
    check_out: bool = True,
    core: str | None | object = _DEFAULT_CORE,
) -> Callable[[_Method], _Method]:
    """
    Build a decorator that takes elements in, runs the method on their payloads, and returns elements.

    The selected arguments must be elements of ``in_space``; the method body receives their
    payloads. A result in ``out_space`` is checked for membership and returned as an element
    of that space. Checks follow ``self.check_level``; at ``"none"`` only the unwrap and wrap run.

    Parameters
    ----------
    in_space : str or None, optional
        Attribute of ``self`` holding the input space, ``"self"``, or ``None`` when no argument is an element.
    out_space : str or None, optional
        Attribute of ``self`` holding the output space, ``"self"``, or ``None`` when the result is not an element.
    arg_positions : int, tuple of int, or None, optional
        Positions in ``*args`` holding elements of ``in_space``; ``(0,)`` by default.
    in_batched : bool, optional
        The inputs are elements of ``in_space.stacked(N)``.
    out_batched : bool, optional
        The output is an element of ``out_space.stacked(N)``.
    out_batched_scalar : bool, optional
        Check the output has shape ``(N,)`` for an input batch of size ``N``; needs ``in_space``.
    check_out : bool, optional
        Check the result for membership. ``False`` for operations a space is closed under.
    core : str or None, optional
        The check-free core this public method calls, ``_<name>_core`` by default; ``None``
        when it has none. A subclass may override a public method only when it has none
        (:func:`install_public_checks`).

    Returns
    -------
    Callable[[_Method], _Method]
        The decorator.
    """
    if out_batched_scalar and in_space is None:
        # TypeError, matching ``require_mutually_exclusive``: both are misuse of
        # the decorator's argument combination, not a bad runtime value.
        raise TypeError("out_batched_scalar requires in_space to locate the batch size.")
    positions = (
        (0,) if arg_positions is None
        else (arg_positions,) if isinstance(arg_positions, int)
        else tuple(arg_positions)
    )
    # The batch size for out_batched_scalar comes from the first element argument.
    batch_pos = positions[0]
    last_pos = max(positions)

    def decorate(method: _Method) -> _Method:
        # Parameter names after ``self``, to find an element argument passed by keyword.
        names = tuple(inspect.signature(method).parameters)[1:]

        @wraps(method)
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            level: CheckLevel = getattr(self, "check_level", "standard")
            if level != "none":
                level = effective_check_level(level, getattr(self, "ops", None))
            checks = level != "none"

            if in_space is not None:
                if len(args) <= last_pos:
                    # An element came by keyword: pass the leading ones positionally.
                    lead = [name for name in names[len(args):last_pos + 1] if name in kwargs]
                    args = args + tuple(kwargs.pop(name) for name in lead)
                in_target = self if in_space == "self" else getattr(self, in_space)
                payloads = list(args)
                for pos in positions:
                    # The payload goes to the core as stored: nothing is converted on the way in.
                    payloads[pos] = in_target._unwrap(args[pos], checks, in_batched)
                    # Batched arguments belong to one stack, so no count can broadcast against another.
                    if checks and in_batched and pos != batch_pos and args[pos].space != args[batch_pos].space:
                        raise ValueError(
                            f"Batched arguments belong to different stacks: {args[batch_pos].space!r} and {args[pos].space!r}."
                        )
                args = payloads

            y = method(self, *args, **kwargs)

            # A batched scalar output must have shape (N,).
            if out_batched_scalar and check_level_at_least(level, "standard"):
                from ._batching import _check_scalar_shape, _leading_batch_size

                _check_scalar_shape(y, (_leading_batch_size(in_target, args[batch_pos]),))
            if out_space is None:
                return y
            out_target = self if out_space == "self" else getattr(self, out_space)
            if out_batched:
                from ._batching import _leading_batch_size

                # The input fixes the count, so a core cannot drop a row or add an axis unnoticed.
                count = (_leading_batch_size(in_target, args[batch_pos], require_axis=True) if in_batched
                         else _leading_batch_size(out_target, y, require_axis=True))
                return out_target._wrap_batch(y, count, checks and check_out)
            if checks and check_out:
                out_target._check_member(y)
            return out_target._wrap(y)

        mark_checked(wrapper, f"_{method.__name__}_core" if core is _DEFAULT_CORE else core)
        return cast(_Method, wrapper)

    return decorate


def mark_checked(wrapper: Any, core: Any) -> None:
    """Record on a checked public method which core it calls."""
    wrapper._spacecore_checked = True
    wrapper._spacecore_core = core


def _call_method_body(owner: Any, name: str, *args: Any) -> Any:
    """Call a nested operation whose input and output the outer method already checks."""
    method = getattr(owner, name)
    # Only peel SpaceCore's membership wrapper; keep the user's selected implementation.
    if getattr(method, "_spacecore_checked", False) and hasattr(method, "__wrapped__"):
        return method.__wrapped__(owner, *args)
    return method(*args)


def install_public_checks(cls: type) -> None:
    """Refuse a subclass that overrides a checked public method: it implements the core.

    Public methods are checked wrappers over check-free ``_*_core`` methods, and every
    internal path (batching, sums, scaling, composition) calls the cores. An override of
    the public method would be seen by direct calls only, so it is rejected at class
    creation. SpaceCore's own classes may redeclare a public method with
    ``@checked_method`` to change its checks. Runs from ``ContextBound.__init_subclass__``,
    so it covers spaces, operators and functionals.
    """
    library = cls.__module__.split(".")[0] == "spacecore"
    for name, method in vars(cls).items():
        if name.startswith("_") or not inspect.isfunction(method):
            continue
        base = next((vars(b)[name] for b in cls.__mro__[1:] if name in vars(b)), None)
        core = getattr(base, "_spacecore_core", None)
        if core is None or method is base or (library and getattr(method, "_spacecore_checked", False)):
            continue
        raise TypeError(
            f"{cls.__qualname__}.{name} overrides a checked public method; implement {core} instead."
        )
