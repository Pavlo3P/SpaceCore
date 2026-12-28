Context, dtype and conversion
=============================

A ``Context`` stores a frozen pair ``(ops, dtype)`` that determines how to
create arrays. The context holds no arrays, device placement or autograd state.
Each object owns its ``check_level``. See :doc:`checking_policy`.

Normalization
-------------

``sc.normalize_context(ctx, dtype=None)`` accepts a context specification
and returns a ``Context``.

====================================  ======================================================
``ctx``                               result
====================================  ======================================================
a ``Context``                         a copy, dtype re-sanitized by ``ops.sanitize_dtype``
a backend name or ``BackendFamily``   a new context for that backend with ``dtype``
``None``                              the active default context
====================================  ======================================================

When given a ``Context`` or ``None``, normalization issues a warning if a
``dtype`` was supplied and ignores that argument.

A constructor uses an explicit ``ctx=`` first. Otherwise all inputs with a
context must belong to the same backend family. Mixed families raise
``ValueError``. The backend's ``result_type`` promotes the input dtypes.

Process-wide defaults
---------------------

Set the default backend, dtype and check levels once for objects that omit
them. An explicit ``ctx`` or ``check_level`` takes precedence.

=============================================  =========================================  ====================================
Default                                        Set for the process                        Set inside a ``with`` block
=============================================  =========================================  ====================================
context (backend + dtype)                      ``set_context(ctx, dtype=None)``           ``use_context(ctx, dtype=None)``
check level of new objects                     ``set_check_level(level)``                 ``use_check_level(level)``
check cap while tracing (``"none"``)           ``set_traced_check_level(level)``          —
=============================================  =========================================  ====================================

* Read the active defaults with ``get_context()``, ``get_check_level()`` and
  ``get_traced_check_level()``.
* A ``use_*`` override applies to the current thread or async task.
  A ``set_*`` change is visible to every thread, but an active ``use_*``
  block keeps its override until it exits.
* Constructors read these defaults once. To move an existing object, call ``convert``.
* Pass ``None`` to either check-level setter to restore its built-in default
  (``"standard"`` or ``"none"``). ``set_context(None)`` keeps the current
  context. Restore the built-in context with ``set_context("numpy", dtype="float64")``.

Dtype and scalar field
----------------------

The storage dtype determines ``space.field``, either ``"real"`` or
``"complex"``. The field has no independent override.

* ``ctx.asarray`` and ``ctx.assparse`` construct arrays with ``ctx.dtype``.
* ``float32`` and ``float64`` give real entries. ``complex64`` and
  ``complex128`` give complex entries.
* ``FieldCheck`` checks real or complex compatibility. ``DTypeCheck`` checks
  the exact dtype, including precision. Real data in a complex space passes
  the field check and fails the dtype check.
* Converting a complex array to a real dtype raises ``TypeError`` even if
  every imaginary part is zero. Pass ``x.real`` to discard the imaginary part.
* ``WeightedInnerProduct`` requires finite, positive, real-valued weights,
  including on a complex space. From ``standard`` upwards, invalid weights
  raise ``ValueError``.
* ``EuclideanElementwiseJordanSpace`` requires a real field and raises
  ``ValueError`` otherwise. Use ``ElementwiseJordanSpace`` for complex data.

A membership check raises ``SpaceValidationError``, which inherits from both
``TypeError`` and ``ValueError``.

Where conversion happens
------------------------

Constructors and explicit conversions can change array representation.
``space.add`` and ``A.apply`` expect elements of their declared spaces.
To move an element, call ``y = X.convert_element(x, new_ctx)``. Its owner
is ``X.convert(new_ctx)``. The space converts a product leaf by leaf and
keeps a factored Hermitian member in factored form. Even for a complex
matrix, its weights stay real.

.. code-block:: python

   import numpy as np
   import spacecore as sc

   H = sc.HermitianSpace(2, ctx=sc.Context(sc.NumpyOps(), np.complex128))
   x = H.element((H.ctx.asarray([[1.], [1j]]), np.array([-3.])))
   target = sc.Context(sc.NumpyOps(), np.complex64)
   y = H.convert_element(x, target)
   assert y.space == H.convert(target)
   assert y.value.U.dtype == np.complex64
   assert y.value.d.dtype == np.float32

* ``ctx.asarray(x)`` builds a dense array in ``ctx``. ``ctx.assparse(x)``
  builds a sparse one.
* ``obj.convert(new_ctx)`` rebuilds the object in ``new_ctx`` and preserves
  ``obj.check_level``. When the context already matches, it returns ``obj``.

The steps in ``convert`` depend on the object's declared fields.

* For the default implementation, declare ``_fields`` as described in
  :doc:`extending`. It replaces ``ctx``, calls ``convert`` recursively
  on spaces, operators and geometries such as ``WeightedInnerProduct``, and
  sends dense arrays through ``new_ctx.asarray``. Override ``_convert`` for
  other storage types. Sparse operators use ``assparse``.
* A ``MatrixFreeLinOp`` converts its spaces and context and keeps the
  callables. Those callables must already work on the target backend.

Conversion fails if the target lacks a required sparse format or dtype, if
a callable cannot operate on the target arrays or if the new data fails
validation. JAX follows ``jax_enable_x64``. Torch tensors stay on the
same device.

Example
-------

.. code-block:: python

   import numpy as np
   import spacecore as sc

   src = sc.Context(sc.NumpyOps(), dtype=np.float32)
   dst = sc.Context(sc.NumpyOps(), dtype=np.float64)
   X = sc.DenseCoordinateSpace((2,), src, check_level="cheap")
   Y = X.convert(dst)
   print(Y.dtype == np.dtype("float64"), Y.check_level)

   try:
       sc.EuclideanElementwiseJordanSpace((2,), sc.Context(sc.NumpyOps(), dtype=np.complex128))
   except ValueError as exc:
       print(exc)

The example prints the converted dtype check, the preserved check level and
the error from constructing the complex Euclidean Jordan space.

.. code-block:: text

   True cheap
   EuclideanElementwiseJordanSpace requires a real scalar field.
