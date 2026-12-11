Performance and JIT
===================

Wrapper cost
------------

Each public call adds a fixed wrapper cost regardless of array size. If that
cost dominates a loop, lower the check level or batch the calls.

* On NumPy the wrapper typically adds less than a microsecond over the core
  at ``"none"`` and about ten microseconds at ``"cheap"`` or ``"standard"``.
  Measure your own loop with ``timeit`` before lowering its level.
* ``vapply``, ``rvapply``, ``vvalue`` and ``vgrad`` check a whole batch in
  one call. See :doc:`batching`.
* A backend performs checks once at trace time, subject to
  :func:`spacecore.get_traced_check_level` (default ``"none"``).
  The compiled program omits the checks. See :doc:`checking_policy`.

Under ``jax.jit``
-----------------

Build operator expressions before entering a jitted function. Operators are
pytrees, so the function can accept them as arguments. Building ``A @ B`` or
``A + B`` inside the function reruns the Python simplifications on each trace.

.. code-block:: python

   import jax
   import jax.numpy as jnp
   import spacecore as sc

   ctx = sc.Context(sc.JaxOps(), dtype="float32")
   X = sc.DenseCoordinateSpace((128,), ctx)
   A = sc.DiagonalLinOp(ctx.asarray(jnp.linspace(1.0, 2.0, 128)), X, ctx)

   system = A.H @ A + 0.01 * sc.IdentityLinOp(X, ctx)  # outside the JIT

   @jax.jit
   def solve(op, rhs):
       return sc.cg(op, rhs, maxiter=50).x

   x = solve(system, ctx.asarray(jnp.ones(128)))
