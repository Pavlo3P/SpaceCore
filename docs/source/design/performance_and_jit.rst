Performance and JIT
===================

Wrapper cost
------------

A public call unwraps its inputs and binds each element result to a space.
Build an input once outside a loop when the same member is reused.

* Measure the loop with ``timeit`` before lowering the check level. At
  ``"none"`` the public signature still requires elements.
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

   b = X.element(ctx.asarray(jnp.ones(128)))
   x = solve(system, b)
   assert x.space == X and x.value.shape == (128,)
