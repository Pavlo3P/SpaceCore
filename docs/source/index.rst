SpaceCore
=========

SpaceCore supplies spaces, geometry, linear operators, functionals and proximal
maps for first-order optimization on NumPy, JAX, Torch and CuPy.

Each space defines the inner product for gradients, adjoints and proximal maps.
An algorithm written against its spaces stays correct with a weighted or operator metric and
with matrices, Jordan algebras or nested trees. Write the optimization loop
yourself or use
`spacecore-optimize <https://github.com/Pavlo3P/spacecore-optimize>`_.

Install
-------

.. code-block:: bash

   pip install spacecore            # NumPy backend
   pip install "spacecore[jax]"     # or [torch], [cupy]

SpaceCore requires Python 3.11 or newer.

Example
-------

.. code-block:: python

   import numpy as np
   import spacecore as sc

   ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
   X = sc.DenseCoordinateSpace((2,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray([2.0, 5.0])))
   A = sc.DenseLinOp(ctx.asarray([[1.0, 2.0], [0.0, 1.0]]), X, X, ctx)
   b = ctx.asarray([1.0, 2.0])

   print(X.inner(b, b))   # 22.0: the weighted inner product 2*1 + 5*4
   print(A.rapply(b))     # [1.  2.8]: the adjoint in this geometry, not A.T @ b = [1. 4.]

   # Weighted lasso, minimize 1/2 ||A x - b||^2 + 0.1 ||x||_1, by proximal gradient.
   f = sc.SquaredL2NormFunctional(X) @ A - sc.InnerProductFunctional(A.rapply(b), X, ctx)
   g = 0.1 * sc.L1NormFunctional(X)
   x, t = X.zeros(), 0.05
   for _ in range(500):
       x = g.prox(X.axpy(-t, f.grad(x), x), t)
   print(x)               # about [-2.83  1.94]

What is in it
-------------

* Represent an unknown as a dense vector or matrix, a Hermitian matrix, a
  member of a Jordan algebra, a stack or a tree of these spaces. Spaces
  support Euclidean, weighted and operator metrics.
* Combine dense, sparse, diagonal, matrix-free and block operators with lazy
  sums, scaling and composition. ``rapply`` always evaluates the metric adjoint.
* Build objectives from linear, quadratic and norm functionals using sums,
  products and pullbacks. Gradients use the space's geometry. Use ``prox`` and
  ``conjugate_prox`` for proximal operations and sets and indicators for constraints.
* Use CG, LSQR, Lanczos, power iteration or ``expm_multiply`` as a substep.
* Objects run on NumPy, JAX, Torch and CuPy and can run inside ``jax.jit``
  and ``torch.compile``.

Extending
---------

To define a space, operator or functional, implement its check-free cores,
such as ``_add_core``, ``_inner_core``, ``_apply_core`` or ``_grad_core``.
The inherited public methods (``add``, ``inner``, ``apply``, ``grad``)
check their arguments and call the cores. Composites call their children's
cores directly so each object checks once. See :doc:`design/extending`.

Checks
------

Choose a ``check_level`` for each object. ``"none"`` disables checks,
``"cheap"`` checks shape and dtype, ``"standard"`` checks membership
(including Hermiticity), and ``"strict"`` adds probes. Set the default with
``sc.set_check_level`` or scope it with ``sc.use_check_level``. Validation
failures raise ``sc.SpaceValidationError``. Inside ``jax.jit`` or
``torch.compile``, ``sc.set_traced_check_level`` caps validation at a level
that defaults to ``"none"``. See :doc:`design/checking_policy`.

Where to go next
----------------

* Work through an example in :doc:`tutorials/index`.
* Read the design decisions in :doc:`design/index`.
* Look up a class or function in :doc:`api/index`.
* Check changes before upgrading in :doc:`release_notes`.
* Find contribution guidelines in :doc:`dev/index`.

SpaceCore 0.x is experimental. The API may change before 1.0.
The project uses the Apache 2.0 license.

.. toctree::
   :maxdepth: 2
   :hidden:

   tutorials/index
   design/index
   dev/index
   api/index
   release_notes
