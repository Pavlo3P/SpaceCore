BackendOps Array API substrate
==============================

Use ``BackendOps`` methods such as ``ops.matmul``, ``ops.reshape`` and
``ops.eigh`` for portable code. They use the backend's Array API namespace,
``ops.xp``, which also gives direct access to backend-specific operations.

For NumPy, Torch and CuPy, ``ops.xp`` refers to ``array_api_compat.numpy``,
``.torch`` and ``.cupy``, respectively. JAX uses ``jax.numpy``. The native
modules are also available. NumPy and SciPy are ``ops.np`` and ``ops.sp``.
On CuPy those names refer to ``cupy`` and ``cupyx.scipy``, with ``ops.cp``
also available. Use ``ops.jax``, ``ops.jnp`` and ``ops.jsparse`` for JAX,
or ``ops.torch`` for Torch.

Where each method is implemented
--------------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Implementation
     - Methods
   * - Once in ``BackendOps``, through ``xp``
     - ``reshape``, ``broadcast_to``, ``stack``, ``conj``, ``real``,
       ``imag``, ``abs``, ``sign``, ``sqrt``, ``exp``, ``log``, ``where``,
       ``isfinite``, ``isnan``, ``sum``, ``mean``, ``min``, ``max``,
       ``prod``, ``sort``, ``argsort``, ``argmin``, ``argmax``, ``diag``,
       ``diagonal``, ``tril``, ``triu``, ``take``
   * - Once in ``BackendOps``, through an Array API name or ``xp.linalg``
     - ``transpose`` (``permute_dims``), ``concatenate`` (``concat``),
       ``eigh``, ``eigvalsh``, ``solve``, ``svd``, ``cholesky``, ``norm``
   * - Composed from other ops
     - ``trace`` = ``sum(diagonal(x), axis=-1)``: trailing two axes, batched
   * - Per backend (abstract in ``BackendOps``)
     - ``dense_array``, ``sparse_array``, ``sanitize_dtype``, ``assparse``,
       ``sparse_matmul``, ``allclose_sparse``, ``logsumexp``, ``ix_``,
       ``fori_loop``, ``while_loop``, ``scan``, ``cond``
   * - Per backend where semantics differ
     - ``index_set`` / ``index_add`` (in-place default; JAX overrides),
       ``vmap`` (loop default; JAX and Torch native)

``TorchOps`` overrides some ``xp``-based methods to preserve Torch
semantics, including ``matmul``, ``where``, ``concatenate``, ``diagonal``,
``sum``, ``eigh``, ``solve``, ``svd``, ``cholesky`` and ``norm``.

Backend tuning arguments
------------------------

Pass mathematical options as explicit arguments. For ``matmul``, ``eigh``,
``eigvalsh``, ``solve``, ``svd`` and ``cholesky``, put backend-specific
options in the ``backend_kwargs`` dictionary. Each method forwards them to
the library call. ``asarray`` and ``astype`` also forward extra keywords.
Access other operations through ``ops.xp`` or the native library modules.

.. code-block:: python

   import numpy as np
   from spacecore import NumpyOps

   ops = NumpyOps()
   A = ops.asarray([[2.0, 1.0], [1.0, 3.0]])

   w, V = ops.eigh(A)                                    # portable
   L = ops.cholesky(A, backend_kwargs={"upper": False})  # forwarded to xp.linalg
   X = ops.xp.linalg.matrix_power(A, 3)                  # escape hatch, not portable
   assert np.allclose(L @ L.T, A) and np.allclose(X, A @ A @ A)
