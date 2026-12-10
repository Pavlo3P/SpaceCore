Backend API
===========

Spaces, operators, functionals and solvers call their backend for numerical
operations. Choose a backend when you construct the context.

Backend families
----------------

.. autosummary::
   :nosignatures:

   spacecore.backend.BackendOps
   spacecore.backend.NumpyOps
   spacecore.backend.JaxOps
   spacecore.backend.TorchOps

SpaceCore always exports ``NumpyOps``. It exports ``JaxOps``, ``TorchOps``
and ``CuPyOps`` when the corresponding package is installed.

Choosing a backend
------------------

Pass the backend and default dtype to ``Context``.

.. code-block:: python

   import numpy as np
   import spacecore as sc

   ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)

All backends use the same abstract operations and the same space and operator
model. Dtype defaults, optional packages, device placement, sparse support,
tracing and autograd behavior depend on the backend.

Array types and editor hints
----------------------------

A concrete backend returns its native dense arrays, including when you pass
that backend to a context explicitly.

.. code-block:: python

   ops = sc.NumpyOps()
   x = ops.asarray([1.0, 2.0])       # numpy.typing.NDArray[Any]
   y = ops.sqrt(x)                  # numpy.typing.NDArray[Any]
   ctx = sc.Context(ops)
   z = ctx.asarray([3.0, 4.0])      # numpy.typing.NDArray[Any]
   z.astype(np.float32)             # native NumPy completions

``JaxOps`` returns ``jax.Array`` and ``TorchOps`` returns ``torch.Tensor``.
The SpaceCore wheel includes the typing metadata. Install the backend in the
Python environment your editor uses to see its native completions.

Use ``BackendOps`` and ``DenseArray`` for portable code. A heterogeneous
``list[BackendOps]`` exposes the common array protocol. So does a context
resolved from a string or from ambient state, because the registry can map
the name to a different type at runtime. Spaces, operators, CuPy results and
sparse results expose their portable representations.

The annotations identify the array family. Space checks handle exact shape,
dtype, device, sparse layout and gradient state at runtime.
``spacecore.ArrayLike`` requires array metadata. Python lists qualify under
NumPy's ``ArrayLike`` but lack that metadata. Constructors such as
``ops.asarray`` accept lists separately.

Autodoc
-------

.. autoclass:: spacecore.backend.BackendOps
   :members:

.. autoclass:: spacecore.backend.NumpyOps
   :members:
   :inherited-members:

.. autoclass:: spacecore.backend.JaxOps
   :members:
   :inherited-members:

.. autoclass:: spacecore.backend.TorchOps
   :members:
   :inherited-members:

