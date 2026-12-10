Context API
===========

``Context`` pairs a backend with its default dtype. Spaces, operators and
functionals store a normalized context for constructing and converting arrays.

Each bound object owns its ``check_level``. Objects with the same backend and
dtype can use different levels. Choose ``check_level="none"``, ``"cheap"``,
``"standard"`` or ``"strict"`` on the object. Use ``set_check_level`` or
``use_check_level`` for the ambient default and the exported
``spacecore.CheckLevel`` literal for annotations. See :doc:`../design/checking_policy`.

Context
-------

.. autosummary::
   :nosignatures:

   spacecore.Context

.. autoclass:: spacecore.Context
   :members:

Context helpers
---------------

.. autosummary::
   :nosignatures:

   spacecore.get_context
   spacecore.set_context
   spacecore.use_context
   spacecore.get_check_level
   spacecore.set_check_level
   spacecore.use_check_level
   spacecore.get_traced_check_level
   spacecore.set_traced_check_level
   spacecore.normalize_context
   spacecore.normalize_ops
   spacecore.resolve_context_priority
   spacecore.register_ops

* ``get_context`` reads the global default and ``set_context`` changes it.
  ``use_context`` overrides it within a block in the current thread or async task.
* ``get_check_level``, ``set_check_level`` and ``use_check_level`` control the
  default validation level for newly constructed bound objects.
* ``get_traced_check_level`` and ``set_traced_check_level`` control the cap
  on each object's checks during ``jax.jit``, ``jax.vmap`` and ``torch.compile``.
  The default ``"none"`` disables checks in traced code.

.. autofunction:: spacecore.get_context
.. autofunction:: spacecore.set_context
.. autofunction:: spacecore.use_context
.. autofunction:: spacecore.get_check_level
.. autofunction:: spacecore.set_check_level
.. autofunction:: spacecore.use_check_level
.. autofunction:: spacecore.get_traced_check_level
.. autofunction:: spacecore.set_traced_check_level
.. autofunction:: spacecore.normalize_context
.. autofunction:: spacecore.normalize_ops
.. autofunction:: spacecore.resolve_context_priority
.. autofunction:: spacecore.register_ops
