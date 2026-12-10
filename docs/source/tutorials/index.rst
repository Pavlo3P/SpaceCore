Tutorials
=========

The first four tutorials cover the foundations. The worked examples build
on them. Each page gives its prerequisites, explains the mathematical choices
and ends with checks and a small experiment. Unless a tutorial specifies
otherwise, its arrays use real float64 values.

Run the examples
----------------

Check out the version you want to use. Create an environment with Python
3.11 or newer and install SpaceCore with its documentation tools.

.. code-block:: console

   python -m venv .venv
   source .venv/bin/activate
   python -m pip install -e ".[docs]"

On Windows, activate the environment with ``.venv\Scripts\activate``. The docs
extra includes Matplotlib for the plots. Run a page's Python blocks in order
in a fresh session or notebook. The examples use NumPy. Tutorial 1 also
compares JAX when it is installed. To run that comparison, use
``python -m pip install -e ".[jax]"``.

The examples use the API from this checkout. If an installed release behaves
differently, check ``spacecore.__version__``. Use the stated numerical
tolerances. Iteration counts, timings and the last printed digits can vary.
The tutorial loops use NumPy for plotting and diagnostics, so the operators'
backend support alone does not make the loops JIT-ready.

Run the examples and their assertions without opening plot windows with the
following command.

.. code-block:: console

   python scripts/check_tutorials.py

Choose a path
-------------

Start with tutorials 1 through 4 in order. Continue to 5 for inverse
problems, 6 or 7 for smooth constrained optimisation, or 8 for primal-dual
methods. Read 9 once you can build and check an operator expression.

Foundations
-----------

* In :doc:`01_backend_and_context`, run one routine in NumPy and JAX and choose
  check levels. The example explains why the backend belongs in an explicit ``Context``.
* In :doc:`02_linear_algebra`, equip spaces with geometry, define an operator
  :math:`A:X\to Y` and solve a system with conjugate gradients.
* In :doc:`03_functionals`, use a scalar objective and its metric gradient
  for gradient descent.
* In :doc:`04_tree_spaces`, solve a block system with a structured unknown
  using block operators on a ``TreeSpace``.

Worked examples
---------------

* Solve a weighted inverse problem with metric adjoints in :doc:`05_weighted_tikhonov`.
* Implement marginalisation as a matrix-free operator and use named dual
  potentials, functional pullbacks and gradient ascent in :doc:`06_optimal_transport`.
* Run Riemannian gradient descent in an operator-defined non-Euclidean geometry
  in :doc:`07_manifold_descent`.
* Use a Jordan-cone projection in a primal-dual solver for a conic program
  in :doc:`08_pdhg_conic_program`.

Performance and internals
-------------------------

Combine operators lazily and fuse the expression explicitly with ``fuse()``
in :doc:`09_kernels_and_fusion`.

.. toctree::
   :hidden:
   :maxdepth: 1

   01_backend_and_context
   02_linear_algebra
   03_functionals
   04_tree_spaces
   05_weighted_tikhonov
   06_optimal_transport
   07_manifold_descent
   08_pdhg_conic_program
   09_kernels_and_fusion
