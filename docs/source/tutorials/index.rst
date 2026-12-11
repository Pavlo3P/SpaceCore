Tutorials
=========

Each page sets up one problem as it is written on paper, solves it with a short
loop and checks the answer against an independent computation. Unless a tutorial specifies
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
in a fresh session or notebook. The examples use NumPy.

The examples use the API from this checkout. If an installed release behaves
differently, check ``spacecore.__version__``. Use the stated numerical
tolerances. Iteration counts, timings and the last printed digits can vary.
Tutorial 4 shows how to make a loop JIT-ready; the other pages use NumPy.

Run the examples and their assertions without opening plot windows with the
following command.

.. code-block:: console

   python scripts/check_tutorials.py

Choose a path
-------------

Read :doc:`01_getting_started` first. Every later page assumes it and is
otherwise independent.

* :doc:`01_getting_started` sets up a problem as it is written on paper, with a space,
  an operator and two functionals, and solves it with a proximal gradient loop.
* :doc:`02_geometry` puts a noise model into the metric of a space. Adjoints, gradients and
  the solver follow the new inner product without changes to the loop.
* :doc:`03_structured_unknowns` puts several unknowns in one ``TreeSpace`` and solves a
  block system with block operators.
* :doc:`04_compiled` writes one solver loop and runs it on NumPy, under ``jax.jit`` and
  under ``torch.compile``, then compares its time with a plain-array loop.
* :doc:`05_duality_and_constraints` writes a primal-dual method from proximal maps and
  adjoints, and handles constraints through their projections.
* :doc:`06_low_rank_maxcut` solves a semidefinite relaxation for a factor of the matrix,
  certifies the answer with a dual matrix and rounds it to a cut.

.. toctree::
   :hidden:
   :maxdepth: 1

   01_getting_started
   02_geometry
   03_structured_unknowns
   04_compiled
   05_duality_and_constraints
   06_low_rank_maxcut
