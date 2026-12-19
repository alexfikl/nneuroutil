Installation
============

``nneuroutil`` requires Python 3.12 or newer. You can directly install
``nneuroutil`` from PyPI with ``pip`` or ``uv``:

.. code-block:: bash

    pip install nneuroutil
    uv add nneuroutil

Optional dependencies are available as extras:

.. code-block:: bash

    pip install "nneuroutil[jax]"            # JAX / Flax interop
    pip install "nneuroutil[torch]"          # PyTorch interop
    pip install "nneuroutil[visualization]"  # Plotting helpers (matplotlib, etc)

Building from Source
--------------------

This library uses `hatchling <https://hatch.pypa.io/latest/>`__ for its
build system. To build wheels and source distributions with ``uv``, run

.. code-block:: bash

    uv build

This will create the source distribution and wheel in a ``dist`` directory that
you can use or distribute.

Development
-----------

For development, create a virtual environment with ``uv`` and activate it:

.. code-block:: bash

    uv venv
    source .venv/bin/activate

Then, install the project in *editable mode*:

.. code-block:: bash

    uv pip install --verbose --no-build-isolation --editable .

This will allow running the tests directly, building the documentation, and all
sorts of other things useful when working on the library. This is all very
standard and explained in the `official Python packaging guides
<https://packaging.python.org/en/latest/>`__, which you should consult if any of
these terms are confusing.

When running on the CI, the dependencies are pinned to specific versions to
avoid unexpected failures due to new releases. The pinned versions can be found
in ``.ci/requirements-test.txt``.
