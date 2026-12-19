Tutorials
=========

DMD Forecasting Across Backends
-------------------------------

Dynamic mode decomposition (DMD) fits a linear operator :math:`A` to pairs of
snapshots :math:`Y_1` and :math:`Y_2` such that :math:`Y_2 \approx A Y_1`.
Once fitted, the operator can be used to forecast the state forward in time.
This tutorial applies DMD to the two-dimensional Duffing oscillator

.. math::

    \begin{cases}
    \dot{x} = v, \\
    \dot{v} = -\delta v - \alpha x - \beta x^3, \\
    \end{cases}

with :math:`\delta = 0.1`, :math:`\alpha = 1.0`, and :math:`\beta = 0.5`. We
integrate the reference trajectory from :math:`(x, v) = (1.5, 0)` over
:math:`t \in [0, 20]` with step :math:`\Delta t = 0.05`. To make it more
interesting for the DMD fit, we add 1% Gaussian noise to the snapshots. DMD is
then fitted to these consecutive snapshots using the ridge method implemented
by :func:`nneuroutil.dmd.build_dense_dmd`.

Basic Usage
~~~~~~~~~~~

Given the noisy snapshot matrix ``X_noisy`` of shape ``(nsnapshots, 2)``, we can
fit a DMD model and forecast forward with

.. code-block:: python

    from nneuroutil.dmd import build_dense_dmd

    model = build_dense_dmd(X_noisy, method="ridge")
    forecast = model.predict(X_noisy[0], nsnapshots - 1, full=True)

When the second snapshot matrix is omitted, ``build_dense_dmd`` forms it from
consecutive rows of ``X_noisy``. The ``full=True`` argument returns the initial
state together with all intermediate forecast states.

This is all the code you need if your data is already on the right backend.
In the following, we will look at how the same code works across backends.
This is mainly achieved through the `Array API Standard
<https://data-apis.org/array-api/latest/>`__ and the `array-api-compat
<https://github.com/data-apis/array-api-compat>`__ helper library that
handles any additional small differences.

DMD Across Backends
~~~~~~~~~~~~~~~~~~~

We will showcase the following backends with different features:

* `NumPy <https://numpy.org/>`__ (version 2.5.5): provides the reference CPU implementation.
* `JAX <https://docs.jax.dev/en/latest/>`__ (version 0.12.1): provides a second CPU implementation
  with JIT (Just-In-Time) capabilities.
* `PyTorch <https://pytorch.org/>`__ (version 2.15.0): provides a GPU implementation.

For reference, this example was run on ``nneuroutil`` version 0.2.0 and an **AMD
Ryzen AI 9 HX 370** CPU with a **Radeon 890M** integrated GPU (gfx1150, with ROCm
10.2). To see how the code behaves over these backends, we set up a little
benchmark.

The benchmark uses the previous functions to perform the DMD fit and rollout.
Using the JIT with JAX requires a bit of setup through :func:`jax.jit`. The
code below creates the needed wrappers that can then be cleanly jitted.

.. literalinclude:: ../examples/tutorial-dmd-forecast.py
    :language: python
    :start-after: [tutorial-jax-start]
    :end-before: [tutorial-jax-end]
    :dedent: 4
    :linenos:

The benchmark then proceeds as follows. We use the ``block_until_ready`` function
to ensure that computations are synchronized at that point and the timings are
accurate. This is needed for asynchronous backends such as JAX and PyTorch,
while the NumPy implementation is synchronous.

.. literalinclude:: ../examples/tutorial-dmd-forecast.py
    :language: python
    :start-after: [tutorial-benchmark-start]
    :end-before: [tutorial-benchmark-end]
    :dedent: 4
    :linenos:

Inside the benchmark, all the ``nneuroutil`` algorithms run without any knowledge
of the backend itself and without any changes. The only backend-specific part of
the benchmark is wrapping the functions with :func:`jax.jit`, which cannot be
avoided. The complete script, including the backend setup, is available at
:download:`examples/tutorial-dmd-forecast.py
<../examples/tutorial-dmd-forecast.py>`.

Forecasting Performance
~~~~~~~~~~~~~~~~~~~~~~~

All available backends produce the same fit residual and final forecast error
up to floating-point precision. The phase portrait below compares the reference
trajectory with the NumPy DMD results.

.. figure:: _static/tutorial_dmd_forecast.svg
    :width: 75%
    :align: center
    :alt: Phase portrait comparing the reference Duffing trajectory with the
        DMD forecast.

    Phase portrait of the reference Duffing trajectory and the DMD forecast.

The DMD forecast follows the reference trajectory closely despite being fitted
to noisy snapshots. The next plot compares the minimum fit and prediction times
for each backend.

.. figure:: _static/tutorial_dmd_timing.svg
    :width: 75%
    :align: center
    :alt: Grouped bar chart of minimum fit and prediction times for each
        backend on a logarithmic scale.

    Minimum fit and prediction times for each backend.

The timing values are illustrative rather than a tight performance benchmark.
However, we can see that the backends behave more or less how we would expect:

* The jitted JAX backend is faster than the standard NumPy backend.
* The GPU backend is actually slower than both, since the small two-dimensional
  problem we have set up here is mainly dominated by kernel launch overhead.
