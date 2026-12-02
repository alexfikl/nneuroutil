nneuroutil 0.2.0 (December 2, 2026)
-----------------------------------

Dependencies
^^^^^^^^^^^^

* Added official support for Python 3.15.
* Bumped minimum Python version to 3.12. This also means we now require at
  least PyTorch v2.5.

Features
^^^^^^^^

* Add a complex autograd-safe ``sign`` function.
* Refactor activation functions. They now follow the functional ``flax`` style
  with thin wrappers when necessary.
* Add generic zero-copy ``view_as_real`` and ``view_as_complex`` functions.
* More efficient ``ComplexLinear`` layer when data is interleaved
  (one less GEMM).
* Add a general `RandomGenerator` interface that mostly follows the stateless
  ``jax`` design. This just supports the few things we require.
* Add SIREN activation (just a sine).
* Add gains for all supported activations: ``tanh``, ``silu``, etc.
* Reduce peak memory usage in ``dmd`` and ``dmdc`` functions. Also remove
  temporaries early, if possible.

nneuroutil 0.1.0 (October 24, 2026)
-----------------------------------

This is the first official release of the project. It currently contains some
minimal helpers and is intentionally small in scope.

All functionality is based on the `Array API <https://data-apis.org/array-api>`__,
so all algorithms work across different backends. Only ``numpy``, ``jax`` and
``torch`` are actively tested at the moment.

Features
^^^^^^^^

* Support for basic classifiers: ``LDA``, ``SVM``.
* Support for basic DMD methods: classic DMD, EDMD, Forward-Backward DMD,
  total least-squares de-biasing. classic DMDc, symmetric DMDc.
* Timeseries focused data loaders: ``SlicedDataLoader``, ``SlidingWindowDataset``.
* Basic scores: DICE, F1, IoU, volumetric similarity.
* Basic thresholding: Otsu's Method.
* Complex activation functions: modReLU, LeakyModReLU, Cardioid, zReLU, phase
  preserving ``log`` and ``exp``, etc.
* Custom Kaiming initializers for all new activations functions.
* Custom layers: ``ComplexLinear``, ``SymmetricLinear``, etc.
