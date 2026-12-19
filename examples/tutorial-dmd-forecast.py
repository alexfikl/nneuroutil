# SPDX-FileCopyrightText: 2026 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
import pathlib
from collections.abc import Callable
from typing import Any, NamedTuple

import array_api_compat
import numpy as np
from rich.table import Table
from scipy.integrate import solve_ivp

from nneuroutil.helpers import TicTocTimer, set_up_logging, stringify_table
from nneuroutil.typing import Array1D, Array2D

set_up_logging("INFO")
log = logging.getLogger(__name__)
rng = np.random.default_rng(seed=42)

# {{{ duffing system


delta = 0.1
alpha = 1.0
beta = 0.5


def duffing(t: float, x: Array2D[np.floating[Any]]) -> Array2D[np.floating[Any]]:
    return np.array([x[1], -delta * x[1] - alpha * x[0] - beta * x[0] ** 3])


tspan = (0.0, 20.0)
dt = 0.05

x0 = np.array([1.5, 0.0])
t = np.arange(tspan[0], tspan[1] + dt, dt)

result = solve_ivp(
    duffing,
    tspan,
    x0,
    method="RK45",
    t_eval=t,
    rtol=1.0e-10,
    atol=1.0e-12,
    max_step=dt,
)

X_ref = result.y.T
nsnapshots, ndim = X_ref.shape

log.info("Snapshot matrix: (%d, %d)", nsnapshots, ndim)

# }}}

# {{{ add noise

sigma = 0.01 * np.linalg.norm(X_ref) / np.sqrt(X_ref.size)
X_noisy = X_ref + sigma * rng.standard_normal(X_ref.shape)
X1, X2 = X_noisy[:-1], X_noisy[1:]
horizon = nsnapshots - 1

# }}}

# {{{ benchmark


class Benchmark(NamedTuple):
    x: Array2D[np.floating[Any]]
    error_forecast: float
    error_residual: float
    t_min_fit: float
    t_min_predict: float


def benchmark(
    Y1,
    Y2,
    *,
    xp: Any,
    block_until_ready: Callable[[Any], Any],
    nrepeats: int = 16,
) -> Benchmark:
    # [tutorial-jax-start]
    from nneuroutil.dmd import (
        DenseDMD,
        build_dense_dmd,
        fit_residual,
        relative_forecast_error,
    )

    def fit_dmd(
        Y1: Array2D[np.floating[Any]], Y2: Array2D[np.floating[Any]], *, xp: Any = None
    ) -> DenseDMD:
        return build_dense_dmd(Y1, Y2, method="ridge", xp=xp)

    def predict_dmd(
        model: DenseDMD, Y0: Array1D[np.floating[Any]], maxit: int
    ) -> Array2D[np.floating[Any]]:
        return model.predict(Y0, maxit, full=True)

    if array_api_compat.is_jax_namespace(xp):
        fit = jax.jit(fit_dmd, static_argnames=("xp",))
        predict = jax.jit(predict_dmd, static_argnames=("maxit",))
    else:
        fit = fit_dmd
        predict = predict_dmd

    # [tutorial-jax-end]

    # [tutorial-benchmark-start]
    ticker = TicTocTimer()

    # Fit the given snapshots using DMD
    model = fit(Y1, Y2, xp=xp)
    block_until_ready(model.A)

    # Time the fitting algorithm
    for _ in range(nrepeats):
        ticker.tic()
        tmp_model = fit(Y1, Y2, xp=xp)
        block_until_ready(tmp_model.A)
        ticker.toc()
    t_min_fit = 1.0e3 * ticker.t_min

    ticker = TicTocTimer()

    # Rollout over the original horizon to determine accuracy
    result = predict(model, Y1[0], horizon)
    block_until_ready(result)

    # Time the rollout algorithm
    for _ in range(nrepeats):
        ticker.tic()
        tmp = predict(model, Y1[0], horizon)
        block_until_ready(tmp)
        ticker.toc()
    t_min_predict = 1.0e3 * ticker.t_min

    # Compute one-step and full forecast errors
    error_residual = fit_residual(model, Y1, Y2, xp=xp).item()  # ty: ignore[missing-attribute]
    error_forecast = relative_forecast_error(model, Y1, result)[-1].item()

    # [tutorial-benchmark-end]
    return Benchmark(result, error_forecast, error_residual, t_min_fit, t_min_predict)


results = {}
results["numpy"] = benchmark(
    X1,
    X2,
    xp=array_api_compat.array_namespace(np.zeros(0)),
    block_until_ready=lambda x: None,
)

try:
    import jax
except ImportError:
    log.warning("Skipping 'jax': package is not installed.")
else:
    import jax.numpy as jnp

    from nneuroutil.interop.flax import set_jax_config

    set_jax_config()

    results["jax"] = benchmark(
        jax.device_put(X1),
        jax.device_put(X2),
        xp=array_api_compat.array_namespace(jnp.zeros(0)),
        block_until_ready=jax.block_until_ready,
    )

try:
    import torch
except ImportError:
    log.warning("Skipping 'torch': package is not installed.")
else:
    from nneuroutil.interop.torch import block_until_ready, torch_default_device

    with torch_default_device("cuda"):
        results["torch"] = benchmark(
            torch.from_numpy(X1),
            torch.from_numpy(X2),
            xp=array_api_compat.array_namespace(torch.zeros(0)),
            block_until_ready=block_until_ready,
        )

# }}}

# {{{ table

table = Table("Backend", "Residual", "Final Error", "Fit (ms)", "Predict (ms)")
for name, bench in results.items():
    table.add_row(
        name,
        f"{bench.error_residual:9.5e}",
        f"{bench.error_forecast:9.5e}",
        f"{bench.t_min_fit:9.3f}",
        f"{bench.t_min_predict:9.3f}",
    )

log.info("Benchmark:\n%s", stringify_table(table))

# }}}

# {{{ plot

from nneuroutil.helpers import on_ci

if on_ci():
    raise SystemExit(0)

try:
    import matplotlib.pyplot as mp  # ruff: ignore[unused-import]
except ImportError:
    raise SystemExit(0) from None

from nneuroutil.visualization import figure, set_plotting_defaults

dirname = pathlib.Path(__file__).parent
set_plotting_defaults()

with figure(dirname / "tutorial_dmd_forecast", overwrite=True) as fig:
    ax = fig.gca()

    X_dmd = results["numpy"].x
    ax.plot(X_ref[:, 0], X_ref[:, 1], color="k", label="Reference")
    ax.plot(X_dmd[:, 0], X_dmd[:, 1], "--", label="DMD")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$v$")
    ax.legend(loc="upper right")

with figure(dirname / "tutorial_dmd_timing", overwrite=True) as fig:
    (ax,) = fig.axes

    backends = list(results)
    x = np.arange(len(backends))
    width = 0.35

    times = np.array([r.t_min_fit for r in results.values()])
    ax.bar(x - width / 2, times, width, label="Fit")

    times = np.array([r.t_min_predict for r in results.values()])
    ax.bar(x + width / 2, times, width, label="Predict")

    ax.set_xticks(x, backends)
    ax.set_yscale("log")
    ax.set_ylabel("time [ms]")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)

# }}}
