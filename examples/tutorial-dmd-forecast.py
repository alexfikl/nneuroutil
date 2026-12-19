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
    error_residual: float
    error_forecast: Array1D[np.floating[Any]]
    t_min_build: float
    t_min_predict: float


def benchmark(
    xp: Any,
    *,
    block_until_ready: Callable[[Array2D[np.floating[Any]]], None],
    nrepeats: int = 16,
) -> Benchmark:

    from nneuroutil.dmd import build_dense_dmd, fit_residual, relative_forecast_error

    ticker = TicTocTimer()

    Y1 = xp.asarray(X1)
    Y2 = xp.asarray(X2)
    model = build_dense_dmd(Y1, Y2, method="ridge", xp=xp)

    for _ in range(nrepeats):
        ticker.tic()
        tmp_model = build_dense_dmd(Y1, Y2, method="ridge", xp=xp)
        block_until_ready(tmp_model.A)
        ticker.toc()
    t_min_build = 1.0e3 * ticker.t_min

    ticker = TicTocTimer()
    result = model.predict(Y1[0], horizon, full=True)

    for _ in range(nrepeats):
        ticker.tic()
        tmp = model.predict(Y1[0], horizon, full=True)
        block_until_ready(tmp)
        ticker.toc()
    t_min_predict = 1.0e3 * ticker.t_min

    error_residual = np.asarray(fit_residual(model, Y1, Y2, xp=xp)).item()
    error_forecast = np.asarray(relative_forecast_error(model, Y1, result))

    return Benchmark(result, error_residual, error_forecast, t_min_build, t_min_predict)


results = {}
results["numpy"] = benchmark(
    array_api_compat.array_namespace(np.zeros(0)),
    block_until_ready=lambda x: None,
)

try:
    import jax
except ImportError:
    log.warning("Skipping 'jax': package is not installed.")
else:
    import jax.numpy as jnp

    results["jax"] = benchmark(
        array_api_compat.array_namespace(jnp.zeros(0)),
        block_until_ready=lambda x: None if x is None else jax.block_until_ready(x),
    )

try:
    import torch
except ImportError:
    log.warning("Skipping 'torch': package is not installed.")
else:
    results["torch"] = benchmark(
        array_api_compat.array_namespace(torch.zeros(0)),
        block_until_ready=lambda x: (
            None
            if x is None
            else (torch.cuda.synchronize(x.device) if x.device.type == "cuda" else None)
        ),
    )

# }}}

# {{{ table

table = Table("backend", "fit residual", "final error", "fit [ms]", "forecast [ms]")
for name, bench in results.items():
    table.add_row(
        name,
        f"{bench.error_residual:9.5e}",
        f"{bench.error_forecast[-1]:9.5e}",
        f"{bench.t_min_build:9.3f}",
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

    times = np.array([r.t_min_build for r in results.values()])
    ax.bar(x - width / 2, times, width, label="Fit")

    times = np.array([r.t_min_predict for r in results.values()])
    ax.bar(x + width / 2, times, width, label="Predict")

    ax.set_xticks(x, backends)
    ax.set_yscale("log")
    ax.set_ylabel("time [ms]")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)

# }}}
