# SPDX-FileCopyrightText: 2026 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
import pathlib
import time
from collections.abc import Callable
from functools import partial
from typing import Any

import array_api_compat
import numpy as np
from rich.table import Table
from scipy.integrate import solve_ivp

from nneuroutil import dmd
from nneuroutil.helpers import set_up_logging, stringify_table
from nneuroutil.typing import Array2D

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

X = result.y.T
nsnapshots, ndim = X.shape

log.info("Snapshot matrix: (%d, %d)", nsnapshots, ndim)

# }}}

# {{{ add noise

sigma = 0.01 * np.linalg.norm(X) / np.sqrt(X.size)
X_noisy = X + sigma * rng.standard_normal(X.shape)
X1, X2 = X_noisy[:-1], X_noisy[1:]
horizon = nsnapshots - 1

# }}}

# {{{ benchmark


def make_backends() -> list[
    tuple[str, Any, Callable[[Any], Any], Callable[[Any], None] | None]
]:
    backends: list[
        tuple[str, Any, Callable[[Any], Any], Callable[[Any], None] | None]
    ] = []

    xp = array_api_compat.array_namespace(np.empty(0, dtype=np.float64))
    backends.append((
        "numpy",
        xp,
        lambda x: np.asarray(x, dtype=np.float64),
        None,
    ))

    try:
        import jax
        import jax.numpy as jnp
    except ImportError:
        log.warning("Skipping 'jax': package is not installed.")
    else:
        from nneuroutil.interop.flax import set_jax_config

        set_jax_config(platform="cpu")
        xp = array_api_compat.array_namespace(jnp.empty(0, dtype=jnp.float64))

        def sync_jax(result: Any) -> None:
            if hasattr(result, "A"):
                result = result.A

            jax.block_until_ready(result)

        backends.append((
            "jax",
            xp,
            lambda x: jnp.asarray(x, dtype=jnp.float64),
            sync_jax,
        ))

    try:
        import torch
    except ImportError:
        log.warning("Skipping 'torch': package is not installed.")
    else:
        xp = array_api_compat.array_namespace(torch.empty(0, dtype=torch.float64))

        def sync_torch(result: Any) -> None:
            if hasattr(result, "A"):
                result = result.A

            if isinstance(result, torch.Tensor) and result.device.type == "cuda":
                torch.cuda.synchronize(result.device)

        backends.append((
            "torch",
            xp,
            lambda x: torch.as_tensor(x, dtype=torch.float64, device="cpu"),
            sync_torch,
        ))

    return backends


def fit_model(X1: Any, X2: Any, *, xp: Any) -> Any:
    return dmd.build_dense_dmd(X1, X2, method="ridge", xp=xp)


def predict_model(model: Any, x0: Any, maxit: int) -> Any:
    return model.predict(x0, maxit, full=True)


def benchmark(
    fn: Callable[[], Any],
    *,
    repeats: int,
    sync: Callable[[Any], None] | None = None,
) -> tuple[Any, float]:
    result = fn()
    if sync is not None:
        sync(result)

    timings = np.empty(repeats)
    for i in range(repeats):
        start = time.perf_counter()
        result = fn()
        if sync is not None:
            sync(result)

        timings[i] = time.perf_counter() - start

    return result, float(np.median(timings))


repeats = 20

forecasts: dict[str, np.ndarray] = {}
errors: dict[str, np.ndarray] = {}
fit_times: dict[str, float] = {}
forecast_times: dict[str, float] = {}

table = Table("backend", "fit residual", "final error", "fit [ms]", "forecast [ms]")
for backend in backends:
    X1_b = convert(X1)
    X2_b = convert(X2)
    x0_b = convert(X[0])

    model, fit_time = benchmark(
        partial(fit_model, X1_b, X2_b, xp=xp),
        repeats=repeats,
        sync=sync,
    )
    pred_b, forecast_time = benchmark(
        partial(predict_model, model, x0_b, horizon),
        repeats=repeats,
        sync=sync,
    )

    fit_resid = float(dmd.fit_residual(model, X1_b, X2_b))
    pred = np.asarray(pred_b)
    error = np.asarray(
        dmd.relative_forecast_error(model, convert(X), pred_b),
    )

    forecasts[name] = pred
    errors[name] = error
    fit_times[name] = fit_time
    forecast_times[name] = forecast_time

    table.add_row(
        name,
        f"{fit_resid:9.5e}",
        f"{float(error[-1]):9.5e}",
        f"{1.0e3 * fit_time:9.3f}",
        f"{1.0e3 * forecast_time:9.3f}",
    )

log.info("Benchmark (CPU, median of %d runs):\n%s", repeats, stringify_table(table))

reference_forecast = forecasts["numpy"]
for name, forecast in forecasts.items():
    if name == "numpy":
        continue

    diff = np.linalg.norm(forecast - reference_forecast) / np.linalg.norm(
        reference_forecast
    )
    log.info("'%s' forecast differs from 'numpy' by %.3e", name, diff)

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

with figure(dirname / "tutorial_dmd_forecast", figsize=(18, 6), overwrite=True) as fig:
    ax = fig.gca()

    ax.plot(X[:, 0], X[:, 1], color="k", label="Reference")
    ax.plot(reference_forecast[:, 0], reference_forecast[:, 1], "--", label="DMD")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$v$")
    ax.legend(loc="upper right")

with figure(
    dirname / "tutorial_dmd_timing",
    nrows=1,
    ncols=2,
    figsize=(12, 5),
    overwrite=True,
) as fig:
    ax1, ax2 = fig.axes

    names = list(fit_times)
    x = np.arange(len(names))

    ax1.bar(x, [1.0e3 * fit_times[n] for n in names])
    ax1.set_xticks(x, names)
    ax1.set_ylabel("time [ms]")
    ax1.set_title("fit")
    ax1.grid(axis="x", visible=False)

    ax2.bar(x, [1.0e3 * forecast_times[n] for n in names])
    ax2.set_xticks(x, names)
    ax2.set_ylabel("time [ms]")
    ax2.set_title("forecast")
    ax2.grid(axis="x", visible=False)

# }}}
