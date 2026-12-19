# SPDX-FileCopyrightText: 2026 Alexandru Fikl <alexfikl@gmail.com>
# SPDX-License-Identifier: MIT

from __future__ import annotations

import argparse
import logging
import os
import pathlib
import sys
import time
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, is_dataclass
from functools import cache
from typing import TYPE_CHECKING, Any, NamedTuple

import array_api_compat
import numpy as np

from nneuroutil.typing import Array1D, DataclassInstance

if TYPE_CHECKING:
    from types import TracebackType

    import rich.table

log = logging.getLogger(__name__)


# {{{ environment


# fmt: off
BOOLEAN_STATES = {
    1: True, "1": True, "yes": True, "true": True, "on": True, "y": True,
    0: False, "0": False, "no": False, "false": False, "off": False, "n": False,
}
# fmt: on


def get_environ_boolean(name: str) -> bool:
    value = os.environ.get(name)
    return BOOLEAN_STATES.get(value.lower(), False) if value else False


def on_ci() -> bool:
    """
    :returns: *True* if the current running system is recognized as a CI.
    """
    return (
        # NOTE: seems to be some new standard for CI?
        get_environ_boolean("CI")
        # NOTE: GitHub CI
        or os.environ.get("GITHUB_ACTIONS") is not None
        # NOTE: Gitlab CI
        or os.environ.get("CI_PROJECT_DIR") is not None
    )


@cache
def enable_test_plotting() -> bool:
    """Check if plotting is enabled.

    This is controlled by the ``NNEUROUTIL_ENABLE_TEST_PLOTTING`` environment
    variable. The name can change, so use this helper function instead, if possible.
    """

    from nneuroutil.visualization import set_plotting_defaults

    enabled = get_environ_boolean("NNEUROUTIL_ENABLE_TEST_PLOTTING")
    if enabled:
        set_plotting_defaults()

    return enabled


# }}}


# {{{ logging


NNEUROUTIL_HANDLER_NAME = "nneuroutil"


def set_up_logging(
    level: int | str | None = None,
    *,
    rich: bool = True,
) -> logging.Logger:
    """Set up logging for scripts, examples, and tests.

    A :class:`rich.logging.RichHandler` writing to ``stderr`` is installed by
    default; the ``NO_COLOR`` environment variable disables colors and
    highlighting. The ``NNEUROUTIL_LOGGING_LEVEL`` environment variable can be
    used to set a default logging level. Any handler previously installed by
    this function is replaced.

    :arg level: log level as an integer or case insensitive name (e.g. ``"INFO"``).
    :arg rich: if *False*, use a plain :class:`logging.StreamHandler` instead.
    """
    root = logging.getLogger()

    if level is None:
        level = os.environ.get("NNEUROUTIL_LOGGING_LEVEL", "INFO")

    if isinstance(level, str):
        level = getattr(logging, level.upper())

    if not isinstance(level, int):
        raise TypeError(f"'level' must be an int or str: {level!r}")

    # remove any existing handler installed by this function
    for handler in root.handlers[:]:
        if handler.get_name() == NNEUROUTIL_HANDLER_NAME:
            root.removeHandler(handler)

    if rich:
        from rich.console import Console
        from rich.highlighter import NullHighlighter
        from rich.logging import RichHandler

        no_color = "NO_COLOR" in os.environ
        handler: logging.Handler = RichHandler(
            level,
            console=Console(stderr=True, no_color=no_color),
            show_time=True,
            omit_repeated_times=False,
            show_level=True,
            show_path=True,
            highlighter=NullHighlighter() if no_color else None,
            markup=False,
        )
    else:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                datefmt="%H:%M:%S",
            )
        )

    handler.set_name(NNEUROUTIL_HANDLER_NAME)
    handler.setLevel(level)
    root.addHandler(handler)
    root.setLevel(level)

    return root


# }}}


# {{{ dataclass


def dc_asdict(dc: DataclassInstance, *, init_only: bool = True) -> dict[str, Any]:
    """
    :returns: a shallow copy of the fields in the dataclass *dc*.
    """
    if not is_dataclass(dc):
        raise TypeError("input 'dc' is not a dataclass")

    return dict(dc_items(dc, init_only=init_only))


def dc_items(
    dc: DataclassInstance, *, init_only: bool = True
) -> Iterator[tuple[str, Any]]:
    """
    :arg init_only: if *False*, all the fields of the dataclass are returned,
        even those with ``init=False``.
    :returns: tuples of the form ``(field, value)`` with the fields from the
        dataclass.
    """
    if not is_dataclass(dc):
        raise TypeError("input 'dc' is not a dataclass")

    from dataclasses import fields

    for f in fields(dc):
        if not init_only or f.init:
            yield f.name, getattr(dc, f.name)


def dc_stringify(
    dc: DataclassInstance | NamedTuple | dict[str, Any],
    header: tuple[str, str] | None = None,
) -> str:
    """Stringify a dataclass, namedtuple or dictionary in a fancy way.

    :returns: a string containing two columns with the object attributes and
        values shown in a nice way.
    """
    if is_dataclass(dc):
        assert not isinstance(dc, type)
        fields = dc_asdict(dc)
    elif isinstance(dc, tuple) and hasattr(dc, "_asdict"):  # is_namedtuple
        fields = dc._asdict()
    elif isinstance(dc, dict):
        fields = dc
    else:
        raise TypeError(f"unrecognized type: '{type(dc).__name__}'")

    width = len(max(fields, key=len))
    fmt = f"{{:{width}}} : {{}}"

    def stringify(v: Any) -> str:
        sv = repr(v)
        if len(sv) > 128:
            sv = f"{type(v).__name__}<...>"

        return sv

    instance_attrs = sorted(
        {k: stringify(v) for k, v in fields.items() if k != "name"}.items()
    )

    header_attrs = []
    if header is None:
        if not isinstance(dc, dict):
            header_attrs.append(("class", type(dc).__name__))
        if "name" in fields:
            header_attrs.append(("name", fields["name"]))
        if not header_attrs:
            header_attrs.append(("attribute", "value"))
    else:
        header_attrs.append(header)
    header_attrs.append(("-" * width, "-" * width))

    return "\n".join([
        "\t{}".format("\n\t".join(fmt.format(k, v) for k, v in header_attrs)),
        "\t{}".format("\n\t".join(fmt.format(k, v) for k, v in instance_attrs)),
    ])


# }}}


# {{{ TicTocTimer


@dataclass
class TicTocTimer:
    """A simple timer that tries to copy MATLAB's ``tic`` and ``toc`` functions.

    .. code:: python

        timer = TicTocTimer()
        timer.tic()

        # ... do some work ...

        elapsed = timer.toc()
        print(timer)

    Note that, unlike MATLAB's function, this class also remembers previous
    calls and gathers statistics. These can be shown with :meth:`stats`.
    """

    t_wall_start: float = field(default=0.0, init=False)
    t_wall: float = field(default=0.0, init=False)

    n_calls: int = field(default=0, init=False)
    t_total: float = field(default=0.0, init=False)
    t_avg: float = field(default=0.0, init=False)
    t_sqr: float = field(default=0.0, init=False)
    t_min: float = field(default=float("inf"), init=False)

    def tic(self) -> None:
        """Start the timer."""
        self.t_wall = 0.0
        self.t_wall_start = time.perf_counter()

    def toc(self) -> float:
        """Stop the timer and update internal statistics."""
        self.t_wall = time.perf_counter() - self.t_wall_start

        # statistics
        self.n_calls += 1
        self.t_total += self.t_wall

        delta0 = self.t_wall - self.t_avg
        self.t_avg += delta0 / self.n_calls
        delta1 = self.t_wall - self.t_avg
        self.t_sqr += delta0 * delta1

        self.t_min = min(self.t_min, self.t_wall)

        return self.t_wall

    def __str__(self) -> str:
        # NOTE: this matches how MATLAB shows the time from `toc`.
        return f"Elapsed time is {self.t_wall:.5f} seconds"

    def stats(self) -> str:
        """Aggregate statistics across multiple calls to :meth:`toc`."""
        import math

        # NOTE: n_calls == 0 => toc was not called yet, so stddev is zero
        #       n_calls == 1 => only one call to toc, so the stddev is zero
        t_std = math.sqrt(self.t_sqr / (self.n_calls - 1)) if self.n_calls > 1 else 0.0

        return f"avg {self.t_avg:.3f}s ± {t_std:.3f}s"

    def short(self) -> str:
        """A shorter string for the last :meth:`tic`-:meth:`toc` cycle."""
        return f"wall {self.t_wall:.5f}s"


@contextmanager
def tictoc(name: str = "timing") -> Generator[None]:
    tt = TicTocTimer()
    tt.tic()

    try:
        yield
    finally:
        tt.toc()
        log.info("%s: %s", name.upper(), tt)


# }}}


# {{{ BlockTimer


@dataclass
class BlockTimer:
    """A context manager for timing blocks of code.

    .. code:: python

        with BlockTimer("my-code-block") as bt:
            # ... do some work ...

        print(bt)
    """

    name: str = "block"
    """An identifier used to differentiate the timer."""

    t_wall_start: float = field(init=False)
    t_wall: float = field(init=False)
    """Total wall time (set after ``__exit__``), obtained from
    :func:`time.perf_counter`.
    """

    t_proc_start: float = field(init=False)
    t_proc: float = field(init=False)
    """Total process time (set after ``__exit__``), obtained from
    :func:`time.process_time`.
    """

    @property
    def t_cpu(self) -> float:
        """Total CPU time, obtained from ``t_proc / t_wall``."""
        return self.t_proc / self.t_wall

    def __enter__(self) -> BlockTimer:
        self.t_wall = self.t_proc = 0.0
        self.t_wall_start = time.perf_counter()
        self.t_proc_start = time.process_time()

        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.t_wall = time.perf_counter() - self.t_wall_start
        self.t_proc = time.process_time() - self.t_proc_start

    def __str__(self) -> str:
        import datetime

        t_wall = datetime.timedelta(seconds=round(self.t_wall))
        return f"{self.name}: {t_wall} wall, {self.t_cpu:.3f}x cpu"

    def pretty(self) -> str:
        # NOTE: this matches how MATLAB shows the time from `toc`.
        return f"[{self.name}] Elapsed time is {self.t_wall:.5f} seconds."


# }}}


# {{{


def _get_memory_usage() -> tuple[float, float]:
    try:
        import psutil
    except ImportError:
        return _get_memory_usage_from_resource()

    info = psutil.Process().memory_info()
    rss = info.rss

    # NOTE: psutil does not have a peak_rss on Unit apparently?
    peak_rss = getattr(info, "peak_wset", None)
    if peak_rss is None:
        _, peak_rss = _get_memory_usage_from_resource()

    return rss, peak_rss


def _get_memory_usage_from_resource() -> tuple[float, float]:
    try:
        # NOTE: this is only available on Unix systems
        import resource
    except ImportError:
        return 0.0, 0.0

    rss = 0.0
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "linux":
        peak_rss *= 1024.0

    return rss, peak_rss


@dataclass(frozen=True)
class MemorySnapshot:
    """A snapshot of the host memory usage at a given point in time."""

    lineno: int
    """The line number where the snapshot was taken."""
    tag: str
    """An identifier for the snapshot."""
    memory: dict[str, float]
    """A dictionary of ``label: value`` for memory usage. All values should be
    in bytes and will be transformed into human readable format on printing.
    """


class MemoryTracker:
    """Track the host memory usage of the current process.

    By default, this only tracks CPU memory usage. It is up to subclasses to
    implement GPU or TPU memory usage. For accurate memory usage, we use the
    ``psutil`` library. If this is not available, we fall back to the
    :mod:`resource` module with its own restrictions (e.g. Unix only).

    Use :meth:`add_record` to take a tagged snapshot and :meth:`as_table` (or
    ``str(tracker)``) to render all the snapshots as a table.

    """

    device: Any
    """The device on which to track memory (unused for host memory)."""
    snapshots: list[MemorySnapshot]
    """The list of recorded snapshots."""

    def __init__(self, device: Any = None) -> None:
        self.device = device
        self.snapshots = []

    def add_record(self, tag: str, *, stacklevel: int = 1) -> None:
        """Record a snapshot with the given *tag*."""
        self.snapshots.append(self.make_record(tag, stacklevel=stacklevel + 1))

    def make_record(self, tag: str, *, stacklevel: int = 1) -> MemorySnapshot:
        """Take a memory snapshot with the given *tag*.

        By default, this method adds CPU memory usage to the snapshot. Subclasses
        can add additional GPU memory usage and other metrics that are relevant.
        The current implementation adds:

        * ``RSS`` (Resident Set Size): current memory usage on the CPU side
          (requires ``psutil`` for accurate values).
        * ``Peak RSS``: maximum memory usage on the CPU.
        * ``Delta RSS``: memory added since the last snapshot.
        """
        try:
            lineno = sys._getframe(stacklevel).f_lineno
        except (AttributeError, ValueError):
            lineno = 0

        rss, peak_rss = _get_memory_usage()
        delta_rss = 0.0
        if self.snapshots:
            delta_rss = rss - self.snapshots[-1].memory["RSS"]

        return MemorySnapshot(
            lineno=lineno,
            tag=tag,
            memory={"RSS": rss, "Delta RSS": delta_rss, "Peak RSS": peak_rss},
        )

    def as_table(
        self,
        title: str = "Memory",
        header_style: str = "bold",
    ) -> rich.table.Table:
        """Build a :class:`rich.table.Table` with all the recorded snapshots."""
        from rich.table import Table

        table = Table(title=title, header_style=header_style)
        if not self.snapshots:
            return table

        table.add_column("Line", justify="left")
        table.add_column("Checkpoint")
        for label in self.snapshots[0].memory:
            table.add_column(f"{label} (MiB)", justify="right")

        for snapshot in self.snapshots:
            table.add_row(
                f"L{snapshot.lineno}",
                snapshot.tag,
                *(f"{value / 1024.0**2:.2f}" for value in snapshot.memory.values()),
            )

        return table

    def __str__(self) -> str:
        return stringify_table(self.as_table())


# }}}


# {{{ slugify


def slugify(stem: str, separator: str = "_") -> str:
    """
    :returns: an ASCII slug representing *stem*, with all the unicode cleaned up
        and all non-standard separators replaced.
    """
    import re
    import unicodedata

    stem = unicodedata.normalize("NFKD", stem)
    stem = stem.encode("ascii", "ignore").decode().lower()
    stem = re.sub(r"[^a-z0-9]+", separator, stem)
    stem = re.sub(rf"[{separator}]+", separator, stem.strip(separator))

    return stem


# }}}


# {{{ stringify_table


def stringify_table(table: rich.table.Table) -> str:
    """Stringify a rich table."""
    import io

    from rich.console import Console

    file = io.StringIO()
    console = Console(file=file)
    console.print(table)

    return str(file.getvalue())


# }}}


# {{{ FuzzyChoiceAction


def _fuzzy_choice_matcher(options: Sequence[str]) -> Callable[[str], str]:
    def match(value: str) -> str:
        matches = [o for o in options if o.startswith(value)]
        if not matches:
            raise argparse.ArgumentTypeError(
                f"invalid choice {value!r} (choose from {options})"
            )

        return matches[0]

    return match


class FuzzyChoiceAction(argparse.Action):
    """A custom action for :mod:`argparse` that handles suffix choices.

    For example, when using ``("cpu", "cuda:0", "cuda:1")`` as choices and passing
    ``--device cuda``, the action will select the first match.

    .. code:: python

        parser.add_argument(
            "--device",
            action=FuzzyChoiceAction,
            choices=("cpu", "cuda:0", "cuda:1"),
            default="cpu",
            help="the default device",
        )
    """

    def __init__(
        self,
        option_strings: Sequence[str],
        dest: str,
        choices: Iterable[Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if choices is None:
            raise ValueError(f"'choices' not provided for {type(self).__name__!r}")

        choices = list(choices)
        metavar = ",".join(choices)

        kwargs.setdefault("metavar", f"{{{metavar}}}")
        kwargs.setdefault("type", _fuzzy_choice_matcher(choices))
        super().__init__(option_strings, dest, choices=None, **kwargs)

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str | Sequence[str] | None,
        option_string: str | None = None,
    ) -> None:
        setattr(namespace, self.dest, values)


# }}}


# {{{ register dataclasses


_PENDING_JAX_REGISTER_DATACLASS = []


def register_dataclass[DataclassInstanceT: DataclassInstance](
    cls: type[DataclassInstanceT],
) -> type[DataclassInstanceT]:
    if "jax" in sys.modules:
        import jax

        jax.tree_util.register_dataclass(cls)
    else:
        _PENDING_JAX_REGISTER_DATACLASS.append(cls)

    # TODO: Anyone else need to register dataclasses?

    return cls


# }}}


# {{{ spectrum_error


def spectrum_error(
    eig_a: Array1D[np.inexact[Any]],
    eig_b: Array1D[np.inexact[Any]],
    *,
    xp: Any | None = None,
) -> float:
    if xp is None:
        xp = array_api_compat.array_namespace(eig_a, eig_b)

    from scipy.optimize import linear_sum_assignment

    M = xp.abs(eig_a[:, None] - eig_b[None, :])
    row, col = linear_sum_assignment(M)

    return xp.linalg.norm(eig_a[row] - eig_b[col]) / xp.linalg.norm(eig_b)


# }}}


# {{{ to_real + to_complex


_REAL_TO_COMPLEX_DTYPE = {
    np.dtype(np.float32): np.dtype(np.complex64),
    np.dtype(np.float64): np.dtype(np.complex128),
    np.dtype(np.longdouble): np.dtype(np.clongdouble),
}
_COMPLEX_TO_REAL_DTYPE = {v: k for k, v in _REAL_TO_COMPLEX_DTYPE.items()}


def to_real(dtype: Any) -> np.dtype[np.floating[Any]]:
    dtype = np.dtype(dtype)
    if dtype.kind == "f":
        return dtype

    try:
        return _COMPLEX_TO_REAL_DTYPE[dtype]  # ty: ignore[invalid-argument-type]
    except KeyError:
        raise TypeError(f"no real counterpart for dtype {dtype!r}") from None


def to_complex(dtype: Any) -> np.dtype[np.complexfloating[Any]]:
    dtype = np.dtype(dtype)
    if dtype.kind == "c":
        return dtype  # ty: ignore[invalid-explicit-return]

    try:
        return _REAL_TO_COMPLEX_DTYPE[dtype]
    except KeyError:
        raise TypeError(f"no complex counterpart for dtype {dtype!r}") from None


# }}}


# {{{ calculate_gain

# NOTE: function name matches torch.nn.init.calculate_gain


def calculate_gain(nonlinearity: str, **kwargs: float) -> float:
    """Calculate the recommended gain for the given *nonlinearity* function.

    The gain is the variance multiplier ``1 / E[f(y) ** 2]`` for an input ``y``
    with zero mean and unit variance. Note that
    :func:`torch.nn.init.calculate_gain` uses a standard-deviation multiplier
    instead.

    See :ref:`notes-initializers` for the values of the gain for custom
    functions. This also accepts all the activations mentioned in
    :func:`torch.nn.init.calculate_gain` for completeness.

    .. warning::

        Most of the activation functions used here are not homogeneous. Therefore,
        the computed gains are only valid under the stated assumptions, i.e.
        the inputs are unit variance Gaussian, etc.
    """
    import math

    if nonlinearity == "quadratic":
        scale = 1.0 / 3.0
    elif nonlinearity == "blended_quadratic":
        alpha = kwargs.get("alpha", 0.5)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"'alpha' must be in [0, 1] for '{nonlinearity}': {alpha}")

        scale = 1.0 / (alpha**2 + 3.0 * (1.0 - alpha) ** 2)
    elif nonlinearity == "siren":
        omega = kwargs.get("omega", 1.0)
        if omega <= 0.0:
            raise ValueError(f"'omega' must be positive for '{nonlinearity}': {omega}")

        # E[sin^2(omega y)] = (1 - exp(-2 omega^2)) / 2 for y ~ N(0, 1)
        scale = 2.0 / -math.expm1(-2.0 * omega * omega)
    elif nonlinearity == "cquadratic":
        scale = 1.0 / 2.0
    elif nonlinearity == "cblended_quadratic":
        alpha = kwargs.get("alpha", 0.5)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"'alpha' must be in [0, 1] for '{nonlinearity}': {alpha}")

        scale = 1.0 / (alpha**2 + 2.0 * (1.0 - alpha) ** 2)
    elif nonlinearity == "clog":
        # NOTE: this was evaluated numerically, will need to work on it
        scale = 2.353051
    elif nonlinearity == "cexp":
        scale = 1.0 / (
            math.sqrt(math.pi)
            * (math.e * math.erfc(-1) - math.exp(0.25) * math.erfc(-0.5))
        )
    elif nonlinearity == "modrelu":
        b = kwargs.get("b", 0.0)

        if b >= 0:
            scale = 1.0 / (1.0 + b * math.sqrt(math.pi) + b**2)
        else:
            scale = 1.0 / (math.exp(-(b**2)) + b * math.sqrt(math.pi) * math.erfc(-b))
    elif nonlinearity == "leaky_modrelu":
        b = kwargs.get("b", 0.0)
        alpha = kwargs.get("alpha", 0.1)

        if b >= 0:
            scale = 1.0 / (1 + b * math.sqrt(math.pi) + b**2)
        else:
            scale0 = math.exp(-(b**2)) + b * math.sqrt(math.pi) * math.erfc(-b)
            scale = 1.0 / (alpha**2 * (1 - (b**2 + 1) * math.exp(-(b**2))) + scale0)
    elif nonlinearity == "ccardioid":
        scale = 8.0 / 3.0
    elif nonlinearity == "zrelu":
        scale = 4.0
    else:  # ruff: ignore[collapsible-else-if]
        # NOTE: https://docs.pytorch.org/docs/2.12/nn.init.html
        if nonlinearity in {"linear", "identity"}:  # ruff: ignore[if-with-identical-branches]
            scale = 1.0
        elif nonlinearity in {"conv1d", "conv2d", "conv3d"}:
            scale = 1.0
        elif nonlinearity == "sigmoid":
            # NOTE: 1 / E[sigmoid(y)^2] for y ~ N(0, 1), evaluated numerically
            scale = 3.408560
        elif nonlinearity == "tanh":
            # NOTE: 1 / E[tanh(y)^2] for y ~ N(0, 1), evaluated numerically
            scale = 2.536175
        elif nonlinearity == "relu":
            scale = 2.0
        elif nonlinearity == "leaky_relu":
            # NOTE: this uses the default value from torch and flax
            alpha = kwargs.get("alpha", 0.01)
            scale = 2.0 / (1.0 + alpha**2)
        elif nonlinearity == "gelu":
            scale = 6.0 * math.pi / (2.0 * math.pi + math.sqrt(3.0))
        elif nonlinearity == "silu":
            # NOTE: 1 / E[silu(y)^2] for y ~ N(0, 1), evaluated numerically
            scale = 2.810761
        elif nonlinearity == "selu":
            # NOTE: E[selu(y)^2] = 1 for the standard SELU constants
            scale = 1.0
        else:
            raise ValueError(f"unknown nonlinearity: {nonlinearity}")

    return scale


# }}}


# {{{ find_git_revision


def find_git_revision(root: str | os.PathLike[str]) -> str | None:
    """Find the Git revision at the given *root*, if it exists.

    :arg root: path to the root of a Git repository, i.e. a directory that
        contains a ``.git`` subdirectory.
    :returns: the full ``HEAD`` commit hash, or *None* if *root* is not a Git
        repository or the ``git`` executable cannot be found.
    """
    from warnings import warn

    root = pathlib.Path(root).expanduser().resolve()
    if not (root / ".git").exists():
        return None

    # construct minimal environment -- stolen from
    # https://github.com/numpy/numpy/blob/055ce3e90b50b5f9ef8cf1b8641c42e391f10735/setup.py#L70-L92
    env: dict[str, str] = {}
    for k in ["SYSTEMROOT", "PATH", "HOME"]:
        if (v := os.environ.get(k)) is not None:
            env[k] = v

    # LANGUAGE is used on win32
    env["LANGUAGE"] = "C"
    env["LANG"] = "C"
    env["LC_ALL"] = "C"

    import shutil

    git = shutil.which("git")
    if git is None:
        warn("unable to find git executable", stacklevel=1)
        return None

    from subprocess import PIPE, STDOUT, Popen  # ruff: ignore[suspicious-subprocess-import]

    p = Popen(  # ruff: ignore[subprocess-without-shell-equals-true]
        [git, "rev-parse", "HEAD"],
        shell=False,
        stdin=PIPE,
        stdout=PIPE,
        stderr=STDOUT,
        close_fds=True,
        cwd=root,
        env=env,
    )
    (git_rev, _) = p.communicate()
    git_rev = git_rev.decode().rstrip()

    retcode = p.returncode
    assert retcode is not None

    if retcode != 0:
        warn(f"unable to find git revision in '{root}'", stacklevel=1)
        return None

    return git_rev


# }}}


# {{{ machine


class MachineInfo(NamedTuple):
    """Information about the machine and environment a checkpoint was created in."""

    timestamp: str
    """A timestamp (in ISO 8601 format) of when the information was collected."""
    hostname: str
    """The name of the machine on which the code is running."""
    platform: str
    """A description of the platform, as given by :func:`platform.platform`."""
    python: str
    """The version of the Python interpreter, as given by :data:`sys.version`."""
    git_rev: str | None
    """The Git revision of the code, if it can be determined, see
    :func:`find_git_revision`.
    """

    def pretty(self) -> str:
        """Format the information as a human-readable string."""
        info = {
            name: "<unknown>" if value is None else value
            for name, value in self._asdict().items()
        }
        width = max(map(len, info))

        return "\n".join(
            f"{name:<{width}} : {' '.join(str(value).split())}"
            for name, value in info.items()
        )


def machine_info(root: str | os.PathLike[str] | None = None) -> MachineInfo:
    """Collect information about the machine on which the code is running.

    :arg root: path to the root of a Git repository, used to determine the
        current Git revision with :func:`find_git_revision`.
    """
    import datetime
    import platform

    if root is None:
        root = pathlib.Path.cwd()
    else:
        root = pathlib.Path(root).expanduser().resolve()

    for path in (root, *root.parents):
        if (path / ".git").exists():
            root = path
            break

    return MachineInfo(
        timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
        hostname=platform.node(),
        platform=platform.platform(),
        python=sys.version,
        git_rev=find_git_revision(root),
    )


# }}}
