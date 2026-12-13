"""Matplotlib plots of testbench results that can be updated in place with new results.

A TestBench describes its plots through three hooks (see :class:`~compyct.definitions.testbench.TestBench`):

- ``PLOT_NAMES``: the plots it can draw, one axes each;
- ``plot_mpl_setup_axes(axes, template, **opts)``: labels, scales, titles, grids, with no data;
- ``plot_mpl_series(result, **opts)``: the curves of a result, as :class:`PlotSeries`.

:class:`PlotUpdaterMPL` does the drawing from those: it fixes the set of curves from a template
result on a (re)draw, then updates their data in place from main and reference results.
"""
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Hashable, Mapping

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.lines import Line2D
    from numpy.typing import ArrayLike
    from compyct.definitions.testbench import Result, TestBench


class _Keep:
    def __repr__(self) -> str: return 'KEEP'

KEEP: Final = _Keep()
"""Default of :meth:`PlotUpdaterMPL.update`: leave that result as it is."""


@dataclass(frozen=True)
class PlotSeries:
    """One curve of a result, on one plot."""
    plot: str
    """Which plot (axes) it goes on, one of the testbench's PLOT_NAMES."""
    key: Hashable
    """Identity of the curve within its plot, the same across results (e.g. an inner sweep value)."""
    x: ArrayLike
    y: ArrayLike
    label: str
    """Legend text."""


REF_STYLE: Final[dict[str, Any]] = dict(linestyle='none', marker='.')
MAIN_STYLE: Final[dict[str, Any]] = dict(linestyle='-', marker='none')
REF, MAIN = 0, 1
"""Indices into the (ref, main) line pairs of :attr:`PlotUpdaterMPL.lines`."""


class PlotUpdaterMPL:
    """Draws a testbench's plots on given axes, and updates them in place.

    Each curve of the template result gets a pair of lines, one for the reference result
    (dots) and one for the main result (line), with one color per curve.  The set of curves is
    fixed when drawn: an update ignores curves not in it, and blanks curves the new result
    lacks.  If anything structural changes (the sweep, which outer value to show, ...), the
    owner calls :meth:`redraw` before the next :meth:`update`.

    Starts in autoscale mode: each update re-fits the limits of axes that autoscale (a
    testbench's setup can turn autoscaling off for an axes, e.g. a Smith chart, and it is then
    never re-fitted).  :meth:`hold_scales` keeps the current limits instead, through updates and
    redraws, until :meth:`autoscale_scales`.
    """
    def __init__(self, tbclass: type[TestBench], axes: Mapping[str, Axes], template: Result,
                 **opts):
        """
        Args:
            tbclass: The testbench class whose plot hooks to use.
            axes: Axes keyed by plot name, any subset of ``tbclass.PLOT_NAMES``.
            template: A result with the structure to plot (e.g. from ``tb.empty_result()``).
            opts: Plot options, passed to the testbench's setup and series hooks.
        """
        if bad := [p for p in axes if p not in tbclass.PLOT_NAMES]:
            raise ValueError(f"Unknown plot names {bad}; choose from {tbclass.PLOT_NAMES}")
        self.tbclass = tbclass
        self.axes: dict[str, Axes] = dict(axes)
        self.autoscale = True
        self._template = template
        self._opts: dict[str, Any] = dict(opts)
        self._results: list[Result|None] = [None, None]  # indexed by REF, MAIN
        self._lines: dict[tuple[str, Hashable], tuple[Line2D, Line2D]] = {}
        self.redraw()

    @property
    def lines(self) -> Mapping[tuple[str, Hashable], tuple[Line2D, Line2D]]:
        """The (ref, main) line pair of each curve, keyed by (plot name, series key)."""
        return MappingProxyType(self._lines)

    @property
    def opts(self) -> Mapping[str, Any]:
        return MappingProxyType(self._opts)

    def redraw(self, template: Result|None = None, **opts) -> None:
        """Clear and rebuild the plots, fixing the set of curves from the template.

        Args:
            template: A new template; None to keep the current one.
            opts: Plot options to change; the others are kept.
        """
        import numpy as np
        import matplotlib.pyplot as plt
        if template is not None:
            self._template = template
        self._opts.update(opts)
        held = {} if self.autoscale else {n: (ax.get_xlim(), ax.get_ylim())
                                          for n, ax in self.axes.items()}
        for ax in self.axes.values():
            ax.clear()
        self.tbclass.plot_mpl_setup_axes(self.axes, self._template, **self._opts)

        keys: dict[str, list[Hashable]] = {p: [] for p in self.axes}
        labels: dict[tuple[str, Hashable], str] = {}
        for s in self.tbclass.plot_mpl_series(self._template, **self._opts):
            if s.plot in keys and (s.plot, s.key) not in labels:
                keys[s.plot].append(s.key)
                labels[(s.plot, s.key)] = s.label
        self._lines = {}
        for p, ax in self.axes.items():
            colors = plt.get_cmap('viridis')(np.linspace(0, .9, max(len(keys[p]), 1)))
            for color, key in zip(colors, keys[p]):
                ref, = ax.plot([], [], color=color, **REF_STYLE)
                main, = ax.plot([], [], color=color, label=labels[(p, key)], **MAIN_STYLE)
                self._lines[(p, key)] = (ref, main)
            if keys[p]:
                ax.legend(handles=[self._lines[(p, k)][MAIN] for k in keys[p]])

        for role in (REF, MAIN):
            self._apply(role)
        for n, (xlim, ylim) in held.items():
            # auto=None: leave the axes' own autoscale setting (from the setup) as it is
            self.axes[n].set_xlim(xlim, auto=None)
            self.axes[n].set_ylim(ylim, auto=None)
        self._rescale()
        self._draw_idle()

    def update(self, result_main: Result|None|_Keep = KEEP,
               result_ref: Result|None|_Keep = KEEP) -> None:
        """Set the data of the established curves from new results; None clears that result."""
        for role, result in ((MAIN, result_main), (REF, result_ref)):
            if not isinstance(result, _Keep):
                self._results[role] = result
                self._apply(role)
        self._rescale()
        self._draw_idle()

    def hold_scales(self) -> None:
        """Keep the current axis limits through updates and redraws."""
        self.autoscale = False

    def autoscale_scales(self) -> None:
        """Re-fit axis limits now and on each update."""
        self.autoscale = True
        self._rescale()
        self._draw_idle()

    def _apply(self, role: int) -> None:
        result = self._results[role]
        series = {} if result is None else \
            {(s.plot, s.key): s for s in self.tbclass.plot_mpl_series(result, **self._opts)}
        for k, lines in self._lines.items():
            s = series.get(k)
            if s is None:
                lines[role].set_data([], [])
            else:
                lines[role].set_data(s.x, s.y)

    def _rescale(self) -> None:
        if not self.autoscale:
            return
        for ax in self.axes.values():
            if ax.get_autoscale_on():
                ax.relim()
                ax.autoscale_view()

    def _draw_idle(self) -> None:
        for fig in {id(ax.figure): ax.figure for ax in self.axes.values()}.values():
            fig.canvas.draw_idle()
