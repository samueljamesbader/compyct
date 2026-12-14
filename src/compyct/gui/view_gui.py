"""Qt window for a FittingView: model parameters on the left, testbench plots in tabs."""
import logging
from typing import TYPE_CHECKING, Any

from matplotlib.backends.backend_qt import NavigationToolbar2QT
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QSignalBlocker, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QMainWindow, QScrollArea,
                               QSplitter, QTabWidget, QToolBar, QVBoxLayout, QWidget)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from compyct.definitions.param_schema import ParamPatch, ParamSchema
    from compyct.definitions.plotting import PlotUpdaterMPL
    from compyct.definitions.testbench import ConnectedTestBench, ConnectedTestBenchViewLike
    from compyct.proj_man.view import FittingView


class MplCanvas(FigureCanvasQTAgg):
    """A Qt widget holding one matplotlib Figure, with a single axes."""
    def __init__(self, parent: QWidget|None = None):
        self.figure: Figure = Figure(layout='constrained')
        super().__init__(self.figure)
        self.setParent(parent)
        self.ax = self.figure.add_subplot()


COMPACT_NAV_DROPPED_TOOLS: tuple[str, ...] = ('Subplots', 'Customize')
"""Tools of matplotlib's navigation toolbar that CompactNavToolbar leaves out."""

class CompactNavToolbar(NavigationToolbar2QT):
    """Matplotlib's navigation toolbar, made small: small icons, no coordinate readout, and
    without the tools in COMPACT_NAV_DROPPED_TOOLS."""
    toolitems = [t for t in NavigationToolbar2QT.toolitems
                 if t[0] not in COMPACT_NAV_DROPPED_TOOLS]
    ICON_SIZE = 16

    def __init__(self, canvas: FigureCanvasQTAgg, parent: QWidget|None = None):
        super().__init__(canvas, parent, coordinates=False)
        self.setIconSize(QSize(self.ICON_SIZE, self.ICON_SIZE))


class PlotCell(QWidget):
    """One plot: a compact navigation toolbar over a canvas."""
    def __init__(self, parent: QWidget|None = None):
        super().__init__(parent)
        self.canvas = MplCanvas(self)
        self.toolbar = CompactNavToolbar(self.canvas, self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)


class PlotFlow(QWidget):
    """Fixed-size plots flowing left to right, then down, in as many columns as fit, with the
    grid centered horizontally.  Each canvas is PLOT_WIDTH wide and ASPECT times as tall.

    Resizing only moves the plots (never resizes them, which would make matplotlib redraw).
    The height follows from the width, so this belongs in a scroll area that sets only its
    width."""
    PLOT_WIDTH = 350
    ASPECT = 0.75
    SPACING = 6

    def __init__(self, parent: QWidget|None = None):
        super().__init__(parent)
        self.cells: list[PlotCell] = []

    def add_cell(self) -> PlotCell:
        cell = PlotCell(self)
        cell.canvas.setFixedSize(self.PLOT_WIDTH, round(self.ASPECT*self.PLOT_WIDTH))
        cell.setFixedSize(cell.sizeHint())
        self.cells.append(cell)
        self._reflow()
        return cell

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._reflow()

    def _reflow(self) -> None:
        if not self.cells:
            return
        sp = self.SPACING
        cell_w, cell_h = self.cells[0].width(), self.cells[0].height()
        ncols = max(1, min(len(self.cells), (self.width() + sp)//(cell_w + sp)))
        x0 = max(0, (self.width() - (ncols*cell_w + (ncols - 1)*sp))//2)
        for i, cell in enumerate(self.cells):
            row, col = divmod(i, ncols)
            cell.move(x0 + col*(cell_w + sp), row*(cell_h + sp))
        nrows = -(-len(self.cells)//ncols)
        self.setMinimumSize(cell_w, nrows*cell_h + (nrows - 1)*sp)


def _unpack_view(ctbv: ConnectedTestBenchViewLike) -> tuple[ConnectedTestBench, list[str]|None, dict[str, Any]]:
    """The connected testbench, plot names (None for all) and plot options of a view-like.

    A ConnectedTestBenchView's plot_kwargs_by_name keys select the plots; since plot options
    apply to a testbench's plots together, their values are merged, and must not conflict.
    """
    from compyct.definitions.testbench import ConnectedTestBenchView
    if not isinstance(ctbv, ConnectedTestBenchView):
        return ctbv, None, {}
    if not ctbv.plot_kwargs_by_name:
        return ctbv.ctb, None, {}
    opts: dict[str, Any] = {}
    for plot_name, kwargs in ctbv.plot_kwargs_by_name.items():
        for k, v in kwargs.items():
            if k in opts and opts[k] != v:
                raise ValueError(f"Conflicting plot option {k}={v!r} for plot {plot_name!r}, "
                                 f"vs {opts[k]!r}; options apply to all of a testbench's plots")
            opts[k] = v
    return ctbv.ctb, list(ctbv.plot_kwargs_by_name), opts


def _add_testbench_plots(flow: PlotFlow, ctbv: ConnectedTestBenchViewLike) -> PlotUpdaterMPL:
    """Add a cell to the flow for each of a testbench's plots, and the updater drawing them,
    which starts from the testbench's empty result."""
    from compyct.definitions.plotting import PlotUpdaterMPL
    ctb, plot_names, opts = _unpack_view(ctbv)
    tb = ctb.testbench
    axes = {p: flow.add_cell().canvas.ax for p in (plot_names or type(tb).PLOT_NAMES)}
    return PlotUpdaterMPL(type(tb), axes, tb.empty_result(), **opts)


class ParamPanel(QWidget):
    """Editable parameter values, in display units, grouped by category.

    On top, a "Suggested only" checkbox narrows the list to the suggested parameters (see
    :meth:`set_suggested`; greyed out when there are none), and a combo box sorts either
    alphabetically, as one list, or by category, alphabetically within each.

    A valid edit emits :attr:`param_edited` with the parameter and its value in calculation
    units; an invalid one is marked, and not emitted.  The panel shows the values given to
    :meth:`set_values`, so its owner decides whether an edit takes effect.
    """
    param_edited = Signal(str, object)
    suggested_only_changed = Signal(bool)
    """Emitted when the user toggles "Suggested only" (not by :meth:`set_suggested`)."""

    SORT_BY_CATEGORY, SORT_ALPHABETICAL = 'By category', 'Alphabetical'
    INVALID_STYLE = 'QLineEdit { background: #f8d0d0; }'

    def __init__(self, param_schema: ParamSchema, params: list[str], parent: QWidget|None = None):
        super().__init__(parent)
        self.param_schema = param_schema
        self.params = params
        self._suggested: list[str] = []
        self._values: dict[str, float|int|str] = {}
        self._editors: dict[str, QLineEdit] = {}

        self.suggested_check = QCheckBox('Suggested only')
        self.suggested_check.setEnabled(False)
        self.suggested_check.toggled.connect(self._on_suggested_toggled)
        self.sort_combo = QComboBox()
        self.sort_combo.addItems([self.SORT_BY_CATEGORY, self.SORT_ALPHABETICAL])
        self.sort_combo.currentIndexChanged.connect(self._rebuild)
        controls = QHBoxLayout()
        controls.addWidget(self.suggested_check)
        controls.addStretch(1)
        controls.addWidget(QLabel('Sort:'))
        controls.addWidget(self.sort_combo)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(controls)
        layout.addWidget(self._scroll)
        self._rebuild()

    @property
    def sort_mode(self) -> str:
        return self.sort_combo.currentText()

    def shown_params(self) -> list[str]:
        """The parameters shown, after the "Suggested only" filter, unsorted."""
        return self._suggested if self.suggested_check.isChecked() else self.params

    def set_suggested(self, params: list[str], suggested_only: bool) -> None:
        """Set the suggested parameters (those the panel has), and whether to show only them.
        With none, the checkbox is greyed out and unchecked, and all parameters show."""
        self._suggested = [p for p in params if p in self.params]
        with QSignalBlocker(self.suggested_check):
            self.suggested_check.setEnabled(bool(self._suggested))
            self.suggested_check.setChecked(bool(self._suggested) and suggested_only)
        self._rebuild()

    def _on_suggested_toggled(self, checked: bool) -> None:
        self._rebuild()
        self.suggested_only_changed.emit(checked)

    def _rebuild(self) -> None:
        body = QWidget()
        layout = QVBoxLayout(body)
        self._editors = {}
        name_labels: list[QLabel] = []
        unit_labels: list[QLabel] = []
        shown = self.shown_params()
        if self.sort_mode == self.SORT_ALPHABETICAL:
            flat = QWidget()
            self._fill_grid(flat, sorted(shown, key=str.lower), name_labels, unit_labels)
            layout.addWidget(flat)
        else:
            for cat, cparams in self.param_schema.get_categorized(shown).items():
                box = QGroupBox(cat)
                self._fill_grid(box, sorted(cparams, key=str.lower), name_labels, unit_labels)
                layout.addWidget(box)
        # Each group has its own grid: equal label widths line the editors up across groups
        for labels in (name_labels, unit_labels):
            width = max((lab.sizeHint().width() for lab in labels), default=0)
            for lab in labels:
                lab.setFixedWidth(width)
        layout.addStretch(1)
        self._scroll.setWidget(body)  # deletes the previous body

    def _fill_grid(self, parent: QWidget, params: list[str],
                   name_labels: list[QLabel], unit_labels: list[QLabel]) -> None:
        """Add a grid of name, editor and units rows to parent, collecting the labels."""
        grid = QGridLayout(parent)
        ps = self.param_schema
        for row, p in enumerate(params):
            label = QLabel(p)
            label.setToolTip(ps.get_description(p))
            name_labels.append(label)
            units = QLabel(ps.get_display_units(p))
            unit_labels.append(units)
            editor = QLineEdit()
            editor.setProperty('param', p)
            editor.setToolTip(ps.get_description(p))
            editor.editingFinished.connect(lambda p=p, e=editor: self._on_edit(p, e))
            if p in self._values:
                editor.setText(self._format(p, self._values[p]))
            self._editors[p] = editor
            grid.addWidget(label, row, 0)
            grid.addWidget(editor, row, 1)
            grid.addWidget(units, row, 2)
        grid.setColumnStretch(1, 1)

    def set_values(self, patch: ParamPatch) -> None:
        """Show the values of a patch, clearing any invalid marks."""
        for p in self.params:
            self._values[p] = patch[p]
        for p, e in self._editors.items():
            e.setText(self._format(p, patch[p]))
            self._mark(e, None)

    def _format(self, p: str, value: float|int|str) -> str:
        if self.param_schema.get_dtype(p) is float:
            return f'{float(value)*self.param_schema.get_display_scale(p):.6g}'
        return str(value)

    def _parse(self, p: str, text: str) -> float|int|str:
        from compyct.util.numbers import strnum2flt
        dtype = self.param_schema.get_dtype(p)
        if dtype is float:
            return strnum2flt(text)/self.param_schema.get_display_scale(p)
        if dtype is int:
            return int(text)
        return text

    def _mark(self, editor: QLineEdit, error: str|None) -> None:
        """Mark an editor invalid, with the error as its tooltip; None clears the mark."""
        editor.setStyleSheet('' if error is None else self.INVALID_STYLE)
        editor.setToolTip(self.param_schema.get_description(editor.property('param'))
                          if error is None else error)

    def mark_invalid(self, p: str, error: str) -> None:
        """Mark a parameter's editor invalid, e.g. when the owner rejects an edited value."""
        if (e := self._editors.get(p)) is not None:
            self._mark(e, error)

    def _on_edit(self, p: str, editor: QLineEdit) -> None:
        text = editor.text().strip()
        if p in self._values and text == self._format(p, self._values[p]):
            self._mark(editor, None)
            return
        try:
            value = self._parse(p, text)
        except Exception as e:
            self._mark(editor, f"Can't read {text!r} as a {self.param_schema.get_dtype(p).__name__}: {e}")
            return
        self.param_edited.emit(p, value)


class FittingViewGUI(QMainWindow):
    """Window for a FittingView.

    A toolbar on top (back, forward, save; not yet connected), model parameters on the left,
    and a tab per FittingView tab holding its testbenches' plots.
    """
    def __init__(self, view: FittingView, parent: QWidget|None = None):
        super().__init__(parent)
        self.view = view
        self.setWindowTitle(f'Compyct: {view.model_id}')

        toolbar = QToolBar('Main')
        toolbar.setMovable(False)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)
        self.back_action = QAction('<<', self)
        self.back_action.setToolTip('Previous parameter state')
        self.forward_action = QAction('>>', self)
        self.forward_action.setToolTip('Next parameter state')
        self.save_action = QAction('Save', self)
        self.save_action.setToolTip('Save parameters')
        for action in (self.back_action, self.forward_action, self.save_action):
            toolbar.addAction(action)

        schema = view.model.param_schema
        # Instance parameters belong to each testbench's DUT, so only model parameters are shown
        params = view.parameter_limiter 
        self.param_panel = ParamPanel(schema, params)
        self.param_panel.set_values(view.get_current_patch())
        self.param_panel.param_edited.connect(self._on_param_edited)
        self._suggested_only: dict[str, bool] = {}
        """Per tab, whether "Suggested only" is checked; tabs not in it start checked."""
        self.param_panel.suggested_only_changed.connect(
            lambda checked: self._suggested_only.__setitem__(self.current_tab, checked))

        self.tabs = QTabWidget()
        self.plot_flows: dict[str, PlotFlow] = {}
        self.updaters: dict[tuple[str, str], PlotUpdaterMPL] = {}
        """The plot updater of each testbench in each tab, keyed by (tab, tb_id)."""
        for tab_name, tb_ids in view.tab_contents.items():
            flow = self.plot_flows[tab_name] = PlotFlow()
            for tb_id in tb_ids:
                updater = _add_testbench_plots(flow, view.testbenches[tb_id])
                updater.update(result_ref=view.get_reference_result(tb_id))
                self.updaters[(tab_name, tb_id)] = updater
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            # Always on, so the scrollbar appearing doesn't narrow the flow and reflow it again
            scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
            scroll.setWidget(flow)
            self.tabs.addTab(scroll, tab_name or 'Plots')
        self._stale_tabs: set[str] = set(view.tab_contents)
        """Tabs whose plots don't show the current parameters yet."""
        self._show_suggested()
        self.tabs.currentChanged.connect(self._on_tab_changed)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.param_panel)
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([320, 1080])
        self.setCentralWidget(splitter)
        self.resize(1400, 900)
        # Once the window is up, rather than delaying its appearance
        QTimer.singleShot(0, self.refresh_plots)

    @property
    def current_tab(self) -> str:
        return list(self.view.tab_contents)[self.tabs.currentIndex()]

    def _show_suggested(self) -> None:
        tab = self.current_tab
        self.param_panel.set_suggested(self.view.suggested_params_by_tab.get(tab, []),
                                       self._suggested_only.get(tab, True))

    def _on_tab_changed(self, index: int) -> None:
        if index < 0:
            return
        self._show_suggested()
        self.refresh_plots()

    def _on_param_edited(self, param: str, value: float|int|str) -> None:
        try: patch = self.view.change_param(param, value)
        except Exception as e:
            self.param_panel.mark_invalid(param, f"Rejected: {e}"); return
        else:
            self.param_panel.set_values(patch)
            self.mark_plots_stale()
            self.refresh_plots()

    def mark_plots_stale(self) -> None:
        """Note that every tab's plots are out of date, e.g. after the parameters change."""
        self._stale_tabs = set(self.view.tab_contents)

    def refresh_plots(self) -> None:
        """If the current tab's plots are out of date, get its results from the view (one
        testbench at a time, so one failure doesn't stop the rest) and draw them.  A failed
        testbench's main curves are cleared, and its error shown in the status bar."""
        tab = self.current_tab
        if tab not in self._stale_tabs:
            return
        tb_ids = self.view.tab_contents[tab]
        errors: list[str] = []
        self.statusBar().showMessage(f"Simulating {len(tb_ids)} testbench(es)...")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()  # show the message and cursor before blocking
        try:
            for tb_id in tb_ids:
                try:
                    result = self.view.get_results([tb_id])[tb_id]
                except Exception as e:
                    logger.exception(f"Simulating {tb_id!r} failed")
                    errors.append(f"{tb_id}: {e}")
                    result = None
                self.updaters[(tab, tb_id)].update(result_main=result)
        finally:
            QApplication.restoreOverrideCursor()
        self._stale_tabs.discard(tab)
        if errors:
            self.statusBar().showMessage("Failed: " + "; ".join(errors))
        else:
            self.statusBar().clearMessage()
