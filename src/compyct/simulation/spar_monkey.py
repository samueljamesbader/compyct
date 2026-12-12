"""Monkey-patched S-parameter analysis for InSpice.

Adds ``Simulation.spar(...)`` to InSpice's base ``Simulation``.  Only the VACASK backend renders it
(as a native ``acsp`` analysis); other backends raise when they translate it.

Each port is a (voltage source, series resistor) pair already present in the circuit: the source
provides the excitation, the resistor's value sets the port's reference impedance, and the free
resistor terminal / the source's negative terminal form the port's interface plane::

    circuit.V('port1', 'p1l', circuit.gnd, 0); circuit.R('port1', 'p1l', 'in', 50)
    circuit.V('port2', 'p2l', circuit.gnd, 0); circuit.R('port2', 'p2l', 'out', 50)
    simulation.spar(ports=[('Vport1', 'Rport1'), ('Vport2', 'Rport2')],
                    frequencies=[1e9, 2e9], run=False)

The result (from ``run_analyses``) is an :class:`SParAnalysis`, with ``frequency`` and an
``s`` array of shape ``(n_frequencies, n_ports, n_ports)``.

Also extends ``Simulation.operating_point`` with ``nodeset``/``store`` (VACASK only), so a
small-signal analysis can linearize at a stored solution (see "Stored operating points" below).

Also makes VACASK netlists stop at the first failed analysis (``abort always``), so failures raise
with VACASK's diagnostic instead of silently skipping the analysis.

Importing this module applies the patches (idempotently).
"""

import logging
import re

import numpy as np

from InSpice.Probe.WaveForm import Analysis
from InSpice.Spice import Simulation as _simulation_module
from InSpice.Spice.AnalysisParameters import (AnalysisParameters, NoiseAnalysisParameters,
                                              OperatingPointAnalysisParameters)
from InSpice.Spice.Simulation import Simulation
import compyct.simulation.spectre_format_monkey  # noqa: F401 -- before importing format_spectre_value
from InSpice.Spice.Spectre import format_spectre_value
from InSpice.Spice.Vacask.RawFile import VacaskRawFile
from InSpice.Spice.Vacask.Simulation import VacaskSimulation
from InSpice.Unit import as_Hz # type: ignore -- InSpice.Unit defines dynamically

_module_logger = logging.getLogger(__name__)

SPAR_PLOT_NAME = 'AC S-parameter Analysis'
"""Plotname VACASK writes into ``acsp`` raw files."""

_S_NAME_RE = re.compile(r's\((\d+),(\d+)\)')


def _element_name(element):
    return str(getattr(element, 'name', element)).lower()


def _format_nodeset(nodeset):
    """VACASK ``nodeset=`` argument: a stored solution name, or a ``{node: value}`` dict."""
    if isinstance(nodeset, str):
        return f'nodeset="{nodeset}"'
    if nodeset:
        items = ', '.join(f'"{node}", {format_spectre_value(value)}' for node, value in nodeset.items())
        return f'nodeset={{{items}}}'  # a (heterogeneous) list, as in VACASK's test_opnodeset.sim
    return None


class SParAnalysisParameters(AnalysisParameters):

    """Analysis parameters for a small-signal S-parameter analysis."""

    _ANALYSIS_TYPE = 'sp'
    _DEFAULT_NAME = 'sp1'

    def __init__(self, ports, frequencies=None, variation=None, number_of_points=None,
                 start_frequency=None, stop_frequency=None,
                 nodeset=None, store=None, opsolve=None, writeop=None):
        self._ports = [(_element_name(v), _element_name(r)) for v, r in ports]
        if not self._ports:
            raise ValueError("S-parameter analysis needs at least one port")

        sweep_args = (variation, number_of_points, start_frequency, stop_frequency)
        if frequencies is not None:
            if any(a is not None for a in sweep_args):
                raise ValueError("Give either frequencies or a (variation, number_of_points, "
                                 "start_frequency, stop_frequency) sweep, not both")
            self._frequencies = [float(as_Hz(f)) for f in np.atleast_1d(frequencies)]
            if not self._frequencies:
                raise ValueError("frequencies must not be empty")
        else:
            if any(a is None for a in sweep_args):
                raise ValueError("Give frequencies, or all of variation, number_of_points, "
                                 "start_frequency and stop_frequency")
            if variation not in ('dec', 'oct', 'lin'):
                raise ValueError("Incorrect variation type")
            self._frequencies = None
        self._variation = variation
        self._number_of_points = number_of_points
        self._start_frequency = None if start_frequency is None else as_Hz(start_frequency)
        self._stop_frequency = None if stop_frequency is None else as_Hz(stop_frequency)

        if opsolve is not None and not opsolve and not isinstance(nodeset, str):
            raise ValueError("opsolve=0 requires nodeset to name a stored solution")
        self._nodeset = nodeset
        self._store = store
        self._opsolve = opsolve
        self._writeop = writeop

    @property
    def ports(self):
        """(voltage source, series resistor) element names, one pair per port."""
        return list(self._ports)

    @property
    def frequencies(self):
        """Explicit frequency list [Hz], or None for a swept analysis."""
        return None if self._frequencies is None else list(self._frequencies)

    def to_spice(self):
        raise NotImplementedError("S-parameter analysis is only implemented for VACASK")

    def to_spectre(self, simulation=None):
        port_names = ', '.join(f'"{name}"' for pair in self._ports for name in pair)
        parts = [f'analysis {self.analysis_name} acsp', f'ports=[{port_names}]']
        if self._frequencies is not None:
            # Full precision: format_spectre_value rounds to 6 significant digits
            parts.append('values=[' + ', '.join(repr(f) for f in self._frequencies) + ']')
        else:
            parts += [f'from={format_spectre_value(self._start_frequency)}',
                      f'to={format_spectre_value(self._stop_frequency)}',
                      f'mode="{self._variation}"',
                      f'points={self._number_of_points}']
        if (nodeset := _format_nodeset(self._nodeset)) is not None:
            parts.append(nodeset)
        if self._store is not None:
            parts.append(f'store="{self._store}"')
        if self._opsolve is not None:
            parts.append(f'opsolve={int(bool(self._opsolve))}')
        if self._writeop is not None:
            parts.append(f'writeop={int(bool(self._writeop))}')
        return [' '.join(parts)]


class SParAnalysis(Analysis):

    """Result of an S-parameter analysis.

    ``frequency`` is a real array of shape ``(nf,)``; ``s`` is a complex array of shape
    ``(nf, n_ports, n_ports)`` with ``s[:, i, j]`` the reflected wave at port ``i+1`` due to
    excitation at port ``j+1``.  Individual entries are also available as ``analysis['s(i,j)']``.
    """

    def __init__(self, simulation, frequency, s):
        super().__init__(simulation=simulation)
        self._frequency = np.asarray(frequency)
        self._s = np.asarray(s)

    @property
    def frequency(self):
        return self._frequency

    @property
    def s(self):
        return self._s

    @property
    def number_of_ports(self):
        return self._s.shape[1]

    def _get_item(self, name):
        if (m := _S_NAME_RE.fullmatch(name.replace(' ', ''))):
            i, j = int(m.group(1)), int(m.group(2))
            if 1 <= i <= self.number_of_ports and 1 <= j <= self.number_of_ports:
                return self._s[:, i - 1, j - 1]
        return super()._get_item(name)


def _to_spar_analysis(raw_file):
    frequency = np.real(raw_file.variables['frequency'].data)
    entries = {}
    for name, variable in raw_file.variables.items():
        if (m := _S_NAME_RE.fullmatch(name)):
            entries[int(m.group(1)), int(m.group(2))] = variable.data
    n_ports = max((i for i, _ in entries), default=0)
    if len(entries) != n_ports * n_ports:
        raise ValueError(f"Incomplete S-matrix in raw file: got {sorted(entries)}")
    s = np.empty((len(frequency), n_ports, n_ports), dtype=complex)
    for (i, j), data in entries.items():
        s[:, i - 1, j - 1] = data
    return SParAnalysis(simulation=raw_file.simulation, frequency=frequency, s=s)


def _impl_spar(self, ports, frequencies=None, variation=None, number_of_points=None,
               start_frequency=None, stop_frequency=None,
               nodeset=None, store=None, opsolve=None, writeop=None):
    """Perform a small-signal S-parameter analysis (VACASK only).

    *ports* is a sequence of (voltage source, series resistor) pairs, as elements or element names.
    Give the frequencies either as an explicit list (*frequencies*) or as an AC-style sweep
    (*variation* in ``dec``/``oct``/``lin``, *number_of_points*, *start_frequency*,
    *stop_frequency*).  *nodeset* (a stored solution name or a ``{node: value}`` dict), *store*,
    *opsolve* and *writeop* control the operating point, as for VACASK's ``acsp`` analysis.
    """
    self._add_analysis(SParAnalysisParameters(
        ports, frequencies=frequencies, variation=variation, number_of_points=number_of_points,
        start_frequency=start_frequency, stop_frequency=stop_frequency,
        nodeset=nodeset, store=store, opsolve=opsolve, writeop=writeop))


####################################################################################################
# Small-signal noise
#
# InSpice's noise() is ngspice-only: it has no Spectre rendering (so VACASK silently drops it) and
# VACASK's raw file plot isn't recognized.  It is extended here, keeping the ngspice signature, with
# explicit frequencies and the stored-operating-point controls (nodeset/store/opsolve/writeop).

NOISE_PLOT_NAME = 'Small-Signal Noise Analysis'
"""Plotname VACASK writes into ``noise`` raw files."""

_NOISE_CONTRIB_RE = re.compile(r'n\((.+)\)')


class VacaskNoiseAnalysisParameters(NoiseAnalysisParameters):

    """Noise analysis parameters, also renderable as a VACASK ``noise`` analysis."""

    def __init__(self, output_node, ref_node, src, variation=None, points=None,
                 start_frequency=None, stop_frequency=None, points_per_summary=None,
                 frequencies=None, nodeset=None, store=None, opsolve=None, writeop=None):
        self._output_node = str(output_node)
        self._ref_node = None if ref_node is None else str(ref_node)
        output = (f'V({self._output_node})' if self._ref_node is None
                  else f'V({self._output_node}, {self._ref_node})')
        src = None if src is None else _element_name(src)
        super().__init__(output, src, variation, points,
                         None if start_frequency is None else as_Hz(start_frequency),
                         None if stop_frequency is None else as_Hz(stop_frequency),
                         points_per_summary)

        sweep_args = (variation, points, start_frequency, stop_frequency)
        if frequencies is not None:
            if any(a is not None for a in sweep_args):
                raise ValueError("Give either frequencies or a (variation, points, "
                                 "start_frequency, stop_frequency) sweep, not both")
            self._frequencies = [float(as_Hz(f)) for f in np.atleast_1d(frequencies)]
            if not self._frequencies:
                raise ValueError("frequencies must not be empty")
        else:
            if any(a is None for a in sweep_args):
                raise ValueError("Give frequencies, or all of variation, points, "
                                 "start_frequency and stop_frequency")
            if variation not in ('dec', 'oct', 'lin'):
                raise ValueError("variation must be 'dec' or 'lin' or 'oct'")
            self._frequencies = None

        if opsolve is not None and not opsolve and not isinstance(nodeset, str):
            raise ValueError("opsolve=0 requires nodeset to name a stored solution")
        self._nodeset = nodeset
        self._store = store
        self._opsolve = opsolve
        self._writeop = writeop

    def to_spice(self):
        if (self._frequencies is not None or self._nodeset is not None or self._store is not None
                or self._opsolve is not None or self._writeop is not None):
            raise NotImplementedError("noise frequencies/nodeset/store/opsolve/writeop "
                                      "are only implemented for VACASK")
        return super().to_spice()

    def to_spectre(self, simulation=None):
        if self._ref_node is None:
            out = f'out="{self._output_node}"'
        else:
            out = f'out=["{self._output_node}", "{self._ref_node}"]'
        parts = [f'analysis {self.analysis_name} noise', out]
        if self.src is not None:
            parts.append(f'in="{self.src}"')
        if self._frequencies is not None:
            # Full precision: format_spectre_value rounds to 6 significant digits
            parts.append('values=[' + ', '.join(repr(f) for f in self._frequencies) + ']')
        else:
            # VACASK's lin 'points' counts intervals, ngspice's counts points
            n = self.points - 1 if self.variation == 'lin' else self.points
            parts += [f'from={format_spectre_value(self.start_frequency)}',
                      f'to={format_spectre_value(self.stop_frequency)}',
                      f'mode="{self.variation}"', f'points={n}']
        if (nodeset := _format_nodeset(self._nodeset)) is not None:
            parts.append(nodeset)
        if self._store is not None:
            parts.append(f'store="{self._store}"')
        if self._opsolve is not None:
            parts.append(f'opsolve={int(bool(self._opsolve))}')
        if self._writeop is not None:
            parts.append(f'writeop={int(bool(self._writeop))}')
        return [' '.join(parts)]


class VacaskNoiseAnalysis(Analysis):

    """Result of a VACASK small-signal noise analysis.

    ``frequency`` [Hz]; ``onoise``, the total output-referred one-sided noise PSD [V²/Hz];
    ``gain``, the power gain ``|H|^2`` from the input source to the output; and ``contributions``,
    ``{instance: PSD}`` (or ``{'instance,contrib': PSD}`` with ``save full``), output-referred.
    The input-referred PSD is ``onoise/gain``.
    """

    def __init__(self, simulation, frequency, onoise, gain, contributions):
        super().__init__(simulation=simulation)
        self._frequency = np.asarray(frequency)
        self._onoise = np.asarray(onoise)
        self._gain = np.asarray(gain)
        self._contributions = contributions

    @property
    def frequency(self):
        return self._frequency

    @property
    def onoise(self):
        return self._onoise

    @property
    def gain(self):
        return self._gain

    @property
    def contributions(self):
        return dict(self._contributions)


def _to_noise_analysis(raw_file):
    variables = raw_file.variables
    contributions = {m.group(1): np.real(v.data) for name, v in variables.items()
                     if (m := _NOISE_CONTRIB_RE.fullmatch(name))}
    return VacaskNoiseAnalysis(simulation=raw_file.simulation,
                               frequency=np.real(variables['frequency'].data),
                               onoise=np.real(variables['onoise'].data),
                               gain=np.real(variables['gain'].data),
                               contributions=contributions)


def _impl_noise(self, output_node, ref_node, src, variation=None, points=None,
                start_frequency=None, stop_frequency=None, points_per_summary=None,
                frequencies=None, nodeset=None, store=None, opsolve=None, writeop=None):
    """Perform a small-signal noise analysis.

    The output is the voltage ``V(output_node, ref_node)`` (``ref_node=None`` for ground); *src*
    is the input source for the gain.  Give the frequencies either as an ngspice-style sweep
    (*variation* in ``dec``/``oct``/``lin``, *points*, *start_frequency*, *stop_frequency*) or,
    VACASK only, as an explicit list (*frequencies*).  *nodeset*, *store*, *opsolve* and *writeop*
    (VACASK only) control the operating point, as for VACASK's ``noise`` analysis.
    """
    self._add_analysis(VacaskNoiseAnalysisParameters(
        output_node, ref_node, src, variation=variation, points=points,
        start_frequency=start_frequency, stop_frequency=stop_frequency,
        points_per_summary=points_per_summary, frequencies=frequencies,
        nodeset=nodeset, store=store, opsolve=opsolve, writeop=writeop))


####################################################################################################
# Stored operating points
#
# A small-signal analysis can linearize at a solution stored by an earlier analysis instead of
# solving its own (VACASK: nodeset="<name>" opsolve=0).  Testbenches use this with manually
# switched components (bias_tee3): solve the operating point in one configuration, then switch
# and linearize there.  InSpice's operating_point() can't store its solution, so it is extended
# here with nodeset/store.

class StoringOperatingPointAnalysisParameters(OperatingPointAnalysisParameters):

    """Operating point analysis that can start from, and store, a named solution (VACASK)."""

    def __init__(self, nodeset=None, store=None):
        self._nodeset = nodeset
        self._store = store

    def to_spice(self):
        if self._nodeset is not None or self._store is not None:
            raise NotImplementedError("operating_point nodeset/store are only implemented for VACASK")
        return super().to_spice()

    def to_spectre(self, simulation=None):
        parts = super().to_spectre(simulation)[0].split(' ')
        if (nodeset := _format_nodeset(self._nodeset)) is not None:
            parts.append(nodeset)
        if self._store is not None:
            parts.append(f'store="{self._store}"')
        return [' '.join(parts)]


def _impl_operating_point(self, nodeset=None, store=None):
    """Compute the operating point of the circuit with capacitors open and inductors shorted.

    *nodeset* (a stored solution name or a ``{node: value}`` dict) and *store* (a name to store
    the solution under, for later analyses' ``nodeset``) are VACASK-only.
    """
    self._add_analysis(StoringOperatingPointAnalysisParameters(nodeset=nodeset, store=store))


####################################################################################################

_original_vacask_to_analysis = VacaskRawFile.to_analysis


def _vacask_to_analysis(self: VacaskRawFile):
    if self.plot_name == SPAR_PLOT_NAME:
        return _to_spar_analysis(self)
    if self.plot_name == NOISE_PLOT_NAME:
        return _to_noise_analysis(self)
    return _original_vacask_to_analysis(self)


_original_vacask_to_spectre = VacaskSimulation.to_spectre


def _vacask_to_spectre(self: VacaskSimulation):
    # By default VACASK reports a failed analysis on stdout and carries on, so the run still
    # "succeeds" and the failure only surfaces as a missing raw file.  'abort always' makes the
    # interpreter stop with an error status whose message holds the diagnostic.
    netlist, n = re.subn(r'^control$', 'control\n  abort always', _original_vacask_to_spectre(self),
                         count=1, flags=re.MULTILINE)
    assert n == 1, "No 'control' line found in VACASK netlist"
    return netlist


def _install(name, impl):
    wrapper = _simulation_module._make_wrapper(impl)
    wrapper.__doc__ = impl.__doc__
    wrapper.__name__ = name
    setattr(Simulation, '_impl_' + name, impl)
    setattr(Simulation, name, wrapper)


if not hasattr(Simulation, 'spar'):
    _install('spar', _impl_spar)
    _install('operating_point', _impl_operating_point)
    _install('noise', _impl_noise)
    VacaskRawFile.to_analysis = _vacask_to_analysis # type: ignore -- expanding allowed analyses
    VacaskSimulation.to_spectre = _vacask_to_spectre # type: ignore -- expanding allowed analyses
