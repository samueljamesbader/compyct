import contextlib
import logging
import os
import tempfile
from typing import TYPE_CHECKING, cast
import weakref
import platformdirs
from pathlib import Path

from compyct.simulation.repeater import Repeater

if TYPE_CHECKING:
    from compyct.util.inspice_util import VacaskSimulation
    from InSpice.Spice.Vacask.Simulator import VacaskSimulator
    from compyct.definitions.testbench import AlterableStructure, ConnectedTestBench, TestBench

_module_logger = logging.getLogger(__name__)


def _flush_c_stdio():
    """Flush C stdio buffers (where VACASK's std::cout output sits, since it's synced with stdio)."""
    import ctypes
    try:
        ctypes.CDLL(None).fflush(None)
    except (OSError, AttributeError):
        pass

@contextlib.contextmanager
def _stdout_fd_to_logger(logger: logging.Logger, level: int = logging.INFO):
    """Route fd-level stdout (e.g. from in-process C++ code) according to ``logger``.

    - If ``logger`` is enabled for ``level`` and stdout is a terminal, output goes straight
      to the terminal, so VACASK can draw its live progress bar (it only does so on a TTY).
    - Otherwise, stdout is redirected and captured, then logged at ``level`` (or dropped,
      if the logger isn't enabled for it).  This mirrors the subprocess backend, which logs
      VACASK's stdout at INFO.

    Without this, VACASK's messages bypass Python's sys.stdout; under pytest's fd capture
    they get buffered and only flushed at exit, after capture has ended.

    Note: fd redirection is process-wide, so this is not thread-safe.
    """
    import sys
    sys.stdout.flush(); _flush_c_stdio()
    if logger.isEnabledFor(level) and os.isatty(1):
        try:
            yield
        finally:
            _flush_c_stdio()
        return
    saved_fd = os.dup(1)
    with tempfile.TemporaryFile() as tmp:
        os.dup2(tmp.fileno(), 1)
        try:
            yield
        finally:
            _flush_c_stdio()
            os.dup2(saved_fd, 1); os.close(saved_fd)
            tmp.seek(0)
            if (output := tmp.read().decode('utf-8', errors='replace')):
                logger.log(level, output.rstrip())



class _VacaskPySetup():
    def __init__(self):
        vacask_super_run_dir =Path(\
            os.environ.get("VACASK_RUN_DIR") or platformdirs.user_cache_dir("compyct"))
        vacask_super_run_dir.mkdir(parents=True, exist_ok=True)
        self._tmpdir = tempfile.TemporaryDirectory(dir=str(vacask_super_run_dir))
        self.path = Path(self._tmpdir.name)
        self._finalizer = weakref.finalize(self,self._tmpdir.cleanup)

        with contextlib.chdir(self.path):
            import vacask 
            vacask.simulator.setup()


_vacaskpy_setup = None
def get_vacaskpy_setup():
    global _vacaskpy_setup
    if _vacaskpy_setup is None: _vacaskpy_setup = _VacaskPySetup()
    return _vacaskpy_setup



class VacaskRepeater[TB:TestBench=TestBench](Repeater[TB]):

    _logger = _module_logger.getChild('VacaskRepeater')

    def __init__(self, ctb: ConnectedTestBench[TB], simulation: VacaskSimulation,
                 alterable_structure: AlterableStructure):
        super().__init__(ctb, simulation, alterable_structure)
        self._tmp_dir = get_vacaskpy_setup().path

        # Load the built-in devices (e.g. spice/resistor.osdi) from this vacask's own module
        # directory: InSpice discovers vacask_bin's by default, which may be built for a
        # different OSDI version.  The simulation keeps its own copy of the path (taken from
        # the simulator when it was created), which is what its netlist uses.
        # TODO: THIS IS A HACK for using vacask instead of vacask-bin.
        import vacask # type: ignore
        simulation._osdi_path = vacask.modulePath()[0] # type: ignore

        self._simulation=self.with_renamed_analyses_for_uniqueness(simulation)
        simulator = cast('VacaskSimulator',simulation.simulator)
        self._analyses = simulator._raw_analyses(self._simulation)

        from vacask import (Status, ParserTables, Parser, # type: ignore
                            OpenvafCompiler, Circuit, CommandInterpreter) # type: ignore
        self._s = s = Status()
        tab = self._tab = ParserTables("")
        p = Parser(tab)
        assert p.parseNetlistString(str(self._simulation), s), s.message()
        assert tab.verify(s), s.message()
        assert tab.processBehaviorals(0, s), s.message()
        assert tab.writeEmbedded(0, s), s.message()

        comp = OpenvafCompiler()
        self._cir  = Circuit(tab, comp, s)
        assert self._cir.isValid(), s.message()
        
        self._interp = CommandInterpreter(tab, self._cir)
        

    def with_renamed_analyses_for_uniqueness(self,simulation):
        # TODO
        return simulation

    def run_analyses_raw(self):
        from vacask import InterpreterExitStatus # type: ignore
        from InSpice.Spice.Vacask.RawFile import VacaskRawFile
        with contextlib.chdir(self._tmp_dir), _stdout_fd_to_logger(self._logger):
            rc = self._interp.run(status=self._s)
        if not (rc == InterpreterExitStatus.EndReached): raise Exception(self._s.message())
        raw_files={name + '.raw': analysis for name, analysis in self._analyses.items()}
        results = {}
        for raw_filename, analysis_parameters in raw_files.items():
            raw_path = os.path.join(self._tmp_dir, raw_filename)
            if not os.path.exists(raw_path):
                raise RuntimeError(
                    f"Expected raw file {raw_filename} not found. "
                    f"Available: {os.listdir(self._tmp_dir)}")
            with open(raw_path, 'rb') as f:
                results[raw_filename.removesuffix(".raw")] = VacaskRawFile(
                    f.read(), simulation=self._simulation, analysis_parameters=analysis_parameters)
        return {k:v.to_analysis() for k, v in results.items()}


    def alter_instance(self, instance:str, **alterations):
        self._alter(instance, 'instance', **alterations)
    def alter_model(self, model:str, **alterations):
        self._alter(model, 'model', **alterations)
        
    def _alter(self, name:str, instance_or_model:str, **alterations):
        from vacask import Value # type: ignore

        # Only matters if the circuit has not been elaborated yet.
        # This line ensures that we can alter parameters before the first run.
        self._interp.defaultElaboration(self._s)

        # TODO: Vacask defines plural e.g. setInstanceParameters which may be faster
        # it's not obvious that it would be though.  Some quick testing
        # (scratch/ideas-to-revisit/set-parameters-plural) on small circuits
        # found the alter-time is already pretty cheap versus the analysis
        # even at ~100 parameters.  If it needs to be cheaper, dropping the getter
        # check could save ~40%.
        setter,getter = (self._cir.setInstanceParameter, self._cir.instanceParameter)\
                if instance_or_model == 'instance'\
            else (self._cir.setModelParameter, self._cir.modelParameter)

        for p,v in alterations.items():
            if v is None: raise NotImplementedError("'Unsetting' a parameter is not yet supported")
            if not setter(name, p, Value(v), self._s):
                raise ValueError(f"Something went wrong setting {p} = {v}: {self._s.message()}")
            if not getter(name, p)[0]: raise ValueError(f"Unspecified error while setting {p} = {v}")
        


