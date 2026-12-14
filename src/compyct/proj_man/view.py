from typing import TYPE_CHECKING, overload
    
from typing import Mapping
from compyct.definitions.testbench import \
    ConnectedTestBenchViewLike, Model



if TYPE_CHECKING:
    from compyct.proj_man.project import Project
    from compyct.gui.view_gui import FittingViewGUI
    from compyct.definitions.testbench import Result


class FittingView():
    SINGLE_TAB: str = ''
    """The name of the one tab, holding every testbench, when no tab_contents is given."""

    @overload # Provide no project, model must be a Model instance.
    def __init__(self, model: Model,
                 testbenches: Mapping[str, ConnectedTestBenchViewLike],
                 tab_contents: Mapping[str, list[str]]|None = None,
                 suggested_params_by_tab: Mapping[str, list[str]]|None = None,
                 parameter_limiter: list[str]|None = None,
                 reference_results: Mapping[str, Result]|None = None): ...

    @overload # Provide a project, model must be a str (model_id).
    def __init__(self, model: str,
                 testbenches: Mapping[str, ConnectedTestBenchViewLike],
                 tab_contents: Mapping[str, list[str]]|None = None,
                 suggested_params_by_tab: Mapping[str, list[str]]|None = None,
                 parameter_limiter: list[str]|None = None,
                 reference_results: Mapping[str, Result]|None = None,
                 *, project: Project): ...

    def __init__(self, model: Model|str,
                 testbenches: Mapping[str, ConnectedTestBenchViewLike],
                 tab_contents: Mapping[str, list[str]]|None = None,
                 suggested_params_by_tab: Mapping[str, list[str]]|None = None,
                 parameter_limiter: list[str]|None = None,
                 reference_results: Mapping[str, Result]|None = None,
                 project: Project|None = None):
        """
        Args:
            testbenches: The testbenches, keyed by tb_id.
            tab_contents: The tb_ids shown in each tab, keyed by tab name; a tb_id may appear in
                several tabs, or none.  None for one tab (named SINGLE_TAB) with every testbench.
            suggested_params_by_tab: Parameters to suggest when fitting in each tab.
            parameter_limiter: The model parameters to offer for fitting; None for all.
            reference_results: Reference results (e.g. measurements) to fit to, keyed by
                tb_id; any subset of the testbenches.
        """

        self.project = project
        if project is not None:
            assert isinstance(model,str), "Provide model_id (str) to FittingView when using project."
            self.model_id = model
            self.model=project.get_model(model)
        else:
            assert isinstance(model, Model), "Can't reference model_id when not using project."
            self.model_id = model.model_name
            self.model=model
        if project is not None:
            from compyct.proj_man.project import ProjectModelParamSaver
            self.saver = ProjectModelParamSaver(project, self.model_id)
            self.state = project.get_state(self.model_id)
        else:
            from compyct.proj_man.project import StandaloneModelParamSaver
            from compyct.proj_man.state import StateStack
            self.saver = StandaloneModelParamSaver(self.model.param_schema)
            self.state = StateStack(self.model.param_schema)

        # Instance parameters belong to each testbench's DUT, so only model parameters are shown
        ps = self.model.param_schema
        self.parameter_limiter = parameter_limiter or list(ps.get_model_params())
        for param in self.parameter_limiter:
            if param not in ps.get_model_params():
                raise ValueError(f"Parameter {param} is not in the model's parameter schema.")

        if project is not None: 
            raise NotImplementedError("Project-based state initialization not implemented yet.")
        else:
            # TODO: this should really start with an EMPTY patch like commented out below
            # But because parameters cannot be "un"-altered to "default state $param_given=0"
            # in VACASK, that means we'd never be able to "go backward" once we've changed a
            # parameter from its default state.  This requires a fix to OpenVAF *and* VACASK.
            # so for now just to keep moving, we'll just have VaModel silently ignore parameters
            # with non-literal defaults or parameters that involve $param_given when building its
            # ParamSchema, and we'll load in all the default parameters from the ParamSchema
            self.state.add_state(patch=self.model.param_schema.get_defaults_patch(
                                                    only_keys=self.parameter_limiter))
            #self.state.add_state(patch=self.model.param_schema.mpp_())

        self.testbenches: Mapping[str, ConnectedTestBenchViewLike] = testbenches
        if tab_contents is None:
            tab_contents = {self.SINGLE_TAB: list(testbenches)}
        for tab, tb_ids in tab_contents.items():
            if unknown := [t for t in tb_ids if t not in testbenches]:
                raise ValueError(f"Tab {tab!r} lists unknown testbench ids {unknown}")
        self.tab_contents: Mapping[str, list[str]] = tab_contents
        self.suggested_params_by_tab: Mapping[str, list[str]] = suggested_params_by_tab or {}
        reference_results = reference_results or {}
        if unknown := [t for t in reference_results if t not in testbenches]:
            raise ValueError(f"reference_results has unknown testbench ids {unknown}")
        self._reference_results: Mapping[str, Result] = reference_results
            
        self._repeaters = None

    def get_repeaters(self):
        if self._repeaters is None:
            self._repeaters = {tb_id: tb.get_repeater(self.model,
                                override_mparams=self.get_current_patch())
                               for tb_id, tb in self.testbenches.items()}
        return self._repeaters


    def change_param(self, param: str, value: float|int|str):
        patch = self.state.get_patch().with_updates({param: value}) # validates
        self.state.add_state(patch)
        return patch

    def get_reference_result(self, tb_id: str) -> Result|None:
        """The reference result of a testbench, or None if it has none."""
        return self._reference_results.get(tb_id)

    def get_current_patch(self): return self.state.get_patch()

    def get_results(self, testbenches: list[str]):
        results={}
        repeaters=self.get_repeaters()
        patch=self.get_current_patch()
        for tb in testbenches:
            if (result := self.state.get_result(tb)) is None:
                repeaters[tb].alter_addressed(**patch)
                result = repeaters[tb].run_analyses()
                self.state.cache_result(tb, result)
            results[tb] = result
        return results

    def gui(self) -> FittingViewGUI:
        """Open a window on this view.

        Inside a running Qt application, shows the window and returns it.  Standalone (no
        QApplication yet), creates the application and runs it until the window is closed.
        """
        from PySide6.QtWidgets import QApplication
        from compyct.gui.view_gui import FittingViewGUI
        app = QApplication.instance()
        standalone = app is None
        if standalone:
            app = QApplication([])
        window = FittingViewGUI(self)
        window.show()
        if standalone:
            app.exec()  # type: ignore[union-attr]
        return window

if __name__ == "__main__":
    import dotenv
    dotenv.load_dotenv()

    from compyct.examples.trivial_xtor_defs import get_trivial_xtor_model
    model = get_trivial_xtor_model()
    dut = model.get_dut({'w':50e-6})
    nf_patch = {'rg': 40.0, 'fnscale': 1e-14,'cgd0': 10e-15, 'gamma': 1.0}

    from compyct.testbenches.dc_iv import DCIdVg, DCIdVd
    from compyct.definitions.sweep import RectangularSweepPlan
    dcidvg=DCIdVg("IdVg",RectangularSweepPlan(slice(0, 1,.1),[.05,1])).with_DUT(dut).as_view()
    dcidvg100=DCIdVg("HT IdVg",RectangularSweepPlan(slice(0, 1,.1),[.05,1]),temp_C=100).with_DUT(dut).as_view()
    dcidvd=DCIdVd("IdVd",RectangularSweepPlan(slice(0, 1,.1),[.05,1])).with_DUT(dut).as_view({'ID_lin':{}})

    from compyct.testbenches.noise import XtorIDriveNoiseFigureTB
    from compyct.definitions.sweep import Sweep1D
    from compyct.definitions.testbench import ConnectedTestBench, ConnectedTestBenchView, TestBench, Result
    
    tb_nf = XtorIDriveNoiseFigureTB(name="nf_idrive", freq_sweep=Sweep1D(slice(4e9,1e11,3e9)),
                                    vg_bounds=(-.5, 1.5),
                                    sweep_plan=RectangularSweepPlan([5,10,25,],
                                            [.5, 1], names=('drain_current','drain')),
                                    normalized_current=True).with_DUT(dut).as_view()
    tbs:dict[str,ConnectedTestBenchView[TestBench]]={'IdVg': dcidvg, 'HT IdVg': dcidvg100, 'IdVd': dcidvd, 'nf_idrive': tb_nf}
    reference_results={tb_id:tb.ctb.run_isolated_sim(model,nf_patch|{'rg':30}) for tb_id,tb in tbs.items()}

    fv=FittingView(model=model,
                testbenches=tbs,
                tab_contents={'dc': ['IdVg', 'HT IdVg', 'IdVd'], 'noise': ['nf_idrive']},
                suggested_params_by_tab={'dc': ['cg', 'u0', 'vs', 'vt0'], 'noise': ['fnscale','rg','gamma']},
                reference_results=reference_results)
    
    fv.gui()