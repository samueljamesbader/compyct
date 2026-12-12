from compyct.model.vamodel import VaModel

_bias_tee_models: dict[int, VaModel] = {}
def get_bias_tee_model(which: int = 1) -> VaModel:
    """Return a singleton ideal bias tee model `bias_tee{which}` from bench_components.va.

    Ports are (dc, rf, rfdc).

    - which=1: switched by analysis("static"); DC / small-signal benches.
    - which=2: like 1, but transient-safe.
    - which=3: switched by its ``mode`` instance parameter, set by the testbench;
      for simulators that don't re-evaluate analysis("static") in small-signal
      analyses (VACASK).

    See docs/source/bench_components.md for how each model works and its caveats.
    """
    if which not in _bias_tee_models:
        from importlib import resources
        with resources.as_file(resources.files("compyct.testbenches")/"bench_components.va") as vapath:
            _bias_tee_models[which] = VaModel.from_va_file(vapath=vapath, module_name=f"bias_tee{which}")
    return _bias_tee_models[which]

_idrive_vbiaser_model: VaModel | None = None
def get_idrive_vbiaser_model() -> VaModel:
    """Return a singleton current-driven voltage biaser model `idrive_vbiaser` from bench_components.va.

    Ports are (vp, vn, cp, cn). Sets V(vp,vn), bounded to (vmin, vmax), so that the
    current through cp -> cn equals idrive. Instance parameters idrive, vmin, vmax, mode;
    vmin and vmax must be set (vmax > vmin). mode=1 holds V(vp,vn) at mid-range: solve
    with it first to start the servo, and switch to it for small-signal analyses.

    See docs/source/bench_components.md for how it works and its caveats.
    """
    global _idrive_vbiaser_model
    if _idrive_vbiaser_model is None:
        from importlib import resources
        with resources.as_file(resources.files("compyct.testbenches")/"bench_components.va") as vapath:
            _idrive_vbiaser_model = VaModel.from_va_file(vapath=vapath, module_name="idrive_vbiaser")
    return _idrive_vbiaser_model

_source_impedance_model: VaModel | None = None
def get_source_impedance_model() -> VaModel:
    """Return a singleton switchable noiseless series impedance model `source_impedance` from
    bench_components.va.

    Ports are (p, n). Instance parameters r [Ohm], l [H] and mode: mode=0 is r in series with l
    (r = l = 0 is a short), mode=1 is an open.

    See docs/source/bench_components.md.
    """
    global _source_impedance_model
    if _source_impedance_model is None:
        from importlib import resources
        with resources.as_file(resources.files("compyct.testbenches")/"bench_components.va") as vapath:
            _source_impedance_model = VaModel.from_va_file(vapath=vapath, module_name="source_impedance")
    return _source_impedance_model

if __name__ == "__main__":
    import dotenv
    dotenv.load_dotenv()
    print(get_bias_tee_model().model_type)