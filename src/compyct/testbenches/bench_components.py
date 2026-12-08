from compyct.model.vamodel import VaModel

_bias_tee_models: dict[int, VaModel] = {}
def get_bias_tee_model(which: int = 1) -> VaModel:
    """Return a singleton ideal bias tee model `bias_tee{which}` from bench_components.va.

    Ports are (dc, rf, rfdc). Use which=1 for DC / small-signal benches only;
    use which=2 if the bench also runs transient or other large-signal analyses.
    See docs/source/bench_components.md for how each model works and its caveats.
    """
    if which not in _bias_tee_models:
        from importlib import resources
        with resources.as_file(resources.files("compyct.testbenches")/"bench_components.va") as vapath:
            _bias_tee_models[which] = VaModel.from_va_file(vapath=vapath, module_name=f"bias_tee{which}")
    return _bias_tee_models[which]

if __name__ == "__main__":
    import dotenv
    dotenv.load_dotenv()
    print(get_bias_tee_model().model_type)