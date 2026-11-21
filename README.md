# Compyct
Open-source semiconductor compact model fitting

# Notes about Licenses
*I am not a lawyer, and this is not legal advice.*

This codebase itself is currently licensed under AGPL-3.0, though we reserve the right to change that in the future.  However, usage of the codebase may involve other projects with their own licenses:
- Simulators: If you use Ngspice as the underlying simulator, [Ngspice](https://ngspice.sourceforge.io/devel.html) is (at time of writing) BSD-3-Clause, while, if you use VACASK as the underlying simulator VACASK is (at time of writing) AGPL-3.0.  This project can interact with VACASK using Python bindings, and the [VACASK README](https://codeberg.org/arpadbuermen/VACASK#agpl-interpretation) interprets that to form a "combined work".  Other simulators may be entirely proprietary.
- Verilog models: Certain models are provided in `src/compyct/standard_models`.  In each case, the relevant LICENSE (often ECL-2.0) and NOTICE is provided in the same directory, and should be understood to apply only to the .va file therein.