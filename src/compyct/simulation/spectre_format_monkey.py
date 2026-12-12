"""Monkey-patched ``InSpice.Spice.Spectre.format_spectre_value``: floats keep a float literal.

InSpice formats values with ``'{:.6g}'``, which writes an integer-valued float such as 2.0 as
``2``.  VACASK reads ``2`` as an integer, so a subcircuit parameter expression like
``Z0 * (A - 1) / (A + 1)`` with A=2.0 is evaluated with integer division.  Here Python
integers (and bools) stay integers, and a float always keeps a ``.`` or an exponent.

TODO: fix this in InSpice itself (and update its tests that expect e.g. ``r=1000``), then
remove this module.

Importing this module applies the patch (idempotently).  Modules that bind
``format_spectre_value`` at import time must import this module first.
"""
import numpy as np

import InSpice.Spice.Spectre as _spectre
import InSpice.Spice.Vacask.Simulation as _vacask_simulation

_original_format_spectre_value = _spectre.format_spectre_value


def format_spectre_value(value):
    """Format a value for Spectre output, stripping units; floats keep a float literal."""
    if isinstance(value, (bool, int, np.integer)):
        return str(int(value))
    s = _original_format_spectre_value(value)
    try:
        float(value)
    except (TypeError, ValueError):
        return s    # not a number: passed through as is
    # 'inf' and 'nan' already aren't integer literals
    return s if any(c in s for c in '.eEn') else s + '.0'


if getattr(_spectre.format_spectre_value, '__module__', None) != __name__:
    _spectre.format_spectre_value = format_spectre_value
    # Bound at import time there
    _vacask_simulation.format_spectre_value = format_spectre_value # type: ignore -- patching
