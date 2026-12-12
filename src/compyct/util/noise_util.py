"""Two-port noise parameters from the ABCD (chain) noise representation.

See docs/source/noise_math.md for the conventions and derivations.
"""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import ArrayLike

T0 = 290.0
"""Standard noise temperature [K], of the source in the definition of the noise factor."""


def source_referred_psd(Sv: ArrayLike, Si: ArrayLike, C: ArrayLike, Zs: ArrayLike) -> np.ndarray:
    """``S(Zs) = Sv + |Zs|^2 Si + 2 Re(Zs C*)``: the noise PSD referred to the voltage of a
    source of impedance Zs [V²/Hz]."""
    import numpy as np
    Zs = np.asarray(Zs, dtype=complex)
    return np.asarray(Sv) + np.abs(Zs)**2*np.asarray(Si) + 2*np.real(Zs*np.conj(C))


def abcd_noise_from_source_impedances(S_short: ArrayLike, S_open: ArrayLike,
        S_r: ArrayLike, r: ArrayLike, S_x: ArrayLike, x: ArrayLike)\
        -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ABCD noise correlations ``(Sv, Si, C)`` from the source-referred noise PSDs with four
    source impedances.

    Args:
        S_short: Referred to an ideal voltage source (Zs = 0) [V²/Hz]; this is Sv.
        S_open: Referred to an ideal current source (Zs = inf) [A²/Hz]; this is Si.
        S_r: Referred to a voltage source behind a resistance r (Zs = r) [V²/Hz].
        r: That resistance [Ohm], nonzero.
        S_x: Referred to a voltage source behind a reactance x (Zs = jx) [V²/Hz].
        x: That reactance [Ohm], nonzero.
    """
    import numpy as np
    Sv, Si, S_r, r, S_x, x = (np.asarray(a, dtype=float) for a in (S_short, S_open, S_r, r, S_x, x))
    C = (S_r - Sv - r**2*Si)/(2*r) + 1j*(S_x - Sv - x**2*Si)/(2*x)
    return Sv, Si, C


def noise_params_from_abcd_noise(Sv: ArrayLike, Si: ArrayLike, C: ArrayLike)\
        -> dict[str, np.ndarray]:
    """Noise parameters from the ABCD noise correlations ``Sv = <|e|^2>``, ``Si = <|i|^2>``
    and ``C = <e i*>``.

    Returns:
        ``{'NFmin': ..., 'Rn': ..., 'Gopt': ..., 'Bopt': ..., 'N': ...}``: the minimum noise
        figure [dB], noise resistance [Ohm], optimum source conductance and susceptance [S], and
        Lange's invariant ``N = Rn*Gopt``.  Gopt can be NaN in the degenerate case described in
        docs/source/noise_math.md.
    """
    import numpy as np
    from scipy.constants import Boltzmann as kb
    Sv, Si, C = np.asarray(Sv, dtype=float), np.asarray(Si, dtype=float), np.asarray(C, dtype=complex)
    Yc = np.conj(C)/Sv
    Rn = Sv/(4*kb*T0)
    Gu = (Si - np.abs(Yc)**2*Sv)/(4*kb*T0)
    Gopt = np.sqrt(Gu/Rn + Yc.real**2)
    Fmin = 1 + 2*Rn*(Yc.real + Gopt)
    return {'NFmin': 10*np.log10(Fmin), 'Rn': Rn, 'Gopt': Gopt, 'Bopt': -Yc.imag, 'N': Rn*Gopt}
