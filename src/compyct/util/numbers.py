from typing import Literal


DEFAULT_TEMP_C: float = 27

def strnum2flt(strnum: str | float, flavor: Literal['spice', 'spectre', 'veriloga'] | None = None) -> float:
    """Convert a numeric string with an optional SI-prefix suffix to a float.

    Plain numbers (anything ``float()`` accepts) are returned directly.  Otherwise the
    last character is treated as a single SI prefix from ``a, f, p, n, u, m, k, g``
    (case-insensitive) or ``meg`` (mega, case-insensitive).

    Warning: a trailing uppercase ``M`` is ambiguous: SPICE is case-insensitive so ``M``
    means milli, whereas Spectre is case-sensitive so ``M`` means mega.  In that case
    ``flavor`` must be given to disambiguate.

    Args:
        strnum: The value to convert, e.g. ``"1.5u"`` or ``"10meg"``.
        flavor: Simulator convention used to interpret a trailing ``"M"``;
            ``'spice'`` (milli) or ``'spectre'`` (mega).  Ignored otherwise.

    Returns:
        The numeric value as a float.

    Raises:
        ValueError: If ``strnum`` ends in ``"M"`` and no flavor is given, or if the part
            before the prefix is not a valid float.
        KeyError: If the suffix is not a recognized SI prefix.

    Examples:
        >>> strnum2flt("2.5")
        2.5
        >>> strnum2flt("1e-3")
        0.001
        >>> strnum2flt("10n")
        1e-08
        >>> strnum2flt("3K")
        3000.0
        >>> strnum2flt("2meg")
        2000000.0
        >>> strnum2flt("1.5G")
        1500000000.0
        >>> strnum2flt("5M", flavor='spectre')
        5000000.0
        >>> strnum2flt("5M", flavor='spice')
        0.005
        >>> strnum2flt("5M")
        Traceback (most recent call last):
            ...
        ValueError: Asked to convert 5M but 'M' is an ambiguous unit ...
    """
    # First see if it's just a number
    try: return float(strnum)

    # If not, assume there's an Si factor
    except:
        strnum = str(strnum)

        # Handle M/meg ambiguity
        if strnum[-1]=="M":
            if flavor in ('spectre', 'veriloga'): pass
            elif flavor=='spice': strnum=strnum[:-1]+'m'
            else:
                raise ValueError(f"Asked to convert {strnum} but "\
                "'M' is an ambiguous unit between spice (where case-insensitive M->milli) "\
                "and spectre (where case-sensitive M->mega). Flavor was not specified.")
        else: strnum=strnum.lower().replace("meg","M")

        # Now any Si factor should be single-character.  Try parsing
        try: fpart=float(strnum[:-1])
        except: raise ValueError(f"{strnum} doesn't make sense as a float + prefix")

        # Convert
        return fpart*\
            {'a':1e-18,'f':1e-15,'p':1e-12,'n':1e-9,
             'u':1e-6,'m':1e-3,'k':1e3,'M':1e6,'g':1e9,'t':1e12}[strnum[-1]]

def flt2strnum(flt: float|str, flavor: Literal['spice', 'spectre', 'veriloga'] | None = None) -> str:
    """Format a number as a string with an SI-prefix suffix.

    Picks the largest SI prefix (``p`` to ``G``, i.e. 1e-12 to 1e9) that does not
    exceed the magnitude of ``flt``.  Values outside that range keep the end-of-range
    prefix (e.g. ``0.001p``, ``5000G``).  The mantissa is formatted with ``:g``, so it
    is limited to 6 significant digits.

    For 1e6, the suffix depends on ``flavor``: ``'spectre'`` gives ``M``, ``'spice'``
    gives ``meg``.  With no flavor, mega is avoided entirely and ``k`` is used instead,
    so the result is unambiguous in either simulator.

    Args:
        flt: The value to format.  A string is first parsed with :func:`strnum2flt`
            using the same ``flavor`` (so a trailing ``"M"`` raises if it is ``None``).
        flavor: Simulator convention for the mega suffix; ``'spice'``, ``'spectre'``,
            or ``None`` to avoid mega.

    Returns:
        The formatted string, e.g. ``"2.2n"``.

    Raises:
        ValueError: If ``flavor`` is not ``'spice'``, ``'spectre'`` or ``None``.

    Examples:
        >>> flt2strnum(2.2e-9)
        '2.2n'
        >>> flt2strnum(-3.3e-6)
        '-3.3u'
        >>> flt2strnum(1.5)
        '1.5'
        >>> flt2strnum(0)
        '0'
        >>> flt2strnum(4.7e-13)
        '0.47p'
        >>> flt2strnum(2.5e6)
        '2500k'
        >>> flt2strnum(2.5e6, flavor='spice')
        '2.5meg'
        >>> flt2strnum(2.5e6, flavor='spectre')
        '2.5M'
        >>> flt2strnum(5e9)
        '5G'
        >>> flt2strnum("10n")
        '10n'
        >>> flt2strnum("5M", flavor='spectre')
        '5M'
        >>> strnum2flt(flt2strnum(5e9))
        5000000000.0
    """
    import numpy as np

    # If given a string, convert to float first
    if isinstance(flt,str): flt = strnum2flt(flt, flavor=flavor)

    # Compute nearest Si prefix less than the magnitude of flt
    if flt==0: return '0'
    ord=np.clip(np.floor(np.log10(np.abs(flt))/3)*3,-12,9)

    # If flavor is unspecified,
    # just use a smaller Si factor to avoid the ambiguous 1e6 case
    if (flavor is None) and ord==6: ord=3

    # Add Si factor
    if flavor in ('spectre', 'veriloga'):
        si={-12:'p',-9:'n',-6:'u',-3:'m',0:'',3:'k',6:'M',9:'G'}[ord]
    elif flavor in ['spice',None]:
        si={-12:'p',-9:'n',-6:'u',-3:'m',0:'',3:'k',6:'meg',9:'G'}[ord]
    else: raise ValueError(f"Unknown language flavor {flavor}, should be 'spice' or 'spectre'.")

    # Convert
    return f'{(flt/10**ord):.8g}{si}'

_ureg=None
def get_ureg():
    global _ureg
    if _ureg is None:
        from pint import UnitRegistry
        _ureg=UnitRegistry()
        _ureg.define("square = 1 = sq")
    return _ureg

# TODO: REMOVE if not using
#class NLNum():
#    """ Number stored as either string or float.
#    
#    It's useful to allow numbers to remain in their specified format so that
#    reading them in and printing them back can be guaranteed not to change any digits.
#    """
#    def __init__(self, num:float|str):
#        self._given_as = 'str' if isinstance(num,str) else 'float'
#        self._num = num
#    
#    def as_float(self):
#        return self._num if self._given_as == 'float' else strnum2flt(self._num)
#
#    def as_str(self):
#        return self._num if self._given_as == 'str' else flt2strnum(self._num)
#
#    def as_given(self):
#        return self._num