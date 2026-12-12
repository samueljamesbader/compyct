"""Sweep definitions for simulations.

A *single sweep* is a one-dimensional list of values for one variable, e.g. a
gate voltage swept from 0 to 1 V.  A *sweep plan* pairs each value of an
outer variable with an inner single sweep, e.g. for a family of I-V curves.

>>> Sweep1D(0, 1, step=.25).to_numpy().tolist()
[0.0, 0.25, 0.5, 0.75, 1.0]
>>> plan = RectangularSweepPlan(slice(0, 1, .5), [0, 1.2])
>>> [(float(vo), vi.to_numpy().tolist()) for vo, vi in plan.iter_sweeps()]
[(0.0, [0.0, 0.5, 1.0]), (1.2, [0.0, 0.5, 1.0])]
"""
from typing import TYPE_CHECKING, Iterator, Mapping, Optional, Sequence, cast, overload

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

SWEEP_STEP_REL_TOL = 1e-3

class Sweep1D:
    """Base class for one-dimensional sweeps.

    Calling ``Sweep1D(...)`` directly dispatches to the appropriate subclass:
      - If supplied a ``slice``, ``dict``, or multiple arguments, calls ``LinSweep1D``
      - If supplied a single sequence/array, calls ``NonUniformSweep1D``.
    
    Also can be passed a ``LinSweep1D``, ``LogSweep1D`` or ``NonUniformSweep1D``
    directly to copy.  (A ``LogSweep1D`` is never chosen from raw arguments;
    construct it explicitly.)

    >>> type(Sweep1D(0, 1, step=.5)).__name__
    'LinSweep1D'
    >>> type(Sweep1D(slice(0, 1, .5))).__name__
    'LinSweep1D'
    >>> type(Sweep1D({'start': 0, 'stop': 1, 'nump': 3})).__name__
    'LinSweep1D'
    >>> type(Sweep1D([0, .1, 1])).__name__
    'NonUniformSweep1D'

    """
    @overload
    def __new__(cls, s: LogSweep1D, /) -> LogSweep1D: ...
    @overload
    def __new__(cls, s: LinSweep1DLike, /) -> LinSweep1D: ...
    @overload
    def __new__(cls, start:float, stop:float, step:Optional[float]=None, nump:Optional[int]=None) -> LinSweep1D: ...
    @overload
    def __new__(cls, values: NonUniformSweep1DLike, /) -> NonUniformSweep1D: ...
    def __new__(cls, *args, **kwargs) -> Sweep1D:
        target: type[Sweep1D] = cls if cls is not Sweep1D else Sweep1D._dispatch(*args, **kwargs)
        return object.__new__(target)

    @staticmethod
    def _dispatch(*args, **kwargs) -> type[Sweep1D]:
        """Choose the concrete subclass for the given constructor arguments.

        >>> Sweep1D._dispatch(0, 1, .5).__name__
        'LinSweep1D'
        >>> Sweep1D._dispatch((0, 1, 2)).__name__
        'NonUniformSweep1D'
        """
        if kwargs or len(args) > 1:
            return LinSweep1D
        if len(args) == 1:
            a = args[0]
            if isinstance(a, LogSweep1D):
                return LogSweep1D
            if isinstance(a, (LinSweep1D, slice, dict)):
                return LinSweep1D
            if isinstance(a, NonUniformSweep1D) or hasattr(a, '__len__'):
                return NonUniformSweep1D
            raise TypeError(f"Cannot construct a Sweep1D from a single {type(a).__name__}.")
        raise TypeError("Cannot construct a Sweep1D from no arguments.")

    def to_numpy(self) -> NDArray[np.float64]:
        """Return the sweep values as a new float64 array."""
        raise NotImplementedError("Subclasses must implement to_numpy()")

class LinSweep1D(Sweep1D):
    """Evenly spaced sweep from ``start`` to ``stop`` (both inclusive).

    Specify exactly one of ``step`` or ``nump`` (number of points); the other
    is derived.

    >>> s = LinSweep1D(0, 1, step=.25)
    >>> s.nump
    5
    >>> s = LinSweep1D(0, 1, nump=3)
    >>> s.step
    0.5
    >>> s.to_numpy().tolist()
    [0.0, 0.5, 1.0]

    Can also be built from a ``slice`` (``slice(start, stop, step)``), a
    ``dict`` of keyword arguments, or copy another ``LinSweep1D``:

    >>> LinSweep1D(slice(0, 1, .5)).to_numpy().tolist()
    [0.0, 0.5, 1.0]
    >>> LinSweep1D({'start': 0, 'stop': 1, 'nump': 2}).to_numpy().tolist()
    [0.0, 1.0]

    The step must evenly divide the range (to within ``SWEEP_STEP_REL_TOL``):

    >>> LinSweep1D(0, 1, step=.3)
    Traceback (most recent call last):
    ...
    ValueError: Step size 0.3 does not evenly divide the range [0, 1].
    >>> LinSweep1D(0, 1, step=.5, nump=3)
    Traceback (most recent call last):
    ...
    ValueError: One of either step or num_points must be specified.
    """

    @overload
    def __init__(self, s: LinSweep1DLike) -> None: ...
    def _from_existing(self, s: LinSweep1DLike) -> None:
        if isinstance(s, slice):
            self.__init__(start=s.start, stop=s.stop, step=s.step)
        elif isinstance(s, dict):
            self.__init__(**s) # type: ignore
        elif isinstance(s, LinSweep1D):
            self.start=s.start; self.stop=s.stop; self.step=s.step; self.nump=s.nump

    @overload
    def __init__(self, start:float, stop:float, step:Optional[float]=None, nump:Optional[int]=None) -> None: ...
    def _from_explicit(self, start:float, stop:float, step:Optional[float]=None, nump:Optional[int]=None) -> None:
        self.start:float = start
        self.stop:float = stop
        if (step is None) == (nump is None):
            raise ValueError("One of either step or num_points must be specified.")
        if step is not None:
            self.step:float = step
        else:
            assert nump is not None
            self.step:float = (stop - start) / (nump - 1)
        if nump is not None:
            if not isinstance(nump, int): raise ValueError("num_points must be an integer.")
            self.nump:int = nump
        else:
            assert step is not None
            self.nump:int = int((stop - start) / step) + 1
            if abs((stop - start) - (self.nump - 1) * step) > SWEEP_STEP_REL_TOL * abs(stop - start):
                raise ValueError(f"Step size {step} does not evenly divide the range [{start}, {stop}].")

    def __init__(self, *args, **kwargs):
        if len(args) == 1 and not kwargs: self._from_existing(args[0])
        else: self._from_explicit(*args, **kwargs)

    def to_numpy(self) -> NDArray[np.float64]:
        """Return the sweep values as a float64 array.

        >>> LinSweep1D(-1, 1, nump=5).to_numpy().tolist()
        [-1.0, -0.5, 0.0, 0.5, 1.0]
        """
        import numpy as np
        return np.linspace(self.start, self.stop, self.nump, dtype=np.float64)

    def to_slice(self) -> slice:
        """Return the sweep as ``slice(start, stop, step)``.

        >>> LinSweep1D(0, 1, nump=3).to_slice()
        slice(0, 1, 0.5)
        """
        return slice(self.start, self.stop, self.step)
type LinSweep1DLike = LinSweep1D | slice | dict[str, float|int]

class LogSweep1D(Sweep1D):
    """Logarithmically spaced sweep from ``start`` to ``stop`` (both inclusive).

    ``start`` and ``stop`` must be nonzero and of the same sign.  Specify
    exactly one of ``nump`` (number of points) or ``ppd`` (points per decade);
    the other is derived.

    >>> s = LogSweep1D(1, 1000, ppd=1)
    >>> s.nump
    4
    >>> s.to_numpy().tolist()
    [1.0, 10.0, 100.0, 1000.0]
    >>> s = LogSweep1D(1e3, 1e9, nump=13)
    >>> s.ppd
    2.0

    Can also be built from a ``dict`` of keyword arguments, or copy another
    ``LogSweep1D``:

    >>> LogSweep1D({'start': .01, 'stop': 1, 'ppd': 1}).to_numpy().tolist()
    [0.01, 0.1, 1.0]
    >>> type(Sweep1D(LogSweep1D(1, 10, nump=2))).__name__
    'LogSweep1D'

    Points-per-decade must give an integer number of steps over the range
    (to within ``SWEEP_STEP_REL_TOL``):

    >>> LogSweep1D(1, 50, ppd=1)
    Traceback (most recent call last):
    ...
    ValueError: 1 points per decade does not evenly divide the range [1, 50].
    >>> LogSweep1D(-1, 10, nump=3)
    Traceback (most recent call last):
    ...
    ValueError: Log sweep endpoints must be nonzero and of the same sign, got [-1, 10].
    """

    @overload
    def __init__(self, s: LogSweep1DLike) -> None: ...
    def _from_existing(self, s: LogSweep1DLike) -> None:
        if isinstance(s, dict):
            self.__init__(**s) # type: ignore
        elif isinstance(s, LogSweep1D):
            self.start=s.start; self.stop=s.stop; self.ppd=s.ppd; self.nump=s.nump

    @overload
    def __init__(self, start:float, stop:float, nump:Optional[int]=None, ppd:Optional[float]=None) -> None: ...
    def _from_explicit(self, start:float, stop:float, nump:Optional[int]=None, ppd:Optional[float]=None) -> None:
        import math
        if start == 0 or stop == 0 or (start < 0) != (stop < 0):
            raise ValueError(f"Log sweep endpoints must be nonzero and of the same sign, got [{start}, {stop}].")
        self.start:float = start
        self.stop:float = stop
        if (nump is None) == (ppd is None):
            raise ValueError("One of either nump or ppd must be specified.")
        decades = abs(math.log10(stop / start))
        if nump is not None:
            if not isinstance(nump, int): raise ValueError("nump must be an integer.")
            self.nump:int = nump
            self.ppd:float = (nump - 1) / decades if decades else math.inf
        else:
            assert ppd is not None
            self.ppd:float = ppd
            steps = decades * ppd
            self.nump:int = round(steps) + 1
            if abs(steps - (self.nump - 1)) > SWEEP_STEP_REL_TOL * max(steps, 1):
                raise ValueError(f"{ppd} points per decade does not evenly divide the range [{start}, {stop}].")

    def __init__(self, *args, **kwargs):
        if len(args) == 1 and not kwargs: self._from_existing(args[0])
        else: self._from_explicit(*args, **kwargs)

    def to_numpy(self) -> NDArray[np.float64]:
        """Return the sweep values as a float64 array.

        >>> LogSweep1D(-1, -100, nump=3).to_numpy().tolist()
        [-1.0, -10.0, -100.0]
        """
        import numpy as np
        return np.geomspace(self.start, self.stop, self.nump, dtype=np.float64)
type LogSweep1DLike = LogSweep1D | dict[str, float|int]

class NonUniformSweep1D(Sweep1D):
    """Sweep over an arbitrary list of values.

    >>> s = NonUniformSweep1D([0, .1, 1])
    >>> s.to_numpy().tolist()
    [0.0, 0.1, 1.0]

    If passed a NonUniformSweep1D, makes a new copy.

    >>> t = NonUniformSweep1D(s)
    >>> a = t.to_numpy(); a[0] = 99
    >>> t.to_numpy().tolist()
    [0.0, 0.1, 1.0]
    """
    def __init__(self, values: NonUniformSweep1DLike) -> None:
        if isinstance(values, NonUniformSweep1D):
            self._values = values.to_numpy()
        else:
            import numpy as np
            self._values: NDArray[np.float64] = np.array(values, dtype=np.float64)

    def to_numpy(self) -> NDArray[np.float64]:
        """Return a copy of the sweep values as a float64 array."""
        return self._values.copy()

if TYPE_CHECKING:
    type NonUniformSweep1DLike = NonUniformSweep1D | Sequence[float] | NDArray[np.float64]
    type Sweep1DLike = LinSweep1DLike | LogSweep1D | NonUniformSweep1DLike

class SweepPlan:
    """Base class for a two-level sweep: an inner sweep for each outer value."""
    
    outer_vals: Sequence[float]
    """The outer-variable values, in iteration order."""

    inner: str|None
    """The name of the inner sweep variable."""
    outer: str|None
    """The name of the outer sweep variable."""

    def iter_sweeps(self) -> Iterator[tuple[float, Sweep1D]]:
        """Yield ``(outer_val, inner_sweep)`` pairs."""
        raise NotImplementedError("Subclasses must implement iter_sweeps()")

    def iter_values(self, zigzag: bool = False) -> Iterator[tuple[float,float]]:
        """Yield ``(outer_val, inner_val)`` pairs.

        With ``zigzag``, every other inner sweep is traversed in reverse, so consecutive pairs
        stay close together across outer values (e.g. for warm-starting operating points).

        >>> plan = RectangularSweepPlan({'start': 0, 'stop': 1, 'nump': 2}, [0, 1, 2])
        >>> [(float(vo), float(vi)) for vo, vi in plan.iter_values(zigzag=True)]
        [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (2.0, 0.0), (2.0, 1.0)]
        """
        for i, (outer_val, inner_sweep) in enumerate(self.iter_sweeps()):
            inner_vals = inner_sweep.to_numpy()
            if zigzag and i % 2: inner_vals = inner_vals[::-1]
            for inner_val in inner_vals:
                yield outer_val, inner_val

class ZeroSweepPlan(SweepPlan):
    """Sweep plan with trivial zero sweeps."""

    outer_vals: Sequence[float] = []
    outer: str|None = None
    inner: str|None = None

    def iter_sweeps(self) -> Iterator[tuple[float, Sweep1D]]:
        return iter([(0,Sweep1D([0]))])

    def iter_values(self, zigzag: bool = False) -> Iterator[tuple[float,float]]:
        return iter([(0,0)])


class RectangularSweepPlan(SweepPlan):
    """Sweep plan with the same uniform inner sweep at every outer value.

    Args:
        inner_sweep: Anything accepted by ``LinSweep1D``.
        outer_vals: Anything accepted by ``Sweep1D``.

    >>> plan = RectangularSweepPlan({'start': 0, 'stop': 1, 'nump': 3}, slice(0, 2, 1))
    >>> [float(v) for v in plan.outer_vals]
    [0.0, 1.0, 2.0]
    >>> [(vo, vi.to_numpy().tolist()) for vo, vi in plan.iter_sweeps()]
    [(0.0, [0.0, 0.5, 1.0]), (1.0, [0.0, 0.5, 1.0]), (2.0, [0.0, 0.5, 1.0])]
    """
    def __init__(self, inner_sweep:Sweep1DLike, outer_vals:Sweep1DLike,
                 names:tuple[str|None, str|None] = (None, None)):
        self.inner, self.outer = names
        self.inner_sweep: Sweep1D = Sweep1D(inner_sweep)
        self.outer_vals: Sequence[float] = Sweep1D(outer_vals).to_numpy().tolist()

    def iter_sweeps(self) -> Iterator[tuple[float, Sweep1D]]:
        for outer_val in self.outer_vals:
            yield outer_val, self.inner_sweep

class UniformRectangularSweepPlan(RectangularSweepPlan):
    """Sweep plan with the same uniform inner sweep at every outer value, using a uniform grid."""

    def __init__(self, inner_sweep:LinSweep1DLike, outer_vals:Sweep1DLike,
                 names:tuple[str|None, str|None] = (None, None)):
        super().__init__(inner_sweep=inner_sweep, outer_vals=outer_vals, names=names)

class RaggedSweepPlan(SweepPlan):
    """Sweep plan with a possibly different inner sweep at each outer value.

    Args:
        sweeps: Mapping from outer value to its inner sweep; iteration
            follows the mapping's order.

    >>> plan = RaggedSweepPlan({0: Sweep1D(0, 1, nump=2),
    ...                         1: Sweep1D([0, .2, .5])})
    >>> plan.outer_vals
    [0, 1]
    >>> [(vo, vi.to_numpy().tolist()) for vo, vi in plan.iter_sweeps()]
    [(0, [0.0, 1.0]), (1, [0.0, 0.2, 0.5])]
    """
    def __init__(self, sweeps:Mapping[float, Sweep1D], names:tuple[str|None, str|None] = (None, None)):
        self.inner, self.outer = names
        self.outer_vals = list(sweeps.keys())
        self._sweeps = sweeps

    def iter_sweeps(self) -> Iterator[tuple[float, Sweep1D]]:
        yield from self._sweeps.items()