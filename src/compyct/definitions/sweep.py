"""Sweep definitions for simulations.

A *single sweep* is a one-dimensional list of values for one variable, e.g. a
gate voltage swept from 0 to 1 V.  A *sweep plan* pairs each value of an
outer variable with an inner single sweep, e.g. for a family of I-V curves.

>>> SingleSweep(0, 1, step=.25).to_numpy().tolist()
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

class SingleSweep:
    """Base class for one-dimensional sweeps.

    Calling ``SingleSweep(...)`` directly dispatches to the appropriate subclass:
      - If supplied a ``slice``, ``dict``, or multiple arguments, calls ``SingleUniformSweep``
      - If supplied a single sequence/array, calls ``SingleNonUniformSweep``.
    
    Also can be passed a ``SingleUniformSweep`` or ``SingleNonUniformSweep`` directly to copy.

    >>> type(SingleSweep(0, 1, step=.5)).__name__
    'SingleUniformSweep'
    >>> type(SingleSweep(slice(0, 1, .5))).__name__
    'SingleUniformSweep'
    >>> type(SingleSweep({'start': 0, 'stop': 1, 'nump': 3})).__name__
    'SingleUniformSweep'
    >>> type(SingleSweep([0, .1, 1])).__name__
    'SingleNonUniformSweep'

    """
    @overload
    def __new__(cls, s: SingleUniformSweepLike, /) -> SingleUniformSweep: ...
    @overload
    def __new__(cls, start:float, stop:float, step:Optional[float]=None, nump:Optional[int]=None) -> SingleUniformSweep: ...
    @overload
    def __new__(cls, values: SingleNonUniformSweepLike, /) -> SingleNonUniformSweep: ...
    def __new__(cls, *args, **kwargs) -> SingleSweep:
        target: type[SingleSweep] = cls if cls is not SingleSweep else SingleSweep._dispatch(*args, **kwargs)
        return object.__new__(target)

    @staticmethod
    def _dispatch(*args, **kwargs) -> type[SingleSweep]:
        """Choose the concrete subclass for the given constructor arguments.

        >>> SingleSweep._dispatch(0, 1, .5).__name__
        'SingleUniformSweep'
        >>> SingleSweep._dispatch((0, 1, 2)).__name__
        'SingleNonUniformSweep'
        """
        if kwargs or len(args) > 1:
            return SingleUniformSweep
        if len(args) == 1:
            a = args[0]
            if isinstance(a, (SingleUniformSweep, slice, dict)):
                return SingleUniformSweep
            if isinstance(a, SingleNonUniformSweep) or hasattr(a, '__len__'):
                return SingleNonUniformSweep
            raise TypeError(f"Cannot construct a SingleSweep from a single {type(a).__name__}.")
        raise TypeError("Cannot construct a SingleSweep from no arguments.")

    def to_numpy(self) -> NDArray[np.float64]:
        """Return the sweep values as a new float64 array."""
        raise NotImplementedError("Subclasses must implement to_numpy()")

class SingleUniformSweep(SingleSweep):
    """Evenly spaced sweep from ``start`` to ``stop`` (both inclusive).

    Specify exactly one of ``step`` or ``nump`` (number of points); the other
    is derived.

    >>> s = SingleUniformSweep(0, 1, step=.25)
    >>> s.nump
    5
    >>> s = SingleUniformSweep(0, 1, nump=3)
    >>> s.step
    0.5
    >>> s.to_numpy().tolist()
    [0.0, 0.5, 1.0]

    Can also be built from a ``slice`` (``slice(start, stop, step)``), a
    ``dict`` of keyword arguments, or copy another ``SingleUniformSweep``:

    >>> SingleUniformSweep(slice(0, 1, .5)).to_numpy().tolist()
    [0.0, 0.5, 1.0]
    >>> SingleUniformSweep({'start': 0, 'stop': 1, 'nump': 2}).to_numpy().tolist()
    [0.0, 1.0]

    The step must evenly divide the range (to within ``SWEEP_STEP_REL_TOL``):

    >>> SingleUniformSweep(0, 1, step=.3)
    Traceback (most recent call last):
    ...
    ValueError: Step size 0.3 does not evenly divide the range [0, 1].
    >>> SingleUniformSweep(0, 1, step=.5, nump=3)
    Traceback (most recent call last):
    ...
    ValueError: One of either step or num_points must be specified.
    """

    @overload
    def __init__(self, s: SingleUniformSweepLike) -> None: ...
    def _from_existing(self, s: SingleUniformSweepLike) -> None:
        if isinstance(s, slice):
            self.__init__(start=s.start, stop=s.stop, step=s.step)
        elif isinstance(s, dict):
            self.__init__(**s) # type: ignore
        elif isinstance(s, SingleUniformSweep):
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

        >>> SingleUniformSweep(-1, 1, nump=5).to_numpy().tolist()
        [-1.0, -0.5, 0.0, 0.5, 1.0]
        """
        import numpy as np
        return np.linspace(self.start, self.stop, self.nump, dtype=np.float64)

    def to_slice(self) -> slice:
        """Return the sweep as ``slice(start, stop, step)``.

        >>> SingleUniformSweep(0, 1, nump=3).to_slice()
        slice(0, 1, 0.5)
        """
        return slice(self.start, self.stop, self.step)
type SingleUniformSweepLike = SingleUniformSweep | slice | dict[str, float|int] 

class SingleNonUniformSweep(SingleSweep):
    """Sweep over an arbitrary list of values.

    >>> s = SingleNonUniformSweep([0, .1, 1])
    >>> s.to_numpy().tolist()
    [0.0, 0.1, 1.0]

    If passed a SingleNonUniformSweep, makes a new copy.

    >>> t = SingleNonUniformSweep(s)
    >>> a = t.to_numpy(); a[0] = 99
    >>> t.to_numpy().tolist()
    [0.0, 0.1, 1.0]
    """
    def __init__(self, values: SingleNonUniformSweepLike) -> None:
        if isinstance(values, SingleNonUniformSweep):
            self._values = values.to_numpy()
        else:
            import numpy as np
            self._values: NDArray[np.float64] = np.array(values, dtype=np.float64)

    def to_numpy(self) -> NDArray[np.float64]:
        """Return a copy of the sweep values as a float64 array."""
        return self._values.copy()

if TYPE_CHECKING:
    type SingleNonUniformSweepLike = SingleNonUniformSweep | Sequence[float] | NDArray[np.float64]
    type SingleSweepLike = SingleUniformSweepLike | SingleNonUniformSweepLike

class SweepPlan:
    """Base class for a two-level sweep: an inner sweep for each outer value.

    Attributes:
        outer_vals: The outer-variable values, in iteration order.
    """
    outer_vals:Sequence[float]

    def iter_sweeps(self) -> Iterator[tuple[float, SingleSweep]]:
        """Yield ``(outer_val, inner_sweep)`` pairs."""
        raise NotImplementedError("Subclasses must implement iter_sweeps()")

class RectangularSweepPlan(SweepPlan):
    """Sweep plan with the same uniform inner sweep at every outer value.

    Args:
        inner_sweep: Anything accepted by ``SingleUniformSweep``.
        outer_vals: Anything accepted by ``SingleSweep``.

    >>> plan = RectangularSweepPlan({'start': 0, 'stop': 1, 'nump': 3}, slice(0, 2, 1))
    >>> [float(v) for v in plan.outer_vals]
    [0.0, 1.0, 2.0]
    >>> [(vo, vi.to_numpy().tolist()) for vo, vi in plan.iter_sweeps()]
    [(0.0, [0.0, 0.5, 1.0]), (1.0, [0.0, 0.5, 1.0]), (2.0, [0.0, 0.5, 1.0])]
    """
    def __init__(self, inner_sweep:SingleUniformSweepLike, outer_vals:SingleSweepLike):
        self.inner_sweep: SingleUniformSweep = SingleUniformSweep(inner_sweep)
        self.outer_vals: Sequence[float] = SingleSweep(outer_vals).to_numpy().tolist()

    def iter_sweeps(self) -> Iterator[tuple[float, SingleSweep]]:
        for outer_val in self.outer_vals:
            yield outer_val, self.inner_sweep

class RaggedSweepPlan(SweepPlan):
    """Sweep plan with a possibly different inner sweep at each outer value.

    Args:
        sweeps: Mapping from outer value to its inner sweep; iteration
            follows the mapping's order.

    >>> plan = RaggedSweepPlan({0: SingleSweep(0, 1, nump=2),
    ...                         1: SingleSweep([0, .2, .5])})
    >>> plan.outer_vals
    [0, 1]
    >>> [(vo, vi.to_numpy().tolist()) for vo, vi in plan.iter_sweeps()]
    [(0, [0.0, 1.0]), (1, [0.0, 0.2, 0.5])]
    """
    def __init__(self, sweeps:Mapping[float, SingleSweep]):
        self.outer_vals = list(sweeps.keys())
        self._sweeps = sweeps

    def iter_sweeps(self) -> Iterator[tuple[float, SingleSweep]]:
        yield from self._sweeps.items()
