"""Parameter schemas and immutable parameter-value patches.

A :class:`ParamSchema` describes a set of model parameters, including their
types, defaults, units, and display metadata. Defaults may be literal values or
expressions evaluated in terms of other parameters.

A :class:`ParamPatch` is an immutable, possibly partial mapping of values
associated with one schema. Patches can be completed with defaults, combined,
or translated between related schemas.

Example:
    >>> schema = ParamSchema("device", {
    ...     "length": {"default": 1e-6, "units": "m"},
    ...     "nf": {"default": 2, "dtype": int, "category": "Geometry"},
    ... })
    >>> schema.get_default("length", {})
    1e-06
    >>> dict(schema.mcp_(length=2e-6)) # short for make_complete_patch
    {'length': 2e-06, 'nf': 2}
    >>> dict(schema.mpp_(length=2e-6)) # short for make_partial_patch
    {'length': 2e-06}

"""

import builtins
from dataclasses import dataclass
from functools import wraps
from os import PathLike
from types import CodeType
from enum import StrEnum, auto
from typing import Any, Collection, Literal, Mapping, Self, cast, overload
import weakref

class ParamPlace(StrEnum):
    """Indicate where a parameter's value applies.

    ``MODEL`` values configure the model as a whole. ``INSTANCE`` values
    configure an individual use of that model in a circuit.
    """

    MODEL = auto()
    INSTANCE = auto()

class ParamValidationError(ValueError):
    """Base class for errors found when validating a parameter value."""

class UnknownParamError(ParamValidationError):
    """The parameter name is not in the schema."""

class ParamTypeError(ParamValidationError):
    """The value is not of the parameter's dtype."""

class ParamBoundsError(ParamValidationError):
    """The value lies outside the parameter's lower/upper bounds."""

class ParamExcludedError(ParamValidationError):
    """The value equals the parameter's excluded value."""

@dataclass(slots=True, frozen=True, kw_only=True)
class ParamDef:
    """Describe one parameter in a :class:`ParamSchema`.

    This class is mainly meant for internal use by ParamSchema
    as a space-efficient quasi-struct and typing aide. ParamSchema
    functions (with their appropriate caching) should be the main
    way to access the contents of these objects externally.

    Exactly one of ``default`` and ``default_expr`` must be supplied. A default
    expression is a Python expression evaluated over other parameters in the
    same schema when a default is needed.
    """

    default: float|int|str|None = None
    """Literal default value."""
    default_expr: str|None = None
    """Python expression used to compute a default."""
    place: ParamPlace = ParamPlace.INSTANCE
    """Whether the parameter applies to a model or a model instance."""
    dtype: type[float|int|str] = float
    """Runtime type accepted for values of this parameter."""
    lower: int|float|None = None
    """Optional lower bound."""
    lower_inclusive: bool = True
    """Whether a value equal to ``lower`` is allowed."""
    upper: int|float|None = None
    """Optional upper bound."""
    upper_inclusive: bool = True
    """Whether a value equal to ``upper`` is allowed."""
    exc: int|float|None = None
    """Optional excluded value."""
    category: str|None = None
    """Group used when categorizing parameters, or ``None``."""
    units: str = ""
    """Units used for values and calculations."""
    display_units: str|None = None
    """Optional units used when presenting values."""
    description: str = ""
    """Human-readable parameter description."""

    def __post_init__(self):
        """Validate that the parameter has exactly one default source."""
        if (self.default is None) == (self.default_expr is None):
            raise ValueError("Must specify exactly one of default or default_expr.")

type ParamDefLike = ParamDef | dict[str,Any]
"""A :class:`ParamDef` or a mapping accepted by its constructor."""


class ParamSchema():
    """Definitions, bounds, and display metadata for a parameter set.

    Schemas provide typed defaults, metadata lookups, categorization, derived
    expressions, and patch construction.
    
    Some parameter schemas may be related (e.g. a derived schema based on
    simplification of a base schema).  Subclasses should define the translations
    by implementing the `_sub_translate_patch` method.
    """

    def __init__(self, name: str, pdict:dict[str,ParamDefLike],
                 irrelevancies:dict[str,dict[tuple[str|float],list[str]]]|None=None,
                 base: ParamSchema|None = None):
        """Create a schema from parameter definitions or definition mappings.

        Args:
            name: Name used to identify patches from this schema.
            pdict: Parameter names mapped to `ParamDef` objects or keyword
                mappings accepted by `ParamDef`.
            irrelevancies: Optional controller values mapped to parameters
                that are irrelevant in those scenarios.
            base: Related base schema, or this schema when omitted.
        """

        self.name= name
        self.base= base or self
        def to_param_def(k: str, v: ParamDefLike) -> ParamDef:
            try: return v if isinstance(v, ParamDef) else ParamDef(**v)
            except Exception as e: raise ValueError(f"Failed to convert {k}={v} to ParamDef") from e
        self._pdict: dict[str,ParamDef] = {k: to_param_def(k, v) for k,v in pdict.items()}

        # Named derived-quantity expressions, see setup_expr/eval_expr
        self._exprs: dict[str,tuple[CodeType,dict[str,float|int|str]]|None] = {}

        # misc caches
        self._disp_scale: dict[str,float] = {}
        self._literal_defaults: dict[str, float|int|str] = {}
        self._potential_irrelevancies_cache={}
        self._model_params: frozenset[str] = frozenset(
            k for k,v in self._pdict.items() if v.place==ParamPlace.MODEL)
        self._instance_params: frozenset[str] = frozenset(
            k for k,v in self._pdict.items() if v.place==ParamPlace.INSTANCE)

        # Collate categorization
        self._cat_to_params: dict[str,list[str]] = {}
        for k,v in self._pdict.items():
            cat=v.category or 'Uncategorized'
            if cat not in self._cat_to_params:
                self._cat_to_params[cat]=[]
            self._cat_to_params[cat].append(k)

        # Validate irrelevancies
        self._irrelevancies: dict[str,dict[tuple[str|float],list[str]]] = irrelevancies or {}
        for cntlr,scenarios in self._irrelevancies.items():
            assert cntlr in self._pdict, f"Specified an irrelevancy using unknown controller param {cntlr}"
            for vals, cntlds in list(scenarios.items()):
                if not all(isinstance(v,self._pdict[cntlr].dtype) for v in vals):
                    raise TypeError(f"Values {vals} for controller {cntlr} do not match expected type {self._pdict[cntlr].dtype}")
                for cntld in cntlds:
                    assert cntld in self._pdict, f"Specified an irrelevancy of unknown param {cntld} with controller {cntlr}"

    def __eq__(self, other: object) -> bool:
        """Compare schemas, with same-type equality defined by subclasses."""
        if type(other) is not type(self): return False
        else: raise NotImplementedError(f"General ParamSchema equality to be implemented in subclasses, attempted {type(self)} and {type(other)}")

    def __contains__(self, item):
        """Return whether *item* is a parameter name in this schema."""
        return item in self._pdict

    def get_dtype(self, param:str) -> type[float|int|str]:
        """Return the runtime type accepted for a parameter's values."""
        return self._pdict[param].dtype

    def validate(self, param:str, value:Any) -> None:
        """Check *value* against the schema's rules for *param*.

        Raises:
            UnknownParamError: If *param* is not in the schema.
            ParamTypeError: If *value* is not of the parameter's dtype.
            ParamBoundsError: If *value* lies outside the lower or upper bound
                (a value equal to an exclusive bound counts as outside).
            ParamExcludedError: If *value* equals the parameter's excluded value.

        All of these are :class:`ValueError` subclasses.

        Example:
            >>> schema = ParamSchema("device", {
            ...     "nf": {"default": 2, "dtype": int, "lower": 1, "upper": 8, "exc": 3},
            ...     "r":  {"default": 1.0, "lower": 0.0, "lower_inclusive": False}})
            >>> schema.validate("nf", 4)
            >>> for name, v in [("nf", "4"), ("nf", 0), ("nf", 9), ("nf", 3), ("zz", 4), ("r", 0.0)]:
            ...     try: schema.validate(name, v)
            ...     except ValueError as exc: print(type(exc).__name__)
            ParamTypeError
            ParamBoundsError
            ParamBoundsError
            ParamExcludedError
            UnknownParamError
            ParamBoundsError
            >>> schema.validate("nf", 8)  # bounds are inclusive by default
            >>> try: schema.validate("r", 0.0)
            ... except ParamBoundsError as exc: print(exc)
            Parameter r=0.0 is outside its bounds (0.0:inf)
        """
        if param not in self:
            raise UnknownParamError(f"Unknown parameter {param}")
        pdef=self._pdict[param]
        if not isinstance(value,pdef.dtype):
            raise ParamTypeError(f"Incorrect type for parameter {param}: "
                                 f"expected {pdef.dtype}, got {type(value)}")
        if isinstance(value, (float, int)):
            lo, hi = pdef.lower, pdef.upper
            if (lo is not None and (value<lo if pdef.lower_inclusive else value<=lo)) or \
               (hi is not None and (value>hi if pdef.upper_inclusive else value>=hi)):
                interval = ("[" if lo is not None and pdef.lower_inclusive else "(") \
                    + f"{'-inf' if lo is None else lo}:{'inf' if hi is None else hi}" \
                    + ("]" if hi is not None and pdef.upper_inclusive else ")")
                raise ParamBoundsError(f"Parameter {param}={value!r} is outside its bounds {interval}")
            if pdef.exc is not None and value==pdef.exc:
                raise ParamExcludedError(f"Parameter {param} may not take the excluded value {pdef.exc}")

    def get_place(self, param:str) -> ParamPlace:
        """Return whether a parameter is model- or instance-scoped."""
        return self._pdict[param].place

    def get_model_params(self) -> frozenset[str]:
        """Return the names of all model-scoped parameters."""
        return self._model_params

    def get_instance_params(self) -> frozenset[str]:
        """Return the names of all instance-scoped parameters."""
        return self._instance_params

    def get_units(self,param:str) -> str:
        """Return the parameter's calculation units."""
        return self._pdict[param].units

    def get_description(self,param:str) -> str:
        """Return the parameter's human-readable description."""
        return self._pdict[param].description

    def get_display_units(self,param:str) -> str:
        """Return display units, falling back to calculation units."""
        return self._pdict[param].display_units or self._pdict[param].units

    def get_display_scale(self,param:str) -> float:
        """Return the multiplier from calculation units to display units.

        Example:
            >>> schema = ParamSchema("device", {
            ...     "good": {"default": 1.0, "units": "m", "display_units": "mm"},
            ...     "bad": {"default": 1.0, "units": "m", "display_units": "s"},
            ... })
            >>> schema.get_display_scale("good")
            1000.0
            >>> try:
            ...     schema.get_display_scale("bad")
            ... except Exception as exc:
            ...     print(type(exc).__name__, "not compatible" in str(exc))
            Exception True
        """
        if param not in self._disp_scale:
            units=self._pdict[param].units
            disp_units=self._pdict[param].display_units
            if (disp_units is None) or (disp_units==units): return 1
            else:
                from pint import DimensionalityError
                from compyct.util.numbers import get_ureg; ureg=get_ureg()
                try: self._disp_scale[param]=(ureg.parse_expression(units)/
                                 ureg.parse_expression(disp_units)).to("").magnitude
                except DimensionalityError as e:
                    raise Exception(f"Units of {units} and Display Units of {disp_units}" \
                                    f" for {param} are not compatible. Pint says \"{str(e)}\"")
                except Exception as e:
                    raise Exception(f"Unit error on {param}. Pint says \"{str(e)}\"")
        return self._disp_scale[param]

    def get_display_default(self, param:str) -> str:
        """Return the raw literal or expression used as the display default."""
        return self._pdict[param].default_expr or str(self._pdict[param].default)

    @overload
    def get_default(self, param:str, patch: ParamPatchLike[Self], literal_only: Literal[True]) -> int|float|str|None: ...
    @overload
    def get_default(self, param:str, patch: ParamPatchLike[Self], literal_only: Literal[False] = False) -> int|float|str: ...
    @overload
    def get_default(self, param:str, patch: ParamPatchLike[Self], literal_only: bool) -> int|float|str|None: ...
    def get_default(self, param:str, patch: ParamPatchLike[Self], literal_only: bool=False) -> int|float|str|None:
        """Return a parameter's default, evaluating dependent expressions if needed.

        Args:
            param: Name of the parameter.
            patch: Values available when evaluating a dependent expression.
            literal_only: If true, return ``None`` instead of evaluating an
                expression.

        Returns:
            The literal, converted, or evaluated default. A missing result is
            possible only when ``literal_only`` is true.

        Raises:
            KeyError: If *param* is not in this schema.

        Example:
            >>> schema = ParamSchema("device", {
            ...     "length": {"default": 1e-6},
            ...     "width": {"default_expr": "2 * length"},
            ... })
            >>> schema.get_default("width", {})
            2e-06
            >>> schema.get_default("width", {"length": 3e-6})
            6e-06
            >>> schema.get_default("width", {}, literal_only=True) is None
            True
        """

        # For any param that has been checked before,
        # _literal_defaults will contain either
        #   False, if the value is not an explicit literal
        #   or the value itself (evaulated to a str/float/int as per its dtype)
        # First we update _literal_defaults if the param is not there,
        # determining if its value is a literal by trying to convert it
        if (ld:=self._literal_defaults.get(param,None)) is None:
            if (explicit_default:=self._pdict[param].default) is not None:
                self._literal_defaults[param]=explicit_default; return explicit_default
            else: # if default is None, default_expr must be used
                assert (raw_def:=self._pdict[param].default_expr) is not None
                try:
                    match self.get_dtype(param):
                        case builtins.int:
                            self._literal_defaults[param]=val=int(raw_def)
                        case builtins.float:
                            from compyct.util.numbers import strnum2flt
                            self._literal_defaults[param]=val=strnum2flt(raw_def)
                        case builtins.str:
                            self._literal_defaults[param]=val=raw_def
                        case _: raise Exception(f"Invalid dtype {self.get_dtype(param)}")
                    return val
                except ValueError, KeyError:
                    self._literal_defaults[param]=False

        # Or if the value was already there, we can just return it
        elif ld is not False: return ld

        if literal_only: return None
        # Finally, if we need to, we compute
        assert (raw_def:=self._pdict[param].default_expr) is not None
        if f"###{param}###" not in self._exprs:
            self.setup_expr(f"###{param}###",raw_def)
        assert (result:=self.eval_expr(f"###{param}###",patch)) is not None
        return result


    def get_categorized(self, params: list[str]):
        """Group selected parameter names by category, preserving their order.

        Empty categories are omitted. Parameters without an explicit category
        appear under ``"Uncategorized"``.

        Example:
            >>> schema = ParamSchema("device", {
            ...     "length": {"default": 1e-6},
            ...     "nf": {"default": 2, "dtype": int, "category": "Geometry"},
            ... })
            >>> schema.get_categorized(["length", "nf"])
            {'Uncategorized': ['length'], 'Geometry': ['nf']}
        """
        categorized={cat:[p for p in cparams if p in params]
                     for cat, cparams in self._cat_to_params.items()}
        return {cat:cparams for cat,cparams in categorized.items() if len(cparams)}

    def __copy__(self):
        raise Exception("You shouldn't be copying a ParamSchema")

    def _complete_with_defaults(self, partial:ParamPatchLike,
                                ignore_keys:Collection[str]|None=None, only_keys:Collection[str]|None=None):
        """Fill missing selected parameters and return an immutable patch.

        Args:
            partial: Values to preserve while defaults are filled in.
            ignore_keys: Parameters to leave out of default completion.
            only_keys: Parameters eligible for default completion.

        Raises:
            Exception: If both *ignore_keys* and *only_keys* are supplied.
        """
        if not isinstance(partial, dict): partial = dict(partial)
        if (only_keys and ignore_keys): raise Exception("Can only supply one of ignore_keys or only_keys")
        if only_keys:     ordered_keys = [k for k in self._pdict if k in only_keys]
        elif ignore_keys: ordered_keys = [k for k in self._pdict if k not in ignore_keys]
        else:             ordered_keys = list(self._pdict.keys())
        for k in ordered_keys: partial[k] = partial[k] if k in partial else self.get_default(k,partial)
        return ParamPatch(self,partial)

    def get_defaults_patch(self, ignore_keys:Collection[str]|None=None, only_keys:Collection[str]|None=None):
        """Return a patch containing defaults for the requested parameters.

        Pass either *ignore_keys* or *only_keys*, not both.

        Example:
            >>> schema = ParamSchema("device", {
            ...     "length": {"default": 1e-6},
            ...     "nf": {"default": 2, "dtype": int},
            ... })
            >>> dict(schema.get_defaults_patch(only_keys=["nf"]))
            {'nf': 2}
        """
        return self._complete_with_defaults({}, ignore_keys=ignore_keys, only_keys=only_keys)

    def make_complete_patch(self, **kwargs) -> ParamPatch[Self]:
        """Return a patch containing *kwargs* plus defaults for missing parameters.

        Example:
            >>> schema = ParamSchema("device", {
            ...     "length": {"default": 1e-6},
            ...     "nf": {"default": 2, "dtype": int},
            ... })
            >>> dict(schema.make_complete_patch(nf=4))
            {'nf': 4, 'length': 1e-06}
        """
        return self._complete_with_defaults(kwargs)
    def mcp_(self, **kwargs):
        """Shorthand for :meth:`make_complete_patch`."""
        return self.make_complete_patch(**kwargs)

    def make_partial_patch(self, **kwargs) -> ParamPatch[Self]:
        """Return an immutable patch containing only the supplied values."""
        return ParamPatch(self,**kwargs)
    def mpp_(self, **kwargs):
        """Shorthand for :meth:`make_partial_patch`."""
        return self.make_partial_patch(**kwargs)


    def get_potential_irrelevancies_for(self,param:str):
        """Return controller values that can make *param* irrelevant.

        Each result is a ``(controller, value)`` pair.

        Example:
            >>> schema = ParamSchema("device", {
            ...     "mode": {"default": "normal", "dtype": str},
            ...     "length": {"default": 1e-6},
            ... }, irrelevancies={"mode": {("special",): ["length"]}})
            >>> schema.get_potential_irrelevancies_for("length")
            [('mode', 'special')]
        """
        if param not in self._potential_irrelevancies_cache:
             self._potential_irrelevancies_cache[param]=\
                [(ctrlr,v) for ctrlr, vdict in self._irrelevancies.items()
                            for vtuple,ctrlds in vdict.items() for v in vtuple
                                    if param in ctrlds]
        return self._potential_irrelevancies_cache[param]

    def translate_patch(self, patch: ParamPatch | dict,
                        other_param_schema: ParamSchema,
                        affected_only: bool = False) -> ParamPatch:
        """Translate a patch from this schema to another related schema.

        Mappings are first interpreted as patches belonging to this schema.
        If the target is this same schema, a new partial patch is returned.
        Otherwise, subclasses implement the actual mapping in
        :meth:`_sub_translate_patch`.

        Args:
            patch: Values belonging to this schema.
            other_param_schema: Schema to translate the values into.
            affected_only: Forwarded to :meth:`_sub_translate_patch` to limit
                the translated result to values affected by the source patch.

        Returns:
            A patch associated with *other_param_schema*.

        Raises:
            ValueError: If *patch* belongs to a different schema.
        """
        if other_param_schema == self: return self.mpp_(**patch)
        if not isinstance(patch, ParamPatch): patch = self.mpp_(**patch)
        if patch.param_schema != self:
            raise ValueError(f"{self.__class__} can only translate patches that belong to {self.__class__}")
        else:
            ret=self._sub_translate_patch(patch, other_param_schema, affected_only=affected_only)
            if isinstance(ret,ParamPatch):
                assert ret.param_schema is other_param_schema, "_sub_translate_patch returned a patch of the wrong ParamSchema"
            elif type(ret) is dict:
                if '$mfactor' in patch: assert '$mfactor' in ret, "Translation seems to have missed '$mfactor'."
                return ParamPatch(other_param_schema,**ret)
            else:
                raise Exception(f"_sub_translate_patch returned something ({type(ret)} that's not a ParamPatch or dict"\
                                f" when trying to go from {patch.param_schema} to {other_param_schema}")
            return ret

    def _sub_translate_patch(self, patch: ParamPatch | dict,
                              other_param_schema: ParamSchema,
                              affected_only: bool = False) -> ParamPatch | dict:
        """Implement translation to another schema in a subclass.

        Return either a patch belonging to *other_param_schema* or a mapping
        that can be used to construct one.

        Args:
            patch: A partial or complete patch belonging to this schema.
            other_param_schema: Schema to translate the values into.
            affected_only: When true, include only target parameters affected
                by values explicitly present in *patch*. Do not propagate
                additional values derived from defaults assumed by the source
                schema, because the target schema may assume different defaults.
        """
        raise NotImplementedError

    def setup_expr(self, name:str, expr:str|None) -> list[str]:
        """Register a named derived quantity, written as a Python expression over this schema's parameters.

        This lets a schema define device-level quantities (e.g. a normalization width) from a string,
        without building a subclass for each model.

        Args:
            name: Key the expression is stored under. Pass the same key to `eval_expr`.
            expr: A Python expression (in `eval` mode, e.g. `'w*nf'`), or None. Every
                non-builtin name in it must be a parameter of this schema. The defaults
                for those parameters are recorded now, so `eval_expr` can fill in any
                that a patch leaves out. If None, the quantity is marked as undefined for
                this schema, and `eval_expr` returns None for it.

        Returns:
            The sorted names of the parameters the expression depends on
            (an empty list if `expr` is None).

        Example:
            >>> ps = ParamSchema('xtor', {'w':  {'units': 'm', 'default': 1e-6},
            ...                           'nf': {'units': '',  'default': 2, 'dtype': int}})
            >>> ps.setup_expr('norm_width', 'w*nf')
            ['nf', 'w']
            >>> ps.eval_expr('norm_width', ps.mpp_())          # both from defaults
            2e-06
            >>> ps.eval_expr('norm_width', ps.mpp_(nf=4))      # nf from patch, w from default
            4e-06
            >>> ps.setup_expr('other', None)
            []
            >>> ps.eval_expr('other', ps.mpp_()) is None
            True
        """
        if expr is not None:
            from compyct.util.misc_util import get_required_variables
            required_vars = sorted(get_required_variables(expr))
            input_defaults = dict(self.get_defaults_patch(only_keys=required_vars))
            self._exprs[name] = (compile(expr,'<string>','eval'),input_defaults)
            return required_vars
        else:
            self._exprs[name] = None
            return []
    def eval_expr(self, name: str, patch: ParamPatchLike[Self]) -> float|None:
        """Evaluate the expression registered under `name` with `setup_expr`, for a given patch.

        Values in `patch` take priority. Any parameter the expression uses but `patch` leaves
        out falls back to the default recorded by `setup_expr`. See `setup_expr` for an example.

        Args:
            name: Key the expression was registered under in `setup_expr`.
            patch: Usually a partial patch of parameters.

        Returns:
            The value of the expression, or None if it was registered with `expr=None`.
            Callers should treat None as "not available for this model".

        Raises:
            Exception: If nothing has been registered under `name`.
        """
        if name not in self._exprs: raise Exception("Need to run setup_expr before eval_expr.")
        if (stored:=self._exprs[name]) is None: return None
        expr, input_defaults = stored
        eval_patch = input_defaults | dict(patch)
        return eval(expr, globals={}, locals=eval_patch)

    def save_patch(self, patch: ParamPatchLike[Self], path: PathLike|str):
        import yaml
        with open(path, 'w') as f:
            yaml.dump(dict(patch), f)
    def load_patch(self, path: PathLike|str) -> ParamPatch[Self]:
        import yaml
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        return self.mpp_(**data)

class _TypedDictView[dtype: float|int|str]:
    """Typed view of a varied-dtype value mapping for a specific dtype."""
    def __init__(self, d: Mapping[str,float|int|str]): self._d=weakref.ref(d)
    def __getitem__(self, key: str) -> dtype:
        assert (d:=self._d()) is not None, "ParamPatch has been garbage collected"
        return d[key] # type: ignore

from frozendict import frozendict # Can remove in Python 3.15
class ParamPatch[PS:ParamSchema](frozendict[str, float|int|str]):
    """Immutable parameter values associated with one schema.

    Values are kept on the patch; the schema validates names and types and is
    available as ``param_schema``.

    Example:
        >>> schema = ParamSchema("device", {
        ...     "length": {"default": 1e-6},
        ...     "nf": {"default": 2, "dtype": int},
        ... })
        >>> patch = schema.mpp_(length=2e-6)
        >>> dict(patch | {"length": 3e-6})
        {'length': 3e-06}
        >>> dict(patch.filled())
        {'length': 2e-06, 'nf': 2}
        >>> patch.f["length"]
        2e-06
        >>> patch.i["nf"]
        2
    """

    __slots__ = ('param_schema','f','i','s','__weakref__')

    param_schema: PS
    """The parameter schema associated with this patch."""

    f: _TypedDictView[float]
    """Convenience: patch.f[param]=patch[param], typed-annotated as a float (not dynamically checked)."""

    i: _TypedDictView[int]
    """Convenience: patch.i[param]=patch[param], typed-annotated as an int (not dynamically checked)."""

    s: _TypedDictView[str]
    """Convenience: patch.s[param]=patch[param], typed-annotated as a str (not dynamically checked)."""

    def __new__(cls, param_schema:PS, *args, parampatch_pre_validated:Any=False, **kwargs):
        """Create a patch, validating parameter names and value types.

        Args:
            param_schema: Schema used to interpret and validate the values.
            *args: Positional mappings accepted by :class:`frozendict`.
            **kwargs: Parameter values to include in the patch.

        Raises:
            ParamValidationError: (a :class:`ValueError`) If a name is unknown,
                or a value has the wrong type, is out of bounds, or is excluded.
        """
        self = super().__new__(cls, *args, **kwargs)
        object.__setattr__(self,'param_schema',param_schema)
        object.__setattr__(self,'f',_TypedDictView(self))
        object.__setattr__(self,'i',_TypedDictView(self))
        object.__setattr__(self,'s',_TypedDictView(self))
        if not parampatch_pre_validated:
            for k,v in self.items(): param_schema.validate(k,v)
        return cast(ParamPatch[PS], self)

    def __getitem__(self, key:str) -> float|int|str:
        """Return an explicit value (or fall back to its schema default).

        Note: if you know the type of the parameter, you can use the corresponding
        typed view (f, i, or s) for convenience, see class-level docstring.

        Example:
            >>> schema = ParamSchema("device", {
            ...     "length": {"default": 1e-6},
            ...     "width": {"default_expr": "2 * length"},
            ... })
            >>> patch = schema.mpp_(length=3e-6)
            >>> patch["length"]
            3e-06
            >>> patch["width"]
            6e-06
            >>> patch.f["length"]
            3e-06
        """
        if key not in self:
            return self.param_schema.get_default(key,self)
        else: return super().__getitem__(key)

    def translated_to[PS2:ParamSchema](self, param_schema: PS2, affected_only: bool = False) -> ParamPatch[PS2]:
        """Return this patch translated to *param_schema*."""
        return self.param_schema.translate_patch(self,param_schema, affected_only=affected_only)

    def __or__(self, other:Self|Mapping, affected_only: bool = True):
        """Convenience syntax for with_updates.

        Example:
            >>> patch = ParamSchema("device", {"length": {"default": 1e-6}}).mpp_(length=1e-6)
            >>> (patch | {"length": 2e-6})["length"]
            2e-06
        """
        other_in_ps = other if not isinstance(other, ParamPatch) else\
            other.translated_to(self.param_schema, affected_only=affected_only)
        validated_other = other_in_ps if isinstance(other_in_ps,ParamPatch) else \
            ParamPatch(self.param_schema,**other_in_ps)
        return ParamPatch(self.param_schema,**{**self, **validated_other},
                          parampatch_pre_validated=True)
    def __ror__(self, other:Self|Mapping, affected_only: bool = True): # type:ignore
        """Convenience syntax for with_updates.

        Note: the result is always a :class:`ParamPatch` associated with the
        appropriate schema: the left patch's schema when *other* is a patch,
        otherwise this patch's schema. This intentionally overrides
        :class:`frozendict`'s behavior of preserving the left operand's type.
        """
        self_in_ps = self if not isinstance(other,ParamPatch) else \
            self.translated_to(other.param_schema, affected_only=affected_only)
        validated_other = other if isinstance(other, ParamPatch) else \
            ParamPatch(self.param_schema,**other)
        return ParamPatch(self.param_schema,**{**validated_other, **self_in_ps},
                          parampatch_pre_validated=True)

    def with_updates(self, other:ParamPatch[PS]|dict, affected_only: bool = True):
        """Return a patch with *other* overlaid, translating it if needed.

        This is the named form of the patch update performed by ``|``.
        *affected_only* controls how another schema's patch is translated.
        """
        # TODO: Add examples of affected_only after SimplierParamSchema exists.
        return self.__or__(other, affected_only=affected_only)

    def filled(self) -> ParamPatch[PS]:
        """Return a complete patch with defaults filled in for missing values."""
        return self.param_schema.make_complete_patch(**self)

    def __setattr__(self, key, value):
        """Reject attribute mutation because patches are immutable."""
        raise TypeError("ParamPatch is immutable")

    def __delattr__(self, key):
        """Reject attribute deletion because patches are immutable."""
        raise TypeError("ParamPatch is immutable")

    def to_base(self, affected_only: bool = False) -> ParamPatch:
        """Return this patch translated to the schema's base schema."""
        if hasattr(self.param_schema,'base'):
            return self.translated_to(self.param_schema.base, affected_only=affected_only)
        else: return self

    def __repr__(self):
        """Return a compact representation sorted by parameter name."""
        return f"<{self.param_schema.name}:"\
                    +",".join(f"{k}={self[k]}" for k in sorted(self) )\
                +">"

    def is_param_irrelevant(self,param):
        """Return whether a supplied controller value makes *param* irrelevant.

        A parameter remains relevant when none of its controller parameters are
        present in this patch.

        Example:
            >>> schema = ParamSchema("device", {
            ...     "mode": {"default": 0, "dtype": int},
            ...     "length": {"default": 1e-6},
            ... }, irrelevancies={"mode": {(1,): ["length"]}})
            >>> schema.mpp_(mode=0).is_param_irrelevant("length")
            False
            >>> schema.mpp_(mode=1).is_param_irrelevant("length")
            True
            >>> schema.mpp_().is_param_irrelevant("length")
            False
        """
        cvs=[(c,v) for c,v in self.param_schema.get_potential_irrelevancies_for(param) if c in self]
        return any((float(self[c])==int(v) for c,v in cvs))

    @wraps(ParamSchema.get_dtype)
    def get_dtype(self, param: str): return self.param_schema.get_dtype(param)
    @wraps(ParamSchema.get_description)
    def get_description(self, param: str): return self.param_schema.get_description(param)
    @wraps(ParamSchema.get_units)
    def get_units(self, param: str): return self.param_schema.get_units(param)
    @wraps(ParamSchema.get_place)
    def get_place(self, param: str): return self.param_schema.get_place(param)
    @wraps(ParamSchema.get_display_scale)
    def get_display_scale(self, param: str): return self.param_schema.get_display_scale(param)
    
    def break_into_model_and_instance(self):
        """Split this patch according to each parameter's :class:`ParamPlace`.

        Returns:
            A pair of patches containing model parameters and instance
            parameters, respectively.

        Example:
            >>> schema = ParamSchema("device", {
            ...     "temperature": {"default": 300.0, "place": ParamPlace.MODEL},
            ...     "length": {"default": 1e-6, "place": ParamPlace.INSTANCE},
            ... })
            >>> model, instance = schema.mcp_().break_into_model_and_instance()
            >>> dict(model)
            {'temperature': 300.0}
            >>> dict(instance)
            {'length': 1e-06}
        """
        model_keys=self.param_schema.get_model_params()
        inst_keys=self.param_schema.get_instance_params()
        modl_params=ParamPatch(self.param_schema,
           **{k:v for k,v in self.items() if k in model_keys},
           parampatch_pre_validated=True)
        inst_params=ParamPatch(self.param_schema,
           **{k:v for k,v in self.items() if k in inst_keys},
           parampatch_pre_validated=True)
        return modl_params,inst_params

    def save(self, file_path: PathLike|str):
        self.param_schema.save_patch(self, file_path)

type ParamPatchLike[PS: ParamSchema] = ParamPatch[PS] | Mapping[str,float|int|str]
"""A :class:`ParamPatch` or an equivalent plain mapping."""