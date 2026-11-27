"""Parameter metadata, defaults, and immutable parameter patches.

A `ParamSchema` defines a set of parameters (e.g. bounds, defaults, units, categories).

A `ParamPatch` represents a (potentially partial) set of parameter values (for a particular `ParamSchema`).

Example:
    >>> schema = ParamSchema("device", {
    ...     "length": {"default": 1e-6, "units": "m"},
    ...     "nf": {"default": 2, "dtype": int, "category": "Geometry"},
    ... })
    >>> schema.get_default("length", {})
    1e-06
    >>> dict(schema.make_complete_patch(length=2e-6))
    {'length': 2e-06, 'nf': 2}
    >>> schema.get_categorized(["length", "nf"])
    {'Uncategorized': ['length'], 'Geometry': ['nf']}

"""

import builtins
from dataclasses import dataclass
from functools import wraps
from types import CodeType
from collections import UserDict
from enum import Enum
from pathlib import Path
from typing import Any, Collection, Literal, Mapping, Optional, Union, Self, cast, overload

class ParamPlace(Enum):
    """Whether a parameter belongs to a model or to a model instance."""

    MODEL = 1
    INSTANCE = 2

@dataclass(slots=True, frozen=True, kw_only=True)
class ParamDef:
    """Metadata for a single parameter.

    This class is mainly meant for internal use by ParamSchema
    as a space-efficient quasi-struct and typing aide. ParamSchema
    functions (with their appropriate caching) should be the main
    way to access the contents of these objects externally.

    `default` is a literal value; `default_expr` is a string interpreted by
    the schema when the default is requested. `dtype` specifies the accepted
    value type (`float`, `int`, `str`).

    Exactly one of `default` or `default_expr` must be specified.
    """

    default: float|int|str|None = None
    default_expr: str|None = None
    place: ParamPlace = ParamPlace.INSTANCE
    dtype: type[float|int|str] = float
    lower: str|None = None
    upper: str|None = None
    exc: str|None = None
    category: str|None = None
    units: str = ""
    display_units: str|None = None
    description: str = ""

    def __post_init__(self):
        if (self.default is None) == (self.default_expr is None):
            raise ValueError("Must specify exactly one of default or default_expr.")

type ParamDefLike = ParamDef | dict[str,Any]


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
        self._exprs: dict[str,tuple[CodeType,dict[str,float]]|None] = {}

        # misc caches
        self._disp_scale: dict[str,float] = {}
        self._literal_defaults: dict[str, float|int|str] = {}
        self._potential_irrelevancies_cache={}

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
        if type(other) is not type(self): return False
        else: raise NotImplementedError(f"General ParamSchema equality to be implemented in subclasses, attempted {type(self)} and {type(other)}")

    def __contains__(self, item):
        return item in self._pdict

    def get_dtype(self, param:str) -> type[float|int|str]:
        return self._pdict[param].dtype

    def get_place(self, param:str) -> ParamPlace:
        return self._pdict[param].place

    def get_units(self,param:str) -> str:
        return self._pdict[param].units

    def get_description(self,param:str) -> str:
        return self._pdict[param].description

    def get_display_units(self,param:str) -> str:
        return self._pdict[param].display_units or self._pdict[param].units

    def get_display_scale(self,param:str) -> float:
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
        return self._pdict[param].default_expr or str(self._pdict[param].default)

    @overload
    def get_default(self, param:str, patch: ParamPatchLike[Self], literal_only: Literal[True]) -> int|float|str|None: ...
    @overload
    def get_default(self, param:str, patch: ParamPatchLike[Self], literal_only: Literal[False] = False) -> int|float|str: ...
    @overload
    def get_default(self, param:str, patch: ParamPatchLike[Self], literal_only: bool) -> int|float|str|None: ...
    def get_default(self, param:str, patch: ParamPatchLike[Self], literal_only: bool=False) -> int|float|str|None:

        # For any param that has been checked before,
        # _literal_defaults will contain either
        #   False, if the value is not an explicit literal
        #   or the value itself (evaulated to a str/float/int as per its dtype)
        # First we update _literal_defaults if the param is not there,
        # determining if its value is a literal by trying to convert it
        if (ld:=self._literal_defaults.get(param,None)) is None:
            if (explicit_default:=self._pdict[param].default) is not None:
                self._literal_defaults[param]=explicit_default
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
        categorized={cat:[p for p in cparams if p in params]
                     for cat, cparams in self._cat_to_params.items()}
        return {cat:cparams for cat,cparams in categorized.items() if len(cparams)}

    #def is_hidden(self,param):
    #    return self._pdict[param].get('hidden',False)

    def __copy__(self):
        raise Exception("You shouldn't be copying a ParamSchema")

    def _complete_with_defaults(self, partial:dict[str,float|int|str],
                                ignore_keys:Collection[str]|None=None, only_keys:Collection[str]|None=None):
        if (only_keys and ignore_keys): raise Exception("Can only supply one of ignore_keys or only_keys")
        if only_keys:     ordered_keys = [k for k in self._pdict if k in only_keys]
        elif ignore_keys: ordered_keys = [k for k in self._pdict if k not in ignore_keys]
        else:             ordered_keys = list(self._pdict.keys())
        for k in ordered_keys: partial[k] = self.get_default(k,partial)
        return ParamPatch(self,partial)

    def get_defaults_patch(self, ignore_keys:Collection[str]|None=None, only_keys:Collection[str]|None=None):
        return self._complete_with_defaults({}, ignore_keys=ignore_keys, only_keys=only_keys)

    def make_complete_patch(self, **kwargs) -> ParamPatch[Self]:
        return self._complete_with_defaults(kwargs)
    def mcp_(self, **kwargs): return self.make_complete_patch(**kwargs)

    def make_partial_patch(self, **kwargs) -> ParamPatch[Self]:
        return ParamPatch(self,**kwargs)
    def mpp_(self, **kwargs): return self.make_partial_patch(**kwargs)


    def get_potential_irrelevancies_for(self,param:str):
        if param not in self._potential_irrelevancies_cache:
             self._potential_irrelevancies_cache[param]=\
                [(ctrlr,v) for ctrlr, vdict in self._irrelevancies.items()
                            for vtuple,ctrlds in vdict.items() for v in vtuple
                                    if param in ctrlds]
        return self._potential_irrelevancies_cache[param]

    def translate_patch(self, patch: Union[ParamPatch,dict], other_param_schema: 'ParamSchema', affected_only: bool = False) -> ParamPatch:
        if not isinstance(patch, ParamPatch): patch = self.mpp_(**patch)
        if patch.param_schema != self:
            raise ValueError(f"{self.__class__} can only translate patches that belong to {self.__class__}")
        if other_param_schema == self:
            return self.mpp_(**patch)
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

    def _sub_translate_patch(self, patch: Union[ParamPatch,dict], other_param_schema: 'ParamSchema', affected_only: bool = False)\
            -> Union[ParamPatch,dict]:
        raise NotImplementedError

    #def get_bounds(self, param: str):
    #    import numpy as np
    #    deets=self._pdict[param]
    #    lower=deets['lower']
    #    upper=deets['upper']
    #    step=np.abs(deets['default'])*.01
    #    return (lower,step,upper)

    def setup_expr(self, name:str, expr:str|None):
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

        Example:
            >>> ps = ParamSchema('xtor', {'w':  {'units': 'm', 'default': 1e-6},
            ...                           'nf': {'units': '',  'default': 2}})
            >>> ps.setup_expr('norm_width', 'w*nf')
            >>> ps.eval_expr('norm_width', ps.mpp_())          # both from defaults
            2e-06
            >>> ps.eval_expr('norm_width', ps.mpp_(nf=4))      # nf from patch, w from default
            4e-06
            >>> ps.setup_expr('other', None)
            >>> ps.eval_expr('other', ps.mpp_()) is None
            True
        """
        if expr is not None:
            from compyct.util.misc_util import get_required_variables
            required_vars = get_required_variables(expr)
            input_defaults = dict(self.get_defaults_patch(only_keys=required_vars))
            self._exprs[name] = (compile(expr,'<string>','eval'),input_defaults)
        else: self._exprs[name] = None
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


from frozendict import frozendict # Can remove in Python 3.15
class ParamPatch[PS:ParamSchema](frozendict):

    __slots__ = ('param_schema',)

    def __new__(cls, param_schema:PS, *args, **kwargs):
        self = super().__new__(cls, *args, **kwargs)
        object.__setattr__(self,'param_schema',param_schema)
        for k,v in self.items():
            if k not in param_schema:
                raise ValueError(f"Unknown parameter {k}")
            if not isinstance(v,param_schema.get_dtype(k)):
                raise ValueError(f"Incorrect type for parameter {k}: expected {param_schema.get_dtype(k)}, got {type(v)}")
        return cast(ParamPatch[PS], self)
            #import numpy as np
            #from compyct.util.numbers import strnum2flt
            #if not isinstance(v,(int,float,np.integer,np.floating)):
            #    self[k]=strnum2flt(v)

    def translated_to[PS2:ParamSchema](self, param_schema: PS2, affected_only: bool = False) -> ParamPatch[PS2]:
        return self.param_schema.translate_patch(self,param_schema, affected_only=affected_only)

    def __or__(self, other:Self|Mapping):
        if isinstance(other, ParamPatch):
            translated_other:dict|ParamPatch[PS]=other.translated_to(self.param_schema)
            return ParamPatch(self.param_schema,**{**self, **translated_other})
        else:
            return ParamPatch(self.param_schema,**{**self, **other})
    def __ror__(self, other:Self|Mapping): # type:ignore
        # Note on the return value: it will always be a ParamPatch with the appropriate schema,
        # either translated or the same as self.  This overrides the frozendict behavior, which
        # tries to maintain the left-hand operand type. TODO: move this to a docstring.
        if isinstance(other, ParamPatch):
            translated_self:dict|ParamPatch[PS]=self.translated_to(other.param_schema)
            return ParamPatch(other.param_schema,**{**other, **translated_self})
        else:
            return ParamPatch(self.param_schema,**{**other, **self})

    #def with_updates(self, other:Union['ParamPatch[PS]',dict]):
    #    if hasattr(other,'translated_to'):
    #        translated_other:dict|ParamPatch[PS]=other.translated_to(self.param_schema) # type: ignore
    #        return self | translated_other
    #    else:
    #        return self | other

    def filled(self) -> 'ParamPatch[PS]':
        return self.param_schema.make_complete_patch(**self)

    def __setattr__(self, key, value): raise TypeError("ParamPatch is immutable")
    def __delattr__(self, key): raise TypeError("ParamPatch is immutable")

    #def update_inplace_and_return_changes(self, other: 'ParamPatch'):
    #    other=other.translated_to(self.param_schema)
    #    changes={}
    #    for k,v in other.items():
    #        if (k not in self) or (self[k]!=other[k]):
    #            self[k]=v
    #            changes[k]=v
    #    return ParamPatch(self.param_schema,**changes)

    #def update_inplace_and_return_base_changes(self, other: 'ParamPatch'):
    #    if not hasattr(self.param_schema,'base'):
    #        return self.update_inplace_and_return_changes(other)
    #    base_1=self.translated_to(self.param_schema.base)
    #    self.update_inplace_and_return_changes(other)
    #    base_2=self.translated_to(self.param_schema.base)
    #    return base_1.update_inplace_and_return_changes(base_2)

    def to_base(self, affected_only: bool = False) -> 'ParamPatch':
        if hasattr(self.param_schema,'base'):
            return self.translated_to(self.param_schema.base, affected_only=affected_only)
        else: return self

    def get_nondefault_values(self):
        return {k:v for k,v in self.items() if self.param_schema._literal_defaults.get(k)!=v}

    def __repr__(self):
        ndf=self.get_nondefault_values()
        return f"<{self.param_schema.name}:"\
                    +",".join(f"{k}={ndf[k]}" for k in sorted(ndf) )\
                +">"

    def is_param_irrelevant(self,param):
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
        modl_params=ParamPatch(self.param_schema,**{k:v for k,v in self.items()
                                               if self.param_schema.get_place(k)==ParamPlace.MODEL})
        inst_params=ParamPatch(self.param_schema,**{k:v for k,v in self.items()
                                               if self.param_schema.get_place(k)==ParamPlace.INSTANCE})
        return modl_params,inst_params

    #def get_as_float(self, param, units=None):
    #    val=self[param]
    #    if units is not None:
    #        from compyct.util.numbers import get_ureg; ureg=get_ureg()
    #        from pint import DimensionalityError
    #        try: true_units=self.get_units(param)
    #        except KeyError: raise Exception(f"No units provided for {param}")
    #        try: scale=(ureg.parse_expression(true_units)/ureg.parse_expression(units)).to("").magnitude
    #        except DimensionalityError as e:
    #            raise Exception(f"Units of {true_units} and desired units of {units}" \
    #                            f" for {param} are not compatible. Pint says \"{str(e)}\"")
    #        except Exception as e:
    #            raise Exception(f"Unit error on {param}. Pint says \"{str(e)}\"")
    #        val=val*scale
    #        
    #    return val

type ParamPatchLike[PS: ParamSchema] = ParamPatch[PS] | dict[str,float|int|str]