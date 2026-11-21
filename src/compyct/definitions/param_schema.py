from collections import UserDict
from enum import Enum
from pathlib import Path
from typing import Any, Generic, TypeVar, Union, Self

class ParamPlace(Enum):
    MODEL = 1
    INSTANCE =2

class ParamSchema():

    def __init__(self, name: str, pdict:dict[str,dict[str,Any]],
                 display_yaml:Union[Path,str,dict]|None=None,):
        self.name=name

        # direct features from model code
        self._pdict: dict[str,dict[str,Any]] = pdict


        # Display units and overriden units
        from pint import DimensionalityError
        from compyct.util.numbers import get_ureg; ureg=get_ureg()
        for p,v in self._disp_yaml.get("unit_overrides",{}).items(): self._pdict[p]['units']=v
        for p,disp_units in self._disp_yaml.get('display_units',{}).items():
            assert p in self._pdict, f"Display units provided for unknown parameter {p}"
            self._pdict[p]['display_units']=disp_units
        for p in self._pdict:
            try:
                units=self._pdict[p]['units']
            except KeyError:
                raise Exception(f"No units provided for {p}")
            disp_units=self._pdict[p].get('display_units',self._pdict[p]['units'])
            try:
                disp_scale=(ureg.parse_expression(units)/ureg.parse_expression(disp_units)).to("").magnitude
            except DimensionalityError as e:
                raise Exception(f"Units of {units} and Display Units of {disp_units}" \
                                f" for {p} are not compatible. Pint says \"{str(e)}\"")
            except Exception as e:
                raise Exception(f"Unit error on {p}. Pint says \"{str(e)}\"")
            self._pdict[p]['display_scale']=disp_scale

        # Categorization
        self._cat_to_params: dict[str,list[str]] = self._disp_yaml.get('categories',{})
        categorized_params=[p for k,v in self._cat_to_params.items() for p in v if k!='Uncategorized']
        #assert 'Uncategorized' not in self._cat_to_params, "Category 'Uncategorized' will be created, do not supply"
        uncategorized=list(sorted([p for p in self._pdict if p not in categorized_params]))
        for p in list(uncategorized):
            if (cat:=self._pdict[p].get('category','Uncategorized'))!='Uncategorized':
                self._cat_to_params[cat].append(p)
                uncategorized.remove(p)
        self._cat_to_params['Uncategorized']=uncategorized
        assert len(set(categorized_params))==len(categorized_params), "A param is listed in multiple categories"
        for cat, ps in self._cat_to_params.items():
            for p in ps:
                self._pdict[p]['category']=cat

        # Irrelevancies
        self._irrelevancies: dict[str,dict[str,list[str]]] = self._disp_yaml.get('irrelevancies',{})
        for p,i in self._irrelevancies.items():
            assert p in self._pdict, f"Specified an irrelevancy using unknown controller param {p}"
            for v, p2s in list(i.items()):
                if type(p2s) is str:
                    i[v]=[p2s]
                for p2 in i[v]:
                    assert p2 in self._pdict, f"Specified an irrelevancy of unknown param {p2} with controller {p}"

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return False
        else:
            raise NotImplementedError(f"General ParamSchema equality to be implemented in subclasses, attempted {type(self)} and {type(other)}")

    def get_dtype(self,param) -> type:
        raise NotImplementedError

    def get_place(self,param) -> ParamPlace:
        raise NotImplementedError

    def get_units(self,param) -> str:
        return self._pdict[param]['units']

    def get_description(self,param) -> str:
        return self._pdict[param].get('desc','')

    def get_display_units(self,param) -> str:
        return self._pdict[param].get('display_units',None) or self._pdict[param]['units']

    def get_display_scale(self,param) -> str:
        return self._pdict[param].get('display_scale',1)

    def get_default(self,param):
        if param=='m': return 1
        return self._pdict[param]['default']

    def get_scale(self,param):
        return self._pdict[param].get('scale',1)

    def get_categorized(self,params):
        categorized={cat:[p for p in cparams if p in params] for cat, cparams in self._cat_to_params.items()}
        return {cat:cparams for cat,cparams in categorized.items() if len(cparams)}

    def is_hidden(self,param):
        return self._pdict[param].get('hidden',False)

    def __copy__(self):
        raise Exception("You shouldn't be copying a ParamSchema")

    def get_defaults_patch(self, ignore_keys=None, only_keys=None):
        assert not (only_keys and ignore_keys), "Can only supply one of ignore_keys or only_keys"
        if only_keys:
            return ParamPatch(self,{k:self._pdict[k]['default'] for k in only_keys})
        else:
            return ParamPatch(self,{k:v['default'] for k,v in self._pdict.items() if k not in (ignore_keys or [])})

    def make_complete_patch(self, **kwargs) -> ParamPatch[Self]:
        for k in kwargs:
            if k!='m': assert k in self._pdict, f"Unknown parameter {k}"
        pat=ParamPatch(self,{k:(kwargs[k] if k in kwargs else self.get_default(k)) for k in self._pdict})
        pat['m']=kwargs.get('m',1)
        return pat

    def mcp_(self, **kwargs): return self.make_complete_patch(**kwargs)

    def make_partial_patch(self, **kwargs) -> ParamPatch[Self]:
        for k in kwargs:
            if k not in self._pdict: raise ValueError(f"Unknown parameter {k}")
        return ParamPatch(self,**kwargs)

    def mpp_(self, **kwargs): return self.make_partial_patch(**kwargs)


    def get_potential_irrelevancies_for(self,param):
        if not(hasattr(self,'_potential_irrelevancies_cache')):
            self._potential_irrelevancies_cache={}
        if param not in self._potential_irrelevancies_cache:
             self._potential_irrelevancies_cache[param]=\
                [(c,int(v)) for c, vdict in self._irrelevancies.items()
                            for vs,irrs in vdict.items()
                                for v in str(vs).split('+')
                                    if param in irrs]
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

    def get_bounds(self, param):
        import numpy as np
        deets=self._pdict[param]
        lower=deets['lower']
        upper=deets['upper']
        step=np.abs(deets['default'])*.01
        return (lower,step,upper)

PS=TypeVar("PS",bound='ParamSchema',covariant=True)
PS2=TypeVar("PS2",bound='ParamSchema',covariant=True)
class ParamPatch(UserDict,Generic[PS]):

    def __init__(self, param_schema:PS, *args, **kwargs):
        self.param_schema: PS=param_schema
        super().__init__(*args,**kwargs)
        for k,v in self.items():
            if k not in param_schema._pdict:
                raise ValueError(f"Unknown parameter {k}")
            import numpy as np
            from compyct.util.numbers import strnum2flt
            if not isinstance(v,(int,float,np.integer,np.floating)):
                self[k]=strnum2flt(v)

    def translated_to(self, param_schema: PS2, affected_only: bool = False) -> 'ParamPatch[PS2]':
        return self.param_schema.translate_patch(self,param_schema, affected_only=affected_only)

    def with_updates(self, other:Union['ParamPatch[PS]',dict]):
        n=self.copy()
        if hasattr(other,'translated_to'):
            translated_other:dict|ParamPatch[PS]=other.translated_to(self.param_schema) # type: ignore
            n.update(**translated_other)
        else:
            n.update(**other)
        return n

    def filled(self) -> 'ParamPatch[PS]':
        return self.param_schema.make_complete_patch(**self)

    def update_inplace_and_return_changes(self, other: 'ParamPatch'):
        other=other.translated_to(self.param_schema)
        changes={}
        for k,v in other.items():
            if (k not in self) or (self[k]!=other[k]):
                self[k]=v
                changes[k]=v
        return ParamPatch(self.param_schema,**changes)

    def update_inplace_and_return_base_changes(self, other: 'ParamPatch'):
        if not hasattr(self.param_schema,'base'):
            return self.update_inplace_and_return_changes(other)
        base_1=self.translated_to(self.param_schema.base)
        self.update_inplace_and_return_changes(other)
        base_2=self.translated_to(self.param_schema.base)
        return base_1.update_inplace_and_return_changes(base_2)

    def to_base(self, affected_only: bool = False) -> 'ParamPatch':
        if hasattr(self.param_schema,'base'):
            return self.translated_to(self.param_schema.base, affected_only=affected_only)
        else:
            return self


    def get_nondefault_values(self):
        return {k:v for k,v in self.items() if self.param_schema.get_default(k)!=v}

    def __repr__(self):
        ndf=self.get_nondefault_values()
        return f"<{self.param_schema.model}:"\
                    +",".join(f"{k}={ndf[k]}" for k in sorted(ndf) )\
                +">"

    def is_param_irrelevant(self,param):
        cvs=[(c,v) for c,v in self.param_schema.get_potential_irrelevancies_for(param) if c in self]
        return any((float(self[c])==int(v) for c,v in cvs))

    def __getattr__(self, item):
        if item in ['get_scale','get_dtype','get_description','get_bounds','get_units',
                    'model','terminals','get_place','get_display_scale','is_hidden']:
            return getattr(self.param_schema,item)
        else:
            raise AttributeError(item)

    def break_into_model_and_instance(self):
        modl_params=ParamPatch(self.param_schema,{k:v for k,v in self.items()
                                               if self.param_schema.get_place(k)==ParamPlace.MODEL})
        inst_params=ParamPatch(self.param_schema,{k:v for k,v in self.items()
                                               if self.param_schema.get_place(k)==ParamPlace.INSTANCE})
        return modl_params,inst_params

    def get_as_float(self, param, units=None):
        val=self[param]
        if units is not None:
            from compyct.util.numbers import get_ureg; ureg=get_ureg()
            from pint import DimensionalityError
            try: true_units=self.get_units(param)
            except KeyError: raise Exception(f"No units provided for {p}")
            try: scale=(ureg.parse_expression(true_units)/ureg.parse_expression(units)).to("").magnitude
            except DimensionalityError as e:
                raise Exception(f"Units of {true_units} and desired units of {units}" \
                                f" for {param} are not compatible. Pint says \"{str(e)}\"")
            except Exception as e:
                raise Exception(f"Unit error on {param}. Pint says \"{str(e)}\"")
            val=val*scale
            
        return val