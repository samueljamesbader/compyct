import re
import warnings
from os import PathLike
from pathlib import Path
import types
from typing import TYPE_CHECKING, Any, Self, Type



from compyct.definitions.param_schema import ParamPatch, ParamPlace
from compyct.definitions.testbench import AlterableStructure, Model
from compyct.definitions.param_schema import ParamSchema

if TYPE_CHECKING:
    from compyct.util.inspice_util import Circuit
    from compyct.definitions.param_schema import ParamSchema
    from InSpice.Spice.Spectre import SpectreContext
    from compyct.util.misc_util import YAMLLike
    from compyct.definitions.testbench import ParamPatchLike

def register_va(context: SpectreContext|None, vafile: PathLike, override_osdi: PathLike|None = None):
    pass

def add_va_to_circuit(circuit: Circuit, vafile: PathLike,
                      model_name: str, model_type: str,
                      override_mparams: ParamPatchLike = {},
                      preexisting_check_id: int|None = None,
                      override_osdi: PathLike|None = None) -> None:

    # Check if a model with the same name has already been defined
    # corresponding to an instance that is not this one
    if (preexisting:=circuit._models.get(model_name)):
        if getattr(preexisting,'parent_vamodel',None)!=preexisting_check_id:
            raise NameError(f"Model {model_name} already defined")
        else: return

    from compyct.model.osdi_compilation import get_confirmed_osdi_path
    osdi_file = override_osdi or get_confirmed_osdi_path(vafile)

    # Build the InSpice Model for this model statement
    from InSpice.Spice.Netlist import DeviceModel
    class VaModelModel(DeviceModel):

        # To enable the above check for preexisting models
        parent_vamodel = preexisting_check_id

        # Define spectre-style output
        def to_spectre(self, context:SpectreContext|None=None):
            """Return the Spectre model declaration."""
            from InSpice.Spice.Spectre import spectre_identifier

            if context is not None: context.register_osdi(str(osdi_file))
            else: warnings.warn(f"Expected non-None context to register OSDI file {osdi_file}")

            # Form statement line (note: should not be needed for cadspect)
            name = spectre_identifier(self._name)
            param_str = ' '.join(f'{k}={v}' for k, v in self._parameters.items())
            return f"model {name} {self._model_type} {param_str}".strip()

    # Add the model to the Circuit
    circuit._models[model_name]=VaModelModel(model_name, model_type, **override_mparams)
    

class VaModel[PS: ParamSchema](Model[PS]):
    def __init__(self, model_name: str, model_type: str, vafile: Path, term_order: list[str],
                 prefix: str, param_schema: PS, osdifile: Path|None):
        super().__init__(model_name=model_name, term_order=term_order, param_schema=param_schema)
        self.model_type = model_type
        self.vafile = vafile
        self.prefix = prefix

        self._osdi_file = osdifile
        self._added_model_to_circuit = False

    @property
    def osdi_file(self) -> Path:
        from compyct.model.osdi_compilation import get_confirmed_osdi_path
        if self._osdi_file is None:
            self._osdi_file = get_confirmed_osdi_path(self.vafile)
        return self._osdi_file

    def add_to_circuit(self, circuit: Circuit, netmap: dict[str, str],
                       iparams: ParamPatchLike, override_mparams: ParamPatchLike = {}, name: str|None = None) -> AlterableStructure:
        from InSpice.Spice.Element import FixedPinElement
        from InSpice.Spice.ElementParameter import FloatKeyParameter, IntKeyParameter, ModelPositionalParameter
        name=name or "I1"

        # Dynamically create a class for this element type as a child of InSpice's FixedPinElement
        def populate(ns: dict[str,Any]):
            ns['PREFIX'] = self.prefix
            ns['PINS'] = self.term_order
            ns['model'] = ModelPositionalParameter(position=0, key_parameter=True)
            for k in iparams.keys():
                ns[k] = FloatKeyParameter(k, spectre_name=k)
                ns['multiplicity'] = IntKeyParameter('m', spectre_name='$mfactor', spectre_default=1)
        ThisElement= types.new_class(self.model_name,(FixedPinElement,),exec_body=populate)

        # Add this new element to the Circuit
        ThisElement(circuit,name,*[netmap[t] for t in self.term_order],model=self.model_name,**iparams)

        # Add the model statement/va-include/osdi-include as needed
        add_va_to_circuit(circuit,self.vafile,self.model_name,self.model_type,
           override_mparams=override_mparams,preexisting_check_id=id(self),override_osdi=self.osdi_file)
        
        return AlterableStructure({
            (ParamPlace.INSTANCE,(name,)):self.param_schema._instance_params,
            (ParamPlace.MODEL,(self.model_name,)):self.param_schema._model_params
        })

    @classmethod
    def from_va_file(cls, vapath: Path, ps_yaml: YAMLLike|None = None,
                     prefix: str = "", ps_cls: type[PS]=ParamSchema, ps_kwargs: dict = {},
                     module_name: str|None = None, safe_only: bool = True) -> Self:
        """Build a VaModel from a Verilog-A file.

        If safe_only, leaves out of the ParamSchema every parameter that the current simulator
        can't reliably alter in a Repeater (see tests/test_alter_edgecases.py): those whose default
        is not a literal (e.g. depends on another parameter), and those appearing inside a
        $param_given() anywhere in vapath (included files are not searched).  Parameters whose
        default couldn't be read from the Verilog-A are also left out, as they can't be checked.
        """
        vams=VaModelSource(vapath=vapath, ps_yaml=ps_yaml, module_name=module_name)
        if safe_only:
            from compyct.util.numbers import strnum2flt
            param_given = set(re.findall(r'\$param_given\s*\(\s*(\w+)\s*\)', Path(vams.vapath).read_text()))
            def is_literal(expr: str) -> bool:
                expr = expr.strip()
                if len(expr) >= 2 and expr[0] == expr[-1] == '"': return True
                try: strnum2flt(expr, flavor='veriloga'); return True
                except (ValueError, KeyError): return False
            def is_safe(name: str, info: dict[str,Any]) -> bool:
                if name in param_given: return False
                if 'default_expr' in info: return is_literal(info['default_expr'])
                return 'default' in info  # e.g. $mfactor, or a default given by ps_yaml
            vams.pdict = {k:v for k,v in vams.pdict.items() if is_safe(k,v)}
        ps=ps_cls(vams.model_type,vams.pdict, **ps_kwargs)
        return cls(model_name=vams.model_type,model_type=vams.model_type, vafile=vams.vapath,
                       term_order=vams.terminals, prefix=vams.prefix, param_schema=ps, osdifile=vams.osdi)
        


from compyct.definitions.testbench import Model, XtorParamSchema, XtorModel
class XtorVaModel[PS: XtorParamSchema = XtorParamSchema](VaModel[PS],XtorModel[PS]):
    """VaModel, but type-annotated for XtorParamSchema"""
    @classmethod
    def from_va_file(cls, vapath: Path, ps_yaml: YAMLLike|None = None,
                     prefix: str = "", ps_cls: type[PS]=XtorParamSchema, ps_kwargs: dict = {},
                     module_name: str|None = None, safe_only: bool = True) -> Self:
        return super().from_va_file(vapath=vapath, ps_yaml=ps_yaml,
                             prefix=prefix, ps_cls=ps_cls, ps_kwargs=ps_kwargs, module_name=module_name,
                             safe_only=safe_only)
    

class VaModelSource():

    def __init__(self, vapath: Path, ps_yaml: YAMLLike|None = None, prefix: str = "",
                 module_name: str|None = None):
        self.vapath: Path = Path(vapath)
        self.model_type, self.pdict, self.terminals, self.osdi \
            = self.read_info_from_osdi_and_va(vapath=vapath, module_name=module_name)
        self.pdict['$mfactor']|= {'default': 1, 'dtype': int, 'place': ParamPlace.INSTANCE}

        if ps_yaml is not None:
            from compyct.util.misc_util import as_yaml_dict
            yd=as_yaml_dict(ps_yaml)
            for param, ps_info in yd['params'].items():
                if param not in self.pdict: raise ValueError(f"Unknown parameter {param} in {ps_yaml}")
                else: self.pdict[param]|=ps_info

        from compyct.util.numbers import strnum2flt
        for name, info in self.pdict.items():
            for bound in ('lower', 'upper', 'exc'):
                value = info.get(bound)
                try:
                    if value is None: continue
                    if info['dtype'] is int:
                        info[bound] = None if value in ('inf', '-inf') else int(value) # No integer representation
                    elif info['dtype'] is float:
                        info[bound] = strnum2flt(value, flavor='veriloga')
                    elif info['dtype'] is str:
                        raise NotImplementedError("Unclear how to handle string parameter bounds")
                    else: raise NotImplementedError(f"Unknown type {info['dtype']}. ")
                except ValueError as e:
                    raise NotImplementedError(f"For now, bounds must be specified as literal values. "\
                                              f"Verilog allows bounds to be expressions; Compyct does not yet. "\
                                              f"Trouble with parameter {name}, {bound} = {value}")

        #self._param_schema=ParamSchema(self.model_type, pdict=pdict)
        self.prefix = prefix

    #def model[MC: VaModel](self, model_cls: type[MC] =  VaModel) -> MC:
    #    return model_cls(model_name=self._model_type,model_type=self._model_type, vafile=self._vapath,
    #                   term_order=self._terminals, prefix=self._prefix, param_schema=self._param_schema)

    @classmethod
    def read_info_from_osdi_and_va(cls, vapath: Path, module_name: str|None = None)\
            -> tuple[str,dict[str,Any],list[str], Path] :
        """ Read information from OSDI and direct from Verilog-A for the module.

        For each parameter, this information will include the default value and bounds (and/or disallowed values),
        keyed as 'default_expr', 'lower', 'upper', 'exc'.  Those are all strings, no parsing performed, as read from
        Verilog-A; alongside bounds are bools 'lower_inclusive' and 'upper_inclusive'.  It will also include the place (ParamPlace), the type (int|float|str) and the description (str),
        as read from the OSDI.

        If the file contains multiple modules, module_name must be specified to disambiguate.

        Returns:
            - the found module name (will match module_name if supplied and no exceptions raised)
            - a dictionary of info for each parameter
            - a list of terminal names in port order
            - the OSDI path
        """
        from compyct.model.osdi_inspection import get_info_from_osdi
        osdi_info_by_module=get_info_from_osdi(vapath)
        if (module_name is None):
            if len(osdi_info_by_module)>1:
                raise Exception(f"Multiple modules found in OSDI for {vapath}."\
                                "  Must disambiguate by supplying module_name.")
            elif len(osdi_info_by_module)==0:
                raise Exception(f"Did not find any module in OSDI for {vapath}")
        if (module_name is not None):
            if module_name not in osdi_info_by_module:
                raise Exception(f"Did not find module '{module_name}' in OSDI for {str(vapath)}")
        module_name = module_name or list(osdi_info_by_module.keys())[0]
        param_info = osdi_info_by_module[module_name]['params']
        _,deft_bnds_dict=cls.read_info_from_cmc_va(vapath=vapath, module_name=module_name)
        for k,va_info_about_param in deft_bnds_dict.items():
            if k not in param_info:
                raise Exception(f"Read parameter {k} from {vapath} but did not find it in OSDI")
            param_info[k]|={k:v for k,v in va_info_about_param.items()
                            if k in ['default_expr','lower','upper','exc','lower_inclusive','upper_inclusive']}
        return module_name, param_info,\
            osdi_info_by_module[module_name]['terminals'], osdi_info_by_module[module_name]['osdi']


    @staticmethod
    def read_info_from_cmc_va(vapath: PathLike, module_name:str|None = None) -> tuple[str,dict[str,dict[str,str|bool]]]:
        """ Read info directly from CMC-style Verilog-A that is not easily obtainable from OSDI.

        The parameter list and units and descriptions of parameters can be read unambiguously from
        a compiled OSDI representation of the Verilog model.  But the OSDI does not explicitly
        provide defaults or bounds, so we attempt to parse that information from the Verilog directly.

        This assumes a typical macro-based CMC format for parameter declarations, which is not guaranteed
        (see e.g. lines 671-2308 of bsimsoi 101.0.0), but can provide a good starting point.  If it fails
        for some parameters on a given Verilog-A file, the param_schema yaml can be used to gap-fill.

        If the file contains multiple modules, module_name must be specified to disambiguate.

        Returns:
            - the found module name (will match module_name if supplied and no exceptions raised)
            - a dictionary of the default_expr and bounds for each parameter, each a string (no parsing performed),
              plus bools 'lower_inclusive'/'upper_inclusive' wherever bounds are given.
        """
        pdict:dict[str,dict[str,str|bool]]={}
        with open(vapath,'r') as f:
            in_module = False
            found_modules = []
            pending_decl: str|None = None # plain parameter declaration continuing over lines
            for l in (l.strip() for l in f):
                #l=l.replace('`P_CELSIUS0','273.15')

                if l.startswith('module'):
                    found_modules.append((model_type:=l.split()[1].split("(")[0]))
                    if (module_name is None) or (module_name == model_type): in_module=True
                if l.startswith('endmodule'):
                    if in_module and module_name is not None: break
                    in_module=False

                if in_module:
                    # Plain Verilog-A declaration, e.g. "(*...*) parameter integer mode = 0 from [0:1];"
                    if pending_decl is not None or re.sub(r'\(\*.*?\*\)', '', l).lstrip().startswith('parameter'):
                        pending_decl = ((pending_decl or '') + ' ' + l.split('//')[0]).strip()
                        if pending_decl.endswith(';'):
                            if (parsed := VaModelSource._parse_va_parameter_decl(pending_decl)) is None:
                                warnings.warn(f"Can't read following line from {vapath}:\n{pending_decl}")
                            else:
                                pdict[parsed[0]] = parsed[1]
                            pending_decl = None
                    elif l.startswith("`MP") or l.startswith("`IP") or l.startswith("`BP"):
                        assert l[-1]==')'

                        # Split "`MACRO(args)" into the macro name and the argument list
                        macro,rest=l[1:].split("(",maxsplit=1)
                        args=rest[:-1]

                        # Split the arguments on commas, except those nested
                        # inside parentheses or quotation marks
                        fields=[]
                        depth,in_quotes,start=0,False,0
                        for i,c in enumerate(args):
                            if c=='"': in_quotes=not in_quotes
                            elif in_quotes: continue
                            elif c=="(": depth+=1
                            elif c==")": depth-=1
                            elif c=="," and depth==0:
                                fields.append(args[start:i])
                                start=i+1
                        fields.append(args[start:])

                        # Strip whitespace from each field
                        fields=[x.strip() for x in fields]

                        # Macro suffix (e.g. 'co' in MPRco) encodes the bounds style
                        suffix=macro[3:]
                        match len(fields):
                           case 4 if suffix in VaModelSource._CMC_IMPLIED_BOUNDS:
                               name,default,units,desc=fields
                               pdict[name]={'default_expr':default}|VaModelSource._CMC_IMPLIED_BOUNDS[suffix]
                           case 5 if suffix=='ex':
                               name,default,units,exc,desc=fields
                               pdict[name]={'default_expr':default,'exc':exc}#,'units':units,'desc':desc}
                           case 6 if suffix in VaModelSource._CMC_BRACKETS:
                               name,default,units,lower,upper,desc=fields
                               lower_inc,upper_inc=VaModelSource._CMC_BRACKETS[suffix]
                               pdict[name]={'default_expr':default,'lower':lower,'upper':upper,
                                            'lower_inclusive':lower_inc,'upper_inclusive':upper_inc}
                           case _: warnings.warn(f"Can't read following line from {vapath}:\n{l}")

            if (module_name is None):
                if len(found_modules)>1:
                    raise Exception(f"Multiple modules found in {vapath}."\
                                    "  Must disambiguate by supplying module_name.")
                elif len(found_modules)==0:
                    raise Exception(f"Did not find any module statement in {vapath}")
            if (module_name is not None):
                if module_name not in found_modules:
                    raise Exception(f"Did not find module '{module_name}' in {str(vapath)}")

        return (module_name or found_modules[0]), pdict

    _CMC_BRACKETS: dict[str,tuple[bool,bool]] = {
        'cc': (True, True), 'co': (True, False), 'oc': (False, True), 'oo': (False, False)}
    """(lower_inclusive, upper_inclusive) for 6-argument CMC macros, keyed by macro suffix."""

    _CMC_IMPLIED_BOUNDS: dict[str,dict[str,str|bool]] = {
        'nb': {},
        'cz': {'lower': '0',  'upper': 'inf', 'lower_inclusive': True,  'upper_inclusive': False},
        'oz': {'lower': '0',  'upper': 'inf', 'lower_inclusive': False, 'upper_inclusive': False},
        'sw': {'lower': '0',  'upper': '1',   'lower_inclusive': True,  'upper_inclusive': True},
        'ty': {'lower': '-1', 'upper': '1',   'lower_inclusive': True,  'upper_inclusive': True, 'exc': '0'},
    }
    """Bounds built into 4-argument CMC macros, keyed by macro suffix."""

    _VA_PARAMETER_DECL_RE = re.compile(
        r'parameter\s+(?:(?:real|integer|string)\s+)?(?P<name>\w+)\s*=\s*(?P<default>.+?)'
        r'(?:\s+from\s*(?P<lbr>[\[\(])\s*(?P<lower>[^:]+?)\s*:\s*(?P<upper>[^\]\)]+?)\s*(?P<ubr>[\]\)]))?'
        r'(?:\s+exclude\s+(?P<exc>[^;]+?))?\s*;')

    @classmethod
    def _parse_va_parameter_decl(cls, stmt: str) -> tuple[str, dict[str,str|bool]]|None:
        """Parse a plain (non-macro) Verilog-A parameter declaration statement.

        Attributes are ignored. Bounds are kept as strings, like those read from CMC macros,
        and whether each is inclusive is read from its bracket.
        Returns None if the statement isn't a single-parameter declaration this can read.

        >>> VaModelSource._parse_va_parameter_decl('parameter integer mode = 0 from [0:1];')
        ('mode', {'default_expr': '0', 'lower': '0', 'upper': '1', 'lower_inclusive': True, 'upper_inclusive': True})
        >>> VaModelSource._parse_va_parameter_decl('(*desc="x"*) parameter real r = 1k from (0:inf) exclude 5;')
        ('r', {'default_expr': '1k', 'lower': '0', 'upper': 'inf', 'exc': '5', 'lower_inclusive': False, 'upper_inclusive': False})
        >>> VaModelSource._parse_va_parameter_decl('parameter real a = 1, b = 2;') is None
        True
        """
        stmt = re.sub(r'\(\*.*?\*\)', '', stmt).strip()
        if not (m := cls._VA_PARAMETER_DECL_RE.fullmatch(stmt)) or ',' in m['default']:
            return None
        info: dict[str,str|bool] = {'default_expr': m['default']}\
            | {k: m[k] for k in ('lower', 'upper', 'exc') if m[k] is not None}
        if m['lbr'] is not None:
            info |= {'lower_inclusive': m['lbr'] == '[', 'upper_inclusive': m['ubr'] == ']'}
        return m['name'], info

    #@staticmethod
    #def read_paramschema_yaml(yamlfile:str|PathLike|dict, pre_pdict: dict|None = None,
    #                          pre_model_type: str|None = None, pre_terminals: list[str]|None = None):

    #    # Handle possible values of yamlfile to produce yamldict
    #    import yaml
    #    if isinstance(yamlfile,str) and (yamlfile.endswith(".yaml") or yamlfile.endswith(".yml")):
    #        yamlfile=Path(yamlfile)
    #    if isinstance(yamlfile,PathLike):
    #        with open(yamlfile,'r') as f: yamldict=yaml.safe_load(f) or {}
    #    elif isinstance(yamlfile,str):    yamldict=yaml.safe_load(yamlfile)
    #    elif isinstance(yamlfile,dict):   yamldict=yamlfile or {}
    #    else: raise ValueError("yamlfile must be a Path (or str) to a .yaml/.yml,"\
    #                           " or a yaml string, or a pre-processed yaml dict")
    #    if not isinstance(yamldict,dict):
    #        raise ValueError(f"Invalid paramschema yaml file/string: {str(yamlfile)}")

    #    # Handle other pre-supplied args
    #    pdict = pre_pdict or {}

    #    # Override terminals with values from yaml if provided
    #    terminals = yamldict.get('terminals',pre_terminals)
    #    if not( isinstance(terminals,list) and all(isinstance(x,str) for x in terminals)):
    #        raise ValueError(f"Expected list of strings for terminals, got: {terminals}")
    #    
    #    # Override model_type with values from yaml if provided
    #    model_type = yamldict.get('model_type',pre_model_type)
    #    if not( isinstance(model_type,str)):
    #        raise ValueError(f"Expected string model type, got {model_type}")

    #    # Override pdict with values from yaml
    #    pdict_yaml = yamldict.get('params',{})
    #    for p,pinfo in pdict_yaml.items():
    #        pdict[p] = pdict.get(p,{}) | pinfo

    #    return model_type, pdict, terminals