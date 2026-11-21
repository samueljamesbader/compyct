
import csv
import io
from os import PathLike
from pathlib import Path
import types
from typing import TYPE_CHECKING, Any



from compyct.definitions.param_schema import ParamPatch
from compyct.definitions.testbench import Model

if TYPE_CHECKING:
    from compyct.util.inspice_util import Circuit
    from compyct.definitions.param_schema import ParamSchema
    from InSpice.Spice.Spectre import SpectreContext

class VaModel(Model):
    def __init__(self, model_name: str, model_type: str, vafile: Path, term_order: list[str],
                 prefix: str, param_schema: ParamSchema):
        self.model_name = model_name
        self.model_type = model_type
        self.vafile = vafile
        self.term_order = term_order
        self.prefix = prefix
        self.param_schema = param_schema

        self._osdi_file = None
        self._added_model_to_circuit = False

    @property
    def osdi_file(self) -> Path:
        from compyct.model.osdi import get_confirmed_osdi_path
        if self._osdi_file is None:
            self._osdi_file = get_confirmed_osdi_path(self.vafile)
        return self._osdi_file

    def add_to_circuit(self, circuit: Circuit, netmap: dict[str, str], iparams: ParamPatch) -> None:
        from InSpice.Spice.Element import FixedPinElement
        from InSpice.Spice.ElementParameter import FloatKeyParameter, IntKeyParameter, ModelPositionalParameter

        # Dynamically create a class for this element type as a child of InSpice's FixedPinElement
        def populate(ns: dict[str,Any]):
            ns['PREFIX'] = self.prefix
            ns['PINS'] = self.term_order
            ns['model'] = ModelPositionalParameter(position=0, key_parameter=True)
            for k in iparams.keys():
                ns[k] = FloatKeyParameter(k, spectre_name=k)
                ns['multiplicity'] = IntKeyParameter('m', spectre_name='$mfactor', spectre_default=1)
        ThisElement= types.new_class(self.model_name,(FixedPinElement,),exec_body=populate)

        # Add this new element and its model statement to the Circuit
        ThisElement(circuit,"N1",*[netmap[t] for t in self.term_order],model=self.model_name,**iparams)
        self._add_model_to_circuit(circuit)

    def _add_model_to_circuit(self, circuit: Circuit) -> None:

        # Check if a model with the same name has already been defined
        # corresponding to an instance that is not this one
        if (preexisting:=circuit._models.get(self.model_name)):
            if getattr(preexisting,'parent_vamodel',None)!=id(self):
                raise NameError(f"Model {self.model_name} already defined")
        else: return

        # Get the OSDI file path for this model at circuit construction time
        # so we don't wait until netlisting if there's a verilog compilation issue
        osdi_file=self.osdi_file

        # Build the InSpice Model for this model statement
        from InSpice.Spice.Netlist import DeviceModel
        class VaModelModel(DeviceModel):

            # To enable the above check for preexisting models
            parent_vamodel = id(self)

            # Define spectre-style output
            def to_spectre(self, context:SpectreContext|None=None):
                """Return the Spectre model declaration."""
                from InSpice.Spice.Spectre import spectre_identifier

                # This model requires the OSDI
                if context is not None: context.register_osdi(osdi_file)

                # Form statement line
                name = spectre_identifier(self._name)
                param_str = ' '.join(f'{k}={v}' for k, v in self._parameters.items())
                return f"model {name} {self._model_type} {param_str}".strip()

        # Add the model to the Circuit
        circuit._models[self.model_name]=VaModelModel(self.model_name,self.model_type)

class VaModelSource():

    def __init__(self, vapath: PathLike, paramschema_yaml: PathLike|None = None, prefix: str = ""):
        self._vapath: Path = Path(vapath)
        self._model_type, pdict, self._terminals \
            = self.read_info_from_cmc_va(vapath=vapath)

        if paramschema_yaml is not None:
            self.m
                   

        self._param_schema=ParamSchema(self._model_type,pdict=pdict)
        self._prefix = prefix

    def model(self, model_name: str,):
        return VaModel(model_name=model_name,model_type=self._model_type, vafile=self._vapath,
                       term_order=self._terminals, prefix=self._prefix, param_schema=self._param_schema)

    @staticmethod
    def read_info_from_cmc_va(vapath:PathLike):
        with open(vapath,'r') as f:
            # Collect the model parameter and instance parameter definition lines
            # Tweak them slightly so they can be read by csv reader with the macro
            # name as the first entry in each line (easier than trying to split
            # by commas since descriptions may contain commas)
            lines=[]
            model_type=None
            terminals=None
            for l in (l.strip() for l in f):
                l=l.replace('`P_CELSIUS0','273.15')

                if l.startswith('module'):
                    model_type=l.split()[1].split("(")[0]
                    terminals=[x.strip() for x in l.split('(')[1].split(')')[0].split(',')]

                if l.startswith("`MP") or l.startswith("`IP") or l.startswith("`BP"):
                    assert l[-1]==')'
        
                    # Make the macro part another comma-separated part of the line
                    macropart,rest=l[1:].split("(",maxsplit=1)
                    l=macropart+","+rest
        
        
                    if "$" in l:
                        #print(l)
                        depth=0
                        for i,c in enumerate(l[l.find("$"):]):
                            if c=="(": depth+=1
                            if c==")": depth-=1
                            if c=="," and depth==0: break
                        l=l.replace(l[l.find("$"):][:i],"???")
                    
                    # Remove double-whitespace
                    # (helps CSV reader when there's mixed quoting)
                    lines.append(" ".join(l.split()).replace(", \"",",\""))
            f=io.StringIO("\n".join(lines))

            if (model_type is None) or (terminals is None):
                raise Exception(f"Did not find model_type (module statement) in {str(vapath)}")
        
            pdict={}
            for line in csv.reader(f):
                match len(line):
                   case 5:
                       macro,name,default,units,desc=[x.strip() for x in line]
                       pdict[name]=\
                           {'macro':macro,'default':default,'units':units,'desc':desc[:-1].strip()}
                   case 6:
                       macro,name,default,units,exc,desc=[x.strip() for x in line]
                       pdict[name]= \
                           {'macro':macro,'default':default,'units':units,'exc':exc,'desc':desc[:-1].strip()}
                   case 7:
                       macro,name,default,units,lower,upper,desc=\
                           [x.strip() for x in line]
                       pdict[name]=\
                           {'macro':macro,'default':default,'units':units,
                            'desc':desc[:-1].strip(),'lower':lower,'upper':upper}
                   case _: raise Exception("Can't read line, best guess is "+",".join(line))

        for p in pdict:
            if pdict[p]['default'] in pdict:
                pdict[p]['default']=pdict[pdict[p]['default']]['default']

        return model_type, pdict, terminals

    @staticmethod
    def read_paramschema_yaml(yamlfile:str|PathLike|dict, pre_pdict: dict|None = None,
                              pre_model_type: str|None = None, pre_terminals: list[str]|None = None):

        # Handle possible values of yamlfile to produce yamldict
        import yaml
        if isinstance(yamlfile,str) and (yamlfile.endswith(".yaml") or yamlfile.endswith(".yml")):
            yamlfile=Path(yamlfile)
        if isinstance(yamlfile,PathLike):
            with open(yamlfile,'r') as f: yamldict=yaml.safe_load(f) or {}
        elif isinstance(yamlfile,str):    yamldict=yaml.safe_load(yamlfile)
        elif isinstance(yamlfile,dict):   yamldict=yamlfile or {}
        else: raise ValueError("yamlfile must be a Path (or str) to a .yaml/.yml,"\
                               " or a yaml string, or a pre-processed yaml dict")
        if not isinstance(yamldict,dict):
            raise ValueError(f"Invalid paramschema yaml file/string: {str(yamlfile)}")

        # Handle other pre-supplied args
        pdict = pre_pdict or {}

        # Override terminals with values from yaml if provided
        terminals = yamldict.get('terminals',pre_terminals)
        if not( isinstance(terminals,list) and all(isinstance(x,str) for x in terminals)):
            raise ValueError(f"Expected list of strings for terminals, got: {terminals}")
        
        # Override model_type with values from yaml if provided
        model_type = yamldict.get('model_type',pre_model_type)
        if not( isinstance(model_type,str)):
            raise ValueError(f"Expected string model type, got {model_type}")

        # Override pdict with values from yaml
        pdict_yaml = yamldict.get('params',{})
        for p,pinfo in pdict_yaml.items():
            pdict[p] = pdict.get(p,{}) | pinfo

        return model_type, pdict, terminals