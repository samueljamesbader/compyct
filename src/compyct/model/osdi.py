import os
from pathlib import Path
import subprocess
import sys

_compyct_osdi_path = None
def COMPYCT_OSDI_PATH():
    global _compyct_osdi_path
    if _compyct_osdi_path is None:
        if (from_env:=os.environ.get('COMPYCT_OSDI_PATH')):
            _compyct_osdi_path=Path(from_env).absolute()
        else:
            import platformdirs
            _compyct_osdi_path = (platformdirs.user_cache_path()/"OSDI").absolute()
    return _compyct_osdi_path

def get_va_path(vaname):
    if Path(vaname).is_absolute(): return Path(vaname)
    else: raise NotImplementedError("haven't migrated VA search path")
    vapath=Path(os.environ['COMPYCT_VA_PATH'])/vaname
    if vapath.exists():
        return vapath
    else:
        ## Okay to assume these va are in a real filesystem because compyct is marked as not zip-safe
        #with irsc.as_file(irsc.files('compyct.examples')) as example_files:
        #    if (example_va:=(example_files/"standard_models/vacode"/vaname)).exists():
        #        return example_va
        #    else:
                raise Exception(f"Can't find {vaname} in {os.environ['COMPYCT_VA_PATH']} or built-in examples.")
#def get_va_paths():
#    user_va=list(Path(os.environ['COMPYCT_VA_PATH']).glob("*.va"))
#
#    # Okay to assume these va are in a real filesystem because compyct is marked as not zip-safe
#    with irsc.as_file(irsc.files('compyct.examples')) as example_files:
#        ex_va=list((example_files/"standard_models/vacode").glob("*.va"))
#
#    return user_va+ex_va

def get_unconfirmed_osdi_path(vaname) -> Path:
    import hashlib
    vapath=get_va_path(vaname=vaname)

    # Read the file in 1kb chunks, updating the hash for each
    hasher=hashlib.sha1()
    with open(vapath,'rb') as input:
        chunk = 0
        while chunk != b'':
            chunk = input.read(1024)
            hasher.update(chunk)

    # Return an osdi filename incorporating the hex digest of the va file
    hash=hasher.hexdigest()
    osdipath=COMPYCT_OSDI_PATH()/(Path(vaname).stem+"_"+hash+".osdi")
    return osdipath

def compile_va_to_osdi(vaname=None):
    COMPYCT_OPENVAF_CMD=Path(os.environ['COMPYCT_OPENVAF_CMD'])

    # Delete any old compilation files that match this vaname
    for osdipath in COMPYCT_OSDI_PATH().glob("*"):
        if vaname is None or str(vaname).replace(".va","") in osdipath.name:
            if not osdipath.name.endswith(".va"):
                osdipath.unlink()

    # Compile anew
    #for vapath in get_va_paths():
    #    if vaname is None or vapath.name==vaname:
    assert (vaname is not None) and Path(vaname).is_absolute(), "haven't migrated VA search logic yet"
    vapath=Path(vaname)
    if True:
            osdipath=get_unconfirmed_osdi_path(vaname)
            osdipath.parent.mkdir(parents=True,exist_ok=True)
            print(f"Compiling {vapath} to {osdipath}")
            result=subprocess.run([str(COMPYCT_OPENVAF_CMD),str(vapath),"-o",str(osdipath)],
                           stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            if result.returncode!=0:
                raise Exception("Compilation seems to have failed: "+result.stdout.decode(sys.stdout.encoding))

def get_confirmed_osdi_path(vaname) -> Path:
    path=get_unconfirmed_osdi_path(vaname=vaname)
    if not path.exists():
        compile_va_to_osdi(vaname=vaname)
    return path