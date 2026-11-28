"""Read module, parameter and opvar information from compiled OSDI files."""
import ctypes as C
from pathlib import Path
from typing import Any

from compyct.definitions.param_schema import ParamPlace
from compyct.model.osdi_compilation import get_confirmed_osdi_path

__all__ = ['get_info_from_osdi']

# Mirrors of the structs and constants in the OSDI header (see get_info_from_osdi docstring).
# Only the leading fields of OsdiDescriptor are declared; this is safe because later
# OSDI versions only append fields, and descriptors are stepped by OSDI_DESCRIPTOR_SIZE.
_u32 = C.c_uint32

PARA_TY_MASK = 3
PARA_TY_REAL, PARA_TY_INT, PARA_TY_STR = 0, 1, 2
PARA_KIND_MASK = 3 << 30
PARA_KIND_MODEL, PARA_KIND_INST, PARA_KIND_OPVAR = 0 << 30, 1 << 30, 2 << 30

_PY_TYPE = {PARA_TY_REAL: float, PARA_TY_INT: int, PARA_TY_STR: str}
_SUPPORTED_VERSIONS = {(0, 4), (0, 5)}

class _OsdiNode(C.Structure):
    _fields_ = [("name", C.c_char_p), ("units", C.c_char_p), ("residual_units", C.c_char_p),
                ("resist_residual_off", _u32), ("react_residual_off", _u32),
                ("resist_limit_rhs_off", _u32), ("react_limit_rhs_off", _u32),
                ("is_flow", C.c_bool)]

class _OsdiParamOpvar(C.Structure):
    _fields_ = [("name", C.POINTER(C.c_char_p)), ("num_alias", _u32),
                ("description", C.c_char_p), ("units", C.c_char_p),
                ("flags", _u32), ("len", _u32)]

class _OsdiDescriptorHead(C.Structure):
    _fields_ = [("name", C.c_char_p),
                ("num_nodes", _u32), ("num_terminals", _u32), ("nodes", C.POINTER(_OsdiNode)),
                ("num_jacobian_entries", _u32), ("jacobian_entries", C.c_void_p),
                ("num_collapsible", _u32), ("collapsible", C.c_void_p), ("collapsed_offset", _u32),
                ("noise_sources", C.c_void_p), ("num_noise_src", _u32),
                ("num_params", _u32), ("num_instance_params", _u32), ("num_opvars", _u32),
                ("param_opvar", C.POINTER(_OsdiParamOpvar))]


def get_info_from_osdi(vafile: Path) -> dict[str, dict[str, Any]]:
    """Read the module descriptors directly from the OSDI (compiling if not already cached)

    The struct layouts and flag constants mirrored here follow the OSDI header from
    OpenVAF-Reloaded, which defines the format:
    https://github.com/OpenVAF/OpenVAF-Reloaded/blob/mob/openvaf/osdi/header/osdi_0_5.h
    Per the OpenVAF-Reloaded README (https://github.com/OpenVAF/OpenVAF-Reloaded/blob/mob/README.md),
    OSDI 0.4 and 0.5 only append members to the module descriptor, so reading the leading
    fields and stepping through OSDI_DESCRIPTORS by OSDI_DESCRIPTOR_SIZE works for both.

    Returns a dict keyed by module name; each value is a dict with:

        - ``terminals``: list of terminal names, in port order
        - ``params``: dict of ``{name: {'place': ParamPlace, 'dtype': float|int|str, 'units': str, 'description': str}}``
        - ``opvars``: dict of ``{name: {'opvar_type': float|int|str, 'units': str, 'description': str}}``
        - ``osdi``: path to the OSDI file

    Names are as declared in the Verilog-A (aliases are not included).
    Defaults and bounds are not part of the OSDI descriptor, so they are not reported.
    """
    # TODO: ambiguous about vafile being a Path or just filename with environment lookup path
    return read_osdi_file(get_confirmed_osdi_path(str(vafile)))


def read_osdi_file(osdi_path: Path) -> dict[str, dict[str, Any]]:
    """Read an already-compiled OSDI file; see get_info_from_osdi for the return format."""
    lib = C.CDLL(str(osdi_path))

    version = tuple(_u32.in_dll(lib, n).value for n in ("OSDI_VERSION_MAJOR", "OSDI_VERSION_MINOR"))
    if version not in _SUPPORTED_VERSIONS:
        raise RuntimeError(f"Unsupported OSDI version {version[0]}.{version[1]} in {osdi_path}")

    num_desc = _u32.in_dll(lib, "OSDI_NUM_DESCRIPTORS").value
    desc_size = _u32.in_dll(lib, "OSDI_DESCRIPTOR_SIZE").value
    if desc_size < C.sizeof(_OsdiDescriptorHead):
        raise RuntimeError(f"OSDI descriptor size {desc_size} is smaller than expected in {osdi_path}")
    base = C.addressof(C.c_char.in_dll(lib, "OSDI_DESCRIPTORS"))

    s = lambda b: b.decode() if b else ""
    modules = {}
    for k in range(num_desc):
        d = _OsdiDescriptorHead.from_address(base + k * desc_size)
        terminals = [s(d.nodes[i].name) for i in range(d.num_terminals)]
        params, opvars = {}, {}
        for i in range(d.num_params + d.num_opvars):
            p = d.param_opvar[i]
            name = s(p.name[0])
            if p.len:
                raise NotImplementedError(f"Array-valued parameter/opvar {name} (len={p.len})")
            typ = _PY_TYPE[p.flags & PARA_TY_MASK]
            info = {'units': s(p.units), 'description': s(p.description)}
            kind = p.flags & PARA_KIND_MASK
            if kind == PARA_KIND_MODEL:
                params[name] = {'place': ParamPlace.MODEL, 'dtype': typ, **info}
            elif kind == PARA_KIND_INST:
                params[name] = {'place': ParamPlace.INSTANCE, 'dtype': typ, **info}
            elif kind == PARA_KIND_OPVAR:
                opvars[name] = {'opvar_type': typ, **info}
            else:
                raise ValueError(f"Unknown parameter kind {kind:#x} for {name}")
        modules[s(d.name)] = {'terminals': terminals, 'params': params, 'opvars': opvars, 'osdi': osdi_path}
    return modules


if __name__ == '__main__':
    import dotenv; dotenv.load_dotenv()
    VA = (Path(__file__).parents[1]/"src/compyct/standard_models/bsimsoi__101.0.0/bsimsoi.va").resolve()
    for modname, info in get_info_from_osdi(vafile=VA).items():
        print(f"Module {modname}: terminals {info['terminals']}")
        print(f"  {len(info['params'])} params, {len(info['opvars'])} opvars")
        for name in ['L', 'TYPE', 'TOXE']:
            print(f"  {name}: {info['params'][name]}")
        print(f"  VTH: {info['opvars']['VTH']}")
