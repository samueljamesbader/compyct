"""Serialization of msgspec Structs that contain numpy arrays.

Two formats are supported:

``"msgpack"``
    Binary and fast. Each array is stored as a msgpack Ext record holding its
    dtype, shape and raw bytes, so decoding reproduces it bit-for-bit (NaN
    payloads, ``-0.0``, byte order and all). Because the record is
    self-describing, arrays decode even under an ``Any`` annotation.

``"json"``
    Human-readable. Each array is stored as ``{"dtype", "shape", "data"}`` with
    ``data`` as nested lists (complex arrays get ``"real"`` and ``"imag"``
    instead). Floats are written in shortest round-trip form and non-finite
    values as the strings ``"nan"``, ``"inf"`` and ``"-inf"``, so values decode
    exactly; only the sign and payload bits of NaNs are not kept. Decoding needs
    the array's field to be annotated as :data:`NDArray`.

numpy is imported only when an array is actually encoded or decoded, so modules
that annotate fields with :data:`NDArray` don't import numpy at load time.

Numpy *scalars* (e.g. ``np.float64``) are refused rather than silently decoded
as Python scalars; convert them with ``float()``/``int()`` first.
"""
import sys
from functools import cache
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import msgspec

if TYPE_CHECKING:
    from typing import TypeAlias
    import numpy as np
    from numpy.typing import NDArray
    NDArrayFloat: TypeAlias = NDArray[np.float64]
    NDArrayComplex: TypeAlias = NDArray[np.complex128]
else:
    class _NDArrayMeta(type):
        def __instancecheck__(cls, obj):
            np = sys.modules.get("numpy")
            return np is not None and isinstance(obj, np.ndarray)

    class NDArray(metaclass=_NDArrayMeta):
        """Runtime stand-in for ``numpy.typing.NDArray``.

        Type checkers see the real ``numpy.typing.NDArray``. At runtime this
        class takes its place so that annotating a field with it doesn't
        import numpy. msgspec accepts any ndarray as an instance of it.

        Prefer the dtype-specific aliases below (``NDArrayFloat``, ...), which
        need no numpy names in annotations. For other dtypes, subscript with the
        dtype as a *string*, e.g. ``NDArray["np.int32"]`` with ``import numpy as
        np`` under ``TYPE_CHECKING``: msgspec evaluates annotations when it
        builds a decoder, and an unquoted ``np.int32`` would fail there. The
        dtype isn't checked at runtime.

        Linters may offer to move imports of these names under
        ``TYPE_CHECKING`` (ruff TC001), or to unquote a string dtype (ruff
        UP037). Either change breaks decoding.
        """
        def __class_getitem__(cls, item):
            return cls

    NDArrayFloat = NDArray
    NDArrayComplex = NDArray

type Format = Literal["msgpack", "json"]

_SUFFIX_FORMATS: dict[str, Format] = {".msgpack": "msgpack", ".mpk": "msgpack", ".json": "json"}
_EXT_NDARRAY = 1
_ALLOWED_KINDS = frozenset("biufc")  # bool, signed/unsigned int, float, complex
_NONFINITE = {"nan": float("nan"), "inf": float("inf"), "-inf": float("-inf")}


def format_from_path(path: str | PathLike) -> Format:
    """Infer the format from a file suffix (``.msgpack``/``.mpk`` or ``.json``)."""
    suffix = Path(path).suffix.lower()
    try:
        return _SUFFIX_FORMATS[suffix]
    except KeyError:
        raise ValueError(f"Can't infer serialization format from suffix {suffix!r};"
                         f" use one of {sorted(_SUFFIX_FORMATS)} or pass fmt explicitly") from None


def encode(obj: Any, fmt: Format = "msgpack") -> bytes:
    """Encode ``obj`` (typically a msgspec Struct) in the given format."""
    if fmt == "msgpack":
        return _MSGPACK_ENCODER.encode(obj)
    if fmt == "json":
        return msgspec.json.format(_JSON_ENCODER.encode(obj), indent=2)
    raise ValueError(f"Unknown format {fmt!r}")


def decode[T](buf: bytes, type: type[T], fmt: Format = "msgpack") -> T:
    """Decode ``buf`` as an instance of ``type``."""
    return get_decoder(type, fmt).decode(buf)


@cache
def get_decoder(type: Any, fmt: Format) -> msgspec.msgpack.Decoder | msgspec.json.Decoder:
    """Return a (cached) decoder for ``type`` in the given format."""
    if fmt == "msgpack":
        return msgspec.msgpack.Decoder(type, ext_hook=_msgpack_ext_hook)
    if fmt == "json":
        return msgspec.json.Decoder(type, dec_hook=_json_dec_hook)
    raise ValueError(f"Unknown format {fmt!r}")


# ---------------------------------------------------------------------------
# Hooks

def _check_supported(obj: Any) -> None:
    """Raise TypeError unless obj is an ndarray with an exactly-serializable dtype."""
    import numpy as np
    if isinstance(obj, np.generic):
        raise TypeError(f"Refusing to serialize numpy scalar {obj!r} of type {type(obj).__name__}:"
                        " it would decode as a plain Python scalar. Convert it first (e.g. float(x)).")
    if not isinstance(obj, np.ndarray):
        raise NotImplementedError(f"Objects of type {type(obj).__name__} are not serializable")
    if obj.dtype.kind not in _ALLOWED_KINDS or obj.dtype.fields is not None:
        raise TypeError(f"Arrays of dtype {obj.dtype} can't be serialized exactly;"
                        " only bool, integer, float and complex dtypes are supported")


def _msgpack_enc_hook(obj: Any) -> msgspec.msgpack.Ext:
    import numpy as np
    _check_supported(obj)
    arr = obj if obj.flags.c_contiguous else obj.copy(order="C")  # (not ascontiguousarray: it makes 0-d arrays 1-d)
    header = msgspec.msgpack.encode((arr.dtype.str, arr.shape))
    payload = bytearray(len(header).to_bytes(4, "little"))
    payload += header
    payload += memoryview(arr.reshape(-1).view(np.uint8))  # raw bytes; reshape handles 0-d/empty
    return msgspec.msgpack.Ext(_EXT_NDARRAY, payload)


def _msgpack_ext_hook(code: int, data: memoryview) -> Any:
    if code != _EXT_NDARRAY:
        raise ValueError(f"Unknown msgpack extension code {code}")
    import numpy as np
    header_len = int.from_bytes(data[:4], "little")
    dtype, shape = msgspec.msgpack.decode(data[4:4 + header_len], type=tuple[str, tuple[int, ...]])
    # Copy: frombuffer would alias the decoder's input buffer (read-only, maybe misaligned)
    return np.frombuffer(data[4 + header_len:], dtype=np.dtype(dtype)).reshape(shape).copy()


def _json_enc_hook(obj: Any) -> dict[str, Any]:
    _check_supported(obj)
    out: dict[str, Any] = {"dtype": obj.dtype.str, "shape": list(obj.shape)}
    if obj.dtype.kind == "c":
        out["real"] = _to_json_list(obj.real)
        out["imag"] = _to_json_list(obj.imag)
    else:
        out["data"] = _to_json_list(obj)
    return out


def _to_json_list(arr: Any) -> Any:
    """Nested lists of Python scalars, with non-finite floats as strings."""
    import numpy as np
    if arr.dtype.kind != "f" or np.isfinite(arr).all():
        return arr.tolist()
    mask = ~np.isfinite(arr)
    obj = arr.astype(object)
    obj[mask] = ["nan" if np.isnan(v) else ("inf" if v > 0 else "-inf") for v in arr[mask]]
    return obj.tolist()


def _json_dec_hook(type: Any, obj: Any) -> Any:
    if type is not NDArray:
        raise NotImplementedError(f"Decoding to {type} is not supported")
    import numpy as np
    dtype, shape = np.dtype(obj["dtype"]), tuple(obj["shape"])
    if dtype.kind == "c":
        part_dtype = np.finfo(dtype).dtype  # float dtype of the real/imag parts
        arr = np.empty(shape, dtype)
        arr.real = _from_json_list(obj["real"], part_dtype, shape)
        arr.imag = _from_json_list(obj["imag"], part_dtype, shape)
        return arr
    return _from_json_list(obj["data"], dtype, shape)


def _from_json_list(data: Any, dtype: Any, shape: tuple[int, ...]) -> Any:
    import numpy as np
    if dtype.kind == "f":
        # Map non-finite strings back to floats (via object array, so nesting is kept)
        obj = np.array(data, dtype=object).reshape(shape)
        flat = obj.reshape(-1)
        for i, v in enumerate(flat):
            if isinstance(v, str):
                flat[i] = _NONFINITE[v]
        return obj.astype(dtype)
    return np.array(data, dtype=dtype).reshape(shape)


_MSGPACK_ENCODER = msgspec.msgpack.Encoder(enc_hook=_msgpack_enc_hook)
_JSON_ENCODER = msgspec.json.Encoder(enc_hook=_json_enc_hook)
