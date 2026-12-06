import subprocess
import sys

import msgspec
import numpy as np
import pytest

from compyct.testbenches.dc_iv import DCIdVd, DCIdVg, DCSweepTBResult
from compyct.definitions.testbench import Result
from compyct.util.serialize import NDArray, decode, encode

FORMATS = ["msgpack", "json"]


def assert_identical(a, b, *, bitwise=True):
    """Same type, dtype and shape; same bytes (or, if not bitwise, same values with NaN == NaN)."""
    assert type(b) is np.ndarray
    assert a.dtype == b.dtype and a.shape == b.shape
    if bitwise:
        assert np.ascontiguousarray(a).tobytes() == b.tobytes()
    else:
        assert np.array_equal(a, b, equal_nan=True)
        assert (np.signbit(np.real(a)) == np.signbit(np.real(b))).all()  # -0.0 kept


ARRAYS = {
    "float64_specials": np.array([1.5, np.nan, np.inf, -np.inf, -0.0, 0.1 + 0.2, 5e-324]),
    "float32": np.array([1 / 3, np.nan, -0.0], dtype=np.float32),
    "float64_bigendian": np.array([1.0, 2.5], dtype=">f8"),
    "int64": np.array([-2**63, 0, 2**63 - 1]),
    "uint8": np.arange(5, dtype=np.uint8),
    "bool": np.array([True, False]),
    "complex128": np.array([1 + 2j, complex(np.nan, -np.inf), complex(-0.0, 0.0)]),
    "zero_d": np.array(3.25),
    "empty_2d": np.empty((0, 3)),
    "fortran_2d": np.asfortranarray(np.arange(6.0).reshape(2, 3)),
    "noncontiguous": np.arange(10.0)[::3],
    "2d_with_nan": np.array([[1.0, np.nan], [np.inf, 2.0]]),
}


class Box(msgspec.Struct):
    a: NDArray


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("name", ARRAYS)
def test_array_roundtrip(name, fmt):
    arr = ARRAYS[name]
    out = decode(encode(Box(a=arr), fmt), Box, fmt).a
    # JSON can't keep NaN sign/payload bits, so compare values there
    assert_identical(arr, out, bitwise=(fmt == "msgpack" or not np.isnan(arr).any()))
    assert out.flags.writeable


def test_msgpack_keeps_nan_bits():
    arr = np.array([0x7FF8_0000_0000_0001, 0xFFF8_0000_0000_0000], dtype=np.uint64).view(np.float64)
    assert_identical(arr, decode(encode(Box(a=arr)), Box).a)


def test_msgpack_decodes_arrays_without_annotation():
    out = decode(encode({"x": ARRAYS["complex128"]}), dict)
    assert_identical(ARRAYS["complex128"], out["x"])


@pytest.mark.parametrize("fmt", FORMATS)
def test_rejects_unsupported(fmt):
    with pytest.raises(TypeError, match="numpy scalar"):
        encode({"x": np.float64(1.0)}, fmt)
    with pytest.raises(TypeError, match="dtype object"):
        encode(Box(a=np.array([None])), fmt)


def make_dc_result(tbclass=DCIdVg):
    v = np.linspace(0, 1, 11)
    return DCSweepTBResult(
        data={0.05: {"V_G [V]": v, "I_D [A]": 1e-6 * v**2},
              -0.0: {"V_G [V]": v, "I_D [A]": np.full_like(v, np.nan)}},
        testbench=tbclass.registry_key(), name="IdVg", sign=1, inner="gate", outer="drain", temp_C=27.0)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("tbclass", [DCIdVg, DCIdVd])
def test_result_save_load(tmp_path, fmt, tbclass):
    res = make_dc_result(tbclass)
    path = tmp_path / f"res.{fmt}"
    res.save(path)
    for loader in (Result, DCSweepTBResult):
        out = loader.load(path)
        assert type(out) is DCSweepTBResult
        assert out.testbench_class is tbclass
        assert (out.name, out.sign, out.inner, out.outer, out.schema_version) == \
               (res.name, res.sign, res.inner, res.outer, res.schema_version)
        assert list(out.data) == list(res.data)
        assert [np.signbit(k) for k in out.data] == [np.signbit(k) for k in res.data]
        for k in res.data:
            assert list(out.data[k]) == list(res.data[k])
            for col in res.data[k]:
                assert_identical(res.data[k][col], out.data[k][col], bitwise=(fmt == "msgpack"))


def test_load_checks_subclass():
    class OtherResult(Result, kw_only=True):
        pass
    with pytest.raises(TypeError, match=r"DCSweepTBResult, not a .*OtherResult"):
        OtherResult.from_bytes(make_dc_result().to_bytes())


def test_json_is_readable():
    text = make_dc_result().to_bytes("json").decode()
    assert '"testbench": "compyct.testbenches.dc_iv.DCIdVg"' in text
    assert '"nan"' in text and '"0.05"' in text
