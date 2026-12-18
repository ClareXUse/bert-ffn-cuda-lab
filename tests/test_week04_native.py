"""Build the delivered C ABI and check guards and uneven native shard output."""
from array import array
import ctypes
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from coursework.week04.lab import batches, shards


@unittest.skipUnless(sys.platform in ("linux", "darwin") and shutil.which("c++"),
                     "native shared-library checks require Linux/macOS C++17; use WSL on Windows")
class NativeABIValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="week04-native-check-")
        cls.addClassCleanup(cls.temp.cleanup)
        root = Path(__file__).resolve().parents[1]
        library = Path(cls.temp.name) / ("op.dylib" if sys.platform == "darwin" else "op.so")
        shared = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
        subprocess.run(["c++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        *shared, str(root / "coursework/week04/wrapper.cpp"), "-o", str(library)],
                       check=True, capture_output=True, timeout=30)
        cls.library = ctypes.CDLL(str(library))
        cls.kernel = cls.library.fused_bias_relu
        pointer = ctypes.POINTER(ctypes.c_float)
        cls.kernel.argtypes = (pointer, pointer, pointer, ctypes.c_int, ctypes.c_int)
        cls.kernel.restype = ctypes.c_int

    def test_invalid_arguments_return_without_writing(self):
        x = (ctypes.c_float * 1)(1)
        bias = (ctypes.c_float * 1)(2)
        out = (ctypes.c_float * 1)(12345)
        invalid = [(None, bias, out, 1, 1), (x, None, out, 1, 1), (x, bias, None, 1, 1),
                   (x, bias, out, 0, 1), (x, bias, out, -1, 1), (x, bias, out, 1, 0),
                   (x, bias, out, 1, -1), (x, bias, out, 1, 2),
                   (x, bias, out, (1 << 31) - 127, 1)]
        for args in invalid:
            with self.subTest(n=args[3], h=args[4]):
                self.assertEqual(self.kernel(*args), 1)
                self.assertEqual(out[0], 12345)
        self.assertEqual(self.kernel(x, bias, out, 1, 1), 0)
        self.assertEqual(out[0], 3)

    def test_three_uneven_native_shards_match_global_reference_and_keep_guards(self):
        _, tokens, hidden, values, bias, reference = next(row for row in batches() if row[0] == "tail")
        parts = shards(values, bias, tokens, hidden, 3)
        self.assertEqual([(p.start, p.tokens) for p in parts], [(0, 3), (3, 2), (5, 2)])
        outputs = []
        for part in parts:
            count = part.tokens * hidden
            x = (ctypes.c_float * count).from_buffer_copy(part.values)
            b = (ctypes.c_float * hidden).from_buffer_copy(part.bias)
            guarded = (ctypes.c_float * (count + 2))()
            guarded[0], guarded[-1] = -12345, 12345
            output = ctypes.cast(ctypes.byref(guarded, ctypes.sizeof(ctypes.c_float)),
                                 ctypes.POINTER(ctypes.c_float))
            self.assertEqual(self.kernel(x, b, output, count, hidden), 0)
            self.assertEqual((guarded[0], guarded[-1]), (-12345, 12345))
            outputs.append(array("f", guarded[1:-1]).tobytes())
        self.assertEqual(b"".join(outputs), reference)


if __name__ == "__main__":
    unittest.main()
