"""E4M3FN software encoding: scale=1, RNE, finite saturation."""
import bisect
import math


def decode(byte):
    if not isinstance(byte, int) or not 0 <= byte <= 255:
        raise ValueError('byte must be an integer in [0,255]')
    sign = -1.0 if byte & 128 else 1.0
    e, m = (byte >> 3) & 15, byte & 7
    if e == 15 and m == 7:
        return math.nan
    value = math.ldexp(m, -9) if e == 0 else math.ldexp(8 + m, e - 10)
    return math.copysign(value, sign)


POSITIVE = tuple(decode(b) for b in range(127))


def encode(value):
    value = float(value)
    if math.isnan(value):
        return 127
    sign = 128 if math.copysign(1.0, value) < 0 else 0
    v = abs(value)
    if v >= 448:
        return sign | 126
    i = bisect.bisect_left(POSITIVE, v)
    if i == 0:
        return sign
    lo, hi = POSITIVE[i-1], POSITIVE[i]
    left, right = v-lo, hi-v
    code = i-1 if left < right else i
    if left == right:
        code = i if i % 2 == 0 else i-1
    return sign | code


def quantize(value):
    return decode(encode(value))
