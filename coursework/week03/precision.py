"""Software E4M3FN quantization and same-input Bias+ReLU comparisons."""
import math
from bisect import bisect_left

THRESHOLD = 0.25
PATHS = ("reference", "fp8", "zero", "fp8_then_zero")


def decode(bits):
    if type(bits) is not int or not 0 <= bits <= 255:
        raise ValueError("expected one FP8 byte")
    exponent, fraction = (bits >> 3) & 15, bits & 7
    sign = -1.0 if bits & 128 else 1.0
    if exponent == 15 and fraction == 7:
        return math.copysign(math.nan, sign)
    if exponent == 0:
        return sign * math.ldexp(fraction, -9)
    return sign * math.ldexp(8 + fraction, exponent - 10)


LEVELS = tuple(decode(code) for code in range(127))


def encode(value):
    magnitude = abs(value)
    sign = 128 if math.copysign(1.0, value) < 0 else 0
    if math.isnan(magnitude):
        return sign | 127
    if magnitude >= LEVELS[-1]:
        return sign | 126
    upper = bisect_left(LEVELS, magnitude)
    if upper == 0:
        return sign
    lower = upper - 1
    midpoint = (LEVELS[lower] + LEVELS[upper]) / 2
    if magnitude < midpoint or (magnitude == midpoint and lower % 2 == 0):
        return sign | lower
    return sign | upper


def zero_small(value):
    return 0.0 if abs(value) < THRESHOLD else value


def input_patterns(hidden):
    bias = [(index % 13 - 6) / 16 for index in range(hidden)]
    # The documented x[i] repeats every 97 positions. Cache its conversions.
    source = [(index - 48) / 32 for index in range(97)]
    fp8 = [decode(encode(value)) for value in source]
    inputs = (source, fp8, [zero_small(value) for value in source],
              [zero_small(value) for value in fp8])
    return bias, dict(zip(PATHS, inputs))


def precision_rows(case, tokens, hidden):
    if tokens < 1 or hidden < 1:
        raise ValueError("tokens and hidden must be positive")
    count = tokens * hidden
    bias, patterns = input_patterns(hidden)
    source = patterns["reference"]
    reference = [max(0.0, source[i % 97] + bias[i % hidden]) for i in range(count)]

    for path, values in patterns.items():
        output = [max(0.0, values[i % 97] + bias[i % hidden]) for i in range(count)]
        errors = [abs(got - want) for got, want in zip(output, reference)]
        output_zeros = output.count(0.0)
        yield {
            "case": case, "tokens": tokens, "hidden": hidden, "path": path, "elements": count,
            "max_abs": max(errors), "rmse": math.sqrt(math.fsum(err * err for err in errors) / count),
            "output_zeros": output_zeros, "output_zero_ratio": output_zeros / count,
        }
