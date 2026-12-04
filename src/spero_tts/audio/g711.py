"""G.711 mu-law, as ffmpeg codes it (`pcm_mulaw`): for reading the gateway's `ulaw` files and for coding a reference the
same way (`docs/output-options.md`, clause 2b). The decoder is G.711's own table (ffmpeg's `ulaw2linear`); the encoder
is ffmpeg's: each 16-bit sample, shifted to 14 bits, takes the code whose level is nearest, by the table ffmpeg builds
(`build_xlaw_table` in libavcodec's `pcm_tablegen.h`). `tests/test_serve_gateway_output_options.py` checks both
against ffmpeg byte for byte when it is installed."""

from __future__ import annotations

from functools import cache

import numpy as np
import numpy.typing as npt

_BIAS = 0x84


def _ulaw_to_linear(code: int) -> int:
    u = ~code & 0xFF
    t = ((u & 0x0F) << 3) + _BIAS
    t <<= (u & 0x70) >> 4
    return (_BIAS - t) if u & 0x80 else (t - _BIAS)


@cache
def _decode_table() -> npt.NDArray[np.int16]:
    return np.array([_ulaw_to_linear(code) for code in range(256)], dtype=np.int16)


@cache
def _encode_table() -> npt.NDArray[np.uint8]:
    """ffmpeg's `linear_to_ulaw`: 16,384 entries, one for each 14-bit level."""
    mask = 0xFF
    table = np.zeros(16384, dtype=np.uint8)
    table[8192] = mask
    j = 1
    for i in range(127):
        v1 = _ulaw_to_linear(i ^ mask)
        v2 = _ulaw_to_linear((i + 1) ^ mask)
        v = (v1 + v2 + 4) >> 3
        while j < v:
            table[8192 - j] = i ^ (mask ^ 0x80)
            table[8192 + j] = i ^ mask
            j += 1
    while j < 8192:
        table[8192 - j] = 127 ^ (mask ^ 0x80)
        table[8192 + j] = 127 ^ mask
        j += 1
    table[0] = table[1]
    return table


def ulaw_decode(data: bytes) -> npt.NDArray[np.int16]:
    """mu-law bytes to 16-bit samples."""
    return _decode_table()[np.frombuffer(data, dtype=np.uint8)]


def ulaw_encode(samples: npt.ArrayLike) -> bytes:
    """16-bit samples to mu-law bytes, as ffmpeg's `pcm_mulaw` encoder makes them."""
    a = np.asarray(samples, dtype=np.int32)
    return bytes(_encode_table()[(a + 32768) >> 2].tobytes())
