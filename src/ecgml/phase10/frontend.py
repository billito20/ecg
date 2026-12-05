"""Python binding for the same bounded-memory front end that runs on the ESP32."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
from os import environ

import numpy as np

from ..common import ROOT

FS = 360
WARMUP = 2 * FS
PRE = 90
POST = 160
RHYTHM_SAMPLES = 30 * FS
RHYTHM_STEP = 5 * FS
HOST = ROOT / 'phase10' / 'data' / 'host'

FloatArray = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags='C_CONTIGUOUS')
ByteArray = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=1, flags='C_CONTIGUOUS')
PeaksArray = np.ctypeslib.ndpointer(dtype=np.int64, ndim=2, flags='C_CONTIGUOUS')


@lru_cache
def library():
    candidates = (
        HOST / 'Release' / 'ecg_frontend.dll',
        HOST / 'libecg_frontend.so',
        HOST / 'libecg_frontend.dylib',
    )
    custom = environ.get('ECG_FRONTEND_LIBRARY')
    path = Path(custom) if custom else next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError('Build the Phase 10 front end with CMake. See phase10/README.md.')
    lib = ct.CDLL(str(path.resolve()))
    lib.ecg_state_size.restype = ct.c_size_t
    lib.ecg_state_size.argtypes = []
    lib.ecg_init.argtypes = [ct.c_void_p, ct.c_uint]
    lib.ecg_init.restype = None
    lib.ecg_process.argtypes = [ct.c_void_p, FloatArray, ByteArray, ct.c_size_t,
                                FloatArray, ByteArray, PeaksArray]
    lib.ecg_process.restype = ct.c_size_t
    return lib


class Frontend:
    def __init__(self, mains_hz=50):
        if mains_hz not in (0, 50, 60):
            raise ValueError('mains_hz must be 50, 60, or 0 for comparison')
        self.lib = library()
        self.state = (ct.c_uint64 * ((self.lib.ecg_state_size() + 7) // 8))()
        self.lib.ecg_init(self.state, mains_hz)

    def process(self, mv, lead_off=None):
        x = np.ascontiguousarray(mv, dtype=np.float32)
        off = np.zeros(len(x), dtype=np.uint8) if lead_off is None else np.ascontiguousarray(lead_off, dtype=np.uint8)
        if x.ndim != 1 or off.shape != x.shape:
            raise ValueError('Expected one ECG channel and one lead-off flag per sample')
        filtered, bad = np.empty_like(x), np.empty_like(off)
        blocks = []
        for begin in range(0, len(x), 8192):
            sl = slice(begin, begin + 8192)
            buf = np.empty((2 * len(x[sl]), 2), np.int64)
            n = self.lib.ecg_process(self.state, x[sl], off[sl], len(x[sl]), filtered[sl], bad[sl], buf)
            blocks.append(buf[:n].copy())
        peaks = np.concatenate(blocks) if blocks else np.empty((0, 2), np.int64)
        return filtered, bad.view(bool), peaks
