"""编译并载入 core.c。按源码内容命名，源码一变就重新编译。"""

import ctypes as ct
import hashlib
import os
import platform
import subprocess
from pathlib import Path

from .paths import CACHE

SRC = Path(__file__).with_name("core.c")


def _build():
    key = hashlib.sha256(SRC.read_bytes()).hexdigest()[:12]
    out = CACHE / f"core-{platform.system()}-{platform.machine()}-{key}.so"
    if out.exists():
        return out
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    args = ["-O3", "-ffast-math", "-shared", "-fPIC", "-o", str(tmp), str(SRC), "-lm"]
    if subprocess.call(["cc", "-march=native", *args], stderr=subprocess.DEVNULL):
        subprocess.check_call(["cc", *args])
    tmp.replace(out)
    return out


C = ct.CDLL(str(_build()))
C.cost.restype = C.best.restype = ct.c_float
C.seed.argtypes = [ct.c_long]
f = ct.c_float


def P(a):
    """数组首地址"""
    return a.ctypes.data_as(ct.c_void_p)
