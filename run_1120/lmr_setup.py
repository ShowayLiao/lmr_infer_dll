#!/usr/bin/env python3
"""lmr_setup.py - lmr_infer.dll 的运行时环境与 ctypes 原型（供本目录脚本共用）。

三件事：
  1. 让 lmr_infer.dll 能找到 TensorRT / CUDA 运行库（否则 ctypes.CDLL 直接报错）；
  2. 声明 4 个导出函数的 restype/argtypes；
  3. 提供 --dll 的默认路径解析。
"""
import ctypes
import os

TRT_BIN = r"C:\deps\TensorRT-11.1.0.106\bin"
CUDA_BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin"
DEFAULT_DLL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "build", "Release", "lmr_infer.dll")


def add_runtime_dll_dirs():
    """把 TRT/CUDA 的 bin 注册为 DLL 搜索目录，并追加进本进程 PATH。"""
    for d in (TRT_BIN, CUDA_BIN):
        if os.path.isdir(d):
            try:
                os.add_dll_directory(d)
            except OSError:
                pass
            os.environ["PATH"] = d + ";" + os.environ.get("PATH", "")


def load_lib(dll_path):
    add_runtime_dll_dirs()
    dll_path = os.path.abspath(dll_path)
    lib = ctypes.CDLL(dll_path)
    lib.lmr_create.restype = ctypes.c_void_p
    lib.lmr_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                               ctypes.c_int, ctypes.c_int, ctypes.c_float]
    lib.lmr_infer.restype = ctypes.c_int
    lib.lmr_infer.argtypes = [ctypes.c_void_p,
                              ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
                              ctypes.POINTER(ctypes.c_uint8),
                              ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)]
    lib.lmr_set_mask_mode.restype = None
    lib.lmr_set_mask_mode.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.lmr_destroy.restype = None
    lib.lmr_destroy.argtypes = [ctypes.c_void_p]
    return lib
