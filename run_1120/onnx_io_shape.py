#!/usr/bin/env python3
"""onnx_io_shape.py - 打印 ONNX 模型的图输入/输出名称与形状（不依赖 onnx 包）。

为什么：lmr_create() 会严格校验引擎的输入张量必须为 [1,3,H,W]、anomaly_map 必须为
[1,1,H,W]，不符直接返回 NULL。建一次 1120x1120 引擎耗时数分钟，先用本脚本确认
ONNX 的实际 I/O 形状再动手，比建完再失败划算。

做法：ONNX 是 protobuf 二进制，这里只实现 wire-format 的最小子集递归下钻
（ModelProto.graph -> input/output -> ValueInfoProto.type -> TensorShapeProto），
全程只读。

用法：
    python onnx_io_shape.py <model.onnx>
"""
import sys

ELEM_TYPES = {
    1: "float32", 2: "uint8", 3: "int8", 4: "uint16", 5: "int16", 6: "int32",
    7: "int64", 8: "string", 9: "bool", 10: "float16", 11: "double",
    12: "uint32", 13: "uint64", 14: "complex64", 15: "complex128", 16: "bfloat16",
}


def read_varint(buf, i):
    shift = 0
    val = 0
    while True:
        b = buf[i]
        i += 1
        val |= (b & 0x7F) << shift
        if not b & 0x80:
            return val, i
        shift += 7


def fields(buf):
    """产出 (field_number, wire_type, value)；value 依 wire_type 为 int / bytes。"""
    i = 0
    n = len(buf)
    while i < n:
        key, i = read_varint(buf, i)
        fnum, wtype = key >> 3, key & 0x7
        if wtype == 0:
            val, i = read_varint(buf, i)
        elif wtype == 1:
            val, i = buf[i:i + 8], i + 8
        elif wtype == 2:
            ln, i = read_varint(buf, i)
            val, i = buf[i:i + ln], i + ln
        elif wtype == 5:
            val, i = buf[i:i + 4], i + 4
        else:
            raise ValueError(f"unsupported wire type {wtype} at offset {i}")
        yield fnum, wtype, val


def sub(buf, want):
    """取第一个 field_number == want 的子消息字节。"""
    for fnum, wtype, val in fields(buf):
        if fnum == want and wtype == 2:
            return val
    return None


def parse_dim(buf):
    """TensorShapeProto.Dimension -> int 或 符号字符串（动态维）。"""
    for fnum, _wtype, val in fields(buf):
        if fnum == 1:
            return val
        if fnum == 2:
            return val.decode("utf-8", "replace")
    return None


def parse_shape(buf):
    dims = []
    for fnum, wtype, val in fields(buf):
        if fnum == 1 and wtype == 2:
            dims.append(parse_dim(val))
    return dims


def parse_value_info(buf):
    name = "?"
    shape, elem = [], None
    for fnum, wtype, val in fields(buf):
        if fnum == 1 and wtype == 2:
            name = val.decode("utf-8", "replace")
        elif fnum == 2 and wtype == 2:
            tensor_type = sub(val, 1)          # TypeProto.tensor_type
            if tensor_type is not None:
                for tf, tw, tv in fields(tensor_type):
                    if tf == 1:                # elem_type
                        elem = tv
                    elif tf == 2 and tw == 2:  # shape
                        shape = parse_shape(tv)
    return name, shape, elem


def main():
    if len(sys.argv) != 2:
        print("usage: onnx_io_shape.py <model.onnx>", file=sys.stderr)
        return 2
    with open(sys.argv[1], "rb") as f:
        model = f.read()

    graph = sub(model, 7)
    if graph is None:
        print("FAIL: ModelProto.graph 未找到，文件可能不是 ONNX", file=sys.stderr)
        return 1

    for label, field_no in (("INPUT", 11), ("OUTPUT", 12)):
        print(f"--- {label} ---")
        for fnum, wtype, val in fields(graph):
            if fnum == field_no and wtype == 2:
                name, shape, elem = parse_value_info(val)
                shape_s = "x".join(str(d) for d in shape) if shape else "(no shape)"
                et = ELEM_TYPES.get(elem, str(elem))
                print(f"  {name:<16} {shape_s:<24} {et}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
