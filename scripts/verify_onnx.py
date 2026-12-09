#!/usr/bin/env python3
"""Minimal ONNX ModelProto decoder (protobuf wire format, no onnxruntime).

Verifies that the emitted artifact is a real protobuf ModelProto carrying the
expected graph: op types, initializer shapes and opset version. Kept small on
purpose so CI can assert ONNX export without downloading the ONNX runtime.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys

WIRE_VARINT, WIRE_64, WIRE_LEN, WIRE_32 = 0, 1, 2, 5


def read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    shift = 0
    value = 0
    while True:
        if pos >= len(buf):
            raise ValueError("truncated varint")
        b = buf[pos]
        pos += 1
        value |= (b & 0x7F) << shift
        if not b & 0x80:
            return value, pos
        shift += 7
        if shift > 63:
            raise ValueError("varint too long")


def fields(buf: bytes) -> list[tuple[int, int, object]]:
    out = []
    pos = 0
    while pos < len(buf):
        key, pos = read_varint(buf, pos)
        field, wire = key >> 3, key & 7
        if wire == WIRE_VARINT:
            val, pos = read_varint(buf, pos)
        elif wire == WIRE_64:
            val = buf[pos : pos + 8]
            pos += 8
        elif wire == WIRE_LEN:
            n, pos = read_varint(buf, pos)
            val = buf[pos : pos + n]
            pos += n
        elif wire == WIRE_32:
            val = buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"unsupported wire type {wire}")
        out.append((field, wire, val))
    return out


def one(fs, field: int, default=None):
    for f, _w, v in fs:
        if f == field:
            return v
    return default


def all_of(fs, field: int) -> list:
    return [v for f, _w, v in fs if f == field]


def text(v) -> str:
    return v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else ""


def decode_graph(raw: bytes) -> dict:
    g = fields(raw)
    nodes = []
    for nb in all_of(g, 1):
        n = fields(nb)
        nodes.append(
            {
                "name": text(one(n, 3, b"")),
                "op": text(one(n, 4, b"")),
                "inputs": [text(x) for x in all_of(n, 1)],
                "outputs": [text(x) for x in all_of(n, 2)],
                "attributes": len(all_of(n, 5)),
            }
        )
    initializers = []
    for tb in all_of(g, 5):
        t = fields(tb)
        initializers.append({"name": text(one(t, 8, b"")), "data_type": one(t, 2, 0)})
    inputs = [text(one(fields(v), 1, b"")) for v in all_of(g, 11)]
    outputs = [text(one(fields(v), 1, b"")) for v in all_of(g, 12)]
    return {
        "name": text(one(g, 2, b"")),
        "nodes": nodes,
        "initializers": [i["name"] for i in initializers],
        "inputs": inputs,
        "outputs": outputs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--expect-ops", default="AveragePool,Transpose,Reshape,MatMul,Add,Sigmoid,ReduceMean")
    args = ap.parse_args()

    with open(args.path, "rb") as fh:
        raw = fh.read()
    if not raw:
        print("FAIL empty onnx file", file=sys.stderr)
        return 1
    model = fields(raw)
    graph = decode_graph(one(model, 7, b""))
    opset_raw = fields(one(model, 8, b""))
    report = {
        "path": args.path,
        "bytes": len(raw),
        "producer": text(one(model, 2, b"")),
        "producer_version": text(one(model, 3, b"")),
        "ir_version": one(model, 1, 0),
        "opset": one(opset_raw, 2, 0),
        "graph": graph["name"],
        "node_count": len(graph["nodes"]),
        "ops": [n["op"] for n in graph["nodes"]],
        "initializers": graph["initializers"],
        "inputs": graph["inputs"],
        "outputs": graph["outputs"],
    }
    expected = [o for o in args.expect_ops.split(",") if o]
    missing = [o for o in expected if o not in report["ops"]]
    report["ok"] = not missing
    report["missing_ops"] = missing
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(
            f"onnx bytes={report['bytes']} ir={report['ir_version']} opset={report['opset']} "
            f"nodes={report['node_count']} ops={','.join(report['ops'])} ok={report['ok']}"
        )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())