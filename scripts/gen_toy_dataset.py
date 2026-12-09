#!/usr/bin/env python3
"""Generate a deterministic toy detect dataset (PNG + YOLO labels).

Three classes are rendered as solid colour rectangles on a noisy grey
background so a colour-conditioned detector can learn them in seconds.
Standard library only (no Pillow): PNG is written with zlib directly.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import struct
import zlib

W = H = 96
CLASSES = [
    ("red", (230, 40, 40)),
    ("green", (40, 210, 90)),
    ("blue", (50, 90, 235)),
]


def png_chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def write_png(path: str, pixels: bytearray) -> None:
    raw = bytearray()
    stride = W * 3
    for y in range(H):
        raw.append(0)  # filter type: none
        raw.extend(pixels[y * stride : (y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)
    payload = (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", ihdr)
        + png_chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + png_chunk(b"IEND", b"")
    )
    with open(path, "wb") as fh:
        fh.write(payload)


def render(rng: random.Random) -> tuple[bytearray, int, float, float, float, float]:
    cls = rng.randrange(len(CLASSES))
    bw = rng.randint(20, 34)
    bh = rng.randint(20, 34)
    x = rng.randint(4, W - bw - 4)
    y = rng.randint(4, H - bh - 4)
    pixels = bytearray(W * H * 3)
    for row in range(H):
        for col in range(W):
            base = 38 + rng.randint(-4, 4)
            off = (row * W + col) * 3
            pixels[off] = base
            pixels[off + 1] = base
            pixels[off + 2] = base
    r, g, b = CLASSES[cls][1]
    for row in range(y, y + bh):
        for col in range(x, x + bw):
            off = (row * W + col) * 3
            pixels[off] = r
            pixels[off + 1] = g
            pixels[off + 2] = b
    cx = (x + bw / 2) / W
    cy = (y + bh / 2) / H
    return pixels, cls, cx, cy, bw / W, bh / H


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=int, default=36)
    ap.add_argument("--val", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20241209)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    manifest = {"classes": [c[0] for c in CLASSES], "width": W, "height": H, "images": []}
    for split, count in (("train", args.train), ("val", args.val)):
        img_dir = os.path.join(args.out, "images", split)
        lbl_dir = os.path.join(args.out, "labels", split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        for i in range(count):
            pixels, cls, cx, cy, bw, bh = render(rng)
            name = f"{split}-{i:03d}.png"
            write_png(os.path.join(img_dir, name), pixels)
            label = f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"
            with open(os.path.join(lbl_dir, f"{split}-{i:03d}.txt"), "w", encoding="utf-8") as fh:
                fh.write(label)
            manifest["images"].append(
                {
                    "split": split,
                    "name": name,
                    "image": os.path.join("images", split, name),
                    "label_file": os.path.join("labels", split, f"{split}-{i:03d}.txt"),
                    "label": label.strip(),
                    "class_id": cls,
                }
            )
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    print(
        f"dataset written to {args.out}: train={args.train} val={args.val} classes={len(CLASSES)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())