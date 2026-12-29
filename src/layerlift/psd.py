"""Minimal layered-PSD writer (pure Python, no psd-tools dependency).

Writes the subset Cubism Editor / Photoshop / Krita need to import a
layer stack: RGB, 8-bit, raw (uncompressed) channels, normal blending.
Layer order in the file is bottom-first, matching PSD convention.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def _pascal_name(name: str) -> bytes:
    raw = name.encode("utf-8", "replace")[:255]
    out = bytes([len(raw)]) + raw
    return out + b"\x00" * ((4 - len(out) % 4) % 4)


def write_psd(path, layers: list[tuple[str, np.ndarray]]) -> None:
    """layers: [(name, HxWx4 uint8 RGBA)] bottom layer first."""
    if not layers:
        raise ValueError("no layers")
    h, w = layers[0][1].shape[:2]
    for _, a in layers:
        if a.shape != (h, w, 4):
            raise ValueError("all layers must share the canvas size")

    records, channel_data = [], []
    for name, a in layers:
        chans = [a[..., 3], a[..., 0], a[..., 1], a[..., 2]]  # alpha, R, G, B
        ids = [-1, 0, 1, 2]
        blobs = [struct.pack(">H", 0) + c.tobytes() for c in chans]  # raw
        info = b"".join(struct.pack(">hI", i, len(b)) for i, b in zip(ids, blobs))
        extra = struct.pack(">I", 0) + struct.pack(">I", 0) + _pascal_name(name)
        rec = (struct.pack(">iiiiH", 0, 0, h, w, 4) + info
               + b"8BIMnorm" + bytes([255, 0, 0, 0])
               + struct.pack(">I", len(extra)) + extra)
        records.append(rec)
        channel_data.append(b"".join(blobs))

    layer_info = struct.pack(">h", len(layers)) + b"".join(records) + b"".join(channel_data)
    if len(layer_info) % 2:
        layer_info += b"\x00"
    layer_mask = struct.pack(">I", len(layer_info)) + layer_info + struct.pack(">I", 0)

    merged = np.zeros((h, w, 4), np.uint8)
    for _, a in layers:  # simple alpha-over for the flattened preview
        alpha = a[..., 3:4].astype(np.float64) / 255
        merged[..., :3] = (a[..., :3] * alpha + merged[..., :3] * (1 - alpha)).astype(np.uint8)
        merged[..., 3] = np.maximum(merged[..., 3], a[..., 3])

    out = (b"8BPS" + struct.pack(">H", 1) + b"\x00" * 6
           + struct.pack(">HIIHH", 3, h, w, 8, 3)
           + struct.pack(">I", 0)          # colour mode data
           + struct.pack(">I", 0)          # image resources
           + struct.pack(">I", len(layer_mask)) + layer_mask
           + struct.pack(">H", 0)          # merged data: raw
           + merged[..., 0].tobytes() + merged[..., 1].tobytes() + merged[..., 2].tobytes())
    Path(path).write_bytes(out)


def read_psd_layers(path):
    """Parse back layer names/sizes (for verification, not a full reader)."""
    data = Path(path).read_bytes()
    assert data[:4] == b"8BPS", "not a PSD"
    channels, h, w = struct.unpack(">HII", data[12:22])
    off = 26
    for _ in range(2):  # colour mode + resources
        (n,) = struct.unpack(">I", data[off:off + 4])
        off += 4 + n
    (lm_len,) = struct.unpack(">I", data[off:off + 4]); off += 4
    (li_len,) = struct.unpack(">I", data[off:off + 4]); off += 4
    (count,) = struct.unpack(">h", data[off:off + 2]); off += 2
    names = []
    for _ in range(abs(count)):
        top, left, bottom, right, nch = struct.unpack(">iiiiH", data[off:off + 18])
        off += 18 + nch * 6 + 12
        (extra_len,) = struct.unpack(">I", data[off:off + 4]); off += 4
        extra_end = off + extra_len
        (mask_len,) = struct.unpack(">I", data[off:off + 4]); off += 4 + mask_len
        (blend_len,) = struct.unpack(">I", data[off:off + 4]); off += 4 + blend_len
        name_len = data[off]
        names.append(data[off + 1:off + 1 + name_len].decode())
        off = extra_end
    return {"channels": channels, "height": h, "width": w, "layers": names}
