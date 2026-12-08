"""Wire format, identical to web/protocol.js.

[u32 little-endian header length][header JSON, UTF-8][buffer bytes, back to back]
header["buffers"] lists {"name", "size"} in the order the bytes follow.
"""

import json
import struct


def encode_message(header: dict, buffers: dict | None = None) -> bytes:
    buffers = buffers or {}
    parts = []
    listing = []
    for name, data in buffers.items():
        mv = memoryview(data).cast("B")
        parts.append(mv)
        listing.append({"name": name, "size": mv.nbytes})
    head = json.dumps({**header, "buffers": listing}).encode("utf-8")
    return b"".join([struct.pack("<I", len(head)), head, *parts])


def decode_message(data: bytes) -> tuple[dict, dict[str, memoryview]]:
    mv = memoryview(data)
    if len(mv) < 4:
        raise ValueError("message too short")
    (head_len,) = struct.unpack_from("<I", mv, 0)
    header = json.loads(bytes(mv[4 : 4 + head_len]).decode("utf-8"))
    out = {}
    off = 4 + head_len
    for b in header.get("buffers", []):
        size = b["size"]
        if off + size > len(mv):
            raise ValueError(f"buffer {b['name']} runs past end of message")
        out[b["name"]] = mv[off : off + size]
        off += size
    return header, out
