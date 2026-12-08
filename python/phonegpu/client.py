"""Python client for the PhoneGPU daemon (phonegpud).

    from phonegpu import PhoneGPU
    gpu = PhoneGPU()
    c = gpu.matmul(a, b)            # runs on the iPhone's GPU
"""

from __future__ import annotations

import json
import math
import struct
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

import numpy as np

from . import kernels
from .protocol import decode_message, encode_message


class PhoneGPUError(RuntimeError):
    pass


@dataclass
class Out:
    """An output buffer the phone fills in. `shape` and `dtype` describe the result array."""
    shape: tuple | int
    dtype: object = np.float32


@dataclass
class InOut:
    """A buffer sent to the phone, modified by the shader, and sent back."""
    array: np.ndarray


@dataclass
class Uniform:
    """Small constant data (a WGSL `var<uniform>`). Pass bytes or a numpy array."""
    data: bytes | np.ndarray


@dataclass
class Result:
    outputs: list
    header: dict = field(default_factory=dict)

    @property
    def gpu_ms(self) -> float | None:
        return self.header.get("gpuMs")

    @property
    def phone_ms(self) -> float | None:
        return self.header.get("phoneMs")

    @property
    def round_trip_ms(self) -> float | None:
        return self.header.get("timing", {}).get("phoneRoundTripMs")


class PhoneGPU:
    def __init__(self, url: str = "http://127.0.0.1:8765", timeout: float = 180.0, worker: int | None = None):
        """`worker` pins every job to one phone (see `status()`); None uses whichever is free."""
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.worker = worker

    # ------------------------------------------------------------ transport

    def status(self) -> dict:
        try:
            with urllib.request.urlopen(self.url + "/api/status", timeout=5) as r:
                return json.load(r)
        except urllib.error.URLError as e:
            raise PhoneGPUError(
                f"Can't reach the PhoneGPU daemon at {self.url}. Start it with: npm start") from e

    def job(self, header: dict, buffers: dict | None = None, wait: float = 30) -> tuple[dict, dict]:
        if self.worker is not None and "worker" not in header:
            header = {**header, "worker": self.worker}
        body = encode_message(header, buffers)
        req = urllib.request.Request(
            f"{self.url}/api/job?wait={wait}", data=body, method="POST",
            headers={"Content-Type": "application/octet-stream"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = r.read()
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read()).get("error", str(e))
            except Exception:
                msg = str(e)
            raise PhoneGPUError(msg) from None
        except urllib.error.URLError as e:
            raise PhoneGPUError(
                f"Can't reach the PhoneGPU daemon at {self.url}. Start it with: npm start") from e
        h, bufs = decode_message(data)
        if not h.get("ok"):
            raise PhoneGPUError(h.get("error", "job failed"))
        return h, bufs

    # ------------------------------------------------------------ basics

    def info(self) -> dict:
        h, _ = self.job({"type": "info"})
        return h

    def ping(self) -> float:
        """Milliseconds for an empty job: daemon -> phone -> daemon."""
        h, _ = self.job({"type": "ping"})
        return h["timing"]["phoneRoundTripMs"]

    def echo(self, upload_bytes: int, return_bytes: int) -> dict:
        h, _ = self.job({"type": "echo", "returnBytes": int(return_bytes)},
                        {"data": np.zeros(int(upload_bytes), np.uint8)} if upload_bytes else None)
        return h

    # ------------------------------------------------------------ compute

    def run(self, wgsl: str, bindings: list, workgroups, entry: str = "main", repeat: int = 1) -> Result:
        """Run a WGSL compute shader on the phone.

        bindings[i] is @binding(i) in group 0 and may be:
          numpy array  -> read-only storage buffer
          Out(...)     -> write-only storage buffer, returned
          InOut(arr)   -> read/write storage buffer, returned
          Uniform(...) -> uniform buffer
        Returns a Result whose .outputs lists the returned arrays in binding order.
        """
        spec, bufs, outs = [], {}, []
        for i, b in enumerate(bindings):
            name = f"b{i}"
            if isinstance(b, Out):
                dtype = np.dtype(b.dtype)
                shape = (b.shape,) if isinstance(b.shape, int) else tuple(b.shape)
                spec.append({"binding": i, "name": name, "kind": "write", "size": int(np.prod(shape)) * dtype.itemsize})
                outs.append((name, shape, dtype))
            elif isinstance(b, InOut):
                arr = np.ascontiguousarray(b.array)
                spec.append({"binding": i, "name": name, "kind": "readwrite"})
                bufs[name] = arr
                outs.append((name, arr.shape, arr.dtype))
            elif isinstance(b, Uniform):
                data = b.data if isinstance(b.data, (bytes, bytearray)) else np.ascontiguousarray(b.data).tobytes()
                spec.append({"binding": i, "name": name, "kind": "uniform"})
                bufs[name] = data
            else:
                arr = np.ascontiguousarray(b)
                spec.append({"binding": i, "name": name, "kind": "read"})
                bufs[name] = arr
        wg = [int(workgroups)] if np.isscalar(workgroups) else [int(x) for x in workgroups]
        h, rb = self.job({"type": "compute", "wgsl": wgsl, "entry": entry, "workgroups": wg,
                          "repeat": int(repeat), "bindings": spec}, bufs)
        results = [np.frombuffer(rb[name], dtype=dt).reshape(shape).copy() for name, shape, dt in outs]
        return Result(results, h)

    def matmul(self, a: np.ndarray, b: np.ndarray, *, return_result: bool = False):
        a = np.ascontiguousarray(a, np.float32)
        b = np.ascontiguousarray(b, np.float32)
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
            raise ValueError(f"can't multiply shapes {a.shape} and {b.shape}")
        m, k = a.shape
        n = b.shape[1]
        params = struct.pack("<4I", m, n, k, 0)
        res = self.run(kernels.MATMUL, [a, b, Out((m, n)), Uniform(params)],
                       [math.ceil(n / 64), math.ceil(m / 64), 1])
        return res if return_result else res.outputs[0]

    def map(self, expr: str, x: np.ndarray) -> np.ndarray:
        """Apply a WGSL expression in `x` to every element, e.g. gpu.map("sin(x) * 2.0", arr)."""
        x = np.ascontiguousarray(x, np.float32)
        groups = math.ceil(x.size / 256)
        gx = min(groups, 65535)
        gy = math.ceil(groups / gx)
        wgsl = kernels.MAP_TEMPLATE.replace("EXPR", expr)
        return self.run(wgsl, [x.ravel(), Out(x.size)], [gx, gy, 1]).outputs[0].reshape(x.shape)

    def blur(self, rgba: np.ndarray, radius: int = 4, sigma: float | None = None) -> np.ndarray:
        """Gaussian blur of an HxWx4 uint8 image."""
        img = np.ascontiguousarray(rgba, np.uint8)
        if img.ndim != 3 or img.shape[2] != 4:
            raise ValueError("expected an HxWx4 RGBA uint8 image")
        h, w = img.shape[:2]
        sigma = sigma or max(radius / 2.0, 0.5)
        params = struct.pack("<IIif", w, h, int(radius), float(sigma))
        packed = img.view(np.uint32).reshape(h * w)
        res = self.run(kernels.BLUR, [packed, Out(h * w, np.uint32), Uniform(params)],
                       [math.ceil(w / 16), math.ceil(h / 16), 1])
        return res.outputs[0].view(np.uint8).reshape(h, w, 4)

    # ------------------------------------------------------------ video

    def encode(self, frames, width: int, height: int, fps: int = 30, codec: str = "avc",
               bitrate: int | None = None, batch: int = 30, on_progress=None) -> tuple[bytes, dict]:
        """Encode RGB/RGBA frames with the phone's hardware video encoder.

        `frames` is an iterable of HxWx3 or HxWx4 uint8 arrays. Returns (annex-B bitstream, stats).
        The stream plays in VLC/ffplay, or wrap it in MP4 with:  ffmpeg -i out.h264 -c copy out.mp4
        """
        if width % 2 or height % 2:
            raise ValueError("width and height must be even")
        stream = bytearray()
        stats = {"frames": 0, "phone_ms": 0.0, "round_trip_ms": 0.0, "codec": None}
        pending: list[np.ndarray] = []

        def flush():
            if not pending:
                return
            data = np.concatenate([rgb_to_i420(f) for f in pending])
            h, rb = self.job({"type": "encode", "codec": codec, "format": "I420", "width": width,
                              "height": height, "fps": fps, "bitrate": bitrate,
                              "startFrame": stats["frames"]}, {"frames": data}, wait=30)
            stream.extend(rb["stream"])
            stats["frames"] += h["frames"]
            stats["phone_ms"] += h["phoneMs"]
            stats["round_trip_ms"] += h["timing"]["phoneRoundTripMs"]
            stats["codec"] = h["codec"]
            pending.clear()
            if on_progress:
                on_progress(stats)

        for f in frames:
            if f.shape[0] != height or f.shape[1] != width:
                raise ValueError(f"frame is {f.shape[1]}x{f.shape[0]}, expected {width}x{height}")
            pending.append(f)
            if len(pending) >= batch:
                flush()
        flush()
        return bytes(stream), stats


def rgb_to_i420(img: np.ndarray) -> np.ndarray:
    """HxWx3/4 uint8 RGB(A) -> flat I420 (BT.601 limited range), done on the laptop to cut USB traffic."""
    rgb = img[..., :3].astype(np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 16 + 0.257 * r + 0.504 * g + 0.098 * b
    u = 128 - 0.148 * r - 0.291 * g + 0.439 * b
    v = 128 + 0.439 * r - 0.368 * g - 0.071 * b
    h, w = y.shape
    u = u.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    v = v.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    return np.concatenate([
        np.clip(y, 0, 255).astype(np.uint8).ravel(),
        np.clip(u, 0, 255).astype(np.uint8).ravel(),
        np.clip(v, 0, 255).astype(np.uint8).ravel(),
    ])
