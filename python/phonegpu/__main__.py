"""Command line: python -m phonegpu <command>"""

from __future__ import annotations

import argparse
import statistics
import sys
import time

import numpy as np

from .client import PhoneGPU, PhoneGPUError


def cmd_status(gpu: PhoneGPU, args) -> None:
    s = gpu.status()
    if not s["workers"]:
        print("No phone connected.")
    for w in s["workers"]:
        a = (w.get("info") or {}).get("adapter") or {}
        name = " · ".join(x for x in [a.get("vendor"), a.get("architecture"), a.get("description")] if x) or "WebGPU device"
        st = w["stats"]
        print(f"worker {w['id']}  {w['remote']}  {name}")
        print(f"  jobs {st['jobs']}  errors {st['errors']}  ping {st['rttMs']} ms  "
              f"sent {st['bytesToPhone'] / 1e6:.1f} MB  received {st['bytesFromPhone'] / 1e6:.1f} MB")
    print("\nPhone addresses:")
    for u in s["urls"]:
        tag = "  [USB hotspot]" if u["usbHotspot"] else ""
        print(f"  {u['interface']}{tag}\n    setup  {u['setup']}\n    worker {u['worker']}")


def bench_link(gpu: PhoneGPU) -> None:
    print("Link")
    rtts = [gpu.ping() for _ in range(20)]
    print(f"  round trip to phone   median {statistics.median(rtts):6.1f} ms   best {min(rtts):5.1f} ms")
    for label, up, down in [("laptop -> phone", 32 << 20, 0), ("phone -> laptop", 0, 32 << 20)]:
        h = gpu.echo(up, down)
        ms = h["timing"]["phoneRoundTripMs"]
        mbps = (up + down) / 1e6 / (ms / 1000)
        print(f"  {label}       {mbps:7.1f} MB/s  ({(up + down) >> 20} MB in {ms:.0f} ms)")


def bench_compute(gpu: PhoneGPU, sizes) -> None:
    print("Matrix multiply (float32), phone GPU vs this laptop's CPU (numpy)")
    print(f"  {'size':>6}  {'phone GPU':>10}  {'GFLOPS':>7}  {'with transfer':>13}  {'laptop CPU':>10}  {'max error':>9}")
    rng = np.random.default_rng(0)
    for n in sizes:
        a = rng.standard_normal((n, n), dtype=np.float32)
        b = rng.standard_normal((n, n), dtype=np.float32)
        gpu.matmul(a[:64, :64], b[:64, :64])  # warm up / compile shader
        t0 = time.perf_counter()
        res = gpu.matmul(a, b, return_result=True)
        wall = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        ref = a @ b
        cpu = (time.perf_counter() - t0) * 1000
        err = float(np.max(np.abs(res.outputs[0] - ref)) / (np.max(np.abs(ref)) + 1e-9))
        gflops = 2 * n ** 3 / (res.gpu_ms / 1000) / 1e9
        ok = "" if err < 1e-3 else "  WRONG"
        print(f"  {n:>6}  {res.gpu_ms:8.1f}ms  {gflops:7.1f}  {wall:11.1f}ms  {cpu:8.1f}ms  {err:9.1e}{ok}")


def cmd_probe(gpu: PhoneGPU, args) -> None:
    """Find the largest transfer the phone's connection survives, doubling until it fails."""
    print("Probing transfer sizes (stops at the first failure)…")
    size = 64 << 10
    best_up = best_down = 0
    while size <= args.max_mb << 20:
        for label, up, down in [("to phone  ", size, 0), ("from phone", 0, size)]:
            try:
                h = gpu.echo(up, down)
            except PhoneGPUError as e:
                print(f"  {label} {size >> 10:>7} KB  FAILED: {e}")
                print(f"\nLargest that worked: to phone {best_up >> 10} KB, from phone {best_down >> 10} KB.")
                return
            ms = h["timing"]["phoneRoundTripMs"]
            print(f"  {label} {size >> 10:>7} KB  ok  {ms:7.0f} ms  {size / 1e6 / max(ms, 1) * 1000:7.1f} MB/s")
            if up:
                best_up = size
            else:
                best_down = size
        size *= 2
    print(f"\nAll sizes up to {args.max_mb} MB worked.")


def cmd_bench(gpu: PhoneGPU, args) -> None:
    s = gpu.status()
    if not any(w["ready"] for w in s["workers"]):
        sys.exit("No phone connected. Open the worker page on the phone first (python -m phonegpu status shows the address).")
    info = gpu.info()
    a = info.get("adapter") or {}
    print(f"Phone GPU: {' · '.join(x for x in [a.get('vendor'), a.get('architecture'), a.get('description')] if x) or 'unknown'}\n")
    if args.what in ("all", "link"):
        bench_link(gpu)
        print()
    if args.what in ("all", "compute"):
        bench_compute(gpu, args.sizes)


def cmd_blur(gpu: PhoneGPU, args) -> None:
    try:
        from PIL import Image
    except ImportError:
        sys.exit("Image files need Pillow:  pip install pillow")
    img = np.asarray(Image.open(args.input).convert("RGBA"))
    t0 = time.perf_counter()
    out = gpu.blur(img, radius=args.radius)
    ms = (time.perf_counter() - t0) * 1000
    Image.fromarray(out, "RGBA").save(args.output)
    print(f"Blurred {img.shape[1]}x{img.shape[0]} on the phone in {ms:.0f} ms -> {args.output}")


def test_pattern(w: int, h: int, n: int):
    """Moving gradients + a bouncing square, so the encoder has real motion to work on."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for i in range(n):
        t = i / 30
        r = (127 + 127 * np.sin(xx / 60 + t * 2)).astype(np.uint8)
        g = (127 + 127 * np.sin(yy / 45 - t * 3)).astype(np.uint8)
        b = (127 + 127 * np.sin((xx + yy) / 90 + t)).astype(np.uint8)
        frame = np.stack([r, g, b], axis=-1)
        s = h // 5
        x0 = int((w - s) * (0.5 + 0.5 * np.sin(t * 1.7)))
        y0 = int((h - s) * (0.5 + 0.5 * np.cos(t * 1.3)))
        frame[y0:y0 + s, x0:x0 + s] = 255
        yield frame


def cmd_encode(gpu: PhoneGPU, args) -> None:
    w, h = (int(x) for x in args.size.lower().split("x"))
    n = int(args.seconds * args.fps)
    print(f"Encoding {n} frames of {w}x{h} test video with the phone's {args.codec.upper()} encoder…")
    t0 = time.perf_counter()
    data, st = gpu.encode(test_pattern(w, h, n), w, h, fps=args.fps, codec=args.codec,
                          on_progress=lambda s: print(f"  {s['frames']}/{n} frames", end="\r"))
    wall = time.perf_counter() - t0
    with open(args.output, "wb") as f:
        f.write(data)
    print(f"\n  codec {st['codec']}, {len(data) / 1e6:.2f} MB written to {args.output}")
    print(f"  phone encode time {st['phone_ms'] / 1000:.2f}s ({st['frames'] / (st['phone_ms'] / 1000):.0f} fps on the phone), "
          f"{wall:.2f}s total including transfer")
    print("  Play it with VLC, or make an MP4:  ffmpeg -i", args.output, "-c copy out.mp4")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="phonegpu", description="Use your iPhone's GPU from this laptop.")
    p.add_argument("--url", default="http://127.0.0.1:8765", help="daemon address")
    p.add_argument("--worker", type=int, help="send jobs only to this phone (ids from `status`)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="show connected phones and the addresses to open on the phone")

    b = sub.add_parser("bench", help="measure the USB link and the phone's GPU")
    b.add_argument("what", nargs="?", default="all", choices=["all", "link", "compute"])
    b.add_argument("--sizes", type=int, nargs="+", default=[512, 1024, 2048])

    pr = sub.add_parser("probe", help="find the largest transfer the phone connection handles")
    pr.add_argument("--max-mb", type=int, default=32)

    bl = sub.add_parser("blur", help="Gaussian-blur an image on the phone")
    bl.add_argument("input")
    bl.add_argument("output")
    bl.add_argument("--radius", type=int, default=6)

    e = sub.add_parser("encode", help="encode test video with the phone's hardware encoder")
    e.add_argument("output", help="e.g. out.h264 (or out.h265 with --codec hevc)")
    e.add_argument("--codec", choices=["avc", "hevc"], default="avc")
    e.add_argument("--size", default="1280x720")
    e.add_argument("--fps", type=int, default=30)
    e.add_argument("--seconds", type=float, default=5)

    args = p.parse_args(argv)
    gpu = PhoneGPU(args.url, worker=args.worker)
    try:
        {"status": cmd_status, "bench": cmd_bench, "probe": cmd_probe, "blur": cmd_blur,
         "encode": cmd_encode}[args.cmd](gpu, args)
    except PhoneGPUError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
