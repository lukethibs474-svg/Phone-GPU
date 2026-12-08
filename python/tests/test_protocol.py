"""Checks that Python and JavaScript encode/decode the same wire format.

Run from the python/ folder:  python -m unittest discover tests
"""

import json
import pathlib
import subprocess
import unittest

import numpy as np

from phonegpu.client import rgb_to_i420
from phonegpu.protocol import decode_message, encode_message

ROOT = pathlib.Path(__file__).resolve().parents[2]


class ProtocolTest(unittest.TestCase):
    def test_round_trip(self):
        a = np.arange(10, dtype=np.float32)
        msg = encode_message({"type": "compute", "x": [1, 2]}, {"a": a, "b": b"\x01\x02\x03"})
        h, bufs = decode_message(msg)
        self.assertEqual(h["type"], "compute")
        self.assertEqual(h["x"], [1, 2])
        np.testing.assert_array_equal(np.frombuffer(bufs["a"], np.float32), a)
        self.assertEqual(bytes(bufs["b"]), b"\x01\x02\x03")

    def test_truncated_message_rejected(self):
        msg = encode_message({}, {"a": b"12345678"})
        with self.assertRaises(ValueError):
            decode_message(msg[:-3])

    def test_python_and_javascript_agree(self):
        msg = encode_message({"hello": "phone"}, {"data": np.array([7, 8, 9], np.uint8)})
        script = (
            "import { decodeMessage, encodeMessage } from './web/protocol.js';"
            "const chunks = []; process.stdin.on('data', d => chunks.push(d));"
            "process.stdin.on('end', () => {"
            "  const { header, buffers } = decodeMessage(new Uint8Array(Buffer.concat(chunks)));"
            "  const back = encodeMessage({ ...header, seen: [...buffers.data] }, { data: buffers.data });"
            "  process.stdout.write(Buffer.from(back));"
            "});"
        )
        out = subprocess.run(["node", "--input-type=module", "-e", script], input=msg,
                             capture_output=True, cwd=ROOT, check=True).stdout
        h, bufs = decode_message(out)
        self.assertEqual(h["hello"], "phone")
        self.assertEqual(h["seen"], [7, 8, 9])
        self.assertEqual(bytes(bufs["data"]), bytes([7, 8, 9]))


class ChunkingTest(unittest.TestCase):
    def test_large_message_split_and_rebuilt_in_javascript(self):
        script = (
            "import { encodeMessage, decodeMessage, chunkMessage, Reassembler, CHUNK_SIZE } from './web/protocol.js';"
            "const data = new Uint8Array(3 * CHUNK_SIZE + 123).map((_, i) => i * 7);"
            "const msg = encodeMessage({ big: true }, { data });"
            "const parts = chunkMessage(msg);"
            "const r = new Reassembler(); let whole = null;"
            "for (const p of parts.reverse()) { const w = r.push(p); if (w) whole = w; }"  # out of order on purpose
            "const back = decodeMessage(whole);"
            "const same = back.buffers.data.every((v, i) => v === data[i]) && back.buffers.data.length === data.length;"
            "const small = chunkMessage(encodeMessage({}, {}));"
            "console.log(JSON.stringify({ parts: parts.length, same, smallParts: small.length, passthrough: r.push(small[0]) === small[0] }));"
        )
        out = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True,
                             cwd=ROOT, check=True, text=True).stdout
        res = json.loads(out)
        self.assertEqual(res["parts"], 4)
        self.assertTrue(res["same"])
        self.assertEqual(res["smallParts"], 1)
        self.assertTrue(res["passthrough"])


class ColorTest(unittest.TestCase):
    def test_i420_size_and_white(self):
        white = np.full((4, 6, 3), 255, np.uint8)
        yuv = rgb_to_i420(white)
        self.assertEqual(yuv.size, 4 * 6 * 3 // 2)
        self.assertTrue(np.all(yuv[:24] == 235))     # limited-range white
        self.assertTrue(np.all(np.abs(yuv[24:].astype(int) - 128) <= 1))  # no color


if __name__ == "__main__":
    unittest.main()
