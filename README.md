# PhoneGPU

Use an iPhone's GPU from a Windows laptop. Plug the phone in, open a page in Safari, and the
laptop can send it GPU work. No iPhone app is needed.

```
Python / CLI ──> phonegpud (Node, on the laptop) ══ USB cable (Personal Hotspot) ══> Safari page on the iPhone
                                                                                     ├─ WebGPU compute
                                                                                     └─ WebCodecs hardware video encoder
```

## Desktop app

```powershell
npm run app
```

1. Flip the switch on.
2. Scan the QR code with the iPhone camera. The first time, the page walks you through trusting
   the laptop's certificate; after that it goes straight to **Become a GPU**.
3. Tap **Start** on the phone and keep Safari open with the screen on.

The phone then appears in the app with live **GPU busy** and **data link** graphs. For speed, plug
the iPhone in and turn on **Personal Hotspot**: the QR code switches to the cable automatically.

PhoneGPU doesn't appear in Windows Task Manager. Task Manager only lists GPUs with a signed
Windows kernel driver, so the app shows its own GPU panel instead.

The app has five tabs:

| Tab | What it does |
|---|---|
| **Phone** | Live GPU and link graphs for each connected phone, plus the activity log. |
| **Games** | Pick a game's `.exe` and launch it with its drawing sent to the phone (experimental, needs the USB cable). |
| **AI chat** | Chat with a model that runs on the iPhone's GPU in Safari (WebLLM). The first load downloads the engine from jsDelivr and the model (about 0.9–2.3 GB) from Hugging Face onto the phone; Safari keeps them after that. Other programs can use it through the OpenAI-compatible API at `http://127.0.0.1:8765/v1` (`/v1/chat/completions`, `/v1/models`). |
| **Video** | Re-encode an MP4/MOV (H.264 or HEVC) with the phone's hardware decoder and encoder, optionally resized, to H.264 or HEVC. Only compressed video crosses the link, so it works over Wi-Fi. Sound is copied unchanged. |
| **Speed test** | Measures ping, laptop → phone and phone → laptop speed, and compares the iPhone GPU with this laptop's GPU. |

## What works today (stages 1–2)

| Feature | Command |
|---|---|
| Link and GPU benchmark | `python -m phonegpu bench` |
| Matrix multiply | `gpu.matmul(a, b)` |
| Any WGSL compute shader | `gpu.run(wgsl, bindings, workgroups)` |
| Element-wise math | `gpu.map("sin(x) * 2.0", arr)` |
| Image blur | `python -m phonegpu blur in.png out.png` |
| Hardware video encode (H.264/HEVC) | `python -m phonegpu encode out.h264` |
| Several phones at once | jobs go to whichever phone is free |

## Games and 3D apps (stages 3–5)

The `icd/` folder is a Vulkan driver (`phonegpu_icd.dll`). It turns a program's Vulkan calls into
WebGPU work for the phone, and shows the finished frames in the program's own window. DirectX 9/10/11
games reach it through DXVK, which translates DirectX to Vulkan.

**To run something:** drag its `.exe` onto **`Run on Phone.bat`**, or double-click the bat and pick
the `.exe`. The launcher:

1. Works out whether the program uses Vulkan or DirectX.
2. Starts PhoneGPU and waits for the phone if it isn't connected yet.
3. For DirectX, downloads DXVK 1.10.3 the first time (it asks first; about 9 MB from GitHub) and puts
   its DLLs next to the game. The game's own files are backed up.
4. Starts the program with only the phone driver visible to it.

To undo the DXVK change in a game folder, drag the game's `.exe` onto **`Restore Game Files.bat`**.

For Steam games, set the game's **Launch Options** to
`"C:\path\to\Run on Phone.bat" %command%`. Otherwise the game may restart through Steam and lose
the phone settings.

Logs go to `logs\`: `<game>-driver.log` from the phone driver, and `<game>_d3d11.log` and similar
from DXVK.

### What the driver does today

| Works (tested) | Notes |
|---|---|
| Triangles, vertex and index buffers, instancing | `icd/examples/triangle.rs`, `quad.rs` |
| Uniform buffers, push constants, textures and samplers | `textured.rs`, `cube.rs` |
| Depth testing and alpha blending | `depth_blend.rs` |
| Live window output (swapchain), resizing | `cube.rs`: a spinning cube at about 20–27 FPS |
| BC1/BC2/BC3 (DXT) compressed textures | Unpacked on the laptop |
| **Direct3D 11 through DXVK 1.10.3** | `d3d11_triangle.rs`: a plain D3D11 program (swap chain, vertex buffer, constant buffer, HLSL shaders) run via `Run on Phone.bat`; correct colours, orientation and culling, about 14 FPS |
| Shader features DXVK relies on | Specialization constants, combined image samplers, 1D textures, flipped (negative-height) viewports, unwritten descriptors, render targets in any slot |
| Compute shaders and storage buffers | `features.rs`: 256 values written by a compute shader came back correct. Storage writes are copied back into the laptop's memory after each job |
| Depth-only passes (shadow maps) | `features.rs`: a depth-only pass, then a comparison-sampler lookup, lit and shadowed results correct |
| Multiple render targets | `features.rs`: five targets written by one fragment shader |
| Cube maps, texture arrays, mip levels above 0 | `features.rs`: sampled correctly, including a mip made with `vkCmdBlitImage` |
| 32-bit programs | A 32-bit driver (`icd\bin\phonegpu_icd32.dll`, `phonegpu_icd32.json`) is built and used by the launcher for 32-bit exes. `features.rs` and `triangle.rs` pass as 32-bit. The 32-bit Direct3D 11 test (`d3d11_triangle`, via DXVK x32) passes and exits cleanly |
| Indirect draws and dispatches | `indirect.rs`: arguments read from a buffer, both correct |

These tests ran with a stand-in for the phone: the laptop's own GPU running the same Safari worker
page in a browser. They have **not** been run on a real iPhone. A real DirectX game has not been
tested yet, only the Direct3D 11 test program above.

Also implemented but **not yet exercised by a test**: 3D textures,
multiple subpasses, secondary command buffers, stencil state, blend constants, buffer and image
copies with sub-ranges, scaled blits, and `vkCmdClearDepthStencilImage`.

**Limits.** These are WebGPU limits, not missing work:

- Geometry shaders are emulated (icd/src/gs.rs): before the render pass, the vertex and geometry
  stages run as compute shaders on the phone, and the draw becomes an indirect draw of the
  primitives they emitted. Not covered: adjacency inputs, outputs packed several to a location,
  stream output, and indirect draws (those are skipped). Emitted primitives may be drawn in a
  different order than on a real GPU. `PHONEGPU_GS_PASSTHROUGH=1` instead draws such pipelines
  without the geometry stage.
- Tessellation shaders: WebGPU has no such stage. Pipelines using them are skipped.
- DirectX 12: vkd3d-proton needs Vulkan 1.3 features (descriptor indexing, buffer device
  address, and more) that WebGPU does not offer, so it can't run. Use a game's DX11 mode.
- Multisampling renders at 1 sample; resolves are plain copies.
- Timestamp queries are unsupported. Occlusion queries always answer "visible"; other queries read 0.
- Texel buffers are unsupported, and a depth texture sampled as an ordinary float can't be bound.
- Partial-area `vkCmdClearAttachments` clears the whole attachment.
- BC4-BC7 textures are not unpacked (BC1-BC3 are).
- Anti-cheat games may refuse to load a custom driver.

Expect simple DX9/DX11 and Vulkan games to show up partly drawn or not at all until these are filled
in. Frames come back as JPEG over the link, so expect added latency (about 40–55 ms per frame on
the stand-in).

### Driver settings (environment variables)

| Variable | Effect |
|---|---|
| `PHONEGPU_COMPAT=1` | Accept everything real games ask for and skip what the phone can't draw yet. The launcher sets it. |
| `PHONEGPU_CODEC` | `jpeg` (default) or `raw` frames from the phone |
| `PHONEGPU_JPEG_QUALITY` | 0.1–1.0, default 0.75 |
| `PHONEGPU_DUAL_GPU` | `1` = dual-GPU mode: frames are shared between the phone and a worker page on the laptop's own GPU (the app's "Launch in Dual GPU mode" button sets this and opens that page). Experimental: effects that reuse the previous frame can flicker |
| `PHONEGPU_STREAM_HEIGHT` | caps how many lines tall frames come back, scaled on the phone (default: the game's own resolution; e.g. `720` saves cable bandwidth) |
| `PHONEGPU_GS_PASSTHROUGH=1` | Draw geometry-shader pipelines without the geometry stage |
| `PHONEGPU_LZ4` | the driver packs each whole job (commands and data) with LZ4 before it leaves the game, so the app passes it straight on (default on; `0` = the app compresses them instead) |
| `PHONEGPU_PACING` | frames that come back in a burst are spread out to the recent average pace, holding none back more than 40 ms (default on; `0` = show each frame as soon as it arrives) |
| `PHONEGPU_PIPELINE=<n>` | Frames kept in flight so the game can record the next frame while the phone draws this one (default 8, 0 = wait for every frame; more = smoother but more input lag) |
| `PHONEGPU_ICD_LOG=1` | Per-frame timing in the driver log |
| `PHONEGPU_HUD=1` | DXVK's FPS overlay (DirectX games, launcher only) |
| `PHONEGPU_PORT` | Daemon port, default 8765 |

### Building the driver

You need Rust (stable). Build it with `icd\build.ps1`, or run `cargo build --release` in `icd\` and
copy `phonegpu_icd.dll` into `icd\bin\`.

To run the tests, start the daemon and a worker (the phone, or the laptop test page below). Then:

```powershell
$env:VK_ADD_DRIVER_FILES = "$PWD\icd\phonegpu_icd.json"
cargo run --release --example cube    # in icd\; CUBE_FRAMES=120 makes it a self-checking test
```

To run the Direct3D 11 test, copy `d3d11_triangle.exe` from the build's `examples` folder into a
folder of its own. Drag it onto `Run on Phone.bat`, which installs DXVK next to it. Set
`D3D_FRAMES` to change how many frames it draws before checking the window.

Debugging: `PHONEGPU_DUMP_SPV=<folder>` saves shaders that fail to translate, and
`PHONEGPU_DUMP_JOBS=<folder>` saves the first 40 jobs sent to the phone as JSON. The
`spv2wgsl` example translates a saved shader by hand.

AI chat models are not built yet.

## Requirements

- **Laptop:** Windows, Node.js 20+, Python 3.10+ with numpy (Pillow for image files), and Git for
  Windows (for OpenSSL). Also Apple's iTunes or **Apple Devices** app, which brings the USB driver
  for Personal Hotspot.
- **iPhone:** iOS 26 or newer (Safari has WebGPU from iOS 26).

## Setup

1. Start the daemon on the laptop:
   ```powershell
   npm start
   ```
   If Windows Firewall asks about Node.js, allow it on private networks, or the phone can't connect.
2. Plug the iPhone in with a USB cable and turn on **Settings → Personal Hotspot → Allow Others to
   Join**. Windows gets a new network adapter, and the daemon prints its address (usually
   `172.20.10.x`). The daemon re-issues its certificate automatically when the address appears.
3. **One time only:** on the iPhone, open the **setup** address the daemon prints
   (`http://<laptop-ip>:8080/`) and follow the steps. They download the laptop's certificate,
   install it, and turn it on under Certificate Trust Settings. Safari only allows the GPU on secure
   pages, and this lets the laptop serve one.
4. Open the **worker** address (`https://<laptop-ip>:8443/`) on the iPhone and tap
   **Start worker**. Keep Safari open with the screen on.
5. On the laptop:
   ```powershell
   cd python
   python -m phonegpu bench
   ```

The dashboard at http://127.0.0.1:8765/ shows connected phones, ping, GPU time and traffic.

**Testing without a phone:** open http://127.0.0.1:8765/worker?autostart in Chrome or Edge on the
laptop. It joins as a worker using the laptop's own GPU.

## Python API

```python
import numpy as np
from phonegpu import PhoneGPU, Out, Uniform

gpu = PhoneGPU()
c = gpu.matmul(np.random.rand(2048, 2048).astype(np.float32),
               np.random.rand(2048, 2048).astype(np.float32))

# Your own shader: binding 0 is read, binding 1 is written and returned
wgsl = """
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x < arrayLength(&y)) { y[g.x] = x[g.x] * x[g.x]; }
}"""
res = gpu.run(wgsl, [np.arange(1000, dtype=np.float32), Out(1000)], workgroups=16)
print(res.outputs[0][:5], res.gpu_ms, "ms on the phone")
```

## Things to know

- **Transfer is usually the bottleneck.** Jobs with lots of math per byte (big matrix multiplies,
  iterative simulations, heavy filters) gain the most. Run `bench` to see your actual link speed.
- **Safari must stay in front.** iOS pauses background pages, and the job resumes when you come back.
- **GPU math is a little less exact** than the CPU for functions like `sin` and `exp` (around 1e-4).
  Basic arithmetic is exact to float32.
- The certificate only vouches for your laptop's own addresses. You can remove it anytime in
  Settings → General → VPN & Device Management.

## Layout

```
phonegpud/   laptop daemon: HTTPS + WebSocket server, job queue, local certificates (no npm packages)
web/         phone page (worker.js), setup page, dashboard, shared protocol.js
python/      phonegpu client library, CLI, built-in WGSL kernels, tests
app/         desktop app (Electron): on/off switch, QR code, GPU graphs, gaming overlay
icd/         Vulkan driver (Rust): Vulkan -> WebGPU translation, swapchain, examples/tests
launcher/    run-on-phone.ps1, behind "Run on Phone.bat" and "Restore Game Files.bat"
```

Tests: `cd python` then `python -m unittest discover tests`.

## The PhoneGPU AI iPhone app

Safari closes a page that uses too much memory, which limits AI models in the browser. The
`ios/` folder is a real iPhone app (Swift + llama.cpp, GGUF models) that may use far more memory.

- **Build:** GitHub's Macs build it on every push that touches `ios/`
  (`.github/workflows/ios-app.yml`) and publish the unsigned `PhoneGPUAI.ipa` on the
  `ios-build` branch. No Mac needed here.
- **Install:** plug the iPhone in and press *Install the iPhone app* in the AI chat tab. It fetches
  the build and opens a window where Impactor's `plumesign` (tools\impactor, MIT,
  github.com/claration/impactor) signs it with your Apple ID and installs it over USB. With a free
  Apple ID the app works for 7 days; press the button again to renew.
- **First run on the iPhone:** turn on Developer Mode (Settings > Privacy & Security), trust your
  Apple ID under Settings > General > VPN & Device Management, open *PhoneGPU AI* and allow local
  network access. It finds the laptop by itself; AI requests then go to the app instead of Safari.
