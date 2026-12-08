//! A plain Direct3D 11 program: a window, a swap chain, a vertex buffer, a constant buffer and
//! HLSL shaders drawing one triangle. It knows nothing about phones. Run through
//! "Run on Phone.bat" (which puts DXVK next to it), it renders on the PhoneGPU Vulkan driver.
//!
//! After D3D_FRAMES frames (default 120) it reads the window's pixels and reports PASS/FAIL.

use windows::core::{s, w, Interface, PCSTR};
use windows::Win32::Foundation::*;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::Graphics::Gdi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::*;

const HLSL: &str = r#"
cbuffer Params : register(b0) { float4 tint; };
struct VIn  { float2 pos : POSITION; float3 col : COLOR; };
struct VOut { float4 pos : SV_Position; float3 col : COLOR; };
VOut vs_main(VIn v) { VOut o; o.pos = float4(v.pos, 0.0, 1.0); o.col = v.col; return o; }
float4 ps_main(VOut p) : SV_Target { return float4(p.col * tint.rgb, 1.0); }
"#;

const CLEAR: [f32; 4] = [0.05, 0.05, 0.15, 1.0];

extern "system" fn wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    unsafe {
        if msg == WM_DESTROY {
            PostQuitMessage(0);
            return LRESULT(0);
        }
        DefWindowProcW(hwnd, msg, wp, lp)
    }
}

fn compile(entry: PCSTR, target: PCSTR) -> Vec<u8> {
    unsafe {
        let mut blob = None;
        let mut err = None;
        let r = D3DCompile(HLSL.as_ptr() as _, HLSL.len(), None, None, None, entry, target, 0, 0, &mut blob, Some(&mut err));
        if let Err(e) = r {
            let msg = err.map(|b: ID3DBlob| String::from_utf8_lossy(std::slice::from_raw_parts(b.GetBufferPointer() as *const u8, b.GetBufferSize())).into_owned());
            panic!("HLSL compile failed: {e} {msg:?}");
        }
        let b = blob.unwrap();
        std::slice::from_raw_parts(b.GetBufferPointer() as *const u8, b.GetBufferSize()).to_vec()
    }
}

fn main() -> windows::core::Result<()> {
    let frames: u32 = std::env::var("D3D_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(120);
    unsafe {
        let hinst = GetModuleHandleW(None)?;
        RegisterClassW(&WNDCLASSW {
            lpfnWndProc: Some(wndproc),
            hInstance: hinst.into(),
            lpszClassName: w!("phonegpu_d3d11"),
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        });
        let mut rect = RECT { left: 0, top: 0, right: 640, bottom: 480 };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        let hwnd = CreateWindowExW(
            WINDOW_EX_STYLE(0), w!("phonegpu_d3d11"), w!("Direct3D 11 test"), WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT, CW_USEDEFAULT, rect.right - rect.left, rect.bottom - rect.top, None, None, hinst, None,
        )?;
        let (w, h) = (640u32, 480u32);

        let sc_desc = DXGI_SWAP_CHAIN_DESC {
            BufferDesc: DXGI_MODE_DESC { Width: w, Height: h, Format: DXGI_FORMAT_R8G8B8A8_UNORM, ..Default::default() },
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: 2,
            OutputWindow: hwnd,
            Windowed: TRUE,
            SwapEffect: DXGI_SWAP_EFFECT_DISCARD,
            ..Default::default()
        };
        let (mut sc, mut dev, mut ctx) = (None, None, None);
        let mut level = D3D_FEATURE_LEVEL::default();
        D3D11CreateDeviceAndSwapChain(
            None, D3D_DRIVER_TYPE_HARDWARE, HMODULE::default(), D3D11_CREATE_DEVICE_FLAG(0),
            Some(&[D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_0]), D3D11_SDK_VERSION,
            Some(&sc_desc), Some(&mut sc), Some(&mut dev), Some(&mut level), Some(&mut ctx),
        )?;
        let (sc, dev, ctx): (IDXGISwapChain, ID3D11Device, ID3D11DeviceContext) = (sc.unwrap(), dev.unwrap(), ctx.unwrap());

        let adapter = dev.cast::<IDXGIDevice>()?.GetAdapter()?.GetDesc()?;
        let name = String::from_utf16_lossy(&adapter.Description);
        println!("Direct3D 11 device on: {} (feature level {:#x})", name.trim_end_matches('\0'), level.0);

        let vs_code = compile(s!("vs_main"), s!("vs_5_0"));
        let ps_code = compile(s!("ps_main"), s!("ps_5_0"));
        let mut vs = None;
        dev.CreateVertexShader(&vs_code, None, Some(&mut vs))?;
        let mut ps = None;
        dev.CreatePixelShader(&ps_code, None, Some(&mut ps))?;
        let layout_desc = [
            D3D11_INPUT_ELEMENT_DESC { SemanticName: s!("POSITION"), Format: DXGI_FORMAT_R32G32_FLOAT, AlignedByteOffset: 0, InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA, ..Default::default() },
            D3D11_INPUT_ELEMENT_DESC { SemanticName: s!("COLOR"), Format: DXGI_FORMAT_R32G32B32_FLOAT, AlignedByteOffset: 8, InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA, ..Default::default() },
        ];
        let mut layout = None;
        dev.CreateInputLayout(&layout_desc, &vs_code, Some(&mut layout))?;

        // Clockwise in D3D = front-facing, so the default rasterizer (cull back) keeps it.
        #[rustfmt::skip]
        let verts: [f32; 15] = [
            -0.8, -0.8,   1.0, 0.2, 0.2,
             0.0,  0.8,   1.0, 0.2, 0.2,
             0.8, -0.8,   1.0, 0.2, 0.2,
        ];
        let buf = |bytes: &[u8], bind: D3D11_BIND_FLAG| -> windows::core::Result<ID3D11Buffer> {
            let desc = D3D11_BUFFER_DESC { ByteWidth: bytes.len() as u32, Usage: D3D11_USAGE_DEFAULT, BindFlags: bind.0 as u32, ..Default::default() };
            let init = D3D11_SUBRESOURCE_DATA { pSysMem: bytes.as_ptr() as _, ..Default::default() };
            let mut b = None;
            dev.CreateBuffer(&desc, Some(&init), Some(&mut b))?;
            Ok(b.unwrap())
        };
        let as_bytes = |f: &[f32]| std::slice::from_raw_parts(f.as_ptr() as *const u8, f.len() * 4).to_vec();
        let vb = buf(&as_bytes(&verts), D3D11_BIND_VERTEX_BUFFER)?;
        // tint: keep red, halve green, zero blue -> the triangle should read about (255, 25, 0)
        let cb = buf(&as_bytes(&[1.0, 0.5, 0.0, 1.0]), D3D11_BIND_CONSTANT_BUFFER)?;

        let back: ID3D11Texture2D = sc.GetBuffer(0)?;
        let mut rtv = None;
        dev.CreateRenderTargetView(&back, None, Some(&mut rtv))?;
        let rtv = rtv.unwrap();

        let start = std::time::Instant::now();
        let mut msg = MSG::default();
        for _ in 0..frames {
            while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                if msg.message == WM_QUIT {
                    return Ok(());
                }
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            ctx.ClearRenderTargetView(&rtv, &CLEAR);
            ctx.OMSetRenderTargets(Some(&[Some(rtv.clone())]), None);
            ctx.RSSetViewports(Some(&[D3D11_VIEWPORT { Width: w as f32, Height: h as f32, MaxDepth: 1.0, ..Default::default() }]));
            ctx.IASetInputLayout(layout.as_ref());
            ctx.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            let (stride, offset) = (20u32, 0u32);
            ctx.IASetVertexBuffers(0, 1, Some(&Some(vb.clone())), Some(&stride), Some(&offset));
            ctx.VSSetShader(vs.as_ref(), None);
            ctx.PSSetShader(ps.as_ref(), None);
            ctx.PSSetConstantBuffers(0, Some(&[Some(cb.clone())]));
            ctx.Draw(3, 0);
            sc.Present(1, DXGI_PRESENT(0)).ok()?;
        }
        let secs = start.elapsed().as_secs_f64();
        println!("{frames} frames in {secs:.1} s = {:.1} FPS", frames as f64 / secs);

        // Read back what is actually in the window.
        std::thread::sleep(std::time::Duration::from_millis(200));
        let dc = GetDC(hwnd);
        let px = |x: i32, y: i32| {
            let c = GetPixel(dc, x, y).0;
            [(c & 0xFF) as u8, ((c >> 8) & 0xFF) as u8, ((c >> 16) & 0xFF) as u8]
        };
        let inside_top = px(320, 80); // just under the apex: inside only if the image is right way up
        let centre = px(320, 260);
        let below = px(320, 460); // under the base: background
        let corner = px(10, 10);
        ReleaseDC(hwnd, dc);
        let _ = DestroyWindow(hwnd);
        println!("centre {centre:?}, near apex {inside_top:?}, below base {below:?}, corner {corner:?}");

        let is_tri = |p: [u8; 3]| p[0] > 200 && p[1] > 10 && p[1] < 60 && p[2] < 30;
        let is_bg = |p: [u8; 3]| p[0] < 30 && p[2] > 25 && p[2] < 55;
        if is_tri(centre) && is_tri(inside_top) && is_bg(below) && is_bg(corner) {
            println!("PASS: Direct3D 11 triangle rendered on {}, right way up, constant buffer applied", name.trim_end_matches('\0'));
            Ok(())
        } else {
            println!("FAIL: the window does not show the expected triangle");
            std::process::exit(1);
        }
    }
}
