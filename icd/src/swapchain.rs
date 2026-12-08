//! VK_KHR_swapchain: images live on the phone; presenting asks the phone for the finished
//! frame (JPEG by default, raw pixels optionally), decodes it here and draws it into the
//! window with GDI.

use crate::resources::{boxed, free, get, Image};
use crate::{obj, Queue};
use ash::vk::{self, Handle};
use std::ffi::c_void;

pub struct Swapchain {
    hwnd: isize,
    images: Vec<u64>,
    next: usize,
    size: (u32, u32),
}

fn log(msg: &str) {
    eprintln!("[phonegpu_icd] {msg}");
}

pub unsafe extern "system" fn create_swapchain(
    _d: vk::Device,
    info: *const vk::SwapchainCreateInfoKHR<'_>,
    _a: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::SwapchainKHR,
) -> vk::Result {
    let i = &*info;
    let Some(hwnd) = crate::surface::hwnd_of(i.surface) else {
        let w = i.surface.as_raw() as *const u32;
        if !w.is_null() {
            log(&format!("unrecognised surface object: {:08x} {:08x} {:08x} {:08x} {:08x} {:08x}", *w, *w.add(1), *w.add(2), *w.add(3), *w.add(4), *w.add(5)));
        }
        return vk::Result::ERROR_SURFACE_LOST_KHR;
    };
    let count = i.min_image_count.clamp(2, 3);
    let images = (0..count)
        .map(|_| {
            boxed(Image {
                one_d: false,
                three_d: false,
                cube: false,
                format: i.image_format,
                extent: vk::Extent3D { width: i.image_extent.width, height: i.image_extent.height, depth: 1 },
                mip_levels: 1,
                array_layers: 1,
                usage: i.image_usage | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::SAMPLED,
                memory: 0,
                offset: 0,
            })
        })
        .collect();
    *out = vk::SwapchainKHR::from_raw(boxed(Swapchain { hwnd, images, next: 0, size: (i.image_extent.width, i.image_extent.height) }));
    vk::Result::SUCCESS
}

pub unsafe extern "system" fn destroy_swapchain(_d: vk::Device, sc: vk::SwapchainKHR, _a: *const vk::AllocationCallbacks<'_>) {
    if sc == vk::SwapchainKHR::null() {
        return;
    }
    let _ = crate::render::wait_idle();
    for img in get::<Swapchain>(sc.as_raw()).images.drain(..) {
        crate::render::RELEASED.lock().unwrap().push(img.to_string());
        crate::render::forget_defs(&[format!("i{img}")]);
        free::<Image>(img);
    }
    free::<Swapchain>(sc.as_raw());
}

pub unsafe extern "system" fn get_swapchain_images(
    _d: vk::Device,
    sc: vk::SwapchainKHR,
    count: *mut u32,
    out: *mut vk::Image,
) -> vk::Result {
    let images: Vec<vk::Image> = get::<Swapchain>(sc.as_raw()).images.iter().map(|h| vk::Image::from_raw(*h)).collect();
    crate::fill(&images, count, out)
}

pub unsafe extern "system" fn acquire_next_image(
    _d: vk::Device,
    sc: vk::SwapchainKHR,
    _timeout: u64,
    _semaphore: vk::Semaphore,
    fence: vk::Fence,
    index: *mut u32,
) -> vk::Result {
    let s = get::<Swapchain>(sc.as_raw());
    if let Some(now) = crate::surface::client_size(s.hwnd) {
        if now.0 > 0 && now.1 > 0 && now != s.size {
            return vk::Result::ERROR_OUT_OF_DATE_KHR; // window was resized: app rebuilds the swapchain
        }
    }
    *index = s.next as u32;
    s.next = (s.next + 1) % s.images.len();
    if fence != vk::Fence::null() {
        crate::render::signal_fence(fence);
    }
    vk::Result::SUCCESS
}

pub unsafe extern "system" fn queue_present(queue: vk::Queue, info: *const vk::PresentInfoKHR<'_>) -> vk::Result {
    let i = &*info;
    let worker = crate::render::live_worker(obj::<Queue>(queue.as_raw()).worker_id);
    let chains = std::slice::from_raw_parts(i.p_swapchains, i.swapchain_count as usize);
    let indices = std::slice::from_raw_parts(i.p_image_indices, i.swapchain_count as usize);
    for (k, sc) in chains.iter().enumerate() {
        let s = get::<Swapchain>(sc.as_raw());
        let image = s.images[indices[k] as usize];
        let hwnd = s.hwnd;
        let show = Box::new(move |frame: crate::render::Frame| {
            let t1 = std::time::Instant::now();
            // Debug: PHONEGPU_DUMP_FRAME=<file.jpg> keeps the latest frame the phone sent.
            if frame.codec == "jpeg" {
                if let Some(path) = std::env::var_os("PHONEGPU_DUMP_FRAME") {
                    let _ = std::fs::write(path, &frame.data);
                }
            }
            if let Err(e) = blit(hwnd, &frame) {
                log(&format!("could not show frame: {e}"));
            }
            if std::env::var_os("PHONEGPU_ICD_LOG").is_some() {
                log(&format!("present: decode+draw {:.1} ms, {} KB {}", t1.elapsed().as_secs_f64() * 1000.0, frame.data.len() / 1024, frame.codec));
            }
        });
        if let Err(e) = crate::render::present_flush(worker, image, show) {
            log(&format!("present failed: {e}"));
            return vk::Result::ERROR_DEVICE_LOST;
        }
        if !i.p_results.is_null() {
            *i.p_results.add(k) = vk::Result::SUCCESS;
        }
    }
    vk::Result::SUCCESS
}

// ------------------------------------------------------------------ drawing into the window

#[repr(C)]
struct BitmapInfoHeader {
    size: u32,
    width: i32,
    height: i32,
    planes: u16,
    bit_count: u16,
    compression: u32,
    size_image: u32,
    x_ppm: i32,
    y_ppm: i32,
    clr_used: u32,
    clr_important: u32,
}

#[link(name = "user32")]
extern "system" {
    fn GetDC(hwnd: isize) -> isize;
    fn ReleaseDC(hwnd: isize, dc: isize) -> i32;
}

#[link(name = "gdi32")]
extern "system" {
    fn StretchDIBits(
        dc: isize, xd: i32, yd: i32, wd: i32, hd: i32, xs: i32, ys: i32, ws: i32, hs: i32,
        bits: *const c_void, bmi: *const BitmapInfoHeader, usage: u32, rop: u32,
    ) -> i32;
    fn SetStretchBltMode(dc: isize, mode: i32) -> i32;
}

/// Turn whatever the phone sent into top-down BGRA bytes.
/// Decode a JPEG frame to BGRA now (on the thread that received it), so frames decode in
/// parallel and showing one in its turn is just a draw.
pub(crate) fn predecode(f: crate::render::Frame) -> crate::render::Frame {
    if f.codec != "jpeg" {
        return f;
    }
    if let Some(path) = std::env::var_os("PHONEGPU_DUMP_FRAME") {
        let _ = std::fs::write(path, &f.data);
    }
    match to_bgra(&f) {
        Ok(data) => crate::render::Frame { codec: "bgra".into(), data, ..f },
        Err(_) => f,
    }
}

fn to_bgra(frame: &crate::render::Frame) -> Result<Vec<u8>, String> {
    let n = (frame.width * frame.height) as usize;
    match frame.codec.as_str() {
        "jpeg" => {
            let mut d = jpeg_decoder::Decoder::new(&frame.data[..]);
            let px = d.decode().map_err(|e| format!("JPEG: {e}"))?;
            let info = d.info().ok_or("JPEG: no info")?;
            let mut out = vec![255u8; n.max(px.len() / 3) * 4];
            match info.pixel_format {
                jpeg_decoder::PixelFormat::RGB24 => {
                    for (p, o) in px.chunks_exact(3).zip(out.chunks_exact_mut(4)) {
                        o[0] = p[2];
                        o[1] = p[1];
                        o[2] = p[0];
                    }
                }
                jpeg_decoder::PixelFormat::L8 => {
                    for (g, o) in px.iter().zip(out.chunks_exact_mut(4)) {
                        o[0] = *g;
                        o[1] = *g;
                        o[2] = *g;
                    }
                }
                other => return Err(format!("JPEG pixel format {other:?}")),
            }
            Ok(out)
        }
        "bgra" => Ok(frame.data.clone()), // (already decoded by predecode)
        "rgba" => {
            let mut out = frame.data.clone();
            for p in out.chunks_exact_mut(4) {
                p.swap(0, 2);
            }
            Ok(out)
        }
        other => Err(format!("unknown frame codec {other}")),
    }
}

unsafe fn blit(hwnd: isize, frame: &crate::render::Frame) -> Result<(), String> {
    let bgra: std::borrow::Cow<[u8]> = if frame.codec == "bgra" { std::borrow::Cow::Borrowed(&frame.data) } else { std::borrow::Cow::Owned(to_bgra(frame)?) };
    if bgra.len() < (frame.width * frame.height * 4) as usize {
        return Err("frame is smaller than expected".into());
    }
    let dc = GetDC(hwnd);
    if dc == 0 {
        return Err("window has no device context".into());
    }
    let (cw, ch) = crate::surface::client_size(hwnd).unwrap_or((frame.width, frame.height));
    let hdr = BitmapInfoHeader {
        size: std::mem::size_of::<BitmapInfoHeader>() as u32,
        width: frame.width as i32,
        height: -(frame.height as i32), // top-down
        planes: 1,
        bit_count: 32,
        compression: 0,
        size_image: 0,
        x_ppm: 0,
        y_ppm: 0,
        clr_used: 0,
        clr_important: 0,
    };
    SetStretchBltMode(dc, 3); // COLORONCOLOR
    StretchDIBits(dc, 0, 0, cw as i32, ch as i32, 0, 0, frame.width as i32, frame.height as i32, bgra.as_ptr() as *const c_void, &hdr, 0, 0x00CC_0020);
    ReleaseDC(hwnd, dc);
    Ok(())
}

