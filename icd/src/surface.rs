//! Window-surface queries (VK_KHR_surface).
//!
//! The loader creates surfaces itself and hands us a pointer to its VkIcdSurfaceWin32.
//! Presenting works by streaming the finished frame back from the phone and drawing it into
//! the window (see swapchain.rs).

use ash::vk::{self, Handle};

/// Layout of the loader's VkIcdSurfaceWin32 (vk_icd.h).
#[repr(C)]
struct IcdSurfaceWin32 {
    platform: u32,
    hinstance: isize,
    hwnd: isize,
}

const VK_ICD_WSI_PLATFORM_WIN32: u32 = 2;

#[repr(C)]
#[derive(Default)]
struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

#[link(name = "user32")]
extern "system" {
    fn GetClientRect(hwnd: isize, rect: *mut Rect) -> i32;
}

/// We create our own surface objects so the loader hands them back to us unchanged
/// (newer loaders no longer pass their internal surface struct to drivers).
pub unsafe extern "system" fn create_win32_surface(
    _instance: vk::Instance,
    info: *const vk::Win32SurfaceCreateInfoKHR<'_>,
    _alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::SurfaceKHR,
) -> vk::Result {
    let i = &*info;
    let s = Box::new(IcdSurfaceWin32 { platform: VK_ICD_WSI_PLATFORM_WIN32, hinstance: i.hinstance, hwnd: i.hwnd });
    *out = vk::SurfaceKHR::from_raw(Box::into_raw(s) as u64);
    vk::Result::SUCCESS
}

pub unsafe extern "system" fn destroy_surface(_instance: vk::Instance, surface: vk::SurfaceKHR, _alloc: *const vk::AllocationCallbacks<'_>) {
    if surface != vk::SurfaceKHR::null() {
        drop(Box::from_raw(surface.as_raw() as *mut IcdSurfaceWin32));
    }
}

pub(crate) unsafe fn hwnd_of(surface: vk::SurfaceKHR) -> Option<isize> {
    let s = surface.as_raw() as *const IcdSurfaceWin32;
    if s.is_null() || (*s).platform != VK_ICD_WSI_PLATFORM_WIN32 {
        return None;
    }
    Some((*s).hwnd)
}

pub(crate) unsafe fn client_size(hwnd: isize) -> Option<(u32, u32)> {
    let mut r = Rect::default();
    if GetClientRect(hwnd, &mut r) == 0 {
        return None;
    }
    Some(((r.right - r.left).max(0) as u32, (r.bottom - r.top).max(0) as u32))
}

pub unsafe extern "system" fn get_win32_presentation_support(_pd: vk::PhysicalDevice, _family: u32) -> vk::Bool32 {
    vk::TRUE
}

unsafe fn window_extent(surface: vk::SurfaceKHR) -> Option<vk::Extent2D> {
    let s = surface.as_raw() as *const IcdSurfaceWin32;
    if s.is_null() || (*s).platform != VK_ICD_WSI_PLATFORM_WIN32 {
        return None;
    }
    let mut r = Rect::default();
    if GetClientRect((*s).hwnd, &mut r) == 0 {
        return None;
    }
    Some(vk::Extent2D { width: (r.right - r.left).max(0) as u32, height: (r.bottom - r.top).max(0) as u32 })
}

pub unsafe extern "system" fn get_support(
    _pd: vk::PhysicalDevice,
    _family: u32,
    _surface: vk::SurfaceKHR,
    supported: *mut vk::Bool32,
) -> vk::Result {
    *supported = vk::TRUE;
    vk::Result::SUCCESS
}

pub unsafe extern "system" fn get_capabilities(
    _pd: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    out: *mut vk::SurfaceCapabilitiesKHR,
) -> vk::Result {
    let extent = window_extent(surface).unwrap_or(vk::Extent2D { width: 1280, height: 720 });
    *out = vk::SurfaceCapabilitiesKHR {
        min_image_count: 2,
        max_image_count: 3,
        current_extent: extent,
        min_image_extent: extent,
        max_image_extent: extent,
        max_image_array_layers: 1,
        supported_transforms: vk::SurfaceTransformFlagsKHR::IDENTITY,
        current_transform: vk::SurfaceTransformFlagsKHR::IDENTITY,
        supported_composite_alpha: vk::CompositeAlphaFlagsKHR::OPAQUE,
        supported_usage_flags: vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::SAMPLED,
    };
    vk::Result::SUCCESS
}

pub unsafe extern "system" fn get_formats(
    _pd: vk::PhysicalDevice,
    _surface: vk::SurfaceKHR,
    count: *mut u32,
    out: *mut vk::SurfaceFormatKHR,
) -> vk::Result {
    let formats = [
        vk::SurfaceFormatKHR { format: vk::Format::B8G8R8A8_UNORM, color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR },
        vk::SurfaceFormatKHR { format: vk::Format::B8G8R8A8_SRGB, color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR },
        vk::SurfaceFormatKHR { format: vk::Format::R8G8B8A8_UNORM, color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR },
        vk::SurfaceFormatKHR { format: vk::Format::R8G8B8A8_SRGB, color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR },
    ];
    crate::fill(&formats, count, out)
}

pub unsafe extern "system" fn get_present_modes(
    _pd: vk::PhysicalDevice,
    _surface: vk::SurfaceKHR,
    count: *mut u32,
    out: *mut vk::PresentModeKHR,
) -> vk::Result {
    crate::fill(&[vk::PresentModeKHR::FIFO, vk::PresentModeKHR::IMMEDIATE], count, out)
}
