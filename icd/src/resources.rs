//! Buffers, images and device memory.
//!
//! Memory lives on the laptop as a CPU-side mirror; it gets uploaded to the phone when
//! command buffers that use it are submitted (next stage). Handles are boxed objects whose
//! address is the Vulkan handle value.

#![allow(dead_code)] // usage/offset fields are read by the command encoder (next stage)

use ash::vk::{self, Handle};
use std::ffi::c_void;

pub struct Memory {
    pub data: Vec<u8>,
    pub type_index: u32,
    pub mapped: bool,
}

pub struct Buffer {
    pub size: u64,
    pub usage: vk::BufferUsageFlags,
    pub memory: u64,
    pub offset: u64,
}

pub struct Image {
    pub one_d: bool,
    pub three_d: bool,
    pub cube: bool,
    pub format: vk::Format,
    pub extent: vk::Extent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub usage: vk::ImageUsageFlags,
    pub memory: u64,
    pub offset: u64,
}

const ALIGN: u64 = 256;
const MEMORY_TYPE_BITS: u32 = 0b11; // both memory types work for everything

/// Every object handle we hand out, with its type: lets the driver notice a handle the app
/// already destroyed (or one reused for another kind of object) instead of crashing on it.
static LIVE: std::sync::Mutex<Option<std::collections::HashMap<u64, std::any::TypeId>>> = std::sync::Mutex::new(None);

pub(crate) fn boxed<T: 'static>(v: T) -> u64 {
    let h = Box::into_raw(Box::new(v)) as u64;
    LIVE.lock().unwrap().get_or_insert_with(Default::default).insert(h, std::any::TypeId::of::<T>());
    h
}
/// Is `h` a live object of type T?
pub(crate) fn alive<T: 'static>(h: u64) -> bool {
    LIVE.lock().unwrap().as_ref().is_some_and(|m| m.get(&h) == Some(&std::any::TypeId::of::<T>()))
}
pub(crate) unsafe fn get<'a, T>(h: u64) -> &'a mut T {
    &mut *(h as *mut T)
}
pub(crate) unsafe fn free<T: 'static>(h: u64) {
    if h != 0 {
        if !alive::<T>(h) {
            return; // destroyed twice, or not ours: leave it alone
        }
        LIVE.lock().unwrap().as_mut().map(|m| m.remove(&h));
        drop(Box::from_raw(h as *mut T));
    }
}
fn align(n: u64, a: u64) -> u64 {
    n.div_ceil(a) * a
}

/// (bytes per block, block width, block height)
pub fn format_block(f: vk::Format) -> (u64, u32, u32) {
    use vk::Format as F;
    match f {
        F::R8_UNORM | F::R8_SNORM | F::R8_UINT | F::R8_SINT | F::S8_UINT => (1, 1, 1),
        F::R8G8_UNORM | F::R8G8_SNORM | F::R8G8_UINT | F::R8G8_SINT | F::R16_SFLOAT | F::R16_UNORM
        | F::R16_UINT | F::R16_SINT | F::D16_UNORM => (2, 1, 1),
        F::R16G16B16A16_SFLOAT | F::R16G16B16A16_UNORM | F::R16G16B16A16_UINT | F::R16G16B16A16_SINT
        | F::R32G32_SFLOAT | F::R32G32_UINT | F::R32G32_SINT | F::D32_SFLOAT_S8_UINT => (8, 1, 1),
        F::R32G32B32_SFLOAT | F::R32G32B32_UINT | F::R32G32B32_SINT => (12, 1, 1),
        F::R32G32B32A32_SFLOAT | F::R32G32B32A32_UINT | F::R32G32B32A32_SINT => (16, 1, 1),
        F::BC1_RGB_UNORM_BLOCK | F::BC1_RGB_SRGB_BLOCK | F::BC1_RGBA_UNORM_BLOCK | F::BC1_RGBA_SRGB_BLOCK
        | F::BC4_UNORM_BLOCK | F::BC4_SNORM_BLOCK | F::ETC2_R8G8B8_UNORM_BLOCK | F::ETC2_R8G8B8_SRGB_BLOCK
        | F::ETC2_R8G8B8A1_UNORM_BLOCK | F::ETC2_R8G8B8A1_SRGB_BLOCK => (8, 4, 4),
        F::BC2_UNORM_BLOCK | F::BC2_SRGB_BLOCK | F::BC3_UNORM_BLOCK | F::BC3_SRGB_BLOCK | F::BC5_UNORM_BLOCK
        | F::BC5_SNORM_BLOCK | F::BC6H_UFLOAT_BLOCK | F::BC6H_SFLOAT_BLOCK | F::BC7_UNORM_BLOCK
        | F::BC7_SRGB_BLOCK | F::ETC2_R8G8B8A8_UNORM_BLOCK | F::ETC2_R8G8B8A8_SRGB_BLOCK
        | F::ASTC_4X4_UNORM_BLOCK | F::ASTC_4X4_SRGB_BLOCK => (16, 4, 4),
        _ => (4, 1, 1), // RGBA8, BGRA8, R32, RG16, D32, D24S8, packed 32-bit formats
    }
}

fn image_size(i: &Image) -> u64 {
    let (bytes, bw, bh) = format_block(i.format);
    let mut total = 0u64;
    for mip in 0..i.mip_levels {
        let w = (i.extent.width >> mip).max(1);
        let h = (i.extent.height >> mip).max(1);
        let d = (i.extent.depth >> mip).max(1);
        total += w.div_ceil(bw) as u64 * h.div_ceil(bh) as u64 * d as u64 * bytes;
    }
    align(total * i.array_layers as u64, ALIGN)
}

// ------------------------------------------------------------------ memory

pub unsafe extern "system" fn allocate_memory(
    _device: vk::Device,
    info: *const vk::MemoryAllocateInfo<'_>,
    _alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::DeviceMemory,
) -> vk::Result {
    let info = &*info;
    if info.memory_type_index > 1 {
        return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
    }
    let mut data = Vec::new();
    if data.try_reserve_exact(info.allocation_size as usize).is_err() {
        return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
    }
    data.resize(info.allocation_size as usize, 0);
    *out = vk::DeviceMemory::from_raw(boxed(Memory { data, type_index: info.memory_type_index, mapped: false }));
    vk::Result::SUCCESS
}

pub unsafe extern "system" fn free_memory(_d: vk::Device, mem: vk::DeviceMemory, _a: *const vk::AllocationCallbacks<'_>) {
    free::<Memory>(mem.as_raw());
}

pub unsafe extern "system" fn map_memory(
    _d: vk::Device,
    mem: vk::DeviceMemory,
    offset: vk::DeviceSize,
    _size: vk::DeviceSize,
    _flags: vk::MemoryMapFlags,
    out: *mut *mut c_void,
) -> vk::Result {
    let m = get::<Memory>(mem.as_raw());
    if m.type_index != 1 {
        return vk::Result::ERROR_MEMORY_MAP_FAILED; // type 0 is device-only
    }
    m.mapped = true;
    *out = m.data.as_mut_ptr().add(offset as usize) as *mut c_void;
    vk::Result::SUCCESS
}

pub unsafe extern "system" fn unmap_memory(_d: vk::Device, mem: vk::DeviceMemory) {
    get::<Memory>(mem.as_raw()).mapped = false;
}

pub unsafe extern "system" fn flush_or_invalidate(_d: vk::Device, _n: u32, _r: *const vk::MappedMemoryRange<'_>) -> vk::Result {
    // Memory is coherent: the mirror is read at submit time.
    vk::Result::SUCCESS
}

pub unsafe extern "system" fn get_memory_commitment(_d: vk::Device, mem: vk::DeviceMemory, out: *mut vk::DeviceSize) {
    *out = get::<Memory>(mem.as_raw()).data.len() as u64;
}

// ------------------------------------------------------------------ buffers

pub unsafe extern "system" fn create_buffer(
    _d: vk::Device,
    info: *const vk::BufferCreateInfo<'_>,
    _a: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Buffer,
) -> vk::Result {
    let i = &*info;
    *out = vk::Buffer::from_raw(boxed(Buffer { size: i.size, usage: i.usage, memory: 0, offset: 0 }));
    vk::Result::SUCCESS
}

pub unsafe extern "system" fn destroy_buffer(_d: vk::Device, b: vk::Buffer, _a: *const vk::AllocationCallbacks<'_>) {
    crate::render::buffer_destroyed(b.as_raw());
    free::<Buffer>(b.as_raw());
}

fn buffer_reqs(b: &Buffer) -> vk::MemoryRequirements {
    vk::MemoryRequirements { size: align(b.size.max(4), 4), alignment: ALIGN, memory_type_bits: MEMORY_TYPE_BITS }
}

pub unsafe extern "system" fn get_buffer_memory_requirements(_d: vk::Device, b: vk::Buffer, out: *mut vk::MemoryRequirements) {
    *out = buffer_reqs(get::<Buffer>(b.as_raw()));
}

pub unsafe extern "system" fn get_buffer_memory_requirements2(
    _d: vk::Device,
    info: *const vk::BufferMemoryRequirementsInfo2<'_>,
    out: *mut vk::MemoryRequirements2<'_>,
) {
    (*out).memory_requirements = buffer_reqs(get::<Buffer>((*info).buffer.as_raw()));
}

pub unsafe extern "system" fn bind_buffer_memory(_d: vk::Device, b: vk::Buffer, mem: vk::DeviceMemory, offset: u64) -> vk::Result {
    let b = get::<Buffer>(b.as_raw());
    b.memory = mem.as_raw();
    b.offset = offset;
    vk::Result::SUCCESS
}

pub unsafe extern "system" fn bind_buffer_memory2(d: vk::Device, n: u32, infos: *const vk::BindBufferMemoryInfo<'_>) -> vk::Result {
    for i in std::slice::from_raw_parts(infos, n as usize) {
        let _ = bind_buffer_memory(d, i.buffer, i.memory, i.memory_offset);
    }
    vk::Result::SUCCESS
}

// ------------------------------------------------------------------ images

pub unsafe extern "system" fn create_image(
    _d: vk::Device,
    info: *const vk::ImageCreateInfo<'_>,
    _a: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Image,
) -> vk::Result {
    let i = &*info;
    if i.tiling != vk::ImageTiling::OPTIMAL {
        return vk::Result::ERROR_FORMAT_NOT_SUPPORTED; // WebGPU has no linear images
    }
    *out = vk::Image::from_raw(boxed(Image {
        one_d: i.image_type == vk::ImageType::TYPE_1D,
        three_d: i.image_type == vk::ImageType::TYPE_3D,
        cube: i.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE),
        format: stored_format(i),
        extent: i.extent,
        mip_levels: i.mip_levels.max(1),
        array_layers: i.array_layers.max(1),
        usage: i.usage,
        memory: 0,
        offset: 0,
    }));
    vk::Result::SUCCESS
}

/// The format the phone keeps an image in. DXVK makes D3D's 32-bit typeless formats
/// (R32_TYPELESS, ...) integer images with float views; a render target of that kind (Unity's
/// depth-texture copy, which the haze and SSAO read) is rendered as float, and WebGPU can't render
/// float into an integer texture. Such images are kept as float; integer reads of them go
/// through a converted copy on the phone, and image copies keep the bits.
fn stored_format(i: &vk::ImageCreateInfo<'_>) -> vk::Format {
    use vk::Format as F;
    if !i.flags.contains(vk::ImageCreateFlags::MUTABLE_FORMAT) || !i.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) {
        return i.format;
    }
    match i.format {
        F::R32_UINT | F::R32_SINT => F::R32_SFLOAT,
        F::R32G32_UINT | F::R32G32_SINT => F::R32G32_SFLOAT,
        F::R32G32B32A32_UINT | F::R32G32B32A32_SINT => F::R32G32B32A32_SFLOAT,
        f => f,
    }
}

pub unsafe extern "system" fn destroy_image(_d: vk::Device, img: vk::Image, _a: *const vk::AllocationCallbacks<'_>) {
    crate::render::RELEASED.lock().unwrap().push(img.as_raw().to_string());
    crate::render::forget_defs(&[format!("i{}", img.as_raw())]);
    free::<Image>(img.as_raw());
}

fn image_reqs(i: &Image) -> vk::MemoryRequirements {
    vk::MemoryRequirements { size: image_size(i), alignment: ALIGN, memory_type_bits: MEMORY_TYPE_BITS }
}

pub unsafe extern "system" fn get_image_memory_requirements(_d: vk::Device, img: vk::Image, out: *mut vk::MemoryRequirements) {
    *out = image_reqs(get::<Image>(img.as_raw()));
}

pub unsafe extern "system" fn get_image_memory_requirements2(
    _d: vk::Device,
    info: *const vk::ImageMemoryRequirementsInfo2<'_>,
    out: *mut vk::MemoryRequirements2<'_>,
) {
    (*out).memory_requirements = image_reqs(get::<Image>((*info).image.as_raw()));
}

pub unsafe extern "system" fn bind_image_memory(_d: vk::Device, img: vk::Image, mem: vk::DeviceMemory, offset: u64) -> vk::Result {
    let i = get::<Image>(img.as_raw());
    i.memory = mem.as_raw();
    i.offset = offset;
    vk::Result::SUCCESS
}

pub unsafe extern "system" fn bind_image_memory2(d: vk::Device, n: u32, infos: *const vk::BindImageMemoryInfo<'_>) -> vk::Result {
    for i in std::slice::from_raw_parts(infos, n as usize) {
        let _ = bind_image_memory(d, i.image, i.memory, i.memory_offset);
    }
    vk::Result::SUCCESS
}

pub unsafe extern "system" fn get_image_sparse_memory_requirements(
    _d: vk::Device,
    _img: vk::Image,
    count: *mut u32,
    _out: *mut vk::SparseImageMemoryRequirements,
) {
    *count = 0;
}

pub unsafe extern "system" fn get_image_sparse_memory_requirements2(
    _d: vk::Device,
    _info: *const vk::ImageSparseMemoryRequirementsInfo2<'_>,
    count: *mut u32,
    _out: *mut vk::SparseImageMemoryRequirements2<'_>,
) {
    *count = 0;
}

pub unsafe extern "system" fn get_image_subresource_layout(
    _d: vk::Device,
    _img: vk::Image,
    _sub: *const vk::ImageSubresource,
    out: *mut vk::SubresourceLayout,
) {
    *out = vk::SubresourceLayout::default(); // only meaningful for linear images, which we don't offer
}
