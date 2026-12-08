//! PhoneGPU Vulkan driver (ICD).
//!
//! The Windows Vulkan loader loads this DLL and asks it for GPUs. Each phone connected to the
//! phonegpud daemon shows up as one physical device, described with the phone's real WebGPU
//! limits.
//!
//! Status: stage 3 skeleton. Instance and device discovery work (apps and `vulkaninfo` see the
//! phone). Resource creation and command recording, which forward work to the phone, come next.

mod bc;
mod lz4;
mod gs;
mod crash;
mod spirv;
mod caps;
mod phone;
mod render;
mod resources;
mod surface;
mod stubs;
mod swapchain;

use ash::vk::{self, Handle};
use phone::PhoneInfo;
use std::ffi::{c_char, CStr};
use std::ptr;

pub(crate) type VoidFn = unsafe extern "system" fn();

// ------------------------------------------------------------------ dispatchable handles
//
// The loader requires every dispatchable handle to point at memory whose first word it can
// overwrite with its own dispatch table. ICD_LOADER_MAGIC marks it as ours until then.

const ICD_LOADER_MAGIC: usize = 0x01CD_C0DE;

#[repr(C)]
pub(crate) struct Dispatchable<T> {
    loader_data: usize,
    obj: T,
}

pub(crate) fn make_handle<T>(obj: T) -> *mut Dispatchable<T> {
    Box::into_raw(Box::new(Dispatchable { loader_data: ICD_LOADER_MAGIC, obj }))
}

pub(crate) unsafe fn obj<'a, T>(raw: u64) -> &'a mut T {
    &mut (*(raw as *mut Dispatchable<T>)).obj
}

pub(crate) unsafe fn free_handle<T>(raw: u64) {
    if raw != 0 {
        drop(Box::from_raw(raw as *mut Dispatchable<T>));
    }
}

struct Instance {
    physical: Vec<*mut Dispatchable<PhysicalDevice>>,
}

struct PhysicalDevice {
    phone: PhoneInfo,
}

struct Device {
    phone: PhoneInfo,
    queue: *mut Dispatchable<Queue>,
}

pub(crate) struct Queue {
    pub(crate) worker_id: u64,
}

// ------------------------------------------------------------------ helpers

/// Standard Vulkan "call once for the count, once for the data" pattern.
unsafe fn fill<T: Copy>(items: &[T], count: *mut u32, out: *mut T) -> vk::Result {
    if out.is_null() {
        *count = items.len() as u32;
        return vk::Result::SUCCESS;
    }
    let n = (*count as usize).min(items.len());
    ptr::copy_nonoverlapping(items.as_ptr(), out, n);
    *count = n as u32;
    if n < items.len() { vk::Result::INCOMPLETE } else { vk::Result::SUCCESS }
}

fn extension(name: &CStr, spec_version: u32) -> vk::ExtensionProperties {
    let mut e = vk::ExtensionProperties { spec_version, ..Default::default() };
    for (d, s) in e.extension_name.iter_mut().zip(name.to_bytes()) {
        *d = *s as c_char;
    }
    e
}

fn instance_extensions() -> Vec<vk::ExtensionProperties> {
    vec![
        extension(vk::KHR_GET_PHYSICAL_DEVICE_PROPERTIES2_NAME, 2),
        extension(vk::KHR_SURFACE_NAME, 25),
        extension(vk::KHR_WIN32_SURFACE_NAME, 6),
    ]
}

// ------------------------------------------------------------------ loader interface

#[no_mangle]
pub unsafe extern "system" fn vk_icdNegotiateLoaderICDInterfaceVersion(version: *mut u32) -> vk::Result {
    // Version 5: dispatchable magic, physical-device proc addr, apiVersion handling.
    *version = (*version).min(5);
    vk::Result::SUCCESS
}

#[no_mangle]
pub unsafe extern "system" fn vk_icdGetInstanceProcAddr(instance: vk::Instance, name: *const c_char) -> Option<VoidFn> {
    vk_get_instance_proc_addr(instance, name)
}

#[no_mangle]
pub unsafe extern "system" fn vk_icdGetPhysicalDeviceProcAddr(_instance: vk::Instance, name: *const c_char) -> Option<VoidFn> {
    if name.is_null() {
        return None;
    }
    let n = CStr::from_ptr(name).to_bytes();
    let r = physical_device_fn(n);
    trace_lookup("GPDPA", n, r.is_some());
    r
}

/// Set PHONEGPU_ICD_LOG=1 to print every function lookup (and whether we have it) to stderr.
fn trace_lookup(kind: &str, name: &[u8], found: bool) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("PHONEGPU_ICD_LOG").is_some()) {
        eprintln!("[phonegpu_icd] {kind} {} -> {}", String::from_utf8_lossy(name), if found { "ok" } else { "MISSING" });
    }
}

macro_rules! f {
    ($e:expr) => {
        Some(std::mem::transmute::<*const (), VoidFn>($e as *const ()))
    };
}

unsafe fn global_fn(name: &[u8]) -> Option<VoidFn> {
    match name {
        b"vkCreateInstance" => f!(create_instance),
        b"vkEnumerateInstanceExtensionProperties" => f!(enumerate_instance_extension_properties),
        b"vkEnumerateInstanceVersion" => f!(enumerate_instance_version),
        _ => None,
    }
}

unsafe fn physical_device_fn(name: &[u8]) -> Option<VoidFn> {
    match name {
        b"vkGetPhysicalDeviceProperties" => f!(get_physical_device_properties),
        b"vkGetPhysicalDeviceProperties2" | b"vkGetPhysicalDeviceProperties2KHR" => f!(get_physical_device_properties2),
        b"vkGetPhysicalDeviceFeatures" => f!(get_physical_device_features),
        b"vkGetPhysicalDeviceFeatures2" | b"vkGetPhysicalDeviceFeatures2KHR" => f!(get_physical_device_features2),
        b"vkGetPhysicalDeviceMemoryProperties" => f!(get_physical_device_memory_properties),
        b"vkGetPhysicalDeviceMemoryProperties2" | b"vkGetPhysicalDeviceMemoryProperties2KHR" => {
            f!(get_physical_device_memory_properties2)
        }
        b"vkGetPhysicalDeviceQueueFamilyProperties" => f!(get_physical_device_queue_family_properties),
        b"vkGetPhysicalDeviceQueueFamilyProperties2" | b"vkGetPhysicalDeviceQueueFamilyProperties2KHR" => {
            f!(get_physical_device_queue_family_properties2)
        }
        b"vkGetPhysicalDeviceFormatProperties" => f!(get_physical_device_format_properties),
        b"vkGetPhysicalDeviceFormatProperties2" | b"vkGetPhysicalDeviceFormatProperties2KHR" => {
            f!(get_physical_device_format_properties2)
        }
        b"vkGetPhysicalDeviceImageFormatProperties" => f!(get_physical_device_image_format_properties),
        b"vkGetPhysicalDeviceImageFormatProperties2" | b"vkGetPhysicalDeviceImageFormatProperties2KHR" => {
            f!(get_physical_device_image_format_properties2)
        }
        b"vkGetPhysicalDeviceSparseImageFormatProperties" => f!(get_physical_device_sparse_image_format_properties),
        b"vkGetPhysicalDeviceSparseImageFormatProperties2" | b"vkGetPhysicalDeviceSparseImageFormatProperties2KHR" => {
            f!(get_physical_device_sparse_image_format_properties2)
        }
        b"vkEnumerateDeviceExtensionProperties" => f!(enumerate_device_extension_properties),
        b"vkEnumerateDeviceLayerProperties" => f!(enumerate_device_layer_properties),
        b"vkCreateDevice" => f!(create_device),
        b"vkGetPhysicalDeviceExternalBufferProperties" | b"vkGetPhysicalDeviceExternalBufferPropertiesKHR"
        | b"vkGetPhysicalDeviceExternalFenceProperties" | b"vkGetPhysicalDeviceExternalFencePropertiesKHR"
        | b"vkGetPhysicalDeviceExternalSemaphoreProperties" | b"vkGetPhysicalDeviceExternalSemaphorePropertiesKHR" => {
            f!(stubs::quiet_ok) // no external memory/sync: leaving the answer zeroed says "not supported"
        }
        b"vkGetPhysicalDeviceWin32PresentationSupportKHR" => f!(surface::get_win32_presentation_support),
        b"vkGetPhysicalDeviceSurfaceSupportKHR" => f!(surface::get_support),
        b"vkGetPhysicalDeviceSurfaceCapabilitiesKHR" => f!(surface::get_capabilities),
        b"vkGetPhysicalDeviceSurfaceFormatsKHR" => f!(surface::get_formats),
        b"vkGetPhysicalDeviceSurfacePresentModesKHR" => f!(surface::get_present_modes),
        _ => None,
    }
}

unsafe fn device_fn(name: &[u8]) -> Option<VoidFn> {
    match name {
        b"vkGetDeviceProcAddr" => f!(get_device_proc_addr),
        b"vkDestroyDevice" => f!(destroy_device),
        b"vkGetDeviceQueue" => f!(get_device_queue),
        b"vkGetDeviceQueue2" => f!(get_device_queue2),
        b"vkDeviceWaitIdle" => f!(device_wait_idle),
        b"vkQueueWaitIdle" => f!(queue_wait_idle),
        b"vkAllocateMemory" => f!(resources::allocate_memory),
        b"vkFreeMemory" => f!(resources::free_memory),
        b"vkMapMemory" => f!(resources::map_memory),
        b"vkUnmapMemory" => f!(resources::unmap_memory),
        b"vkFlushMappedMemoryRanges" | b"vkInvalidateMappedMemoryRanges" => f!(resources::flush_or_invalidate),
        b"vkGetDeviceMemoryCommitment" => f!(resources::get_memory_commitment),
        b"vkCreateBuffer" => f!(resources::create_buffer),
        b"vkDestroyBuffer" => f!(resources::destroy_buffer),
        b"vkGetBufferMemoryRequirements" => f!(resources::get_buffer_memory_requirements),
        b"vkGetBufferMemoryRequirements2" | b"vkGetBufferMemoryRequirements2KHR" => f!(resources::get_buffer_memory_requirements2),
        b"vkBindBufferMemory" => f!(resources::bind_buffer_memory),
        b"vkBindBufferMemory2" | b"vkBindBufferMemory2KHR" => f!(resources::bind_buffer_memory2),
        b"vkCreateImage" => f!(resources::create_image),
        b"vkDestroyImage" => f!(resources::destroy_image),
        b"vkGetImageMemoryRequirements" => f!(resources::get_image_memory_requirements),
        b"vkGetImageMemoryRequirements2" | b"vkGetImageMemoryRequirements2KHR" => f!(resources::get_image_memory_requirements2),
        b"vkBindImageMemory" => f!(resources::bind_image_memory),
        b"vkBindImageMemory2" | b"vkBindImageMemory2KHR" => f!(resources::bind_image_memory2),
        b"vkGetImageSparseMemoryRequirements" => f!(resources::get_image_sparse_memory_requirements),
        b"vkGetImageSparseMemoryRequirements2" | b"vkGetImageSparseMemoryRequirements2KHR" => {
            f!(resources::get_image_sparse_memory_requirements2)
        }
        b"vkGetImageSubresourceLayout" => f!(resources::get_image_subresource_layout),
        b"vkCreateSwapchainKHR" => f!(swapchain::create_swapchain),
        b"vkDestroySwapchainKHR" => f!(swapchain::destroy_swapchain),
        b"vkGetSwapchainImagesKHR" => f!(swapchain::get_swapchain_images),
        b"vkAcquireNextImageKHR" => f!(swapchain::acquire_next_image),
        b"vkQueuePresentKHR" => f!(swapchain::queue_present),
        _ => render::lookup(name),
    }
}

unsafe extern "system" fn vk_get_instance_proc_addr(instance: vk::Instance, name: *const c_char) -> Option<VoidFn> {
    crash::install();
    if name.is_null() {
        return None;
    }
    let n = CStr::from_ptr(name).to_bytes();
    let r = if let Some(f) = global_fn(n) {
        Some(f)
    } else if instance == vk::Instance::null() {
        None
    } else {
        match n {
            b"vkGetInstanceProcAddr" => f!(vk_get_instance_proc_addr),
            b"vkDestroyInstance" => f!(destroy_instance),
            b"vkEnumeratePhysicalDevices" => f!(enumerate_physical_devices),
            b"vkCreateWin32SurfaceKHR" => f!(surface::create_win32_surface),
            b"vkDestroySurfaceKHR" => f!(surface::destroy_surface),
            _ => physical_device_fn(n).or_else(|| device_fn(n)),
        }
    };
    trace_lookup("GIPA", n, r.is_some());
    crash::arity(n, r);
    r
}

unsafe extern "system" fn get_device_proc_addr(_device: vk::Device, name: *const c_char) -> Option<VoidFn> {
    if name.is_null() {
        return None;
    }
    let n = CStr::from_ptr(name).to_bytes();
    let r = device_fn(n);
    trace_lookup("GDPA", n, r.is_some());
    crash::arity(n, r);
    r
}

// ------------------------------------------------------------------ instance

unsafe extern "system" fn enumerate_instance_version(version: *mut u32) -> vk::Result {
    *version = caps::API_VERSION;
    vk::Result::SUCCESS
}

unsafe extern "system" fn enumerate_instance_extension_properties(
    layer: *const c_char,
    count: *mut u32,
    props: *mut vk::ExtensionProperties,
) -> vk::Result {
    if !layer.is_null() {
        return vk::Result::ERROR_LAYER_NOT_PRESENT;
    }
    fill(&instance_extensions(), count, props)
}

unsafe extern "system" fn create_instance(
    info: *const vk::InstanceCreateInfo<'_>,
    _alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Instance,
) -> vk::Result {
    let info = &*info;
    let supported = instance_extensions();
    for i in 0..info.enabled_extension_count as usize {
        let want = CStr::from_ptr(*info.pp_enabled_extension_names.add(i));
        if !supported.iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == want) {
            return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
        }
    }
    // Snapshot the connected phones now; Vulkan expects the device list to stay stable.
    // A worker page on the laptop itself (dual-GPU mode) is a helper, not the game's GPU.
    let mut phones = phone::connected_phones();
    if phones.iter().any(|p| !p.local) {
        phones.retain(|p| !p.local);
    }
    let physical = phones
        .into_iter()
        .map(|phone| make_handle(PhysicalDevice { phone }))
        .collect();
    *out = vk::Instance::from_raw(make_handle(Instance { physical }) as u64);
    vk::Result::SUCCESS
}

unsafe extern "system" fn destroy_instance(instance: vk::Instance, _alloc: *const vk::AllocationCallbacks<'_>) {
    if instance == vk::Instance::null() {
        return;
    }
    for p in obj::<Instance>(instance.as_raw()).physical.drain(..) {
        free_handle::<PhysicalDevice>(p as u64);
    }
    free_handle::<Instance>(instance.as_raw());
}

unsafe extern "system" fn enumerate_physical_devices(
    instance: vk::Instance,
    count: *mut u32,
    out: *mut vk::PhysicalDevice,
) -> vk::Result {
    let handles: Vec<vk::PhysicalDevice> = obj::<Instance>(instance.as_raw())
        .physical
        .iter()
        .map(|p| vk::PhysicalDevice::from_raw(*p as u64))
        .collect();
    fill(&handles, count, out)
}

// ------------------------------------------------------------------ physical device queries

unsafe fn phone_of<'a>(pd: vk::PhysicalDevice) -> &'a PhoneInfo {
    &obj::<PhysicalDevice>(pd.as_raw()).phone
}

unsafe extern "system" fn get_physical_device_properties(pd: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceProperties) {
    *out = caps::properties(phone_of(pd));
}

unsafe extern "system" fn get_physical_device_properties2(pd: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceProperties2<'_>) {
    (*out).properties = caps::properties(phone_of(pd));
    // Fill the extension structs that apps (DXVK in particular) chain behind this one.
    let mut next = (*out).p_next as *mut vk::BaseOutStructure<'_>;
    while !next.is_null() {
        match (*next).s_type {
            vk::StructureType::PHYSICAL_DEVICE_SUBGROUP_PROPERTIES => {
                let p = &mut *(next as *mut vk::PhysicalDeviceSubgroupProperties<'_>);
                p.subgroup_size = 32;
                p.supported_stages = vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE;
                p.supported_operations = vk::SubgroupFeatureFlags::BASIC;
                p.quad_operations_in_all_stages = vk::FALSE;
            }
            vk::StructureType::PHYSICAL_DEVICE_ID_PROPERTIES => {
                let p = &mut *(next as *mut vk::PhysicalDeviceIDProperties<'_>);
                p.device_uuid = *b"PhoneGPU-iPhone\0";
                p.driver_uuid = *b"PhoneGPU-driver\0";
                p.device_luid_valid = vk::FALSE;
            }
            vk::StructureType::PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT => {
                let p = &mut *(next as *mut vk::PhysicalDeviceTransformFeedbackPropertiesEXT<'_>);
                p.max_transform_feedback_streams = 4;
                p.max_transform_feedback_buffers = 4;
                p.max_transform_feedback_buffer_size = 1 << 30;
                p.max_transform_feedback_stream_data_size = 512;
                p.max_transform_feedback_buffer_data_size = 512;
                p.max_transform_feedback_buffer_data_stride = 512;
                p.transform_feedback_queries = vk::TRUE;
                p.transform_feedback_streams_lines_triangles = vk::TRUE;
                p.transform_feedback_rasterization_stream_select = vk::FALSE;
                p.transform_feedback_draw = vk::TRUE;
            }
            vk::StructureType::PHYSICAL_DEVICE_DRIVER_PROPERTIES => {
                let p = &mut *(next as *mut vk::PhysicalDeviceDriverProperties<'_>);
                p.driver_id = vk::DriverId::MESA_LLVMPIPE; // closest generic id; nothing keys off it
                for (d, s) in p.driver_name.iter_mut().zip(b"PhoneGPU".iter()) {
                    *d = *s as c_char;
                }
                for (d, s) in p.driver_info.iter_mut().zip(b"iPhone GPU over WebGPU".iter()) {
                    *d = *s as c_char;
                }
                p.conformance_version = vk::ConformanceVersion { major: 1, minor: 1, subminor: 0, patch: 0 };
            }
            _ => {}
        }
        next = (*next).p_next;
    }
}

unsafe extern "system" fn get_physical_device_features(pd: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceFeatures) {
    *out = caps::features(phone_of(pd));
}

unsafe extern "system" fn get_physical_device_features2(pd: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceFeatures2<'_>) {
    (*out).features = caps::features(phone_of(pd));
    let compat = render::compat();
    let on = if compat { vk::TRUE } else { vk::FALSE };
    let mut next = (*out).p_next as *mut vk::BaseOutStructure<'_>;
    while !next.is_null() {
        match (*next).s_type {
            vk::StructureType::PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES => {
                (*(next as *mut vk::PhysicalDeviceShaderDrawParametersFeatures<'_>)).shader_draw_parameters = on;
            }
            vk::StructureType::PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT => {
                let f = &mut *(next as *mut vk::PhysicalDeviceTransformFeedbackFeaturesEXT<'_>);
                f.transform_feedback = on;
                f.geometry_streams = on;
            }
            vk::StructureType::PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES => {
                (*(next as *mut vk::PhysicalDeviceHostQueryResetFeatures<'_>)).host_query_reset = on;
            }
            _ => {}
        }
        next = (*next).p_next;
    }
}

unsafe extern "system" fn get_physical_device_memory_properties(pd: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceMemoryProperties) {
    *out = caps::memory_properties(phone_of(pd));
}

unsafe extern "system" fn get_physical_device_memory_properties2(
    pd: vk::PhysicalDevice,
    out: *mut vk::PhysicalDeviceMemoryProperties2<'_>,
) {
    (*out).memory_properties = caps::memory_properties(phone_of(pd));
}

unsafe extern "system" fn get_physical_device_queue_family_properties(
    _pd: vk::PhysicalDevice,
    count: *mut u32,
    out: *mut vk::QueueFamilyProperties,
) {
    let _ = fill(&[caps::queue_family()], count, out);
}

unsafe extern "system" fn get_physical_device_queue_family_properties2(
    _pd: vk::PhysicalDevice,
    count: *mut u32,
    out: *mut vk::QueueFamilyProperties2<'_>,
) {
    if out.is_null() {
        *count = 1;
        return;
    }
    if *count >= 1 {
        (*out).queue_family_properties = caps::queue_family();
        *count = 1;
    }
}

unsafe extern "system" fn get_physical_device_format_properties(
    pd: vk::PhysicalDevice,
    format: vk::Format,
    out: *mut vk::FormatProperties,
) {
    let (optimal, buffer) = caps::format_features(phone_of(pd), format).unwrap_or_default();
    *out = vk::FormatProperties {
        linear_tiling_features: vk::FormatFeatureFlags::empty(),
        optimal_tiling_features: optimal,
        buffer_features: buffer,
    };
}

unsafe extern "system" fn get_physical_device_format_properties2(
    pd: vk::PhysicalDevice,
    format: vk::Format,
    out: *mut vk::FormatProperties2<'_>,
) {
    get_physical_device_format_properties(pd, format, &mut (*out).format_properties);
}

unsafe fn image_format_props(
    pd: vk::PhysicalDevice,
    format: vk::Format,
    ty: vk::ImageType,
    tiling: vk::ImageTiling,
    usage: vk::ImageUsageFlags,
) -> Result<vk::ImageFormatProperties, vk::Result> {
    let phone = phone_of(pd);
    let Some((features, _)) = caps::format_features(phone, format) else {
        return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
    };
    if tiling != vk::ImageTiling::OPTIMAL || features.is_empty() {
        return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
    }
    let needs = [
        (vk::ImageUsageFlags::COLOR_ATTACHMENT, vk::FormatFeatureFlags::COLOR_ATTACHMENT),
        (vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT, vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT),
        (vk::ImageUsageFlags::STORAGE, vk::FormatFeatureFlags::STORAGE_IMAGE),
        (vk::ImageUsageFlags::SAMPLED, vk::FormatFeatureFlags::SAMPLED_IMAGE),
    ];
    if needs.iter().any(|(u, f)| usage.contains(*u) && !features.contains(*f)) {
        return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
    }
    let dim = phone.limit("maxTextureDimension2D", 8192) as u32;
    let extent = match ty {
        vk::ImageType::TYPE_1D => vk::Extent3D { width: dim, height: 1, depth: 1 },
        vk::ImageType::TYPE_3D => vk::Extent3D { width: 2048, height: 2048, depth: 2048 },
        _ => vk::Extent3D { width: dim, height: dim, depth: 1 },
    };
    Ok(vk::ImageFormatProperties {
        max_extent: extent,
        max_mip_levels: 32 - dim.leading_zeros(),
        max_array_layers: if ty == vk::ImageType::TYPE_3D { 1 } else { 256 },
        sample_counts: if ty == vk::ImageType::TYPE_2D { vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4 } else { vk::SampleCountFlags::TYPE_1 },
        max_resource_size: phone.limit("maxBufferSize", 1 << 30),
    })
}

unsafe extern "system" fn get_physical_device_image_format_properties(
    pd: vk::PhysicalDevice,
    format: vk::Format,
    ty: vk::ImageType,
    tiling: vk::ImageTiling,
    usage: vk::ImageUsageFlags,
    _flags: vk::ImageCreateFlags,
    out: *mut vk::ImageFormatProperties,
) -> vk::Result {
    match image_format_props(pd, format, ty, tiling, usage) {
        Ok(p) => {
            *out = p;
            vk::Result::SUCCESS
        }
        Err(e) => e,
    }
}

unsafe extern "system" fn get_physical_device_image_format_properties2(
    pd: vk::PhysicalDevice,
    info: *const vk::PhysicalDeviceImageFormatInfo2<'_>,
    out: *mut vk::ImageFormatProperties2<'_>,
) -> vk::Result {
    let i = &*info;
    match image_format_props(pd, i.format, i.ty, i.tiling, i.usage) {
        Ok(p) => {
            (*out).image_format_properties = p;
            vk::Result::SUCCESS
        }
        Err(e) => e,
    }
}

unsafe extern "system" fn get_physical_device_sparse_image_format_properties(
    _pd: vk::PhysicalDevice,
    _format: vk::Format,
    _ty: vk::ImageType,
    _samples: vk::SampleCountFlags,
    _usage: vk::ImageUsageFlags,
    _tiling: vk::ImageTiling,
    count: *mut u32,
    _out: *mut vk::SparseImageFormatProperties,
) {
    *count = 0; // no sparse resources
}

unsafe extern "system" fn get_physical_device_sparse_image_format_properties2(
    _pd: vk::PhysicalDevice,
    _info: *const vk::PhysicalDeviceSparseImageFormatInfo2<'_>,
    count: *mut u32,
    _out: *mut vk::SparseImageFormatProperties2<'_>,
) {
    *count = 0;
}

unsafe extern "system" fn enumerate_device_extension_properties(
    _pd: vk::PhysicalDevice,
    layer: *const c_char,
    count: *mut u32,
    out: *mut vk::ExtensionProperties,
) -> vk::Result {
    if !layer.is_null() {
        return vk::Result::ERROR_LAYER_NOT_PRESENT;
    }
    fill(&device_extensions(), count, out)
}

/// Device extensions. In compat mode (DirectX through DXVK) also the ones DXVK insists on; the
/// driver accepts their calls and skips what the phone can't do.
fn device_extensions() -> Vec<vk::ExtensionProperties> {
    let mut v = vec![extension(vk::KHR_SWAPCHAIN_NAME, 70)];
    if render::compat() {
        v.push(extension(vk::KHR_IMAGE_FORMAT_LIST_NAME, 1));
        v.push(extension(vk::EXT_TRANSFORM_FEEDBACK_NAME, 1));
        v.push(extension(vk::EXT_HOST_QUERY_RESET_NAME, 1));
        v.push(extension(vk::KHR_DRIVER_PROPERTIES_NAME, 1));
    }
    v
}

unsafe extern "system" fn enumerate_device_layer_properties(
    _pd: vk::PhysicalDevice,
    count: *mut u32,
    _out: *mut vk::LayerProperties,
) -> vk::Result {
    *count = 0;
    vk::Result::SUCCESS
}

// ------------------------------------------------------------------ logical device

unsafe extern "system" fn create_device(
    pd: vk::PhysicalDevice,
    info: *const vk::DeviceCreateInfo<'_>,
    _alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Device,
) -> vk::Result {
    let info = &*info;
    let known = device_extensions();
    for i in 0..info.enabled_extension_count as usize {
        let name = CStr::from_ptr(*info.pp_enabled_extension_names.add(i));
        if !known.iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == name) {
            return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
        }
    }
    let phone = phone_of(pd).clone();
    let queue = make_handle(Queue { worker_id: phone.worker_id });
    *out = vk::Device::from_raw(make_handle(Device { phone, queue }) as u64);
    vk::Result::SUCCESS
}

unsafe extern "system" fn destroy_device(device: vk::Device, _alloc: *const vk::AllocationCallbacks<'_>) {
    if device == vk::Device::null() {
        return;
    }
    let d = obj::<Device>(device.as_raw());
    let _ = render::wait_idle();
    let _ = &d.phone;
    free_handle::<Queue>(d.queue as u64);
    free_handle::<Device>(device.as_raw());
}

unsafe extern "system" fn get_device_queue(device: vk::Device, family: u32, index: u32, out: *mut vk::Queue) {
    let d = obj::<Device>(device.as_raw());
    *out = if family == 0 && index == 0 { vk::Queue::from_raw(d.queue as u64) } else { vk::Queue::null() };
}

unsafe extern "system" fn get_device_queue2(device: vk::Device, info: *const vk::DeviceQueueInfo2<'_>, out: *mut vk::Queue) {
    get_device_queue(device, (*info).queue_family_index, (*info).queue_index, out);
}

unsafe extern "system" fn device_wait_idle(_device: vk::Device) -> vk::Result {
    render::wait_idle()
}

unsafe extern "system" fn queue_wait_idle(_queue: vk::Queue) -> vk::Result {
    render::wait_idle()
}
