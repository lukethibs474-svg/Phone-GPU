//! The rest of the Vulkan 1.0/1.1 device API.
//!
//! Real apps (and DXVK, which runs DirectX games on Vulkan) look up every core function when
//! they create a device and crash if one is missing. Anything the phone can't do yet is
//! answered here: state that doesn't change the picture is accepted and ignored, queries read
//! back as zero, events are always "set". Each ignored call is logged once.

use crate::VoidFn;
use ash::vk;
use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::Mutex;

/// Handle value for objects that exist only so the app can carry on (events, query pools...).
pub(crate) const DUMMY: u64 = 0x0D0D_0000;

static WARNED: Mutex<Option<HashSet<&'static str>>> = Mutex::new(None);

fn warn_once(what: &'static str) {
    let mut w = WARNED.lock().unwrap();
    if w.get_or_insert_with(HashSet::new).insert(what) {
        eprintln!("[phonegpu_icd] {what} is not supported on the phone yet; ignoring it");
    }
}

macro_rules! f {
    ($e:expr) => {
        Some(std::mem::transmute::<*const (), VoidFn>($e as *const ()))
    };
}

/// On 32-bit x86 `extern "system"` is stdcall: the callee pops its own arguments, so a stub must
/// declare exactly as many 4-byte argument slots as the real function takes (a 64-bit handle is
/// two slots). Pointers, handles to dispatchable objects, u32 and f32 are one slot each.
macro_rules! stub {
    ($name:ident, $label:expr, $($a:ident),*) => {
        #[allow(unused_variables)]
        pub(crate) unsafe extern "system" fn $name($($a: u32),*) -> vk::Result {
            if let Some(l) = $label {
                warn_once(l);
            }
            vk::Result::SUCCESS
        }
    };
}

// quiet_ok{N}: silently accepted calls with N 4-byte argument slots
stub!(quiet_ok2, None::<&'static str>, a, b);
stub!(quiet_ok3, None::<&'static str>, a, b, c);
stub!(quiet_ok4, None::<&'static str>, a, b, c, d);
stub!(quiet_ok5, None::<&'static str>, a, b, c, d, e);
stub!(quiet_ok11, None::<&'static str>, a, b, c, d, e, f, g, h, i, j, k);
// the vkGetPhysicalDeviceExternal*Properties family: (physical device, info, properties)
pub(crate) use quiet_ok3 as quiet_ok;
// logged-once stubs
stub!(query_begin, Some("timestamps, pipeline statistics and query pauses"), a, b, c, d, e);
stub!(query_end, Some("timestamps, pipeline statistics and query pauses"), a, b, c, d);
stub!(query_indexed_begin, Some("timestamps, pipeline statistics and query pauses"), a, b, c, d, e, f);
stub!(sparse, Some("sparse binding"), a, b, c, d, e);
stub!(xfb_bind, Some("stream output (transform feedback)"), a, b, c, d, e, f);
stub!(xfb_begin_end, Some("stream output (transform feedback)"), a, b, c, d, e);
stub!(xfb_draw, Some("stream output (transform feedback)"), a, b, c, d, e, f, g, h, i);

unsafe extern "system" fn create_dummy(_d: vk::Device, _info: *const c_void, _a: *const c_void, out: *mut u64) -> vk::Result {
    *out = DUMMY;
    vk::Result::SUCCESS
}

unsafe extern "system" fn get_event_status(_d: vk::Device, _e: u64) -> vk::Result {
    vk::Result::EVENT_SET
}

unsafe extern "system" fn get_pipeline_cache_data(_d: vk::Device, _c: u64, size: *mut usize, _data: *mut c_void) -> vk::Result {
    *size = 0;
    vk::Result::SUCCESS
}

unsafe extern "system" fn get_render_area_granularity(_d: vk::Device, _rp: u64, out: *mut vk::Extent2D) {
    *out = vk::Extent2D { width: 1, height: 1 };
}

unsafe extern "system" fn get_descriptor_set_layout_support(
    _d: vk::Device,
    _info: *const c_void,
    out: *mut vk::DescriptorSetLayoutSupport<'_>,
) {
    (*out).supported = vk::TRUE;
}

unsafe extern "system" fn get_peer_memory_features(_d: vk::Device, _h: u32, _l: u32, _r: u32, out: *mut vk::PeerMemoryFeatureFlags) {
    *out = vk::PeerMemoryFeatureFlags::COPY_SRC | vk::PeerMemoryFeatureFlags::COPY_DST;
}

pub(crate) unsafe fn lookup(name: &[u8]) -> Option<VoidFn> {
    match name {
        // dynamic state with no WebGPU effect yet
        b"vkCmdSetLineWidth" | b"vkCmdSetDeviceMask" | b"vkCmdSetDeviceMaskKHR" => f!(quiet_ok2),
        b"vkCmdSetDepthBounds" | b"vkCmdSetStencilCompareMask" | b"vkCmdSetStencilWriteMask" => f!(quiet_ok3),
        b"vkCmdSetDepthBias" => f!(quiet_ok4),
        b"vkCmdBeginQuery" | b"vkCmdResetQueryPool" | b"vkCmdWriteTimestamp" => f!(query_begin),
        b"vkCmdEndQuery" => f!(query_end),
        b"vkCmdSetEvent" | b"vkCmdResetEvent" => f!(quiet_ok4),
        b"vkCmdWaitEvents" => f!(quiet_ok11),
        b"vkQueueBindSparse" => f!(sparse),
        // VK_EXT_transform_feedback (DXVK uses it for D3D10/11 stream output)
        b"vkCmdBindTransformFeedbackBuffersEXT" => f!(xfb_bind),
        b"vkCmdBeginTransformFeedbackEXT" | b"vkCmdEndTransformFeedbackEXT" => f!(xfb_begin_end),
        b"vkCmdDrawIndirectByteCountEXT" => f!(xfb_draw),
        b"vkCmdBeginQueryIndexedEXT" => f!(query_indexed_begin),
        b"vkCmdEndQueryIndexedEXT" => f!(query_begin),
        // objects that only need to exist
        b"vkCreateEvent" | b"vkCreateBufferView" | b"vkCreateSamplerYcbcrConversion"
        | b"vkCreateSamplerYcbcrConversionKHR" => f!(create_dummy),
        b"vkDestroyEvent" | b"vkDestroyBufferView" | b"vkDestroySamplerYcbcrConversion"
        | b"vkDestroySamplerYcbcrConversionKHR" | b"vkTrimCommandPool" | b"vkTrimCommandPoolKHR" => f!(quiet_ok4),
        b"vkSetEvent" | b"vkResetEvent" => f!(quiet_ok3),
        b"vkMergePipelineCaches" | b"vkResetQueryPool" | b"vkResetQueryPoolEXT" => f!(quiet_ok5),
        b"vkGetEventStatus" => f!(get_event_status),
        b"vkGetPipelineCacheData" => f!(get_pipeline_cache_data),
        b"vkGetRenderAreaGranularity" => f!(get_render_area_granularity),
        b"vkGetDescriptorSetLayoutSupport" | b"vkGetDescriptorSetLayoutSupportKHR" => f!(get_descriptor_set_layout_support),
        b"vkGetDeviceGroupPeerMemoryFeatures" | b"vkGetDeviceGroupPeerMemoryFeaturesKHR" => f!(get_peer_memory_features),
        _ => None,
    }
}
