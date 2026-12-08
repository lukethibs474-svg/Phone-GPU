//! What the phone GPU can do, translated from WebGPU limits/features into Vulkan terms.
//!
//! Only things the WebGPU backend can really honour are reported. Features WebGPU lacks
//! (geometry/tessellation shaders, 64-bit floats, linear-tiled images) are reported as
//! unsupported until the emulation layer exists.

use crate::phone::PhoneInfo;
use ash::vk;

pub const API_VERSION: u32 = vk::make_api_version(0, 1, 1, 0);
pub const DRIVER_VERSION: u32 = vk::make_api_version(0, 0, 1, 0);
const APPLE_PCI_VENDOR: u32 = 0x106B;

pub fn properties(p: &PhoneInfo) -> vk::PhysicalDeviceProperties {
    let mut props = vk::PhysicalDeviceProperties {
        api_version: API_VERSION,
        driver_version: DRIVER_VERSION,
        vendor_id: if p.is_iphone { APPLE_PCI_VENDOR } else { 0 },
        device_id: 0x5047_0001,
        // Phones share memory between CPU and GPU, like an integrated GPU.
        device_type: vk::PhysicalDeviceType::INTEGRATED_GPU,
        pipeline_cache_uuid: *b"PhoneGPU-wgpu-01",
        limits: limits(p),
        ..Default::default()
    };
    for (dst, src) in props.device_name.iter_mut().zip(p.name.bytes().take(255)) {
        *dst = src as _;
    }
    props
}

fn limits(p: &PhoneInfo) -> vk::PhysicalDeviceLimits {
    let tex2d = p.limit("maxTextureDimension2D", 8192) as u32;
    let wg_dim = p.limit("maxComputeWorkgroupsPerDimension", 65535) as u32;
    let storage = p.limit("maxStorageBufferBindingSize", 128 << 20).min(u32::MAX as u64) as u32;
    let uniform = p.limit("maxUniformBufferBindingSize", 64 << 10).min(u32::MAX as u64) as u32;
    // One bind group is reserved for emulated push constants.
    let sets = (p.limit("maxBindGroups", 4) as u32).saturating_sub(1).max(1);
    let storage_per_stage = p.limit("maxStorageBuffersPerShaderStage", 8) as u32;
    vk::PhysicalDeviceLimits {
        max_image_dimension1_d: tex2d,
        max_image_dimension2_d: tex2d,
        max_image_dimension3_d: 2048,
        max_image_dimension_cube: tex2d,
        max_image_array_layers: 256,
        max_texel_buffer_elements: 0, // no texel buffers in WebGPU
        max_uniform_buffer_range: uniform,
        max_storage_buffer_range: storage,
        max_push_constants_size: 128, // emulated with a small uniform buffer
        max_memory_allocation_count: 4096,
        max_sampler_allocation_count: 4000,
        buffer_image_granularity: 1,
        max_bound_descriptor_sets: sets,
        max_per_stage_descriptor_samplers: 16,
        max_per_stage_descriptor_uniform_buffers: 12,
        max_per_stage_descriptor_storage_buffers: storage_per_stage,
        max_per_stage_descriptor_sampled_images: 16,
        max_per_stage_descriptor_storage_images: 4,
        max_per_stage_descriptor_input_attachments: 0,
        max_per_stage_resources: 64,
        max_descriptor_set_samplers: 16 * sets,
        max_descriptor_set_uniform_buffers: 12 * sets,
        max_descriptor_set_uniform_buffers_dynamic: 8,
        max_descriptor_set_storage_buffers: storage_per_stage * sets,
        max_descriptor_set_storage_buffers_dynamic: 4,
        max_descriptor_set_sampled_images: 16 * sets,
        max_descriptor_set_storage_images: 4 * sets,
        max_vertex_input_attributes: 16,
        max_vertex_input_bindings: 8,
        max_vertex_input_attribute_offset: 2047,
        max_vertex_input_binding_stride: 2048,
        max_vertex_output_components: 64,
        max_fragment_input_components: 64,
        max_fragment_output_attachments: 8,
        max_fragment_combined_output_resources: 16,
        max_compute_shared_memory_size: p.limit("maxComputeWorkgroupStorageSize", 16384) as u32,
        max_compute_work_group_count: [wg_dim; 3],
        max_compute_work_group_invocations: p.limit("maxComputeInvocationsPerWorkgroup", 256) as u32,
        max_compute_work_group_size: [
            p.limit("maxComputeWorkgroupSizeX", 256) as u32,
            p.limit("maxComputeWorkgroupSizeY", 256) as u32,
            p.limit("maxComputeWorkgroupSizeZ", 64) as u32,
        ],
        sub_pixel_precision_bits: 4,
        sub_texel_precision_bits: 4,
        mipmap_precision_bits: 4,
        max_draw_indexed_index_value: u32::MAX,
        max_draw_indirect_count: 1,
        max_sampler_lod_bias: 0.0,
        max_sampler_anisotropy: 16.0,
        max_viewports: 1,
        max_viewport_dimensions: [tex2d, tex2d],
        viewport_bounds_range: [-2.0 * tex2d as f32, 2.0 * tex2d as f32 - 1.0],
        min_memory_map_alignment: 64,
        min_texel_buffer_offset_alignment: 256,
        min_uniform_buffer_offset_alignment: 256,
        min_storage_buffer_offset_alignment: 256,
        max_texel_offset: 7,
        min_texel_offset: -8,
        max_framebuffer_width: tex2d,
        max_framebuffer_height: tex2d,
        max_framebuffer_layers: 1,
        framebuffer_color_sample_counts: vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4,
        framebuffer_depth_sample_counts: vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4,
        framebuffer_stencil_sample_counts: vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4,
        framebuffer_no_attachments_sample_counts: vk::SampleCountFlags::TYPE_1,
        max_color_attachments: 8,
        sampled_image_color_sample_counts: vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4,
        sampled_image_integer_sample_counts: vk::SampleCountFlags::TYPE_1,
        sampled_image_depth_sample_counts: vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4,
        sampled_image_stencil_sample_counts: vk::SampleCountFlags::TYPE_1,
        storage_image_sample_counts: vk::SampleCountFlags::TYPE_1,
        max_sample_mask_words: 1,
        timestamp_compute_and_graphics: vk::FALSE,
        timestamp_period: 1.0,
        max_clip_distances: 0,
        max_cull_distances: 0,
        max_combined_clip_and_cull_distances: 0,
        discrete_queue_priorities: 2,
        point_size_range: [1.0, 1.0],
        line_width_range: [1.0, 1.0],
        point_size_granularity: 0.0,
        line_width_granularity: 0.0,
        strict_lines: vk::FALSE,
        standard_sample_locations: vk::TRUE,
        optimal_buffer_copy_offset_alignment: 256,
        optimal_buffer_copy_row_pitch_alignment: 256,
        non_coherent_atom_size: 256,
        ..Default::default()
    }
}

pub fn features(p: &PhoneInfo) -> vk::PhysicalDeviceFeatures {
    let b = |x: bool| if x { vk::TRUE } else { vk::FALSE };
    let mut f = vk::PhysicalDeviceFeatures {
        robust_buffer_access: vk::TRUE,
        full_draw_index_uint32: vk::TRUE,
        image_cube_array: vk::TRUE,
        independent_blend: vk::TRUE,
        sample_rate_shading: vk::TRUE,
        dual_src_blend: b(p.has("dual-source-blending")),
        draw_indirect_first_instance: b(p.has("indirect-first-instance")),
        depth_clamp: b(p.has("depth-clip-control")),
        sampler_anisotropy: vk::TRUE,
        texture_compression_etc2: b(p.has("texture-compression-etc2")),
        texture_compression_astc_ldr: b(p.has("texture-compression-astc")),
        texture_compression_bc: b(p.has("texture-compression-bc")),
        fragment_stores_and_atomics: vk::TRUE,
        shader_storage_image_extended_formats: vk::FALSE,
        shader_clip_distance: b(p.has("clip-distances")),
        ..Default::default()
    };
    if crate::render::compat() {
        // DirectX-on-Vulkan (DXVK) refuses to start without these. The driver accepts the
        // calls; work the phone can't do yet is skipped (see render.rs / stubs.rs).
        let t = vk::TRUE;
        f.geometry_shader = t;
        f.tessellation_shader = t;
        f.depth_clamp = t;
        f.depth_bias_clamp = t;
        f.fill_mode_non_solid = t;
        f.depth_bounds = t;
        f.multi_viewport = t;
        f.multi_draw_indirect = t;
        f.draw_indirect_first_instance = t;
        f.occlusion_query_precise = t;
        f.pipeline_statistics_query = t;
        f.vertex_pipeline_stores_and_atomics = t;
        f.fragment_stores_and_atomics = t;
        f.shader_image_gather_extended = t;
        f.shader_storage_image_extended_formats = t;
        f.shader_storage_image_write_without_format = t;
        f.shader_storage_image_read_without_format = t;
        f.shader_clip_distance = t;
        f.shader_cull_distance = t;
        f.texture_compression_bc = t;
        f.dual_src_blend = t;
        f.logic_op = t;
        f.variable_multisample_rate = t;
        f.inherited_queries = t;
        f.shader_uniform_buffer_array_dynamic_indexing = t;
        f.shader_sampled_image_array_dynamic_indexing = t;
        f.shader_storage_buffer_array_dynamic_indexing = t;
        f.shader_storage_image_array_dynamic_indexing = t;
    }
    f
}

pub fn memory_properties(p: &PhoneInfo) -> vk::PhysicalDeviceMemoryProperties {
    // Unified memory: one heap, visible to both sides. The driver keeps a CPU-side mirror
    // and syncs it to the phone on flush/submit.
    let heap = (p.limit("maxBufferSize", 1 << 30) * 4).min(8 << 30);
    let mut m = vk::PhysicalDeviceMemoryProperties { memory_type_count: 2, memory_heap_count: 1, ..Default::default() };
    m.memory_heaps[0] = vk::MemoryHeap { size: heap, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
    m.memory_types[0] = vk::MemoryType {
        property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL,
        heap_index: 0,
    };
    m.memory_types[1] = vk::MemoryType {
        property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT,
        heap_index: 0,
    };
    m
}

pub fn queue_family() -> vk::QueueFamilyProperties {
    vk::QueueFamilyProperties {
        queue_flags: vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER,
        queue_count: 1,
        timestamp_valid_bits: 0,
        min_image_transfer_granularity: vk::Extent3D { width: 1, height: 1, depth: 1 },
    }
}

/// Optimal-tiling and buffer features for a format, or None if WebGPU has no equivalent.
pub fn format_features(p: &PhoneInfo, f: vk::Format) -> Option<(vk::FormatFeatureFlags, vk::FormatFeatureFlags)> {
    use vk::Format as F;
    use vk::FormatFeatureFlags as FF;
    let xfer = FF::TRANSFER_SRC | FF::TRANSFER_DST;
    let sampled = FF::SAMPLED_IMAGE | xfer | FF::BLIT_SRC;
    let filter = FF::SAMPLED_IMAGE_FILTER_LINEAR;
    let color = FF::COLOR_ATTACHMENT | FF::COLOR_ATTACHMENT_BLEND | FF::BLIT_DST;
    let storage = FF::STORAGE_IMAGE;
    let vertex = FF::VERTEX_BUFFER;
    let depth = FF::DEPTH_STENCIL_ATTACHMENT | FF::SAMPLED_IMAGE | xfer;

    let r = match f {
        F::R8G8B8A8_UNORM => (sampled | filter | color | storage, vertex),
        F::R8G8B8A8_SRGB | F::B8G8R8A8_SRGB => (sampled | filter | color, FF::empty()),
        F::B8G8R8A8_UNORM => (sampled | filter | color | storage, FF::empty()),
        F::R8_UNORM | F::R8G8_UNORM | F::A2B10G10R10_UNORM_PACK32 => (sampled | filter | color | storage, vertex),
        F::R8_UINT | F::R8_SINT | F::R8G8_UINT | F::R8G8_SINT | F::R16_UINT | F::R16_SINT | F::R16G16_UINT | F::R16G16_SINT
        | F::R16G16B16A16_UINT | F::R16G16B16A16_SINT => (sampled | color | storage, vertex),
        F::R8_SNORM | F::R8G8_SNORM => (sampled | filter, vertex),
        F::R8G8B8A8_SNORM => (sampled | filter, vertex),
        F::R8G8B8A8_UINT | F::R8G8B8A8_SINT => (sampled | color | storage, vertex),
        F::R16_SFLOAT | F::R16G16_SFLOAT => (sampled | filter | color | storage, vertex),
        F::R16G16B16A16_SFLOAT => (sampled | filter | color | storage, vertex),
        F::B10G11R11_UFLOAT_PACK32 => (sampled | filter | color | storage, FF::empty()),
        F::E5B9G9R9_UFLOAT_PACK32 => (sampled | filter, FF::empty()),
        F::R32_SFLOAT | F::R32G32_SFLOAT | F::R32G32B32A32_SFLOAT => {
            let f32f = if p.has("float32-filterable") { filter } else { FF::empty() };
            (sampled | f32f | color | storage, vertex)
        }
        F::R32G32B32_SFLOAT => (FF::empty(), vertex),
        F::R32_UINT | F::R32_SINT | F::R32G32_UINT | F::R32G32B32A32_UINT | F::R32G32B32A32_SINT => {
            (sampled | color | storage, vertex)
        }
        // 16-bit normalized formats: native with WebGPU's texture-formats-tier1, otherwise the
        // phone stores them as 16-bit float (fine for render targets, which is what games use them for).
        F::R16_UNORM | F::R16G16_UNORM | F::R16G16B16A16_UNORM | F::R16_SNORM | F::R16G16_SNORM | F::R16G16B16A16_SNORM => {
            (sampled | filter | color | storage, vertex)
        }
        F::D16_UNORM | F::D32_SFLOAT | F::D24_UNORM_S8_UINT => (depth | filter, FF::empty()),
        F::D32_SFLOAT_S8_UINT if p.has("depth32float-stencil8") => (depth, FF::empty()),
        F::S8_UINT => (FF::DEPTH_STENCIL_ATTACHMENT | xfer, FF::empty()),
        // BC1-3 are decoded to RGBA by the driver, so they work on any phone.
        F::BC1_RGB_UNORM_BLOCK | F::BC1_RGB_SRGB_BLOCK | F::BC1_RGBA_UNORM_BLOCK | F::BC1_RGBA_SRGB_BLOCK
        | F::BC2_UNORM_BLOCK | F::BC2_SRGB_BLOCK | F::BC3_UNORM_BLOCK | F::BC3_SRGB_BLOCK => (sampled | filter, FF::empty()),
        F::BC4_UNORM_BLOCK | F::BC5_UNORM_BLOCK
        | F::BC6H_UFLOAT_BLOCK | F::BC7_UNORM_BLOCK | F::BC7_SRGB_BLOCK
            if p.has("texture-compression-bc") => (sampled | filter, FF::empty()),
        F::ETC2_R8G8B8_UNORM_BLOCK | F::ETC2_R8G8B8_SRGB_BLOCK | F::ETC2_R8G8B8A8_UNORM_BLOCK
        | F::ETC2_R8G8B8A8_SRGB_BLOCK if p.has("texture-compression-etc2") => (sampled | filter, FF::empty()),
        F::ASTC_4X4_UNORM_BLOCK | F::ASTC_4X4_SRGB_BLOCK if p.has("texture-compression-astc") => {
            (sampled | filter, FF::empty())
        }
        _ => return None,
    };
    Some(r)
}
