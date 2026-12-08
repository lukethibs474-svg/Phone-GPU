//! Drawing: shaders, pipelines, render passes, command buffers and queue submit.
//!
//! Vulkan commands are recorded into a list on the laptop. At vkQueueSubmit the list becomes
//! one "render" job: SPIR-V shaders already translated to WGSL (naga), pipeline descriptions
//! and an op list. The phone replays it with WebGPU and sends back any image the app copied
//! into a buffer, which we write into that buffer's memory.
//!
//! Covered so far: one color attachment per pass, vertex-index driven draws (no vertex
//! buffers / descriptor sets yet), clears, image-to-buffer readback. Everything else a game
//! needs builds on this same path.

use crate::resources::{alive, boxed, free, get, Buffer, Image, Memory};
use crate::{free_handle, make_handle, obj, Queue, VoidFn};
use ash::vk::{self, Handle};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_void, CStr};
use std::sync::{Arc, Mutex};

/// Images destroyed by the app; the phone frees its copies at the next job.
pub(crate) static RELEASED: Mutex<Vec<String>> = Mutex::new(Vec::new());

// ------------------------------------------------------------------ objects

struct ShaderModule {
    spirv: Arc<Vec<u8>>,
    hash: u64,
}

#[derive(Clone, Copy)]
struct AttDesc {
    format: vk::Format,
    clear: bool,         // load op is CLEAR (colour, or depth for a depth attachment)
    stencil_clear: bool, // stencil load op is CLEAR
}

struct Subpass {
    colors: Vec<Option<usize>>,   // attachment index for each colour slot
    resolves: Vec<Option<usize>>, // multisample resolve target for each colour slot
    depth: Option<usize>,
}

struct RenderPass {
    atts: Vec<AttDesc>,
    subpasses: Vec<Subpass>,
}

struct ImageView {
    image: u64,
    base_mip: u32,
    mips: u32,
    base_layer: u32,
    layers: u32,
    /// Component swizzle as 4 chars from "rgba01" (None = identity). DXVK uses it for D3D's A8
    /// format (text!), formats without alpha (alpha = 1) and a few others.
    swizzle: Option<String>,
    /// The view's own format (D3D SRVs often read an RGBA8 texture as sRGB, which decodes it).
    format: vk::Format,
}

fn swizzle_of(c: vk::ComponentMapping) -> Option<String> {
    use vk::ComponentSwizzle as S;
    let one = |s: S, own: char| match s {
        S::ZERO => '0',
        S::ONE => '1',
        S::R => 'r',
        S::G => 'g',
        S::B => 'b',
        S::A => 'a',
        _ => own, // IDENTITY
    };
    let sw: String = [one(c.r, 'r'), one(c.g, 'g'), one(c.b, 'b'), one(c.a, 'a')].iter().collect();
    (sw != "rgba").then_some(sw)
}

struct Framebuffer {
    views: Vec<u64>,
}

#[derive(Clone, Copy)]
struct LayoutBinding {
    binding: u32,
    ty: vk::DescriptorType,
    visibility: u32, // WebGPU: 1 vertex, 2 fragment
}

struct LayoutData {
    id: u64,
    sets: Vec<Vec<LayoutBinding>>,
    push_size: u32,
}

/// Bind group index reserved for emulated push constants (WebGPU has no push constants).
pub(crate) const PUSH_SET: usize = 3;
static NEXT_LAYOUT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

struct SetLayout {
    bindings: Vec<LayoutBinding>,
    /// Samplers fixed in the layout (pImmutableSamplers): binding -> sampler description.
    immutable: Vec<(u32, Value)>,
}

enum Entry {
    Buffer { buffer: u64, offset: u64, range: u64 },
    Image { view: u64 },
    Sampler { desc: Value },
}

struct DescriptorSet {
    bindings: Vec<LayoutBinding>,
    entries: HashMap<u32, Entry>,
}

struct Sampler {
    desc: Value,
}

struct Pipeline {
    /// Compute pipelines keep their (WGSL, entry point) here; the graphics fields stay empty.
    compute: Option<(String, String)>,
    bindings: Value,
    vs_module: Option<(Arc<Vec<u8>>, u64, Vec<(u32, u32)>)>,
    /// The vertex shader without the Y flip, for apps that flip with a negative viewport height.
    vs_noflip: std::sync::OnceLock<Option<String>>,
    viewport: Option<vk::Viewport>,
    scissor: Option<vk::Rect2D>,
    layout: Option<Arc<LayoutData>>,
    vs_wgsl: String,
    vs_entry: String,
    fs_wgsl: String, // empty: no fragment stage (depth-only pipelines)
    fs_entry: String,
    /// One entry per colour slot of the subpass: {format, mask, blend?} or null.
    targets: Value,
    topology: &'static str,
    cull: &'static str,
    front_face: &'static str,
    vertex_buffers: Value,
    depth: Value,
    stencil_ref: Option<u32>,
    blend_const: Option<[f32; 4]>,
    /// Geometry shader emulation (gs.rs): (vertex compute WGSL, geometry compute WGSL, settings).
    gs: Option<(String, String, Value)>,
    /// The fragment shader's input interpolation, which the vertex outputs must repeat.
    fs_interp: Vec<(u32, String)>,
}

impl Pipeline {
    fn empty() -> Pipeline {
        Pipeline {
            compute: None,
            bindings: json!({}),
            vs_module: None,
            vs_noflip: std::sync::OnceLock::new(),
            viewport: None,
            scissor: None,
            layout: None,
            vs_wgsl: String::new(),
            vs_entry: String::new(),
            fs_wgsl: String::new(),
            fs_entry: String::new(),
            targets: json!([]),
            topology: "triangle-list",
            cull: "none",
            front_face: "ccw",
            vertex_buffers: json!([]),
            depth: Value::Null,
            stencil_ref: None,
            blend_const: None,
            gs: None,
            fs_interp: vec![],
        }
    }
}

/// (colour, depth, stencil) clear values for one attachment.
type ClearVal = ([f32; 4], f32, u32);

/// A range of mip levels and array layers. A count of u32::MAX means "all the rest".
#[derive(Clone, Copy)]
struct SubRange {
    base_mip: u32,
    mips: u32,
    base_layer: u32,
    layers: u32,
}

#[derive(Clone, Copy)]
struct CopyRegion {
    src_mip: u32,
    src_layer: u32,
    src: [u32; 3],
    dst_mip: u32,
    dst_layer: u32,
    dst: [u32; 3],
    size: [u32; 3],
    layers: u32,
}

#[derive(Clone, Copy)]
struct BufImage {
    buffer_offset: u64,
    row_length: u32,
    image_height: u32,
    mip: u32,
    layer: u32,
    layers: u32,
    offset: [u32; 3],
    extent: [u32; 3],
}

#[derive(Clone, Copy)]
struct BlitRegion {
    src_mip: u32,
    src_layer: u32,
    src: [[i32; 2]; 2],
    dst_mip: u32,
    dst_layer: u32,
    dst: [[i32; 2]; 2],
    layers: u32,
}

#[derive(Clone)]
enum Cmd {
    BeginPass { rp: u64, fb: u64, clears: Vec<ClearVal> },
    NextSubpass,
    EndPass,
    ClearAttachments { colors: Vec<(u32, [f32; 4])>, depth: Option<f32>, stencil: Option<u32> },
    BindPipeline(u64),
    BindComputePipeline(u64),
    Draw { vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32 },
    DrawIndexed { index_count: u32, instance_count: u32, first_index: u32, vertex_offset: i32, first_instance: u32 },
    DrawIndirect { buffer: u64, offset: u64, count: u32, stride: u32, indexed: bool },
    Dispatch { x: u32, y: u32, z: u32 },
    DispatchIndirect { buffer: u64, offset: u64 },
    SetViewport(vk::Viewport),
    SetScissor(vk::Rect2D),
    SetBlendConstants([f32; 4]),
    SetStencilReference(u32),
    PushConstants { offset: u32, data: Vec<u8> },
    CopyBuffer { src: u64, dst: u64, regions: Vec<(u64, u64, u64)> },
    FillBuffer { dst: u64, offset: u64, size: u64, value: u32 },
    UpdateBuffer { dst: u64, offset: u64, data: Vec<u8> },
    ClearImage { image: u64, color: [f32; 4], range: SubRange },
    ClearDepthImage { image: u64, depth: Option<f32>, stencil: Option<u32>, range: SubRange },
    CopyImage { src: u64, dst: u64, regions: Vec<CopyRegion> },
    BlitImage { src: u64, dst: u64, regions: Vec<BlitRegion>, linear: bool },
    BindSets { compute: bool, layout: Arc<LayoutData>, first: u32, sets: Vec<u64>, dynamic: Vec<u32> },
    CopyBufferToImage { buffer: u64, image: u64, regions: Vec<BufImage> },
    CopyImageToBuffer { image: u64, buffer: u64, regions: Vec<BufImage> },
    BindVertex { first: u32, items: Vec<(u64, u64)> },
    BindIndex { buffer: u64, offset: u64, u32: bool },
    CopyQueryResults { pool: u64, #[allow(dead_code)] first: u32, count: u32, buffer: u64, offset: u64, stride: u64, flags: vk::QueryResultFlags },
}

pub(crate) struct CommandBuffer {
    cmds: Vec<Cmd>,
}

struct Fence {
    signaled: bool,
}

// ------------------------------------------------------------------ lookup

macro_rules! f {
    ($e:expr) => {
        Some(std::mem::transmute::<*const (), VoidFn>($e as *const ()))
    };
}

pub(crate) unsafe fn lookup(name: &[u8]) -> Option<VoidFn> {
    match name {
        b"vkCreateShaderModule" => f!(create_shader_module),
        b"vkDestroyShaderModule" => f!(destroy_obj::<ShaderModule>),
        b"vkCreatePipelineLayout" => f!(create_pipeline_layout),
        b"vkDestroyPipelineLayout" => f!(destroy_obj::<Arc<LayoutData>>),
        b"vkCreateDescriptorSetLayout" => f!(create_set_layout),
        b"vkDestroyDescriptorSetLayout" => f!(destroy_obj::<SetLayout>),
        b"vkCreateDescriptorPool" => f!(create_descriptor_pool),
        b"vkDestroyDescriptorPool" => f!(destroy_nothing),
        b"vkResetDescriptorPool" => f!(reset_descriptor_pool),
        b"vkAllocateDescriptorSets" => f!(allocate_descriptor_sets),
        b"vkFreeDescriptorSets" => f!(free_descriptor_sets),
        b"vkUpdateDescriptorSets" => f!(update_descriptor_sets),
        b"vkCreateSampler" => f!(create_sampler),
        b"vkDestroySampler" => f!(destroy_obj::<Sampler>),
        b"vkCmdBindDescriptorSets" => f!(cmd_bind_descriptor_sets),
        b"vkCmdCopyBufferToImage" => f!(cmd_copy_buffer_to_image),
        b"vkCreatePipelineCache" => f!(create_pipeline_cache),
        b"vkDestroyPipelineCache" => f!(destroy_nothing),
        b"vkCreateRenderPass" => f!(create_render_pass),
        b"vkDestroyRenderPass" => f!(destroy_obj::<RenderPass>),
        b"vkCreateImageView" => f!(create_image_view),
        b"vkDestroyImageView" => f!(destroy_obj::<ImageView>),
        b"vkCreateFramebuffer" => f!(create_framebuffer),
        b"vkDestroyFramebuffer" => f!(destroy_obj::<Framebuffer>),
        b"vkCreateGraphicsPipelines" => f!(create_graphics_pipelines),
        b"vkCreateComputePipelines" => f!(create_compute_pipelines),
        b"vkCreateQueryPool" => f!(create_query_pool),
        b"vkDestroyQueryPool" => f!(destroy_obj::<QueryPool>),
        b"vkGetQueryPoolResults" => f!(get_query_pool_results),
        b"vkCmdCopyQueryPoolResults" => f!(cmd_copy_query_pool_results),
        b"vkCmdNextSubpass" => f!(cmd_next_subpass),
        b"vkCmdExecuteCommands" => f!(cmd_execute_commands),
        b"vkCmdDrawIndirect" => f!(cmd_draw_indirect),
        b"vkCmdDrawIndexedIndirect" => f!(cmd_draw_indexed_indirect),
        b"vkCmdDispatch" => f!(cmd_dispatch),
        b"vkCmdDispatchBase" | b"vkCmdDispatchBaseKHR" => f!(cmd_dispatch_base),
        b"vkCmdDispatchIndirect" => f!(cmd_dispatch_indirect),
        b"vkCmdClearDepthStencilImage" => f!(cmd_clear_depth_stencil_image),
        b"vkCmdResolveImage" => f!(cmd_resolve_image),
        b"vkCmdSetBlendConstants" => f!(cmd_set_blend_constants),
        b"vkCmdSetStencilReference" => f!(cmd_set_stencil_reference),
        b"vkDestroyPipeline" => f!(destroy_pipeline),
        b"vkCreateDescriptorUpdateTemplate" | b"vkCreateDescriptorUpdateTemplateKHR" => f!(create_update_template),
        b"vkDestroyDescriptorUpdateTemplate" | b"vkDestroyDescriptorUpdateTemplateKHR" => f!(destroy_obj::<UpdateTemplate>),
        b"vkUpdateDescriptorSetWithTemplate" | b"vkUpdateDescriptorSetWithTemplateKHR" => f!(update_with_template),
        b"vkCreateCommandPool" => f!(create_command_pool),
        b"vkDestroyCommandPool" => f!(destroy_nothing),
        b"vkResetCommandPool" => f!(reset_command_pool),
        b"vkAllocateCommandBuffers" => f!(allocate_command_buffers),
        b"vkFreeCommandBuffers" => f!(free_command_buffers),
        b"vkBeginCommandBuffer" => f!(begin_command_buffer),
        b"vkEndCommandBuffer" => f!(end_command_buffer),
        b"vkResetCommandBuffer" => f!(reset_command_buffer),
        b"vkCmdBeginRenderPass" => f!(cmd_begin_render_pass),
        b"vkCmdEndRenderPass" => f!(cmd_end_render_pass),
        b"vkCmdBindPipeline" => f!(cmd_bind_pipeline),
        b"vkCmdDraw" => f!(cmd_draw),
        b"vkCmdBindVertexBuffers" => f!(cmd_bind_vertex_buffers),
        b"vkCmdBindIndexBuffer" => f!(cmd_bind_index_buffer),
        b"vkCmdDrawIndexed" => f!(cmd_draw_indexed),
        b"vkCmdCopyImageToBuffer" => f!(cmd_copy_image_to_buffer),
        b"vkCmdPipelineBarrier" => f!(cmd_pipeline_barrier),
        b"vkCmdSetViewport" => f!(cmd_set_viewport),
        b"vkCmdPushConstants" => f!(cmd_push_constants),
        b"vkCmdCopyBuffer" => f!(cmd_copy_buffer),
        b"vkCmdFillBuffer" => f!(cmd_fill_buffer),
        b"vkCmdUpdateBuffer" => f!(cmd_update_buffer),
        b"vkCmdClearColorImage" => f!(cmd_clear_color_image),
        b"vkCmdCopyImage" => f!(cmd_copy_image),
        b"vkCmdBlitImage" => f!(cmd_blit_image),
        b"vkCmdClearAttachments" => f!(cmd_clear_attachments),
        b"vkCmdSetScissor" => f!(cmd_set_scissor),
        b"vkCreateFence" => f!(create_fence),
        b"vkDestroyFence" => f!(destroy_obj::<Fence>),
        b"vkResetFences" => f!(reset_fences),
        b"vkGetFenceStatus" => f!(get_fence_status),
        b"vkWaitForFences" => f!(wait_for_fences),
        b"vkCreateSemaphore" => f!(create_semaphore),
        b"vkDestroySemaphore" => f!(destroy_nothing),
        b"vkQueueSubmit" => f!(queue_submit),
        _ => crate::stubs::lookup(name),
    }
}

unsafe extern "system" fn destroy_obj<T: 'static>(_d: vk::Device, h: u64, _a: *const vk::AllocationCallbacks<'_>) {
    free::<T>(h);
}
unsafe extern "system" fn destroy_pipeline(_d: vk::Device, h: u64, _a: *const vk::AllocationCallbacks<'_>) {
    if h != crate::stubs::DUMMY {
        forget_defs(&[format!("p{h}"), format!("p{h}n"), format!("pc{h}"), format!("s{h}f"), format!("s{h}g")]);
        free::<Pipeline>(h);
    }
}
unsafe extern "system" fn destroy_nothing(_d: vk::Device, _h: u64, _a: *const vk::AllocationCallbacks<'_>) {}

/// Compatibility mode (set by the launcher for DirectX games): anything the phone can't do yet
/// is skipped instead of failing, so the app keeps running and draws what it can.
pub(crate) fn compat() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("PHONEGPU_COMPAT").map(|v| v != "0").unwrap_or(false))
}

fn supported_descriptor(t: vk::DescriptorType) -> bool {
    use vk::DescriptorType as T;
    matches!(
        t,
        T::UNIFORM_BUFFER | T::UNIFORM_BUFFER_DYNAMIC | T::STORAGE_BUFFER | T::STORAGE_BUFFER_DYNAMIC | T::SAMPLED_IMAGE | T::STORAGE_IMAGE | T::SAMPLER
    )
}

/// What the phone calls a binding of this Vulkan type.
fn layout_kind(t: vk::DescriptorType) -> &'static str {
    use vk::DescriptorType as T;
    match t {
        T::SAMPLED_IMAGE => "texture",
        T::SAMPLER => "sampler",
        T::STORAGE_BUFFER | T::STORAGE_BUFFER_DYNAMIC => "storage",
        T::STORAGE_IMAGE => "storageTexture",
        _ => "uniform",
    }
}

/// A slice from a Vulkan pointer + count, tolerating null pointers with a zero count.
unsafe fn sl<'a, T>(p: *const T, n: u32) -> &'a [T] {
    if n == 0 || p.is_null() { &[] } else { std::slice::from_raw_parts(p, n as usize) }
}

fn log(msg: &str) {
    eprintln!("[phonegpu_icd] {msg}");
}

// ------------------------------------------------------------------ shaders

/// WebGPU has no base-vertex / base-instance / draw-index inputs. DXVK reads them to turn
/// Vulkan's instance index back into D3D's; with no instance offset they are 0.
fn zero_draw_parameters(module: &mut naga::Module) {
    use naga::{Binding, BuiltIn, Expression, Literal, ScalarKind, TypeInner};
    let types = module.types.clone();
    for ep in module.entry_points.iter_mut() {
        let f = &mut ep.function;
        let mut drop: Vec<usize> = vec![];
        for (i, a) in f.arguments.iter().enumerate() {
            if matches!(a.binding, Some(Binding::BuiltIn(BuiltIn::BaseInstance | BuiltIn::BaseVertex | BuiltIn::DrawID))) {
                drop.push(i);
            }
        }
        if drop.is_empty() {
            continue;
        }
        let zero_of = |i: usize| match types[f.arguments[i].ty].inner {
            TypeInner::Scalar(sc) if sc.kind == ScalarKind::Sint => Literal::I32(0),
            _ => Literal::U32(0),
        };
        let zeros: Vec<(usize, Literal)> = drop.iter().map(|&i| (i, zero_of(i))).collect();
        for (_, e) in f.expressions.iter_mut() {
            if let Expression::FunctionArgument(k) = *e {
                let k = k as usize;
                if let Some((_, lit)) = zeros.iter().find(|(i, _)| *i == k) {
                    *e = Expression::Literal(*lit);
                } else {
                    let shift = drop.iter().filter(|&&d| d < k).count();
                    *e = Expression::FunctionArgument((k - shift) as u32);
                }
            }
        }
        for &i in drop.iter().rev() {
            f.arguments.remove(i);
        }
    }
}

/// Vertex positions are computed the same way in every shader that computes them the same way
/// (WGSL @invariant). Games draw a depth pre-pass and then the colour pass with depth test EQUAL
/// (Unity URP's depth priming); without this, the phone's compiler may round a long position
/// calculation (wind-swayed grass, skinned meshes) differently in the two shaders, and the colour
/// pass then fails the depth test almost everywhere: the object vanishes.
pub(crate) fn invariant_position(module: &mut naga::Module) {
    use naga::{Binding, BuiltIn, ShaderStage, TypeInner};
    let mark = |b: &mut Option<Binding>| {
        if let Some(Binding::BuiltIn(BuiltIn::Position { invariant })) = b {
            *invariant = true;
        }
    };
    let mut structs = vec![];
    for ep in module.entry_points.iter_mut() {
        if ep.stage != ShaderStage::Vertex {
            continue;
        }
        if let Some(r) = ep.function.result.as_mut() {
            mark(&mut r.binding);
            structs.push(r.ty);
        }
    }
    for ty in structs {
        let mut t = module.types[ty].clone();
        if let TypeInner::Struct { members, .. } = &mut t.inner {
            let mut changed = false;
            for m in members.iter_mut() {
                if matches!(m.binding, Some(Binding::BuiltIn(BuiltIn::Position { invariant: false }))) {
                    mark(&mut m.binding);
                    changed = true;
                }
            }
            if changed {
                module.types.replace(ty, t);
            }
        }
    }
}

/// WGSL has no isNan(); x != x is true exactly for NaN.
pub(crate) fn replace_isnan(module: &mut naga::Module) {
    use naga::{BinaryOperator, Expression, RelationalFunction};
    let fix = |f: &mut naga::Function| {
        for (_, e) in f.expressions.iter_mut() {
            if let Expression::Relational { fun: RelationalFunction::IsNan, argument } = *e {
                *e = Expression::Binary { op: BinaryOperator::NotEqual, left: argument, right: argument };
            }
        }
    };
    for (_, f) in module.functions.iter_mut() {
        fix(f);
    }
    for ep in module.entry_points.iter_mut() {
        fix(&mut ep.function);
    }
}

type SpecKey = (u64, bool, Vec<(u32, u32)>, String);
type Translated = Result<(String, Value), String>;
static TRANSLATED: Mutex<Option<HashMap<SpecKey, Translated>>> = Mutex::new(None);

fn storage_format(f: naga::StorageFormat) -> &'static str {
    use naga::StorageFormat as S;
    match f {
        S::R8Unorm => "r8unorm", S::R8Snorm => "r8snorm", S::R8Uint => "r8uint", S::R8Sint => "r8sint",
        S::R16Uint => "r16uint", S::R16Sint => "r16sint", S::R16Float => "r16float",
        S::Rg8Unorm => "rg8unorm", S::Rg8Snorm => "rg8snorm", S::Rg8Uint => "rg8uint", S::Rg8Sint => "rg8sint",
        S::R32Uint => "r32uint", S::R32Sint => "r32sint", S::R32Float => "r32float",
        S::Rg16Uint => "rg16uint", S::Rg16Sint => "rg16sint", S::Rg16Float => "rg16float",
        S::Rgba8Unorm => "rgba8unorm", S::Rgba8Snorm => "rgba8snorm", S::Rgba8Uint => "rgba8uint", S::Rgba8Sint => "rgba8sint",
        S::Bgra8Unorm => "bgra8unorm",
        S::Rgb10a2Uint => "rgb10a2uint", S::Rgb10a2Unorm => "rgb10a2unorm", S::Rg11b10Ufloat => "rg11b10ufloat",
        S::R64Uint => "r64uint",
        S::Rg32Uint => "rg32uint", S::Rg32Sint => "rg32sint", S::Rg32Float => "rg32float",
        S::Rgba16Uint => "rgba16uint", S::Rgba16Sint => "rgba16sint", S::Rgba16Float => "rgba16float",
        S::Rgba32Uint => "rgba32uint", S::Rgba32Sint => "rgba32sint", S::Rgba32Float => "rgba32float",
        S::R16Unorm => "r16unorm", S::R16Snorm => "r16snorm", S::Rg16Unorm => "rg16unorm", S::Rg16Snorm => "rg16snorm",
        S::Rgba16Unorm => "rgba16unorm", S::Rgba16Snorm => "rgba16snorm",
    }
}

/// What WebGPU's bind group layouts need but Vulkan's descriptor layouts don't say: each
/// texture's view dimension and sample type, which samplers compare, whether a storage buffer is
/// written, and each storage image's format and access.
/// {"textures": {"set:binding": [dim, sampleType]}, "samplers": {"set:binding": "comparison"},
///  "buffers": {"set:binding": "storage" | "read-only-storage"},
///  "storage": {"set:binding": [dim, format, access]}, "outputs": bool}
pub(crate) fn binding_types(module: &naga::Module) -> Value {
    use naga::{AddressSpace, ImageClass, ImageDimension as D, ScalarKind, StorageAccess, TypeInner};
    let (mut textures, mut samplers, mut buffers, mut storage) =
        (serde_json::Map::new(), serde_json::Map::new(), serde_json::Map::new(), serde_json::Map::new());
    for (_, g) in module.global_variables.iter() {
        let Some(rb) = &g.binding else { continue };
        let key = format!("{}:{}", rb.group, rb.binding);
        if let AddressSpace::Storage { access } = g.space {
            buffers.insert(key, json!(if access.contains(StorageAccess::STORE) { "storage" } else { "read-only-storage" }));
            continue;
        }
        match module.types[g.ty].inner {
            TypeInner::Image { dim, arrayed, class } => {
                let dim = match (dim, arrayed) {
                    (D::D1, _) => "1d",
                    (D::D2, false) => "2d",
                    (D::D2, true) => "2d-array",
                    (D::D3, _) => "3d",
                    (D::Cube, false) => "cube",
                    (D::Cube, true) => "cube-array",
                };
                match class {
                    ImageClass::Storage { format, access } => {
                        let a = match (access.contains(StorageAccess::LOAD), access.contains(StorageAccess::STORE)) {
                            (true, true) => "read-write",
                            (false, true) => "write-only",
                            _ => "read-only",
                        };
                        storage.insert(key, json!([dim, storage_format(format), a]));
                    }
                    ImageClass::Depth { .. } => {
                        textures.insert(key, json!([dim, "depth"]));
                    }
                    ImageClass::Sampled { kind, .. } => {
                        let sample = match kind {
                            ScalarKind::Sint => "sint",
                            ScalarKind::Uint => "uint",
                            _ => "float",
                        };
                        textures.insert(key, json!([dim, sample]));
                    }
                    _ => {}
                }
            }
            TypeInner::Sampler { comparison: true } => {
                samplers.insert(key, json!("comparison"));
            }
            _ => {}
        }
    }
    let outputs = module.entry_points.iter().any(|ep| ep.function.result.is_some());
    json!({ "textures": textures, "samplers": samplers, "buffers": buffers, "storage": storage, "outputs": outputs })
}

pub(crate) fn merge_bindings(a: &mut Value, b: &Value) {
    for part in ["textures", "samplers", "buffers", "storage"] {
        if let Some(src) = b[part].as_object() {
            if !a[part].is_object() {
                a[part] = json!({});
            }
            let dst = a[part].as_object_mut().unwrap();
            for (k, v) in src {
                dst.insert(k.clone(), v.clone());
            }
        }
    }
}

/// SPIR-V → WGSL for one pipeline stage. `flip_y` flips Y so Vulkan's clip space matches WebGPU's;
/// `spec` holds the stage's specialization constants (id, raw 32-bit value).
fn translate(m: &ShaderModule, flip_y: bool, spec: &[(u32, u32)], entry: &str) -> Translated {
    let key: SpecKey = (m.hash, flip_y, spec.to_vec(), entry.to_string());
    if let Some(hit) = TRANSLATED.lock().unwrap().get_or_insert_with(HashMap::new).get(&key) {
        return hit.clone();
    }
    let result = translate_uncached(&m.spirv, flip_y, spec, entry);
    if let (Err(_), Some(dir)) = (&result, std::env::var_os("PHONEGPU_DUMP_SPV")) {
        let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{:016x}.spv", m.hash)), m.spirv.as_slice());
    }
    TRANSLATED.lock().unwrap().get_or_insert_with(HashMap::new).insert(key, result.clone());
    result
}

fn translate_uncached(spirv: &[u8], flip_y: bool, spec: &[(u32, u32)], entry: &str) -> Translated {
    let opts = naga::front::spv::Options { adjust_coordinate_space: flip_y, ..Default::default() };
    let mut module = naga::front::spv::parse_u8_slice(&crate::spirv::prepare(spirv, spec), &opts).map_err(|e| format!("SPIR-V: {e:?}"))?;
    zero_draw_parameters(&mut module);
    replace_isnan(&mut module);
    invariant_position(&mut module);
    // Keep only the entry point this stage uses.
    module.entry_points.retain(|ep| ep.name == entry);
    let stage = module.entry_points.first().map(|ep| ep.stage).ok_or(format!("entry point {entry} not found"))?;
    let (module, wgsl) = finish_wgsl(module, Some((stage, entry)), spec)?;
    Ok((wgsl, binding_types(&module)))
}

/// Validate a parsed shader, fix its specialization constants and write it as WGSL the phone
/// accepts. Returns the final module (for its types and bindings) and the WGSL.
pub(crate) fn finish_wgsl(module: naga::Module, ep: Option<(naga::ShaderStage, &str)>, spec: &[(u32, u32)]) -> Result<(naga::Module, String), String> {
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .map_err(|e| format!("validate: {e:?}"))?;
    // Specialization constants become WGSL overrides, which have to be fixed before writing.
    let mut consts = naga::back::PipelineConstants::default();
    for (_, o) in module.overrides.iter() {
        let Some(id) = o.id else { continue };
        let Some(&(_, raw)) = spec.iter().find(|(sid, _)| *sid == id as u32) else { continue };
        let v = match module.types[o.ty].inner {
            naga::TypeInner::Scalar(sc) => match sc.kind {
                naga::ScalarKind::Float => f32::from_bits(raw) as f64,
                naga::ScalarKind::Sint => raw as i32 as f64,
                naga::ScalarKind::Bool => (raw != 0) as u32 as f64,
                _ => raw as f64,
            },
            _ => raw as f64,
        };
        consts.insert(id.to_string(), v);
    }
    let (module, info) = naga::back::pipeline_constants::process_overrides(&module, &info, ep, &consts)
        .map_err(|e| format!("specialization: {e:?}"))?;
    let wgsl = naga::back::wgsl::write_string(&module, &info, naga::back::wgsl::WriterFlags::empty()).map_err(|e| format!("WGSL: {e:?}"))?;
    // WebGPU has no push constants: they become a small uniform buffer in the reserved group.
    // DirectX shaders often sample inside branches that WGSL's uniformity analysis can't prove
    // uniform; D3D and Vulkan allow it, so turn the check off instead of rejecting the shader.
    let wgsl = single_sampled(&guard_const_bitcasts(&fix_float_literals(&wgsl)));
    let wgsl = format!("diagnostic(off, derivative_uniformity);
var<private> pg_false: bool = false;
{wgsl}");
    let module = module.into_owned();
    Ok((module, wgsl.replace("var<push_constant>", &format!("@group({PUSH_SET}) @binding(0) var<uniform>"))))
}

/// Multisampled images are single-sampled on the phone (MSAA is resolved by copying), so a shader
/// that reads one sample of an MSAA texture (custom resolves, MSAA depth reads at high settings)
/// reads the plain texture instead: the type loses `multisampled`, the sample index becomes mip 0
/// and the sample count is 1. Without this such pipelines fail to build and their draws vanish.
fn single_sampled(src: &str) -> String {
    if !src.contains("multisampled_2d") {
        return src.to_string();
    }
    let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut names: Vec<String> = vec![];
    let mut rest = src;
    while let Some(at) = rest.find("multisampled_2d") {
        // `name: texture_multisampled_2d<f32>` / `name: texture_depth_multisampled_2d`
        let before = rest[..at].trim_end_matches(|c: char| c.is_ascii_alphabetic() || c == '_');
        if let Some(b) = before.trim_end().strip_suffix(':') {
            let b = b.trim_end();
            let start = b.char_indices().rev().take_while(|(_, c)| ident(*c)).last().map(|(i, _)| i).unwrap_or(b.len());
            if start < b.len() {
                names.push(b[start..].to_string());
            }
        }
        rest = &rest[at + "multisampled_2d".len()..];
    }
    let mut out = src.replace("texture_depth_multisampled_2d", "texture_depth_2d").replace("texture_multisampled_2d", "texture_2d");
    for n in &names {
        out = out.replace(&format!("textureNumSamples({n})"), "1u");
        let pat = format!("textureLoad({n}, ");
        let mut res = String::with_capacity(out.len());
        let mut rest = out.as_str();
        while let Some(at) = rest.find(&pat) {
            let ok = at == 0 || !ident(rest[..at].chars().last().unwrap_or(' '));
            res.push_str(&rest[..at + pat.len()]);
            rest = &rest[at + pat.len()..];
            if !ok {
                continue;
            }
            // the coordinate argument ends at the first top-level comma; the sample index after it
            let (mut depth, mut comma, mut end) = (0i32, None, None);
            for (i, ch) in rest.char_indices() {
                match ch {
                    '(' | '[' => depth += 1,
                    ')' | ']' if depth == 0 => {
                        end = Some(i);
                        break;
                    }
                    ')' | ']' => depth -= 1,
                    ',' if depth == 0 && comma.is_none() => comma = Some(i),
                    _ => {}
                }
            }
            if let (Some(c), Some(e)) = (comma, end) {
                res.push_str(&rest[..c]);
                res.push_str(", 0i)");
                rest = &rest[e + 1..];
            }
        }
        res.push_str(rest);
        out = res;
    }
    out
}

/// Vulkan doesn't require a vertex output's interpolation to match the fragment input it feeds
/// (DXVK leaves `nointerpolation` only on the fragment side); WebGPU does, and rejects the
/// pipeline. Give each vertex output the fragment shader's interpolation for that location.
/// `fs` holds (location, attribute text) as gs::fs_interp writes it.
pub(crate) fn match_interpolation(vs: &str, fs: &[(u32, String)]) -> String {
    if fs.is_empty() {
        return vs.to_string();
    }
    // Only outputs: skip the `@vertex fn ...(inputs)` signature.
    let sig = vs.find("@vertex").and_then(|a| vs[a..].find('{').map(|b| (a, a + b)));
    let mut out = String::with_capacity(vs.len() + 64);
    let mut i = 0;
    while let Some(off) = vs[i..].find("@location(") {
        let at = i + off;
        let in_sig = sig.is_some_and(|(a, b)| at >= a && at < b);
        let num_start = at + "@location(".len();
        let Some(close) = vs[num_start..].find(')') else { break };
        let loc: Option<u32> = vs[num_start..num_start + close].trim().parse().ok();
        let mut after = num_start + close + 1;
        out.push_str(&vs[i..after]);
        i = after;
        let Some(attr) = loc.filter(|_| !in_sig).and_then(|l| fs.iter().find(|(x, _)| *x == l)).map(|(_, a)| a) else { continue };
        // drop the vertex side's own @interpolate(...), if any
        let rest = &vs[after..];
        let trimmed = rest.trim_start();
        if trimmed.starts_with("@interpolate(") {
            if let Some(e) = trimmed.find(')') {
                after += rest.len() - trimmed.len() + e + 1;
            }
        }
        out.push(' ');
        out.push_str(attr.trim_end());
        i = after;
    }
    out.push_str(&vs[i..]);
    out
}

/// WGSL can't spell NaN or infinity, but naga writes constant-folded ones as `nan` / `inf`
/// (e.g. `-nan`, `inff`). Replace them with bit patterns.
fn fix_float_literals(src: &str) -> String {
    let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut out = String::with_capacity(src.len());
    let b = src.as_bytes();
    let mut i = 0;
    while i < src.len() {
        let rest = &src[i..];
        let prev_ok = i == 0 || !ident(b[i - 1] as char);
        let neg = rest.starts_with('-');
        let body = if neg { &rest[1..] } else { rest };
        let word: String = body.chars().take_while(|c| ident(*c)).collect();
        let value = match word.as_str() {
            "nan" | "nanf" | "NaN" => Some("bitcast<f32>(0x7fc00000u)"),
            "inf" | "inff" | "infinity" => Some(if neg { "bitcast<f32>(0xff800000u)" } else { "bitcast<f32>(0x7f800000u)" }),
            _ => None,
        };
        if prev_ok && (neg || !rest.is_empty()) {
            if let Some(v) = value {
                out.push_str(v);
                i += word.len() + usize::from(neg);
                continue;
            }
        }
        let c = rest.chars().next().unwrap();
        out.push(c);
        i += c.len_utf8();
    }
    out
}

/// `bitcast` of a constant (how naga writes NaN / infinity bit patterns, e.g.
/// `bitcast<vec2<f32>>(vec2<u32>(4294967295u, 4294967295u))`) is a constant expression, and
/// WGSL compilers (Safari's included) reject constant expressions that come out as NaN or
/// infinity. Routing the argument through `select(x, x, pg_false)`, where `pg_false` is a
/// private variable, makes it a run-time value with the same bits.
fn guard_const_bitcasts(src: &str) -> String {
    const TYPES: [&str; 6] = ["vec2", "vec3", "vec4", "u32", "i32", "f32"];
    let mut out = String::with_capacity(src.len() + 64);
    let mut rest = src;
    while let Some(at) = rest.find("bitcast<") {
        // the type argument: bitcast<...>( with nested <>
        let after = &rest[at + "bitcast".len()..];
        let mut depth = 0;
        let mut ty_end = None;
        for (i, ch) in after.char_indices() {
            match ch {
                '<' => depth += 1,
                '>' => {
                    depth -= 1;
                    if depth == 0 {
                        ty_end = Some(i + 1);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(ty_end) = ty_end else { break };
        let open = at + "bitcast".len() + ty_end;
        if !rest[open..].starts_with('(') {
            out.push_str(&rest[..open]);
            rest = &rest[open..];
            continue;
        }
        // the value argument, up to the matching ')'
        let mut depth = 0;
        let mut close = None;
        for (i, ch) in rest[open..].char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        close = Some(open + i);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(close) = close else { break };
        let arg = &rest[open + 1..close];
        // constant = only literals and vector / scalar constructors
        let constant = arg
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'))
            .filter(|w| !w.is_empty())
            .all(|w| TYPES.contains(&w) || w.chars().next().is_some_and(|c| c.is_ascii_digit() || c == '.'));
        out.push_str(&rest[..open + 1]);
        if constant && !arg.trim().is_empty() {
            out.push_str(&format!("select({arg}, {arg}, pg_false)"));
        } else {
            out.push_str(arg);
        }
        out.push(')');
        rest = &rest[close + 1..];
    }
    out.push_str(rest);
    out
}

/// Raw specialization constants of one stage: (constant id, first 32 bits of its value).
unsafe fn spec_of(info: *const vk::SpecializationInfo<'_>) -> Vec<(u32, u32)> {
    if info.is_null() || (*info).map_entry_count == 0 {
        return vec![];
    }
    let i = &*info;
    let data = std::slice::from_raw_parts(i.p_data as *const u8, i.data_size);
    let mut v: Vec<(u32, u32)> = std::slice::from_raw_parts(i.p_map_entries, i.map_entry_count as usize)
        .iter()
        .filter_map(|e| {
            let o = e.offset as usize;
            let b = data.get(o..o + e.size.min(4))?;
            let mut raw = [0u8; 4];
            raw[..b.len()].copy_from_slice(b);
            Some((e.constant_id, u32::from_le_bytes(raw)))
        })
        .collect();
    v.sort();
    v
}

unsafe extern "system" fn create_shader_module(
    _d: vk::Device,
    info: *const vk::ShaderModuleCreateInfo<'_>,
    _a: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::ShaderModule,
) -> vk::Result {
    // Translation happens when a pipeline uses the module: only then are the entry point and
    // specialization constants known.
    let i = &*info;
    let bytes = std::slice::from_raw_parts(i.p_code as *const u8, i.code_size);
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut h);
    *out = vk::ShaderModule::from_raw(boxed(ShaderModule { spirv: Arc::new(bytes.to_vec()), hash: h.finish() }));
    vk::Result::SUCCESS
}

unsafe extern "system" fn create_pipeline_layout(
    _d: vk::Device,
    info: *const vk::PipelineLayoutCreateInfo<'_>,
    _a: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::PipelineLayout,
) -> vk::Result {
    let i = &*info;
    let mut sets: Vec<Vec<LayoutBinding>> = if i.set_layout_count == 0 {
        vec![]
    } else {
        std::slice::from_raw_parts(i.p_set_layouts, i.set_layout_count as usize)
            .iter()
            .map(|l| get::<SetLayout>(l.as_raw()).bindings.clone())
            .collect()
    };
    let mut push_size = 0u32;
    let mut visibility = 0u32;
    if i.push_constant_range_count > 0 {
        for r in std::slice::from_raw_parts(i.p_push_constant_ranges, i.push_constant_range_count as usize) {
            push_size = push_size.max(r.offset + r.size);
            if r.stage_flags.contains(vk::ShaderStageFlags::VERTEX) { visibility |= 1; }
            if r.stage_flags.contains(vk::ShaderStageFlags::FRAGMENT) { visibility |= 2; }
            if r.stage_flags.contains(vk::ShaderStageFlags::COMPUTE) { visibility |= 4; }
            if r.stage_flags.contains(vk::ShaderStageFlags::ALL) { visibility |= 7; }
        }
        push_size = push_size.next_multiple_of(16).min(256);
        if sets.len() > PUSH_SET {
            log("this pipeline layout uses every bind group, leaving none for push constants");
            return vk::Result::ERROR_FEATURE_NOT_PRESENT;
        }
        while sets.len() < PUSH_SET {
            sets.push(vec![]);
        }
        sets.push(vec![LayoutBinding { binding: 0, ty: vk::DescriptorType::UNIFORM_BUFFER, visibility: if visibility == 0 { 3 } else { visibility } }]);
    }
    let id = NEXT_LAYOUT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    *out = vk::PipelineLayout::from_raw(boxed(Arc::new(LayoutData { id, sets, push_size })));
    vk::Result::SUCCESS
}

// ------------------------------------------------------------------ descriptors

unsafe extern "system" fn create_set_layout(
    _d: vk::Device,
    info: *const vk::DescriptorSetLayoutCreateInfo<'_>,
    _a: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::DescriptorSetLayout,
) -> vk::Result {
    let i = &*info;
    let mut bindings = vec![];
    let mut immutable = vec![];
    let all = if i.binding_count == 0 { &[][..] } else { std::slice::from_raw_parts(i.p_bindings, i.binding_count as usize) };
    for b in all {
        use vk::DescriptorType as T;
        if !supported_descriptor(b.descriptor_type) && !compat() {
            log(&format!("descriptor type {:?} not supported yet (combined image samplers and storage come later)", b.descriptor_type));
            return vk::Result::ERROR_FEATURE_NOT_PRESENT;
        }
        let _ = T::SAMPLER;
        let mut visibility = 0;
        if b.stage_flags.contains(vk::ShaderStageFlags::VERTEX) { visibility |= 1; }
        if b.stage_flags.contains(vk::ShaderStageFlags::FRAGMENT) { visibility |= 2; }
        if b.stage_flags.contains(vk::ShaderStageFlags::COMPUTE) { visibility |= 4; }
        if b.stage_flags.contains(vk::ShaderStageFlags::ALL_GRAPHICS) { visibility |= 3; }
        if b.stage_flags.contains(vk::ShaderStageFlags::ALL) { visibility = 7; }
        if visibility == 0 { visibility = 7; }
        let sampler_binding = if b.descriptor_type == T::COMBINED_IMAGE_SAMPLER {
            bindings.push(LayoutBinding { binding: b.binding, ty: T::SAMPLED_IMAGE, visibility });
            bindings.push(LayoutBinding { binding: b.binding + crate::spirv::SAMPLER_OFFSET, ty: T::SAMPLER, visibility });
            Some(b.binding + crate::spirv::SAMPLER_OFFSET)
        } else {
            bindings.push(LayoutBinding { binding: b.binding, ty: b.descriptor_type, visibility });
            (b.descriptor_type == T::SAMPLER).then_some(b.binding)
        };
        if let (Some(sb), false) = (sampler_binding, b.p_immutable_samplers.is_null()) {
            let smp = *b.p_immutable_samplers;
            if smp != vk::Sampler::null() {
                immutable.push((sb, get::<Sampler>(smp.as_raw()).desc.clone()));
            }
        }
    }
    bindings.sort_by_key(|b| b.binding);
    *out = vk::DescriptorSetLayout::from_raw(boxed(SetLayout { bindings, immutable }));
    vk::Result::SUCCESS
}

unsafe extern "system" fn create_descriptor_pool(
    _d: vk::Device,
    _i: *const vk::DescriptorPoolCreateInfo<'_>,
    _a: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::DescriptorPool,
) -> vk::Result {
    *out = vk::DescriptorPool::from_raw(1);
    vk::Result::SUCCESS
}

unsafe extern "system" fn reset_descriptor_pool(_d: vk::Device, _p: vk::DescriptorPool, _f: vk::DescriptorPoolResetFlags) -> vk::Result {
    vk::Result::SUCCESS // sets are small; freed individually or at exit
}

unsafe extern "system" fn allocate_descriptor_sets(
    _d: vk::Device,
    info: *const vk::DescriptorSetAllocateInfo<'_>,
    out: *mut vk::DescriptorSet,
) -> vk::Result {
    let i = &*info;
    for (n, l) in std::slice::from_raw_parts(i.p_set_layouts, i.descriptor_set_count as usize).iter().enumerate() {
        let layout = get::<SetLayout>(l.as_raw());
        let entries = layout.immutable.iter().map(|(b, desc)| (*b, Entry::Sampler { desc: desc.clone() })).collect();
        *out.add(n) = vk::DescriptorSet::from_raw(boxed(DescriptorSet { bindings: layout.bindings.clone(), entries }));
    }
    vk::Result::SUCCESS
}

unsafe extern "system" fn free_descriptor_sets(_d: vk::Device, _p: vk::DescriptorPool, n: u32, sets: *const vk::DescriptorSet) -> vk::Result {
    for s in std::slice::from_raw_parts(sets, n as usize) {
        free::<DescriptorSet>(s.as_raw());
    }
    vk::Result::SUCCESS
}

unsafe fn write_descriptor(
    set: &mut DescriptorSet,
    binding: u32,
    ty: vk::DescriptorType,
    image: *const vk::DescriptorImageInfo,
    buffer: *const vk::DescriptorBufferInfo,
) {
    use vk::DescriptorType as T;
    if ty == T::COMBINED_IMAGE_SAMPLER && !image.is_null() {
        let im = &*image;
        if im.image_view != vk::ImageView::null() {
            set.entries.insert(binding, Entry::Image { view: im.image_view.as_raw() });
        }
        if im.sampler != vk::Sampler::null() {
            set.entries.insert(binding + crate::spirv::SAMPLER_OFFSET, Entry::Sampler { desc: get::<Sampler>(im.sampler.as_raw()).desc.clone() });
        }
        return;
    }
    let entry = match ty {
        T::UNIFORM_BUFFER | T::UNIFORM_BUFFER_DYNAMIC | T::STORAGE_BUFFER | T::STORAGE_BUFFER_DYNAMIC if !buffer.is_null() => {
            let b = &*buffer;
            if b.buffer == vk::Buffer::null() {
                return;
            }
            Entry::Buffer { buffer: b.buffer.as_raw(), offset: b.offset, range: b.range }
        }
        T::SAMPLED_IMAGE | T::STORAGE_IMAGE if !image.is_null() && (*image).image_view != vk::ImageView::null() => {
            Entry::Image { view: (*image).image_view.as_raw() }
        }
        T::SAMPLER if !image.is_null() && (*image).sampler.as_raw() != 0 => {
            Entry::Sampler { desc: get::<Sampler>((*image).sampler.as_raw()).desc.clone() }
        }
        _ => return,
    };
    set.entries.insert(binding, entry);
}

unsafe extern "system" fn update_descriptor_sets(
    _d: vk::Device,
    nw: u32,
    writes: *const vk::WriteDescriptorSet<'_>,
    nc: u32,
    _copies: *const vk::CopyDescriptorSet<'_>,
) {
    if nc > 0 {
        log("vkUpdateDescriptorSets copies are not supported yet");
    }
    if nw == 0 {
        return;
    }
    for w in std::slice::from_raw_parts(writes, nw as usize) {
        let set = get::<DescriptorSet>(w.dst_set.as_raw());
        for k in 0..w.descriptor_count as usize {
            let img = if w.p_image_info.is_null() { std::ptr::null() } else { w.p_image_info.add(k) };
            let buf = if w.p_buffer_info.is_null() { std::ptr::null() } else { w.p_buffer_info.add(k) };
            write_descriptor(set, w.dst_binding + k as u32, w.descriptor_type, img, buf);
        }
    }
}

/// vkUpdateDescriptorSetWithTemplate (core 1.1, used heavily by DXVK).
struct UpdateTemplate {
    entries: Vec<vk::DescriptorUpdateTemplateEntry>,
}

unsafe extern "system" fn create_update_template(
    _d: vk::Device,
    info: *const vk::DescriptorUpdateTemplateCreateInfo<'_>,
    _a: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::DescriptorUpdateTemplate,
) -> vk::Result {
    let i = &*info;
    let entries = if i.descriptor_update_entry_count == 0 {
        vec![]
    } else {
        std::slice::from_raw_parts(i.p_descriptor_update_entries, i.descriptor_update_entry_count as usize).to_vec()
    };
    *out = vk::DescriptorUpdateTemplate::from_raw(boxed(UpdateTemplate { entries }));
    vk::Result::SUCCESS
}

unsafe extern "system" fn update_with_template(_d: vk::Device, set: vk::DescriptorSet, t: vk::DescriptorUpdateTemplate, data: *const c_void) {
    let set = get::<DescriptorSet>(set.as_raw());
    for e in &get::<UpdateTemplate>(t.as_raw()).entries {
        for k in 0..e.descriptor_count as usize {
            let p = (data as *const u8).add(e.offset + k * e.stride);
            write_descriptor(set, e.dst_binding + k as u32, e.descriptor_type, p as *const vk::DescriptorImageInfo, p as *const vk::DescriptorBufferInfo);
        }
    }
}

fn filter(f: vk::Filter) -> &'static str {
    if f == vk::Filter::NEAREST { "nearest" } else { "linear" }
}
fn address(m: vk::SamplerAddressMode) -> &'static str {
    match m {
        vk::SamplerAddressMode::REPEAT => "repeat",
        vk::SamplerAddressMode::MIRRORED_REPEAT => "mirror-repeat",
        _ => "clamp-to-edge",
    }
}

unsafe extern "system" fn create_sampler(
    _d: vk::Device,
    info: *const vk::SamplerCreateInfo<'_>,
    _a: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Sampler,
) -> vk::Result {
    let i = &*info;
    let min_lod = i.min_lod.max(0.0);
    let mut desc = json!({
        "magFilter": filter(i.mag_filter), "minFilter": filter(i.min_filter),
        "mipmapFilter": if i.mipmap_mode == vk::SamplerMipmapMode::NEAREST { "nearest" } else { "linear" },
        "addressModeU": address(i.address_mode_u), "addressModeV": address(i.address_mode_v), "addressModeW": address(i.address_mode_w),
        "lodMinClamp": min_lod, "lodMaxClamp": i.max_lod.clamp(min_lod, 32.0),
    });
    if i.compare_enable == vk::TRUE {
        desc["compare"] = json!(compare_op(i.compare_op));
    }
    // WebGPU only allows anisotropic filtering when every filter is linear.
    let all_linear = i.mag_filter == vk::Filter::LINEAR && i.min_filter == vk::Filter::LINEAR && i.mipmap_mode == vk::SamplerMipmapMode::LINEAR;
    if i.anisotropy_enable == vk::TRUE && i.max_anisotropy > 1.0 && all_linear {
        desc["maxAnisotropy"] = json!(i.max_anisotropy.round().clamp(1.0, 16.0) as u32);
    }
    *out = vk::Sampler::from_raw(boxed(Sampler { desc }));
    vk::Result::SUCCESS
}

unsafe extern "system" fn create_pipeline_cache(
    _d: vk::Device,
    _i: *const vk::PipelineCacheCreateInfo<'_>,
    _a: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::PipelineCache,
) -> vk::Result {
    *out = vk::PipelineCache::from_raw(1);
    vk::Result::SUCCESS
}

// ------------------------------------------------------------------ passes and views

unsafe extern "system" fn create_render_pass(
    _d: vk::Device,
    info: *const vk::RenderPassCreateInfo<'_>,
    _a: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::RenderPass,
) -> vk::Result {
    let i = &*info;
    if i.subpass_count < 1 {
        return vk::Result::ERROR_FEATURE_NOT_PRESENT;
    }
    let atts: Vec<AttDesc> = sl(i.p_attachments, i.attachment_count)
        .iter()
        .map(|a| AttDesc {
            format: a.format,
            clear: a.load_op == vk::AttachmentLoadOp::CLEAR,
            stencil_clear: a.stencil_load_op == vk::AttachmentLoadOp::CLEAR,
        })
        .collect();
    let valid = |a: u32| (a != vk::ATTACHMENT_UNUSED && (a as usize) < atts.len()).then_some(a as usize);
    let mut subpasses = vec![];
    for sp in sl(i.p_subpasses, i.subpass_count) {
        let colors: Vec<Option<usize>> = sl(sp.p_color_attachments, sp.color_attachment_count).iter().map(|r| valid(r.attachment)).collect();
        let resolves: Vec<Option<usize>> = if sp.p_resolve_attachments.is_null() {
            vec![None; colors.len()]
        } else {
            sl(sp.p_resolve_attachments, sp.color_attachment_count).iter().map(|r| valid(r.attachment)).collect()
        };
        let depth = if sp.p_depth_stencil_attachment.is_null() { None } else { valid((*sp.p_depth_stencil_attachment).attachment) };
        subpasses.push(Subpass { colors, resolves, depth });
    }
    *out = vk::RenderPass::from_raw(boxed(RenderPass { atts, subpasses }));
    vk::Result::SUCCESS
}

unsafe extern "system" fn create_image_view(
    _d: vk::Device,
    info: *const vk::ImageViewCreateInfo<'_>,
    _a: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::ImageView,
) -> vk::Result {
    let i = &*info;
    let im = get::<Image>(i.image.as_raw());
    let r = i.subresource_range;
    let mips = if r.level_count == vk::REMAINING_MIP_LEVELS { im.mip_levels.saturating_sub(r.base_mip_level) } else { r.level_count };
    let layers = if r.layer_count == vk::REMAINING_ARRAY_LAYERS { im.array_layers.saturating_sub(r.base_array_layer) } else { r.layer_count };
    *out = vk::ImageView::from_raw(boxed(ImageView {
        image: i.image.as_raw(),
        base_mip: r.base_mip_level,
        mips: mips.max(1),
        base_layer: r.base_array_layer,
        layers: layers.max(1),
        swizzle: swizzle_of(i.components),
        format: i.format,
    }));
    vk::Result::SUCCESS
}

unsafe extern "system" fn create_framebuffer(
    _d: vk::Device,
    info: *const vk::FramebufferCreateInfo<'_>,
    _a: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Framebuffer,
) -> vk::Result {
    let i = &*info;
    if i.attachment_count < 1 {
        return vk::Result::ERROR_FEATURE_NOT_PRESENT;
    }
    let views = std::slice::from_raw_parts(i.p_attachments, i.attachment_count as usize).iter().map(|v| v.as_raw()).collect();
    *out = vk::Framebuffer::from_raw(boxed(Framebuffer { views }));
    vk::Result::SUCCESS
}

// ------------------------------------------------------------------ pipelines

fn topology(t: vk::PrimitiveTopology) -> Option<&'static str> {
    Some(match t {
        vk::PrimitiveTopology::POINT_LIST => "point-list",
        vk::PrimitiveTopology::LINE_LIST => "line-list",
        vk::PrimitiveTopology::LINE_STRIP => "line-strip",
        vk::PrimitiveTopology::TRIANGLE_LIST => "triangle-list",
        vk::PrimitiveTopology::TRIANGLE_STRIP => "triangle-strip",
        _ => return None, // fans need index rewriting (emulation stage)
    })
}

/// Log a message only the first time it comes up (pipelines are created in bulk).
fn log_once(msg: &str) {
    static SEEN: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);
    if SEEN.lock().unwrap().get_or_insert_with(Default::default).insert(msg.to_string()) {
        log(msg);
    }
}

/// PHONEGPU_GS_PASSTHROUGH=1 draws pipelines that have a geometry shader as if it weren't there.
/// Only right when the shader just passes its input through; otherwise such draws are skipped.
fn gs_passthrough() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("PHONEGPU_GS_PASSTHROUGH").map(|v| v != "0").unwrap_or(false))
}

/// Keep the shaders of each geometry-shader pipeline (and what they became) in logs/gs/ for
/// diagnosis.
fn dump_gs(gm: &ShaderModule, vm: &ShaderModule, fm: Option<&ShaderModule>, r: &Result<crate::gs::GsBuilt, String>) {
    let Some(dir) = std::env::var_os("PHONEGPU_LOG_FILE").and_then(|f| std::path::PathBuf::from(f).parent().map(|p| p.join("gs"))) else { return };
    let _ = std::fs::create_dir_all(&dir);
    let name = format!("{:016x}-{:016x}", gm.hash, vm.hash);
    let w = |ext: &str, data: &[u8]| {
        let _ = std::fs::write(dir.join(format!("{name}.{ext}")), data);
    };
    w("gs.spv", &gm.spirv);
    w("vs.spv", &vm.spirv);
    if let Some(f) = fm {
        w("fs.spv", &f.spirv);
    }
    match r {
        Ok(b) => {
            w("vsc.wgsl", b.vsc.as_bytes());
            w("gsc.wgsl", b.gsc.as_bytes());
            w("pass.wgsl", b.pass_flip.as_bytes());
            w("meta.json", b.meta.to_string().as_bytes());
        }
        Err(e) => w("error.txt", e.as_bytes()),
    }
}

unsafe extern "system" fn create_graphics_pipelines(
    _d: vk::Device,
    _cache: vk::PipelineCache,
    count: u32,
    infos: *const vk::GraphicsPipelineCreateInfo<'_>,
    _a: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Pipeline,
) -> vk::Result {
    let mut result = vk::Result::SUCCESS;
    for (n, i) in sl(infos, count).iter().enumerate() {
        let mut vs = None;
        let mut fs = None;
        let mut vs_src = None;
        let (mut gs_src, mut fs_src) = (None, None);
        let (mut has_gs, mut has_tess) = (false, false);
        let mut fs_outputs = true;
        let mut bindings = json!({ "textures": {}, "samplers": {}, "buffers": {}, "storage": {} });
        for s in sl(i.p_stages, i.stage_count) {
            if s.stage == vk::ShaderStageFlags::GEOMETRY {
                has_gs = true;
                gs_src = Some((s.module.as_raw(), spec_of(s.p_specialization_info), CStr::from_ptr(s.p_name).to_string_lossy().into_owned()));
                continue;
            }
            if s.stage == vk::ShaderStageFlags::TESSELLATION_CONTROL || s.stage == vk::ShaderStageFlags::TESSELLATION_EVALUATION {
                has_tess = true;
                continue;
            }
            if s.stage != vk::ShaderStageFlags::VERTEX && s.stage != vk::ShaderStageFlags::FRAGMENT {
                continue;
            }
            let m = get::<ShaderModule>(s.module.as_raw());
            let entry = CStr::from_ptr(s.p_name).to_string_lossy().into_owned();
            let spec = spec_of(s.p_specialization_info);
            let wgsl = match translate(m, true, &spec, &entry) {
                Ok((w, b)) => {
                    if s.stage == vk::ShaderStageFlags::FRAGMENT {
                        fs_outputs = b["outputs"].as_bool().unwrap_or(true);
                    }
                    merge_bindings(&mut bindings, &b);
                    w
                }
                Err(e) => {
                    log(&format!("shader translation failed ({:?}): {e}", s.stage));
                    String::new()
                }
            };
            if s.stage == vk::ShaderStageFlags::VERTEX {
                vs_src = Some((s.module.as_raw(), spec));
                vs = Some((wgsl, entry));
            } else {
                fs_src = Some((s.module.as_raw(), spec));
                fs = Some((wgsl, entry));
            }
        }
        let rp = get::<RenderPass>(i.render_pass.as_raw());
        let sub = rp.subpasses.get(i.subpass as usize).or(rp.subpasses.first());
        let topo = if i.p_input_assembly_state.is_null() { Some("triangle-list") } else { topology((*i.p_input_assembly_state).topology) };
        let usable = |m: &Option<(String, String)>| m.as_ref().is_some_and(|(w, _)| !w.is_empty());
        // Geometry shaders are emulated with compute shaders (gs.rs).
        let mut gs_built = None;
        let mut gs_error = None;
        if has_gs && !gs_passthrough() && !has_tess {
            match (&gs_src, &vs_src, &vs, topo, i.layout.is_null()) {
                (Some((gm, gspec, gentry)), Some((vm, vspec)), Some((_, ventry)), Some(ia), false) => {
                    let group = get::<Arc<LayoutData>>(i.layout.as_raw()).sets.len().max(PUSH_SET + 1) as u32;
                    let (gm, vm) = (get::<ShaderModule>(*gm), get::<ShaderModule>(*vm));
                    let fm = fs_src.as_ref().map(|(m, spec)| (get::<ShaderModule>(*m), spec));
                    let fentry = fs.as_ref().map(|f| f.1.clone()).unwrap_or_default();
                    let vbufs = vertex_layout(i.p_vertex_input_state).unwrap_or(json!([]));
                    let r = crate::gs::build(
                        (vm.spirv.as_slice(), vspec, ventry),
                        (gm.spirv.as_slice(), gspec, gentry),
                        fm.map(|(m, spec)| (m.spirv.as_slice(), spec.as_slice(), fentry.as_str())),
                        ia,
                        &vbufs,
                        group,
                    );
                    dump_gs(gm, vm, fs_src.as_ref().map(|(m, _)| &*get::<ShaderModule>(*m)), &r);
                    match r {
                        Ok(b) => gs_built = Some(b),
                        Err(e) => gs_error = Some(e),
                    }
                }
                _ => gs_error = Some("its geometry pipeline is missing a stage or layout".into()),
            }
        }
        let has_colors = sub.is_some_and(|s| s.colors.iter().any(|c| c.is_some()));
        let colors_ok = sub.is_some_and(|s| s.colors.iter().flatten().all(|a| wgpu_format(rp.atts[*a].format).is_some()));
        let depth_ok = sub.is_some_and(|s| s.depth.is_none_or(|a| wgpu_depth_format(rp.atts[a].format).is_some()));
        let why: Option<String> = if has_tess {
            Some("it uses tessellation shaders and WebGPU has no tessellation stage".into())
        } else if let Some(e) = gs_error.as_ref().filter(|_| gs_built.is_none()) {
            Some(format!("its geometry shader could not be emulated: {e} (PHONEGPU_GS_PASSTHROUGH=1 draws without it)"))
        } else if !usable(&vs) {
            Some(format!("its vertex shader is {}", if vs.is_some() { "untranslatable" } else { "missing" }))
        } else if has_colors && !usable(&fs) {
            Some(format!("its fragment shader is {}", if fs.is_some() { "untranslatable" } else { "missing" }))
        } else if topo.is_none() {
            Some("it uses a triangle fan or patch topology".into())
        } else if sub.is_none() || !colors_ok || !depth_ok {
            Some("it renders to a format the phone can't render to".into())
        } else if !has_colors && sub.is_some_and(|s| s.depth.is_none()) {
            Some("it has no attachments".into())
        } else {
            None
        };
        if let Some(why) = why {
            log_once(&format!("a pipeline can't run on the phone, so its draws will be skipped: {why}"));
            if compat() {
                *out.add(n) = vk::Pipeline::from_raw(crate::stubs::DUMMY);
            } else {
                *out.add(n) = vk::Pipeline::null();
                result = vk::Result::ERROR_FEATURE_NOT_PRESENT;
            }
            continue;
        }
        let (sub, topo, vs) = (sub.unwrap(), topo.unwrap(), vs.unwrap());
        // A fragment shader that writes colour needs somewhere to write it.
        let fs = if has_colors || !fs_outputs { fs.filter(|f| !f.0.is_empty()) } else { None };
        let (cull, front_face) = if i.p_rasterization_state.is_null() {
            ("none", "cw")
        } else {
            let r = &*i.p_rasterization_state;
            let cull = match r.cull_mode {
                vk::CullModeFlags::FRONT => "front",
                vk::CullModeFlags::BACK => "back",
                _ => "none",
            };
            // The shader's Y flip and WebGPU's Y-up clip space cancel out: triangles land on the
            // same framebuffer pixels as in Vulkan, and both APIs judge winding there. So the
            // front face carries over unchanged (also for the unflipped variant used with
            // negative-height viewports, which reproduces Vulkan's pixels the same way).
            (cull, if r.front_face == vk::FrontFace::COUNTER_CLOCKWISE { "ccw" } else { "cw" })
        };
        let vertex_buffers = match vertex_layout(i.p_vertex_input_state) {
            Ok(v) => v,
            Err(e) => {
                log(&e);
                if compat() {
                    *out.add(n) = vk::Pipeline::from_raw(crate::stubs::DUMMY);
                    continue;
                }
                *out.add(n) = vk::Pipeline::null();
                result = vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
                continue;
            }
        };
        let (mut dyn_viewport, mut dyn_scissor, mut dyn_stencil_ref, mut dyn_blend_const) = (false, false, false, false);
        if !i.p_dynamic_state.is_null() {
            let d = &*i.p_dynamic_state;
            for st in sl(d.p_dynamic_states, d.dynamic_state_count) {
                dyn_viewport |= *st == vk::DynamicState::VIEWPORT;
                dyn_scissor |= *st == vk::DynamicState::SCISSOR;
                dyn_stencil_ref |= *st == vk::DynamicState::STENCIL_REFERENCE;
                dyn_blend_const |= *st == vk::DynamicState::BLEND_CONSTANTS;
            }
        }
        let mut stencil_ref = None;
        let depth = match sub.depth {
            None => Value::Null,
            Some(a) => {
                let fmt = rp.atts[a].format;
                let name = wgpu_depth_format(fmt).unwrap_or("depth32float");
                if i.p_depth_stencil_state.is_null() {
                    json!({ "format": name, "write": false, "compare": "always" })
                } else {
                    let d = &*i.p_depth_stencil_state;
                    let test = d.depth_test_enable == vk::TRUE;
                    let mut v = json!({
                        "format": name,
                        "write": test && d.depth_write_enable == vk::TRUE,
                        "compare": if test { compare_op(d.depth_compare_op) } else { "always" },
                    });
                    if d.stencil_test_enable == vk::TRUE && has_stencil(fmt) {
                        v["stencil"] = json!({
                            "front": stencil_face(&d.front), "back": stencil_face(&d.back),
                            "readMask": d.front.compare_mask, "writeMask": d.front.write_mask,
                        });
                        if !dyn_stencil_ref {
                            stencil_ref = Some(d.front.reference);
                        }
                    }
                    v
                }
            }
        };
        let cbs = if i.p_color_blend_state.is_null() { None } else { Some(&*i.p_color_blend_state) };
        let mut targets: Vec<Value> = vec![];
        for (slot, att) in sub.colors.iter().enumerate() {
            let Some(a) = att else {
                targets.push(Value::Null);
                continue;
            };
            let mut t = json!({ "format": wgpu_format(rp.atts[*a].format).unwrap_or("rgba8unorm") });
            if let Some(cb) = cbs {
                if (slot as u32) < cb.attachment_count {
                    let at = &*cb.p_attachments.add(slot);
                    t["mask"] = json!(at.color_write_mask.as_raw());
                    if at.blend_enable == vk::TRUE {
                        t["blend"] = json!({
                            "color": { "srcFactor": blend_factor(at.src_color_blend_factor), "dstFactor": blend_factor(at.dst_color_blend_factor), "operation": blend_op(at.color_blend_op) },
                            "alpha": { "srcFactor": blend_factor(at.src_alpha_blend_factor), "dstFactor": blend_factor(at.dst_alpha_blend_factor), "operation": blend_op(at.alpha_blend_op) },
                        });
                    }
                }
            }
            targets.push(t);
        }
        while targets.last().is_some_and(|t| t.is_null()) {
            targets.pop();
        }
        let blend_const = (!dyn_blend_const).then(|| cbs.map(|c| c.blend_constants)).flatten();
        let (mut viewport, mut scissor) = (None, None);
        if !i.p_viewport_state.is_null() {
            let v = &*i.p_viewport_state;
            if !dyn_viewport && v.viewport_count > 0 && !v.p_viewports.is_null() { viewport = Some(*v.p_viewports); }
            if !dyn_scissor && v.scissor_count > 0 && !v.p_scissors.is_null() { scissor = Some(*v.p_scissors); }
        }
        let layout = (!i.layout.is_null()).then(|| get::<Arc<LayoutData>>(i.layout.as_raw()).clone());
        let (fs_wgsl, fs_entry) = fs.unwrap_or_default();
        let fs_interp = match &fs_src {
            Some((m, spec)) if !fs_wgsl.is_empty() => crate::gs::fs_interp(&get::<ShaderModule>(*m).spirv, spec, &fs_entry),
            _ => vec![],
        };
        let vs = (match_interpolation(&vs.0, &fs_interp), vs.1);
        let mut topo = topo;
        let mut vertex_buffers = vertex_buffers;
        let mut vs = vs;
        let mut vs_src = vs_src;
        let noflip = std::sync::OnceLock::new();
        let gs = gs_built.map(|b| {
            log_once("a pipeline uses a geometry shader: it runs as compute shaders on the phone");
            merge_bindings(&mut bindings, &b.bindings);
            topo = b.topology;
            vertex_buffers = json!([]);
            // (the pass-through vertex stage must agree with the fragment stage's interpolation too)
            vs = (match_interpolation(&b.pass_flip, &fs_interp), "pgxvs".to_string());
            vs_src = None;
            let _ = noflip.set(Some(match_interpolation(&b.pass_noflip, &fs_interp)));
            (b.vsc, b.gsc, b.meta)
        });
        *out.add(n) = vk::Pipeline::from_raw(boxed(Pipeline {
            gs,
            fs_interp,
            vs_noflip: noflip,
            bindings,
            vs_module: vs_src.map(|(m, spec)| {
                let m = get::<ShaderModule>(m);
                (m.spirv.clone(), m.hash, spec)
            }),
            viewport,
            scissor,
            layout,
            vs_wgsl: vs.0,
            vs_entry: vs.1,
            fs_wgsl,
            fs_entry,
            targets: Value::Array(targets),
            topology: topo,
            cull,
            front_face,
            vertex_buffers,
            depth,
            stencil_ref,
            blend_const,
            ..Pipeline::empty()
        }));
    }
    result
}

unsafe extern "system" fn create_compute_pipelines(
    _d: vk::Device,
    _cache: vk::PipelineCache,
    count: u32,
    infos: *const vk::ComputePipelineCreateInfo<'_>,
    _a: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Pipeline,
) -> vk::Result {
    let mut result = vk::Result::SUCCESS;
    for (n, i) in sl(infos, count).iter().enumerate() {
        let s = &i.stage;
        let m = get::<ShaderModule>(s.module.as_raw());
        let entry = CStr::from_ptr(s.p_name).to_string_lossy().into_owned();
        let spec = spec_of(s.p_specialization_info);
        match translate(m, false, &spec, &entry) {
            Ok((wgsl, bindings)) => {
                let layout = (!i.layout.is_null()).then(|| get::<Arc<LayoutData>>(i.layout.as_raw()).clone());
                *out.add(n) = vk::Pipeline::from_raw(boxed(Pipeline { compute: Some((wgsl, entry)), bindings, layout, ..Pipeline::empty() }));
            }
            Err(e) => {
                log(&format!("compute shader translation failed: {e}"));
                if compat() {
                    *out.add(n) = vk::Pipeline::from_raw(crate::stubs::DUMMY);
                } else {
                    *out.add(n) = vk::Pipeline::null();
                    result = vk::Result::ERROR_FEATURE_NOT_PRESENT;
                }
            }
        }
    }
    result
}

fn compare_op(c: vk::CompareOp) -> &'static str {
    match c {
        vk::CompareOp::NEVER => "never",
        vk::CompareOp::LESS => "less",
        vk::CompareOp::EQUAL => "equal",
        vk::CompareOp::LESS_OR_EQUAL => "less-equal",
        vk::CompareOp::GREATER => "greater",
        vk::CompareOp::NOT_EQUAL => "not-equal",
        vk::CompareOp::GREATER_OR_EQUAL => "greater-equal",
        _ => "always",
    }
}

fn blend_factor(f: vk::BlendFactor) -> &'static str {
    match f {
        vk::BlendFactor::ZERO => "zero",
        vk::BlendFactor::SRC_COLOR => "src",
        vk::BlendFactor::ONE_MINUS_SRC_COLOR => "one-minus-src",
        vk::BlendFactor::DST_COLOR => "dst",
        vk::BlendFactor::ONE_MINUS_DST_COLOR => "one-minus-dst",
        vk::BlendFactor::SRC_ALPHA => "src-alpha",
        vk::BlendFactor::ONE_MINUS_SRC_ALPHA => "one-minus-src-alpha",
        vk::BlendFactor::DST_ALPHA => "dst-alpha",
        vk::BlendFactor::ONE_MINUS_DST_ALPHA => "one-minus-dst-alpha",
        vk::BlendFactor::CONSTANT_COLOR | vk::BlendFactor::CONSTANT_ALPHA => "constant",
        vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR | vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA => "one-minus-constant",
        vk::BlendFactor::SRC_ALPHA_SATURATE => "src-alpha-saturated",
        _ => "one",
    }
}

fn blend_op(o: vk::BlendOp) -> &'static str {
    match o {
        vk::BlendOp::SUBTRACT => "subtract",
        vk::BlendOp::REVERSE_SUBTRACT => "reverse-subtract",
        vk::BlendOp::MIN => "min",
        vk::BlendOp::MAX => "max",
        _ => "add",
    }
}

fn wgpu_depth_format(f: vk::Format) -> Option<&'static str> {
    Some(match f {
        vk::Format::D32_SFLOAT => "depth32float",
        vk::Format::D16_UNORM => "depth16unorm",
        vk::Format::D24_UNORM_S8_UINT => "depth24plus-stencil8",
        vk::Format::X8_D24_UNORM_PACK32 => "depth24plus",
        vk::Format::D32_SFLOAT_S8_UINT => "depth32float-stencil8",
        _ => return None,
    })
}

fn has_stencil(f: vk::Format) -> bool {
    matches!(f, vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT)
}

fn stencil_op(o: vk::StencilOp) -> &'static str {
    match o {
        vk::StencilOp::ZERO => "zero",
        vk::StencilOp::REPLACE => "replace",
        vk::StencilOp::INCREMENT_AND_CLAMP => "increment-clamp",
        vk::StencilOp::DECREMENT_AND_CLAMP => "decrement-clamp",
        vk::StencilOp::INVERT => "invert",
        vk::StencilOp::INCREMENT_AND_WRAP => "increment-wrap",
        vk::StencilOp::DECREMENT_AND_WRAP => "decrement-wrap",
        _ => "keep",
    }
}

fn stencil_face(s: &vk::StencilOpState) -> Value {
    json!({ "compare": compare_op(s.compare_op), "failOp": stencil_op(s.fail_op), "depthFailOp": stencil_op(s.depth_fail_op), "passOp": stencil_op(s.pass_op) })
}

fn vertex_format(f: vk::Format) -> Option<&'static str> {
    Some(match f {
        vk::Format::R32_SFLOAT => "float32",
        vk::Format::R32G32_SFLOAT => "float32x2",
        vk::Format::R32G32B32_SFLOAT => "float32x3",
        vk::Format::R32G32B32A32_SFLOAT => "float32x4",
        vk::Format::R32_UINT => "uint32",
        vk::Format::R32G32_UINT => "uint32x2",
        vk::Format::R32G32B32_UINT => "uint32x3",
        vk::Format::R32G32B32A32_UINT => "uint32x4",
        vk::Format::R32_SINT => "sint32",
        vk::Format::R32G32_SINT => "sint32x2",
        vk::Format::R32G32B32_SINT => "sint32x3",
        vk::Format::R32G32B32A32_SINT => "sint32x4",
        vk::Format::R8G8B8A8_UNORM => "unorm8x4",
        vk::Format::R8G8B8A8_UINT => "uint8x4",
        vk::Format::R16G16_SFLOAT => "float16x2",
        vk::Format::R16G16B16A16_SFLOAT => "float16x4",
        _ => return None,
    })
}

/// Vulkan vertex bindings + attributes → WebGPU vertex buffer layouts (indexed by binding slot).
unsafe fn vertex_layout(state: *const vk::PipelineVertexInputStateCreateInfo<'_>) -> Result<Value, String> {
    if state.is_null() {
        return Ok(json!([]));
    }
    let s = &*state;
    let bindings = std::slice::from_raw_parts(s.p_vertex_binding_descriptions, s.vertex_binding_description_count as usize);
    let attrs = std::slice::from_raw_parts(s.p_vertex_attribute_descriptions, s.vertex_attribute_description_count as usize);
    let slots = bindings.iter().map(|b| b.binding + 1).max().unwrap_or(0);
    let mut out = vec![];
    for slot in 0..slots {
        let Some(b) = bindings.iter().find(|b| b.binding == slot) else {
            out.push(Value::Null); // unused slot
            continue;
        };
        let mut list = vec![];
        for a in attrs.iter().filter(|a| a.binding == slot) {
            let format = vertex_format(a.format).ok_or(format!("vertex format {:?} not supported yet", a.format))?;
            list.push(json!({ "shaderLocation": a.location, "offset": a.offset, "format": format }));
        }
        out.push(json!({
            "arrayStride": b.stride,
            "stepMode": if b.input_rate == vk::VertexInputRate::INSTANCE { "instance" } else { "vertex" },
            "attributes": list,
        }));
    }
    Ok(Value::Array(out))
}

// ------------------------------------------------------------------ command buffers

unsafe extern "system" fn create_command_pool(
    _d: vk::Device,
    _i: *const vk::CommandPoolCreateInfo<'_>,
    _a: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::CommandPool,
) -> vk::Result {
    *out = vk::CommandPool::from_raw(1);
    vk::Result::SUCCESS
}

unsafe extern "system" fn reset_command_pool(_d: vk::Device, _p: vk::CommandPool, _f: vk::CommandPoolResetFlags) -> vk::Result {
    vk::Result::SUCCESS
}

unsafe extern "system" fn allocate_command_buffers(
    _d: vk::Device,
    info: *const vk::CommandBufferAllocateInfo<'_>,
    out: *mut vk::CommandBuffer,
) -> vk::Result {
    for n in 0..(*info).command_buffer_count as usize {
        *out.add(n) = vk::CommandBuffer::from_raw(make_handle(CommandBuffer { cmds: vec![] }) as u64);
    }
    vk::Result::SUCCESS
}

unsafe extern "system" fn free_command_buffers(_d: vk::Device, _p: vk::CommandPool, n: u32, cbs: *const vk::CommandBuffer) {
    for cb in std::slice::from_raw_parts(cbs, n as usize) {
        free_handle::<CommandBuffer>(cb.as_raw());
    }
}

unsafe fn cb<'a>(c: vk::CommandBuffer) -> &'a mut CommandBuffer {
    obj::<CommandBuffer>(c.as_raw())
}

unsafe extern "system" fn begin_command_buffer(c: vk::CommandBuffer, _i: *const vk::CommandBufferBeginInfo<'_>) -> vk::Result {
    cb(c).cmds.clear();
    vk::Result::SUCCESS
}
unsafe extern "system" fn end_command_buffer(_c: vk::CommandBuffer) -> vk::Result {
    vk::Result::SUCCESS
}
unsafe extern "system" fn reset_command_buffer(c: vk::CommandBuffer, _f: vk::CommandBufferResetFlags) -> vk::Result {
    cb(c).cmds.clear();
    vk::Result::SUCCESS
}

fn clear_val(v: &vk::ClearValue) -> ClearVal {
    // The union's two views overlap: colour is four floats, depth/stencil is a float and a uint.
    unsafe { (v.color.float32, v.depth_stencil.depth, v.depth_stencil.stencil) }
}

unsafe extern "system" fn cmd_begin_render_pass(c: vk::CommandBuffer, info: *const vk::RenderPassBeginInfo<'_>, _s: vk::SubpassContents) {
    let i = &*info;
    let clears = sl(i.p_clear_values, i.clear_value_count).iter().map(clear_val).collect();
    cb(c).cmds.push(Cmd::BeginPass { rp: i.render_pass.as_raw(), fb: i.framebuffer.as_raw(), clears });
}
unsafe extern "system" fn cmd_next_subpass(c: vk::CommandBuffer, _s: vk::SubpassContents) {
    cb(c).cmds.push(Cmd::NextSubpass);
}
unsafe extern "system" fn cmd_end_render_pass(c: vk::CommandBuffer) {
    cb(c).cmds.push(Cmd::EndPass);
}
unsafe extern "system" fn cmd_execute_commands(c: vk::CommandBuffer, n: u32, secondary: *const vk::CommandBuffer) {
    for s in sl(secondary, n) {
        let cmds = cb(*s).cmds.clone();
        cb(c).cmds.extend(cmds);
    }
}
unsafe extern "system" fn cmd_bind_pipeline(c: vk::CommandBuffer, bp: vk::PipelineBindPoint, p: vk::Pipeline) {
    match bp {
        vk::PipelineBindPoint::GRAPHICS => cb(c).cmds.push(Cmd::BindPipeline(p.as_raw())),
        vk::PipelineBindPoint::COMPUTE => cb(c).cmds.push(Cmd::BindComputePipeline(p.as_raw())),
        _ => {}
    }
}
unsafe extern "system" fn cmd_draw(c: vk::CommandBuffer, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32) {
    cb(c).cmds.push(Cmd::Draw { vertex_count, instance_count, first_vertex, first_instance });
}
unsafe extern "system" fn cmd_draw_indirect(c: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count: u32, stride: u32) {
    cb(c).cmds.push(Cmd::DrawIndirect { buffer: buffer.as_raw(), offset, count, stride, indexed: false });
}
unsafe extern "system" fn cmd_draw_indexed_indirect(c: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count: u32, stride: u32) {
    cb(c).cmds.push(Cmd::DrawIndirect { buffer: buffer.as_raw(), offset, count, stride, indexed: true });
}
unsafe extern "system" fn cmd_dispatch(c: vk::CommandBuffer, x: u32, y: u32, z: u32) {
    cb(c).cmds.push(Cmd::Dispatch { x, y, z });
}
unsafe extern "system" fn cmd_dispatch_base(c: vk::CommandBuffer, _bx: u32, _by: u32, _bz: u32, x: u32, y: u32, z: u32) {
    // A non-zero base only shifts gl_WorkGroupID; shaders written for it are rare.
    cb(c).cmds.push(Cmd::Dispatch { x, y, z });
}
unsafe extern "system" fn cmd_dispatch_indirect(c: vk::CommandBuffer, buffer: vk::Buffer, offset: u64) {
    cb(c).cmds.push(Cmd::DispatchIndirect { buffer: buffer.as_raw(), offset });
}
unsafe extern "system" fn cmd_bind_descriptor_sets(
    c: vk::CommandBuffer,
    bp: vk::PipelineBindPoint,
    layout: vk::PipelineLayout,
    first: u32,
    n: u32,
    sets: *const vk::DescriptorSet,
    nd: u32,
    dynamic: *const u32,
) {
    if bp != vk::PipelineBindPoint::GRAPHICS && bp != vk::PipelineBindPoint::COMPUTE {
        return;
    }
    let layout = get::<Arc<LayoutData>>(layout.as_raw()).clone();
    let sets = sl(sets, n).iter().map(|s| s.as_raw()).collect();
    let dynamic = sl(dynamic, nd).to_vec();
    cb(c).cmds.push(Cmd::BindSets { compute: bp == vk::PipelineBindPoint::COMPUTE, layout, first, sets, dynamic });
}

fn buf_image(r: &vk::BufferImageCopy) -> BufImage {
    let s = r.image_subresource;
    BufImage {
        buffer_offset: r.buffer_offset,
        row_length: r.buffer_row_length,
        image_height: r.buffer_image_height,
        mip: s.mip_level,
        layer: s.base_array_layer,
        layers: s.layer_count,
        offset: [r.image_offset.x.max(0) as u32, r.image_offset.y.max(0) as u32, r.image_offset.z.max(0) as u32],
        extent: [r.image_extent.width, r.image_extent.height, r.image_extent.depth],
    }
}

unsafe extern "system" fn cmd_copy_buffer_to_image(
    c: vk::CommandBuffer,
    buffer: vk::Buffer,
    image: vk::Image,
    _layout: vk::ImageLayout,
    n: u32,
    regions: *const vk::BufferImageCopy,
) {
    let regions = sl(regions, n).iter().map(buf_image).collect();
    cb(c).cmds.push(Cmd::CopyBufferToImage { buffer: buffer.as_raw(), image: image.as_raw(), regions });
}
unsafe extern "system" fn cmd_bind_vertex_buffers(
    c: vk::CommandBuffer,
    first: u32,
    n: u32,
    buffers: *const vk::Buffer,
    offsets: *const vk::DeviceSize,
) {
    let bs = sl(buffers, n);
    let os = sl(offsets, n);
    let items = bs.iter().zip(os).map(|(b, o)| (b.as_raw(), *o)).collect();
    cb(c).cmds.push(Cmd::BindVertex { first, items });
}
unsafe extern "system" fn cmd_bind_index_buffer(c: vk::CommandBuffer, buffer: vk::Buffer, offset: vk::DeviceSize, ty: vk::IndexType) {
    cb(c).cmds.push(Cmd::BindIndex { buffer: buffer.as_raw(), offset, u32: ty == vk::IndexType::UINT32 });
}
unsafe extern "system" fn cmd_draw_indexed(
    c: vk::CommandBuffer,
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    vertex_offset: i32,
    first_instance: u32,
) {
    cb(c).cmds.push(Cmd::DrawIndexed { index_count, instance_count, first_index, vertex_offset, first_instance });
}
unsafe extern "system" fn cmd_copy_image_to_buffer(
    c: vk::CommandBuffer,
    image: vk::Image,
    _layout: vk::ImageLayout,
    buffer: vk::Buffer,
    n: u32,
    regions: *const vk::BufferImageCopy,
) {
    let regions = sl(regions, n).iter().map(buf_image).collect();
    cb(c).cmds.push(Cmd::CopyImageToBuffer { image: image.as_raw(), buffer: buffer.as_raw(), regions });
}

// WebGPU tracks hazards and the pass covers the whole target, so these need no translation yet.
#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn cmd_pipeline_barrier(
    _c: vk::CommandBuffer, _s: vk::PipelineStageFlags, _d: vk::PipelineStageFlags, _f: vk::DependencyFlags,
    _a: u32, _b: *const vk::MemoryBarrier<'_>, _cc: u32, _e: *const vk::BufferMemoryBarrier<'_>, _g: u32, _h: *const vk::ImageMemoryBarrier<'_>,
) {}
unsafe extern "system" fn cmd_set_viewport(c: vk::CommandBuffer, first: u32, n: u32, v: *const vk::Viewport) {
    if first == 0 && n > 0 {
        cb(c).cmds.push(Cmd::SetViewport(*v));
    }
}
unsafe extern "system" fn cmd_set_scissor(c: vk::CommandBuffer, first: u32, n: u32, s: *const vk::Rect2D) {
    if first == 0 && n > 0 {
        cb(c).cmds.push(Cmd::SetScissor(*s));
    }
}
unsafe extern "system" fn cmd_set_blend_constants(c: vk::CommandBuffer, v: *const [f32; 4]) {
    cb(c).cmds.push(Cmd::SetBlendConstants(*v));
}
unsafe extern "system" fn cmd_set_stencil_reference(c: vk::CommandBuffer, _face: vk::StencilFaceFlags, reference: u32) {
    cb(c).cmds.push(Cmd::SetStencilReference(reference));
}
unsafe extern "system" fn cmd_push_constants(
    c: vk::CommandBuffer,
    _layout: vk::PipelineLayout,
    _stages: vk::ShaderStageFlags,
    offset: u32,
    size: u32,
    data: *const c_void,
) {
    if offset + size <= 256 {
        cb(c).cmds.push(Cmd::PushConstants { offset, data: std::slice::from_raw_parts(data as *const u8, size as usize).to_vec() });
    }
}
unsafe extern "system" fn cmd_copy_buffer(c: vk::CommandBuffer, src: vk::Buffer, dst: vk::Buffer, n: u32, regions: *const vk::BufferCopy) {
    let regions = sl(regions, n).iter().map(|r| (r.src_offset, r.dst_offset, r.size)).collect();
    cb(c).cmds.push(Cmd::CopyBuffer { src: src.as_raw(), dst: dst.as_raw(), regions });
}
unsafe extern "system" fn cmd_fill_buffer(c: vk::CommandBuffer, dst: vk::Buffer, offset: u64, size: u64, value: u32) {
    cb(c).cmds.push(Cmd::FillBuffer { dst: dst.as_raw(), offset, size, value });
}
unsafe extern "system" fn cmd_update_buffer(c: vk::CommandBuffer, dst: vk::Buffer, offset: u64, size: u64, data: *const c_void) {
    cb(c).cmds.push(Cmd::UpdateBuffer { dst: dst.as_raw(), offset, data: std::slice::from_raw_parts(data as *const u8, size as usize).to_vec() });
}
fn sub_range(r: &vk::ImageSubresourceRange) -> SubRange {
    SubRange { base_mip: r.base_mip_level, mips: r.level_count, base_layer: r.base_array_layer, layers: r.layer_count }
}
unsafe extern "system" fn cmd_clear_color_image(
    c: vk::CommandBuffer,
    image: vk::Image,
    _layout: vk::ImageLayout,
    color: *const vk::ClearColorValue,
    n: u32,
    ranges: *const vk::ImageSubresourceRange,
) {
    for r in sl(ranges, n) {
        cb(c).cmds.push(Cmd::ClearImage { image: image.as_raw(), color: (*color).float32, range: sub_range(r) });
    }
}
unsafe extern "system" fn cmd_clear_depth_stencil_image(
    c: vk::CommandBuffer,
    image: vk::Image,
    _layout: vk::ImageLayout,
    value: *const vk::ClearDepthStencilValue,
    n: u32,
    ranges: *const vk::ImageSubresourceRange,
) {
    for r in sl(ranges, n) {
        let depth = r.aspect_mask.contains(vk::ImageAspectFlags::DEPTH).then_some((*value).depth);
        let stencil = r.aspect_mask.contains(vk::ImageAspectFlags::STENCIL).then_some((*value).stencil);
        cb(c).cmds.push(Cmd::ClearDepthImage { image: image.as_raw(), depth, stencil, range: sub_range(r) });
    }
}
fn copy_region(s: &vk::ImageSubresourceLayers, so: vk::Offset3D, d: &vk::ImageSubresourceLayers, d_o: vk::Offset3D, e: vk::Extent3D) -> CopyRegion {
    let u = |v: i32| v.max(0) as u32;
    CopyRegion {
        src_mip: s.mip_level, src_layer: s.base_array_layer, src: [u(so.x), u(so.y), u(so.z)],
        dst_mip: d.mip_level, dst_layer: d.base_array_layer, dst: [u(d_o.x), u(d_o.y), u(d_o.z)],
        size: [e.width, e.height, e.depth], layers: s.layer_count,
    }
}
unsafe extern "system" fn cmd_copy_image(
    c: vk::CommandBuffer,
    src: vk::Image,
    _sl: vk::ImageLayout,
    dst: vk::Image,
    _dl: vk::ImageLayout,
    n: u32,
    regions: *const vk::ImageCopy,
) {
    let regions = sl(regions, n).iter().map(|r| copy_region(&r.src_subresource, r.src_offset, &r.dst_subresource, r.dst_offset, r.extent)).collect();
    cb(c).cmds.push(Cmd::CopyImage { src: src.as_raw(), dst: dst.as_raw(), regions });
}
// Multisampled images are single-sampled on the phone, so a resolve is a plain copy.
unsafe extern "system" fn cmd_resolve_image(
    c: vk::CommandBuffer,
    src: vk::Image,
    _sl: vk::ImageLayout,
    dst: vk::Image,
    _dl: vk::ImageLayout,
    n: u32,
    regions: *const vk::ImageResolve,
) {
    let regions = sl(regions, n).iter().map(|r| copy_region(&r.src_subresource, r.src_offset, &r.dst_subresource, r.dst_offset, r.extent)).collect();
    cb(c).cmds.push(Cmd::CopyImage { src: src.as_raw(), dst: dst.as_raw(), regions });
}
#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn cmd_blit_image(
    c: vk::CommandBuffer,
    src: vk::Image,
    _sl: vk::ImageLayout,
    dst: vk::Image,
    _dl: vk::ImageLayout,
    n: u32,
    regions: *const vk::ImageBlit,
    filter: vk::Filter,
) {
    let regions = sl(regions, n)
        .iter()
        .map(|r| BlitRegion {
            src_mip: r.src_subresource.mip_level,
            src_layer: r.src_subresource.base_array_layer,
            src: [[r.src_offsets[0].x, r.src_offsets[0].y], [r.src_offsets[1].x, r.src_offsets[1].y]],
            dst_mip: r.dst_subresource.mip_level,
            dst_layer: r.dst_subresource.base_array_layer,
            dst: [[r.dst_offsets[0].x, r.dst_offsets[0].y], [r.dst_offsets[1].x, r.dst_offsets[1].y]],
            layers: r.src_subresource.layer_count,
        })
        .collect();
    cb(c).cmds.push(Cmd::BlitImage { src: src.as_raw(), dst: dst.as_raw(), regions, linear: filter != vk::Filter::NEAREST });
}
unsafe extern "system" fn cmd_clear_attachments(c: vk::CommandBuffer, n: u32, a: *const vk::ClearAttachment, _m: u32, _r: *const vk::ClearRect) {
    let (mut colors, mut depth, mut stencil) = (vec![], None, None);
    for at in sl(a, n) {
        if at.aspect_mask.contains(vk::ImageAspectFlags::COLOR) {
            colors.push((at.color_attachment, at.clear_value.color.float32));
        }
        if at.aspect_mask.contains(vk::ImageAspectFlags::DEPTH) {
            depth = Some(at.clear_value.depth_stencil.depth);
        }
        if at.aspect_mask.contains(vk::ImageAspectFlags::STENCIL) {
            stencil = Some(at.clear_value.depth_stencil.stencil);
        }
    }
    cb(c).cmds.push(Cmd::ClearAttachments { colors, depth, stencil });
}


// ------------------------------------------------------------------ queries

/// Query pools exist so apps can create and read them. Occlusion queries always answer "visible"
/// (a game that culls on a zero answer would otherwise draw nothing); everything else reads as 0.
struct QueryPool {
    ty: vk::QueryType,
}

unsafe extern "system" fn create_query_pool(
    _d: vk::Device,
    info: *const vk::QueryPoolCreateInfo<'_>,
    _a: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::QueryPool,
) -> vk::Result {
    *out = vk::QueryPool::from_raw(boxed(QueryPool { ty: (*info).query_type }));
    vk::Result::SUCCESS
}

unsafe fn write_query_results(pool: &QueryPool, count: u32, data: *mut u8, stride: u64, flags: vk::QueryResultFlags) {
    let wide = flags.contains(vk::QueryResultFlags::TYPE_64);
    let values = [if pool.ty == vk::QueryType::OCCLUSION { 1u64 } else { 0 }, 1]; // result, availability
    let n = if flags.contains(vk::QueryResultFlags::WITH_AVAILABILITY) { 2 } else { 1 };
    for q in 0..count as u64 {
        let at = data.add((q * stride) as usize);
        for (k, v) in values.iter().enumerate().take(n) {
            if wide {
                (at as *mut u64).add(k).write_unaligned(*v);
            } else {
                (at as *mut u32).add(k).write_unaligned(*v as u32);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn get_query_pool_results(
    _d: vk::Device,
    pool: vk::QueryPool,
    _first: u32,
    count: u32,
    size: usize,
    data: *mut c_void,
    stride: u64,
    flags: vk::QueryResultFlags,
) -> vk::Result {
    let _ = size;
    write_query_results(get::<QueryPool>(pool.as_raw()), count, data as *mut u8, stride, flags);
    vk::Result::SUCCESS
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn cmd_copy_query_pool_results(
    c: vk::CommandBuffer,
    pool: vk::QueryPool,
    first: u32,
    count: u32,
    buffer: vk::Buffer,
    offset: u64,
    stride: u64,
    flags: vk::QueryResultFlags,
) {
    cb(c).cmds.push(Cmd::CopyQueryResults { pool: pool.as_raw(), first, count, buffer: buffer.as_raw(), offset, stride, flags });
}

// ------------------------------------------------------------------ sync

unsafe extern "system" fn create_fence(
    _d: vk::Device,
    info: *const vk::FenceCreateInfo<'_>,
    _a: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Fence,
) -> vk::Result {
    let signaled = (*info).flags.contains(vk::FenceCreateFlags::SIGNALED);
    *out = vk::Fence::from_raw(boxed(Fence { signaled }));
    vk::Result::SUCCESS
}
unsafe extern "system" fn reset_fences(_d: vk::Device, n: u32, fences: *const vk::Fence) -> vk::Result {
    for f in std::slice::from_raw_parts(fences, n as usize) {
        get::<Fence>(f.as_raw()).signaled = false;
    }
    vk::Result::SUCCESS
}
unsafe extern "system" fn get_fence_status(_d: vk::Device, f: vk::Fence) -> vk::Result {
    if let Err(e) = flush(None) {
        log(&format!("work failed on the phone: {e}"));
        return vk::Result::ERROR_DEVICE_LOST;
    }
    if get::<Fence>(f.as_raw()).signaled { vk::Result::SUCCESS } else { vk::Result::NOT_READY }
}
unsafe extern "system" fn wait_for_fences(_d: vk::Device, n: u32, fences: *const vk::Fence, _all: vk::Bool32, _t: u64) -> vk::Result {
    // Submitted work is batched; waiting is where it actually goes to the phone.
    if let Err(e) = flush(None) {
        log(&format!("work failed on the phone: {e}"));
        return vk::Result::ERROR_DEVICE_LOST;
    }
    let all = std::slice::from_raw_parts(fences, n as usize).iter().all(|f| get::<Fence>(f.as_raw()).signaled);
    if all { vk::Result::SUCCESS } else { vk::Result::TIMEOUT }
}
pub(crate) unsafe fn signal_fence(f: vk::Fence) {
    get::<Fence>(f.as_raw()).signaled = true;
}
pub(crate) unsafe fn wait_idle() -> vk::Result {
    let r = flush(None);
    drain();
    match r {
        Ok(_) => vk::Result::SUCCESS,
        Err(e) => {
            log(&format!("work failed on the phone: {e}"));
            vk::Result::ERROR_DEVICE_LOST
        }
    }
}
unsafe extern "system" fn create_semaphore(
    _d: vk::Device,
    _i: *const vk::SemaphoreCreateInfo<'_>,
    _a: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Semaphore,
) -> vk::Result {
    *out = vk::Semaphore::from_raw(1);
    vk::Result::SUCCESS
}

// ------------------------------------------------------------------ submit → phone

fn wgpu_format(f: vk::Format) -> Option<&'static str> {
    Some(match f {
        vk::Format::R8G8B8A8_UNORM => "rgba8unorm",
        vk::Format::R8G8B8A8_SRGB => "rgba8unorm-srgb",
        vk::Format::B8G8R8A8_UNORM => "bgra8unorm",
        vk::Format::B8G8R8A8_SRGB => "bgra8unorm-srgb",
        vk::Format::R16G16B16A16_SFLOAT => "rgba16float",
        vk::Format::R32G32B32A32_SFLOAT => "rgba32float",
        vk::Format::R8_UNORM => "r8unorm",
        vk::Format::R8G8_UNORM => "rg8unorm",
        vk::Format::R16_SFLOAT => "r16float",
        vk::Format::R32_SFLOAT => "r32float",
        vk::Format::A2B10G10R10_UNORM_PACK32 => "rgb10a2unorm",
        vk::Format::B10G11R11_UFLOAT_PACK32 => "rg11b10ufloat",
        vk::Format::R8G8B8A8_SNORM => "rgba8snorm",
        vk::Format::R16_UNORM => "r16unorm",
        vk::Format::R16G16_UNORM => "rg16unorm",
        vk::Format::R16G16B16A16_UNORM => "rgba16unorm",
        vk::Format::R16_SNORM => "r16snorm",
        vk::Format::R16G16_SNORM => "rg16snorm",
        vk::Format::R16G16B16A16_SNORM => "rgba16snorm",
        vk::Format::R8G8B8A8_UINT => "rgba8uint",
        vk::Format::R8G8B8A8_SINT => "rgba8sint",
        vk::Format::R8_SNORM => "r8snorm",
        vk::Format::R8_UINT => "r8uint",
        vk::Format::R8_SINT => "r8sint",
        vk::Format::R8G8_SNORM => "rg8snorm",
        vk::Format::R8G8_UINT => "rg8uint",
        vk::Format::R8G8_SINT => "rg8sint",
        vk::Format::R16_UINT => "r16uint",
        vk::Format::R16_SINT => "r16sint",
        vk::Format::R16G16_SFLOAT => "rg16float",
        vk::Format::R16G16_UINT => "rg16uint",
        vk::Format::R16G16_SINT => "rg16sint",
        vk::Format::R16G16B16A16_UINT => "rgba16uint",
        vk::Format::R16G16B16A16_SINT => "rgba16sint",
        vk::Format::R32_UINT => "r32uint",
        vk::Format::R32_SINT => "r32sint",
        vk::Format::R32G32_SFLOAT => "rg32float",
        vk::Format::R32G32_UINT => "rg32uint",
        vk::Format::R32G32_SINT => "rg32sint",
        vk::Format::R32G32B32A32_UINT => "rgba32uint",
        vk::Format::R32G32B32A32_SINT => "rgba32sint",
        vk::Format::E5B9G9R9_UFLOAT_PACK32 => "rgb9e5ufloat",
        // BC1-3 are decoded to RGBA on the laptop (see bc.rs)
        f if crate::bc::is_decoded(f) => if crate::bc::is_srgb(f) { "rgba8unorm-srgb" } else { "rgba8unorm" },
        other => return wgpu_depth_format(other),
    })
}

/// A frame handed back by the phone for presentation.
pub struct Frame {
    pub codec: String, // "jpeg", "bgra" or "rgba"
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

/// One submit, translated and waiting to be sent. Sending is deferred until something needs the
/// result (fence wait, idle, present), so a submit followed by a present costs one trip.
struct Pending {
    worker: u64,
    job: Value,
    data: Vec<(String, Vec<u8>)>,
    readbacks: Vec<Readback>,
    writebacks: Vec<(String, u64)>, // (name, buffer handle): buffers the phone changed
}

/// An image region the phone sends back to be written into a buffer's memory.
struct Readback {
    name: String,
    memory: u64,
    start: usize,
    width: u32,
    height: u32,
    slices: u32,
    bpp: u64,
    row_length: u32,   // texels per row in the destination
    image_height: u32, // rows per slice in the destination
}

static PENDING: Mutex<Vec<Pending>> = Mutex::new(Vec::new());

/// What the phone already holds of each buffer (as of the jobs sent so far, in order).
/// Per GPU (worker id) -> buffer -> bytes: in dual-GPU mode each GPU has its own copies.
static SHADOW: Mutex<BTreeMap<u64, BTreeMap<u64, Vec<u8>>>> = Mutex::new(BTreeMap::new());
static SHADOW_WORKER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const PAGE: usize = 4096;
/// Changed pages are sent in blocks of this many bytes (a multiple of 4, as WebGPU wants).
const BLOCK: usize = 64;
/// Buffers the app destroyed: the phone can free its copy.
pub(crate) static RELEASED_BUFFERS: Mutex<Vec<String>> = Mutex::new(Vec::new());
/// Forget what the phone holds (after a job was lost or the phone changed): next use re-sends everything.
pub(crate) fn buffer_destroyed(h: u64) {
    for m in SHADOW.lock().unwrap().values_mut() {
        m.remove(&h);
    }
    RELEASED_BUFFERS.lock().unwrap().push(h.to_string());
}
/// GPUs that went away and the GPU that took over their work (the phone's page restarted and
/// reconnected under a new id). Followed when choosing where the next frame goes.
static MOVED: Mutex<BTreeMap<u64, u64>> = Mutex::new(BTreeMap::new());
/// The GPU that now stands in for `worker` (itself if it never went away).
pub(crate) fn live_worker(mut worker: u64) -> u64 {
    let moved = MOVED.lock().unwrap();
    for _ in 0..16 {
        match moved.get(&worker) {
            Some(&w) if w != worker => worker = w,
            _ => break,
        }
    }
    worker
}
/// A reply came from another GPU than the job was made for: the old one is gone. From now on
/// work goes to the new one, which holds nothing yet, so everything is sent again.
fn note_reply_worker(job_worker: u64, reply: &Value) {
    let Some(actual) = reply["timing"]["worker"].as_u64() else { return };
    if actual == 0 || actual == job_worker || dual_on() {
        return;
    }
    let mut moved = MOVED.lock().unwrap();
    if moved.get(&job_worker) == Some(&actual) {
        return;
    }
    moved.insert(job_worker, actual);
    drop(moved);
    log(&format!("GPU {job_worker} went away; GPU {actual} took over, sending it everything again"));
    forget_phone_buffers();
}
pub(crate) fn forget_phone_buffers() {
    SHADOW.lock().unwrap().clear();
    DEFS_GEN.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    SENT_DEFS.lock().unwrap().clear();
}

/// Definitions each GPU already holds ("s"hader, "p"ipeline, "l"ayout, "i"mage + id). They go
/// to the phone once instead of with every job (shaders were most of every job's size).
static SENT_DEFS: Mutex<BTreeMap<u64, std::collections::HashSet<String>>> = Mutex::new(BTreeMap::new());
static DEFS_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// A handle was destroyed: a new object may get the same handle (id), so it is sent again.
pub(crate) fn forget_defs(keys: &[String]) {
    DEFS_GEN.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    for set in SENT_DEFS.lock().unwrap().values_mut() {
        for k in keys {
            set.remove(k);
        }
    }
}

/// Buffer contents (and other blobs) going to the phone with the job.
#[derive(Default)]
struct Blobs {
    worker: u64,
    info: HashMap<u64, (usize, Value)>, // buffer -> (size, patches [[offset, length], ...])
    uploads: Vec<Value>,
    data: Vec<(String, Vec<u8>)>,
    seen_data: std::collections::HashSet<u64>,
    seen_gpu: std::collections::HashSet<u64>,
    extra: u32,
}

impl Blobs {
    /// Ship a buffer's current contents (once per job). `gpu` also makes it a GPU buffer on the
    /// phone (vertex/index/uniform); plain data is just the source of an image copy.
    unsafe fn buffer(&mut self, h: u64, gpu: bool) -> Result<String, String> {
        let id = h.to_string();
        let name = format!("ub{h}");
        if self.seen_data.insert(h) {
            let b = get::<Buffer>(h);
            if b.memory == 0 {
                return Err("buffer used before memory was bound".into());
            }
            let mem = get::<Memory>(b.memory);
            let start = (b.offset as usize).min(mem.data.len());
            let end = (start + b.size as usize).min(mem.data.len());
            let bytes = &mem.data[start..end];
            if gpu {
                // Buffers stay on the phone between jobs; only pages that changed are sent.
                let mut all = SHADOW.lock().unwrap();
                let shadow = all.entry(self.worker).or_default();
                let mut patches: Vec<[usize; 2]> = vec![];
                let mut data = vec![];
                // The game may be writing other parts of this memory right now (next frame's data,
                // from another thread). Each page is read exactly once, so what is sent and what is
                // remembered as sent are always the same bytes. (Reading it twice let a page change
                // in between: the phone then kept stale data, e.g. an old mesh, for a frame.)
                match shadow.get_mut(&h) {
                    Some(prev) if prev.len() == bytes.len() => {
                        let mut page = [0u8; PAGE];
                        let mut at = 0;
                        while at < bytes.len() {
                            let n = PAGE.min(bytes.len() - at);
                            let page = &mut page[..n];
                            page.copy_from_slice(&bytes[at..at + n]);
                            if prev[at..at + n] != *page {
                                // Only the blocks that changed: bytes the laptop didn't change may
                                // have been changed on the phone (by its own copies or shaders),
                                // and sending the whole page would put old values back.
                                let mut b = 0;
                                while b < n {
                                    let m = BLOCK.min(n - b);
                                    let o = at + b;
                                    if prev[o..o + m] != page[b..b + m] {
                                        match patches.last_mut() {
                                            Some([off, len]) if *off + *len == o => *len += m,
                                            _ => patches.push([o, m]),
                                        }
                                        data.extend_from_slice(&page[b..b + m]);
                                        prev[o..o + m].copy_from_slice(&page[b..b + m]);
                                    }
                                    b += m;
                                }
                            }
                            at += n;
                        }
                    }
                    _ => {
                        let snap = bytes.to_vec();
                        patches.push([0, snap.len()]);
                        data.extend_from_slice(&snap);
                        shadow.insert(h, snap);
                    }
                }
                self.info.insert(h, (bytes.len(), json!(patches)));
                self.data.push((name.clone(), data));
            } else {
                SHADOW.lock().unwrap().entry(self.worker).or_default().remove(&h);
                self.info.insert(h, (bytes.len(), json!([[0, bytes.len()]])));
                self.data.push((name.clone(), bytes.to_vec()));
            }
        }
        if gpu && self.seen_gpu.insert(h) {
            let (size, patches) = self.info.get(&h).cloned().unwrap_or((0, json!([])));
            self.uploads.push(json!({ "id": id, "name": name, "persist": true, "size": size, "patches": patches }));
        }
        Ok(id)
    }
    /// Has this buffer already gone to the phone in this job?
    fn on_phone(&self, h: u64) -> bool {
        self.seen_data.contains(&h)
    }
    /// Bytes that are only the source of a copy (e.g. decoded texture data).
    fn raw(&mut self, bytes: Vec<u8>) -> String {
        self.extra += 1;
        let name = format!("raw{}", self.extra);
        self.data.push((name.clone(), bytes));
        name
    }
    /// A small uniform buffer made on the fly (push constants).
    fn blob(&mut self, bytes: Vec<u8>) -> String {
        self.extra += 1;
        let id = format!("pc{}", self.extra);
        self.uploads.push(json!({ "id": id, "name": id }));
        self.data.push((id.clone(), bytes));
        id
    }
}

/// Returns the op and whether the viewport is flipped (negative height, as DXVK and many
/// D3D-style engines use). A flipped viewport is drawn with the unflipped vertex shader.
fn viewport_op(v: &vk::Viewport) -> Option<(Value, bool)> {
    let (mut y, mut h, mut flipped) = (v.y, v.height, false);
    if h < 0.0 {
        y += h;
        h = -h;
        flipped = true;
    }
    (v.width > 0.0 && h > 0.0).then(|| (json!({ "op": "setViewport", "x": v.x, "y": y, "w": v.width, "h": h, "minDepth": v.min_depth, "maxDepth": v.max_depth }), flipped))
}

fn scissor_op(r: &vk::Rect2D) -> Value {
    json!({ "op": "setScissor", "x": r.offset.x.max(0), "y": r.offset.y.max(0), "w": r.extent.width, "h": r.extent.height })
}

fn frame_codec() -> (String, f64) {
    let codec = std::env::var("PHONEGPU_CODEC").unwrap_or_else(|_| "jpeg".into());
    let q = std::env::var("PHONEGPU_JPEG_QUALITY").ok().and_then(|q| q.parse::<f64>().ok()).unwrap_or(0.75);
    (codec, q.clamp(0.1, 1.0))
}

/// An image as the phone needs to create it.
unsafe fn image_json(h: u64, format: &str) -> Value {
    let im = get::<Image>(h);
    let (dimension, depth) = if im.one_d {
        ("1d", 1)
    } else if im.three_d {
        ("3d", im.extent.depth.max(1))
    } else {
        ("2d", im.array_layers.max(1))
    };
    json!({
        "id": h.to_string(), "format": format, "width": im.extent.width, "height": im.extent.height.max(1), "depth": depth,
        "mips": im.mip_levels, "dimension": dimension, "storage": im.usage.contains(vk::ImageUsageFlags::STORAGE),
    })
}

/// (first, count) of a mip or layer range, with "all the rest" resolved.
fn resolve_range(base: u32, count: u32, total: u32) -> (u32, u32) {
    let left = total.saturating_sub(base).max(1);
    (base, if count == u32::MAX { left } else { count.max(1).min(left) })
}

fn mip_size(v: u32, mip: u32) -> u32 {
    (v >> mip.min(31)).max(1)
}

/// The state of the render pass being recorded.
struct Pass {
    rp: u64,
    fb: u64,
    sub: usize,
    clears: Vec<ClearVal>,
    cleared: std::collections::HashSet<usize>,
    /// The beginPass op with its clears removed: what to re-begin with after a mid-pass clear.
    load_begin: Option<Value>,
}

fn strip_clears(v: &mut Value) {
    if let Some(cs) = v["colors"].as_array_mut() {
        for c in cs.iter_mut().filter(|c| !c.is_null()) {
            c["clear"] = Value::Null;
        }
    }
    if !v["depth"].is_null() {
        v["depth"]["clear"] = Value::Null;
        v["depth"]["stencilClear"] = Value::Null;
    }
}

/// The beginPass op for one subpass, or None when there is nothing the phone can draw into.
/// An attachment gets its clear value the first time a subpass uses it.
unsafe fn begin_op(
    rp: &RenderPass,
    fb: &Framebuffer,
    sub: usize,
    clears: &[ClearVal],
    cleared: &mut std::collections::HashSet<usize>,
    add_image: &mut dyn FnMut(u64) -> Result<String, String>,
) -> Result<Option<Value>, String> {
    let Some(sp) = rp.subpasses.get(sub) else { return Ok(None) };
    let mut colors = vec![];
    for slot in &sp.colors {
        let Some(a) = *slot else {
            colors.push(Value::Null);
            continue;
        };
        let Some(&view_h) = fb.views.get(a) else {
            colors.push(Value::Null);
            continue;
        };
        if wgpu_format(rp.atts[a].format).is_none() {
            if compat() {
                log_once(&format!("skipping render passes into {:?} (the phone can't render to it)", rp.atts[a].format));
                return Ok(None);
            }
            return Err(format!("render target format {:?} not supported yet", rp.atts[a].format));
        }
        if !alive::<ImageView>(view_h) || !alive::<Image>(get::<ImageView>(view_h).image) {
            log_once("a render target was already destroyed by the game; skipping that pass");
            return Ok(None);
        }
        let view = get::<ImageView>(view_h);
        let image = add_image(view.image)?;
        let clear = if rp.atts[a].clear && !cleared.contains(&a) { clears.get(a).map(|c| c.0) } else { None };
        cleared.insert(a);
        colors.push(json!({ "image": image, "mip": view.base_mip, "layer": view.base_layer, "layers": view.layers, "clear": clear, "format": wgpu_format(rp.atts[a].format) }));
    }
    while colors.last().is_some_and(|c| c.is_null()) {
        colors.pop();
    }
    let mut depth = Value::Null;
    if let Some(a) = sp.depth {
        if let Some(&view_h) = fb.views.get(a) {
            if wgpu_format(rp.atts[a].format).is_none() {
                if compat() {
                    log_once(&format!("skipping render passes with a {:?} depth buffer (the phone can't use it)", rp.atts[a].format));
                    return Ok(None);
                }
                return Err(format!("depth format {:?} not supported yet", rp.atts[a].format));
            }
            let view = get::<ImageView>(view_h);
            let image = add_image(view.image)?;
            let first = !cleared.contains(&a);
            let clear = (rp.atts[a].clear && first).then(|| clears.get(a).map(|c| c.1)).flatten();
            let stencil_clear = (rp.atts[a].stencil_clear && first).then(|| clears.get(a).map(|c| c.2)).flatten();
            cleared.insert(a);
            depth = json!({ "image": image, "mip": view.base_mip, "layer": view.base_layer, "layers": view.layers, "clear": clear, "stencilClear": stencil_clear });
        }
    }
    if colors.is_empty() && depth.is_null() {
        return Ok(None);
    }
    Ok(Some(json!({ "op": "beginPass", "colors": colors, "depth": depth })))
}

/// Multisampled images are single-sampled on the phone, so resolving a subpass is a copy.
unsafe fn resolve_ops(
    rp: &RenderPass,
    fb: &Framebuffer,
    sub: usize,
    add_image: &mut dyn FnMut(u64) -> Result<String, String>,
) -> Result<Vec<Value>, String> {
    let mut out = vec![];
    let Some(sp) = rp.subpasses.get(sub) else { return Ok(out) };
    for (slot, res) in sp.resolves.iter().enumerate() {
        let (Some(r), Some(Some(a))) = (res, sp.colors.get(slot)) else { continue };
        let (Some(&sv), Some(&dv)) = (fb.views.get(*a), fb.views.get(*r)) else { continue };
        let (s, d) = (get::<ImageView>(sv), get::<ImageView>(dv));
        let (si, di) = (get::<Image>(s.image), get::<Image>(d.image));
        if wgpu_format(si.format).is_none() || si.format != di.format {
            continue;
        }
        let (w, h) = (mip_size(si.extent.width, s.base_mip), mip_size(si.extent.height, s.base_mip));
        out.push(json!({ "op": "copyImage", "src": add_image(s.image)?, "dst": add_image(d.image)?, "regions": [{
            "srcMip": s.base_mip, "srcLayer": s.base_layer, "srcX": 0, "srcY": 0, "srcZ": 0,
            "dstMip": d.base_mip, "dstLayer": d.base_layer, "dstX": 0, "dstY": 0, "dstZ": 0,
            "width": w, "height": h, "depth": 1, "layers": 1 }] }));
    }
    Ok(out)
}

/// Turn recorded commands into a phone job (not sent yet).
// ------------------------------------------------------------------ dual-GPU mode
// PHONEGPU_DUAL_GPU=1: whole frames are shared out between the phone and a WebGPU worker page
// running on this laptop's own GPU (the PhoneGPU app opens one). Each frame goes to whichever GPU
// has fewer frames in flight, so the faster one simply takes more of them. Texture uploads and
// work that creates new images go to both, so each GPU has the game's textures. Effects that
// reuse the previous frame's image (motion blur, TAA, some reflections) see the other GPU's
// older picture: that is the price of this mode, which is why it is a separate mode.

pub(crate) fn dual_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("PHONEGPU_DUAL_GPU").map(|v| v != "0" && !v.is_empty()).unwrap_or(false))
}

use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
static DUAL_BASE: AtomicU64 = AtomicU64::new(0); // the phone
static DUAL_PARTNER: AtomicU64 = AtomicU64::new(0); // the laptop's worker page (0 = none)
static FRAME_WORKER: AtomicU64 = AtomicU64::new(0); // GPU for the frame being built (0 = the phone)
static FRAMES_OUT: Mutex<BTreeMap<u64, i64>> = Mutex::new(BTreeMap::new());
static FRAMES_ON: Mutex<BTreeMap<u64, u64>> = Mutex::new(BTreeMap::new());
static KNOWN_IMAGES: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);
/// Releases not yet sent, per GPU: in dual-GPU mode both hold every resource.
static RELEASE_QUEUES: Mutex<BTreeMap<u64, (Vec<String>, Vec<String>)>> = Mutex::new(BTreeMap::new());

fn dual_pair() -> Option<(u64, u64)> {
    let (b, p) = (DUAL_BASE.load(SeqCst), DUAL_PARTNER.load(SeqCst));
    (dual_on() && b != 0 && p != 0).then_some((b, p))
}

/// The GPU that renders the frame now being recorded.
pub(crate) fn frame_worker(base: u64) -> u64 {
    match FRAME_WORKER.load(SeqCst) {
        w if w != 0 && dual_pair().is_some() => w,
        _ => base,
    }
}

/// The other GPU of the pair, if `worker` is one of them.
fn other_gpu(worker: u64) -> Option<u64> {
    let (b, p) = dual_pair()?;
    if worker == b {
        Some(p)
    } else if worker == p {
        Some(b)
    } else {
        None
    }
}

fn take_releases(worker: u64) -> (Vec<String>, Vec<String>) {
    let images = std::mem::take(&mut *RELEASED.lock().unwrap());
    if !images.is_empty() {
        forget_defs(&images.iter().map(|id| format!("i{id}")).collect::<Vec<_>>());
    }
    let buffers = std::mem::take(&mut *RELEASED_BUFFERS.lock().unwrap());
    if !images.is_empty() {
        if let Some(known) = KNOWN_IMAGES.lock().unwrap().as_mut() {
            for id in &images {
                known.remove(id); // a handle used again later is a new image
            }
        }
    }
    let mut q = RELEASE_QUEUES.lock().unwrap();
    let targets = match dual_pair() {
        Some((b, p)) => vec![b, p],
        None => vec![worker],
    };
    for w in targets {
        let e = q.entry(w).or_default();
        e.0.extend(images.iter().cloned());
        e.1.extend(buffers.iter().cloned());
    }
    std::mem::take(q.entry(worker).or_default())
}

/// Does this job also have to run on the other GPU? (It uploads textures or makes new images.)
fn needs_both_gpus(job: &Value) -> bool {
    let uploads = job["ops"].as_array().is_some_and(|ops| ops.iter().any(|o| o["op"] == "copyBufferToImage"));
    let mut known = KNOWN_IMAGES.lock().unwrap();
    let known = known.get_or_insert_with(Default::default);
    let mut new = false;
    for im in job["images"].as_array().into_iter().flatten() {
        if let Some(id) = im["id"].as_str() {
            new |= known.insert(id.to_string());
        }
    }
    uploads || new
}

/// A copy for the other GPU only keeps the GPU's state in step: nothing comes back from it.
fn mirror_only(p: &mut Pending) {
    p.readbacks.clear();
    p.writebacks.clear();
    p.job["writebacks"] = json!([]);
    p.job["mirror"] = json!(true);
    if let Some(ops) = p.job["ops"].as_array_mut() {
        ops.retain(|o| o["op"] != "copyImageToBuffer");
    }
}

/// Look for the laptop's worker page (every 2 s at most).
fn refresh_partner(base: u64) {
    static CHECKED: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    {
        let mut c = CHECKED.lock().unwrap();
        if c.is_some_and(|t| t.elapsed() < std::time::Duration::from_secs(2)) && DUAL_BASE.load(SeqCst) == base {
            return;
        }
        *c = Some(std::time::Instant::now());
    }
    let partner = crate::phone::connected_phones().into_iter().find(|w| w.local && w.worker_id != base).map(|w| w.worker_id).unwrap_or(0);
    DUAL_BASE.store(base, SeqCst);
    let old = DUAL_PARTNER.swap(partner, SeqCst);
    if old != partner {
        if partner != 0 {
            log(&format!("dual GPU: the laptop's GPU joined (worker {partner}); frames are now shared between it and the phone"));
        } else {
            log("dual GPU: the laptop's GPU is not connected; every frame goes to the phone (is the PhoneGPU app open?)");
        }
        // what the GPUs hold is unknown again: everything is re-sent
        forget_phone_buffers();
        *KNOWN_IMAGES.lock().unwrap() = None;
    }
}

/// After a present: choose the GPU for the next frame.
fn choose_next_frame_gpu(base: u64, used: u64) {
    if !dual_on() {
        return;
    }
    refresh_partner(base);
    let Some((b, p)) = dual_pair() else {
        FRAME_WORKER.store(base, SeqCst);
        return;
    };
    let next = {
        let out = FRAMES_OUT.lock().unwrap();
        let (nb, np) = (out.get(&b).copied().unwrap_or(0), out.get(&p).copied().unwrap_or(0));
        if nb < np {
            b
        } else if np < nb {
            p
        } else if used == b {
            p
        } else {
            b
        }
    };
    FRAME_WORKER.store(next, SeqCst);
    // a line every 3 s on how the frames were shared
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut on = FRAMES_ON.lock().unwrap();
    *on.entry(used).or_default() += 1;
    let mut last = LAST.lock().unwrap();
    if last.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(3)) {
        if last.is_some() {
            log(&format!("dual GPU: last frames - phone {}, laptop {}", on.get(&b).copied().unwrap_or(0), on.get(&p).copied().unwrap_or(0)));
        }
        on.clear();
        *last = Some(std::time::Instant::now());
    }
}

unsafe fn build_job(worker_id: u64, cmds: &[Cmd]) -> Result<Option<Pending>, String> {
    use std::collections::{BTreeSet, HashSet};
    let mut images: Vec<Value> = vec![];
    let mut shaders: Vec<Value> = vec![];
    let mut pipelines: Vec<Value> = vec![];
    let mut compute_pipelines: Vec<Value> = vec![];
    let mut ops: Vec<Value> = vec![];
    let mut seen_images = HashSet::new();
    let mut seen_pipes: HashSet<(u64, bool)> = HashSet::new();
    let mut seen_fs = HashSet::new();
    let mut seen_cpipes = HashSet::new();
    let mut cur_pipe: Option<u64> = None;
    let mut flip = false;
    let mut emitted: Option<(u64, bool)> = None;
    let mut cur_cpipe: Option<u64> = None;
    let mut cemitted: Option<u64> = None;
    let mut readbacks: Vec<Readback> = vec![];
    // Buffers the phone changed during this job; their new contents come back afterwards.
    let mut written: BTreeSet<u64> = BTreeSet::new();
    // Storage buffers bound so far, per bind point (0 graphics, 1 compute): (set, binding) -> buffer.
    let mut storage_bound: [HashMap<(u32, u32), u64>; 2] = [HashMap::new(), HashMap::new()];
    let mut blobs = Blobs { worker: worker_id, ..Default::default() };
    // (In dual-GPU mode jobs alternate between GPUs on purpose; each has its own copies.)
    if !dual_on() && SHADOW_WORKER.swap(worker_id, std::sync::atomic::Ordering::SeqCst) != worker_id {
        forget_phone_buffers();
    }
    let (released, released_buffers) = take_releases(worker_id);
    // what the phone already holds; this job's new definitions count once it is actually built
    // Held while this job is built: a handle destroyed meanwhile (another thread) is forgotten
    // after this job's definitions are recorded, never lost in between. (Before, any destroy
    // during a build threw the whole job's record away, so busy scenes re-sent every shader.)
    let mut defs_lock = SENT_DEFS.lock().unwrap();
    let known_defs = defs_lock.get(&worker_id).cloned().unwrap_or_default();
    let new_defs: std::cell::RefCell<Vec<String>> = Default::default();
    let fresh = |key: String| -> bool {
        if known_defs.contains(&key) {
            return false;
        }
        new_defs.borrow_mut().push(key);
        true
    };
    let mut layouts: Vec<Value> = vec![];
    let mut seen_layouts = HashSet::new();
    let mut add_layout = |l: &Arc<LayoutData>| -> String {
        let id = l.id.to_string();
        if seen_layouts.insert(l.id) && fresh(format!("l{id}")) {
            let sets: Vec<Value> = l.sets.iter().map(|set| Value::Array(set.iter().filter(|b| supported_descriptor(b.ty)).map(|b| {
                json!({ "binding": b.binding, "kind": layout_kind(b.ty), "visibility": b.visibility })
            }).collect())).collect();
            layouts.push(json!({ "id": id, "sets": sets }));
        }
        id
    };
    let mut released = released;
    released.sort();
    released.dedup();

    let mut add_image = |h: u64| -> Result<String, String> {
        let id = h.to_string();
        if seen_images.insert(h) && fresh(format!("i{id}")) {
            let im = get::<Image>(h);
            let format = wgpu_format(im.format).ok_or(format!("image format {:?} not supported yet", im.format))?;
            images.push(image_json(h, format));
        }
        Ok(id)
    };

    // Emulated push constants: the latest values, re-sent as a bind group before each draw/dispatch.
    let mut push_data = [0u8; 256];
    let mut push_written = false;
    let (mut push_dirty_g, mut push_dirty_c) = (false, false);
    let mut cur_layout: Option<Arc<LayoutData>> = None;
    let mut cur_clayout: Option<Arc<LayoutData>> = None;
    let mut skip_draws = false; // current graphics pipeline is one the phone can't run
    let mut skip_dispatch = false; // same for compute
    let mut skip_pass = false; // current subpass renders into something the phone can't draw to
    let mut pass: Option<Pass> = None;

    // Start the pass's current subpass: emit its beginPass op, or note that it can't be drawn.
    macro_rules! start_subpass {
        ($p:expr) => {{
            let p: &mut Pass = $p;
            if !alive::<RenderPass>(p.rp) || !alive::<Framebuffer>(p.fb) {
                log_once("a render pass uses a render pass or framebuffer the game already destroyed; skipping it");
                p.load_begin = None;
                skip_pass = true;
            } else {
            let (rp, fb) = (get::<RenderPass>(p.rp), get::<Framebuffer>(p.fb));
            match begin_op(rp, fb, p.sub, &p.clears, &mut p.cleared, &mut add_image)? {
                Some(begin) => {
                    let mut load = begin.clone();
                    strip_clears(&mut load);
                    p.load_begin = Some(load);
                    ops.push(begin);
                    skip_pass = false;
                }
                None => {
                    p.load_begin = None;
                    skip_pass = true;
                }
            }
            }
        }};
    }
    // End the current subpass: close the pass and do its resolves.
    macro_rules! finish_subpass {
        ($p:expr) => {{
            let p: &Pass = $p;
            if !skip_pass {
                ops.push(json!({ "op": "endPass" }));
                let (rp, fb) = (get::<RenderPass>(p.rp), get::<Framebuffer>(p.fb));
                ops.extend(resolve_ops(rp, fb, p.sub, &mut add_image)?);
            }
        }};
    }

    for c in cmds {
        if skip_pass && !matches!(c, Cmd::EndPass | Cmd::NextSubpass) {
            continue;
        }
        let is_draw = matches!(c, Cmd::Draw { .. } | Cmd::DrawIndexed { .. } | Cmd::DrawIndirect { .. });
        let is_dispatch = matches!(c, Cmd::Dispatch { .. } | Cmd::DispatchIndirect { .. });
        if (skip_draws && is_draw) || (skip_dispatch && is_dispatch) {
            continue;
        }
        for (dirty, layout, compute) in [(&mut push_dirty_g, &cur_layout, false), (&mut push_dirty_c, &cur_clayout, true)] {
            if *dirty && ((compute && is_dispatch) || (!compute && is_draw)) {
                *dirty = false;
                if let Some(l) = layout.clone().filter(|l| l.push_size > 0) {
                    let layout_id = add_layout(&l);
                    let buf = blobs.blob(push_data.to_vec());
                    ops.push(json!({ "op": "setBindGroup", "compute": compute, "layout": layout_id, "set": PUSH_SET,
                        "entries": [{ "kind": "uniform", "binding": 0, "buffer": buf, "offset": 0, "size": l.push_size }] }));
                }
            }
        }
        if let (true, Some(p)) = (is_draw, cur_pipe) {
            if get::<Pipeline>(p).gs.is_some() {
                log_once(&format!("geometry shader pipeline drawn with {}", match c {
                    Cmd::Draw { .. } => "draw",
                    Cmd::DrawIndexed { .. } => "drawIndexed",
                    _ => "an indirect draw (not supported for geometry shaders yet)",
                }));
            }
            if emitted != Some((p, flip)) {
                let pl = get::<Pipeline>(p);
                let base = p.to_string();
                let id = if flip { format!("{base}n") } else { base.clone() };
                if seen_pipes.insert((p, flip)) && fresh(format!("p{id}")) {
                    let vs_wgsl = if flip {
                        pl.vs_noflip
                            .get_or_init(|| {
                                let (spirv, hash, spec) = pl.vs_module.as_ref()?;
                                let m = ShaderModule { spirv: spirv.clone(), hash: *hash };
                                translate(&m, false, spec, &pl.vs_entry).ok().map(|t| match_interpolation(&t.0, &pl.fs_interp))
                            })
                            .clone()
                            .unwrap_or_default()
                    } else {
                        pl.vs_wgsl.clone()
                    };
                    shaders.push(json!({ "id": format!("{id}v"), "wgsl": vs_wgsl }));
                    let fs = if pl.fs_wgsl.is_empty() {
                        Value::Null
                    } else {
                        if seen_fs.insert(p) && fresh(format!("s{base}f")) {
                            shaders.push(json!({ "id": format!("{base}f"), "wgsl": pl.fs_wgsl }));
                        }
                        json!({ "shader": format!("{base}f"), "entry": pl.fs_entry })
                    };
                    let layout = pl.layout.as_ref().map(&mut add_layout);
                    let mut def = json!({
                        "id": id, "layout": layout, "bindings": pl.bindings,
                        "vs": { "shader": format!("{id}v"), "entry": pl.vs_entry }, "fs": fs,
                        "targets": pl.targets, "topology": pl.topology, "cull": pl.cull, "frontFace": pl.front_face,
                        "vertexBuffers": pl.vertex_buffers, "depth": pl.depth,
                    });
                    if let Some((vsc, gsc, meta)) = &pl.gs {
                        if seen_fs.insert(p ^ (1 << 63)) && fresh(format!("s{base}g")) {
                            shaders.push(json!({ "id": format!("{base}gv"), "wgsl": vsc }));
                            shaders.push(json!({ "id": format!("{base}gg"), "wgsl": gsc }));
                        }
                        let mut m = meta.clone();
                        m["vsc"] = json!(format!("{base}gv"));
                        m["gsc"] = json!(format!("{base}gg"));
                        def["gs"] = m;
                    }
                    pipelines.push(def);
                }
                ops.push(json!({ "op": "setPipeline", "pipeline": id }));
                emitted = Some((p, flip));
            }
        }
        if let (true, Some(p)) = (is_dispatch, cur_cpipe) {
            if cemitted != Some(p) {
                let pl = get::<Pipeline>(p);
                let id = format!("c{p}");
                if seen_cpipes.insert(p) && fresh(format!("p{id}")) {
                    if let Some((wgsl, entry)) = &pl.compute {
                        shaders.push(json!({ "id": format!("{id}s"), "wgsl": wgsl }));
                        let layout = pl.layout.as_ref().map(&mut add_layout);
                        compute_pipelines.push(json!({ "id": id, "layout": layout, "bindings": pl.bindings, "shader": format!("{id}s"), "entry": entry }));
                    }
                }
                ops.push(json!({ "op": "setComputePipeline", "pipeline": id }));
                cemitted = Some(p);
            }
        }
        // A draw or dispatch may write the storage buffers it has bound (if its shader says so).
        if is_draw || is_dispatch {
            let (bp, pipe) = if is_dispatch { (1, cur_cpipe) } else { (0, cur_pipe) };
            if let Some(p) = pipe {
                let b = &get::<Pipeline>(p).bindings["buffers"];
                for ((set, binding), buf) in &storage_bound[bp] {
                    if b[format!("{set}:{binding}")] == "storage" {
                        written.insert(*buf);
                    }
                }
            }
        }
        match c {
            Cmd::BeginPass { rp, fb, clears } => {
                let mut p = Pass { rp: *rp, fb: *fb, sub: 0, clears: clears.clone(), cleared: HashSet::new(), load_begin: None };
                start_subpass!(&mut p);
                pass = Some(p);
            }
            Cmd::NextSubpass => {
                if let Some(mut p) = pass.take() {
                    finish_subpass!(&p);
                    p.sub += 1;
                    start_subpass!(&mut p);
                    pass = Some(p);
                }
            }
            Cmd::EndPass => {
                if let Some(p) = pass.take() {
                    finish_subpass!(&p);
                }
                skip_pass = false;
            }
            Cmd::ClearAttachments { colors, depth, stencil } => {
                // Approximated as clearing the whole attachment (the clear rectangle is ignored).
                if let Some(mut begin) = pass.as_ref().and_then(|p| p.load_begin.clone()) {
                    for (slot, rgba) in colors {
                        if let Some(c) = begin["colors"].get_mut(*slot as usize).filter(|c| !c.is_null()) {
                            c["clear"] = json!(rgba);
                        }
                    }
                    if !begin["depth"].is_null() {
                        if let Some(d) = depth {
                            begin["depth"]["clear"] = json!(d);
                        }
                        if let Some(s) = stencil {
                            begin["depth"]["stencilClear"] = json!(s);
                        }
                    }
                    ops.push(json!({ "op": "endPass" }));
                    ops.push(begin);
                }
            }
            Cmd::BindPipeline(p) => {
                skip_draws = *p == crate::stubs::DUMMY || *p == 0;
                if skip_draws {
                    continue;
                }
                let pl = get::<Pipeline>(*p);
                cur_pipe = Some(*p);
                emitted = None; // set right before the next draw, in the variant the viewport needs
                if let Some((v, f)) = pl.viewport.as_ref().and_then(viewport_op) {
                    ops.push(v);
                    flip = f;
                }
                if let Some(r) = pl.scissor.as_ref() { ops.push(scissor_op(r)); }
                if let Some(r) = pl.stencil_ref { ops.push(json!({ "op": "setStencilReference", "value": r })); }
                if let Some(k) = pl.blend_const { ops.push(json!({ "op": "setBlendConstant", "color": k })); }
                cur_layout = pl.layout.clone();
                push_dirty_g = push_written;
            }
            Cmd::BindComputePipeline(p) => {
                skip_dispatch = *p == crate::stubs::DUMMY || *p == 0;
                if skip_dispatch {
                    continue;
                }
                cur_cpipe = Some(*p);
                cemitted = None;
                cur_clayout = get::<Pipeline>(*p).layout.clone();
                push_dirty_c = push_written;
            }
            Cmd::SetViewport(v) => {
                if let Some((op, f)) = viewport_op(v) {
                    ops.push(op);
                    flip = f;
                }
            }
            Cmd::SetScissor(r) => ops.push(scissor_op(r)),
            Cmd::SetBlendConstants(k) => ops.push(json!({ "op": "setBlendConstant", "color": k })),
            Cmd::SetStencilReference(r) => ops.push(json!({ "op": "setStencilReference", "value": r })),
            Cmd::PushConstants { offset, data } => {
                push_data[*offset as usize..*offset as usize + data.len()].copy_from_slice(data);
                push_written = true;
                push_dirty_g = true;
                push_dirty_c = true;
            }
            Cmd::Draw { vertex_count, instance_count, first_vertex, first_instance } => ops.push(json!({
                "op": "draw", "vertexCount": vertex_count, "instanceCount": instance_count,
                "firstVertex": first_vertex, "firstInstance": first_instance,
            })),
            Cmd::BindVertex { first, items } => {
                for (k, (buffer, offset)) in items.iter().enumerate() {
                    let id = blobs.buffer(*buffer, true)?;
                    ops.push(json!({ "op": "setVertexBuffer", "slot": first + k as u32, "buffer": id, "offset": offset }));
                }
            }
            Cmd::BindIndex { buffer, offset, u32: wide } => {
                let id = blobs.buffer(*buffer, true)?;
                ops.push(json!({ "op": "setIndexBuffer", "buffer": id, "offset": offset, "format": if *wide { "uint32" } else { "uint16" } }));
            }
            Cmd::DrawIndexed { index_count, instance_count, first_index, vertex_offset, first_instance } => ops.push(json!({
                "op": "drawIndexed", "indexCount": index_count, "instanceCount": instance_count,
                "firstIndex": first_index, "vertexOffset": vertex_offset, "firstInstance": first_instance,
            })),
            Cmd::DrawIndirect { buffer, offset, count, stride, indexed } => {
                let id = blobs.buffer(*buffer, true)?;
                ops.push(json!({ "op": if *indexed { "drawIndexedIndirect" } else { "drawIndirect" }, "buffer": id,
                    "offset": offset, "count": count, "stride": stride }));
            }
            Cmd::Dispatch { x, y, z } => ops.push(json!({ "op": "dispatch", "x": x, "y": y, "z": z })),
            Cmd::DispatchIndirect { buffer, offset } => {
                let id = blobs.buffer(*buffer, true)?;
                ops.push(json!({ "op": "dispatchIndirect", "buffer": id, "offset": offset }));
            }
            Cmd::BindSets { compute, layout, first, sets, dynamic } => {
                let layout_id = add_layout(layout);
                let bp = *compute as usize;
                let mut next_dynamic = dynamic.iter();
                for (k, set_handle) in sets.iter().enumerate() {
                    let set = get::<DescriptorSet>(*set_handle);
                    let set_index = first + k as u32;
                    let mut entries = vec![];
                    for b in &set.bindings {
                        let is_dynamic = matches!(b.ty, vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC);
                        let extra = if is_dynamic { *next_dynamic.next().unwrap_or(&0) as u64 } else { 0 };
                        if !supported_descriptor(b.ty) {
                            continue;
                        }
                        let kind = layout_kind(b.ty);
                        match set.entries.get(&b.binding) {
                            Some(Entry::Buffer { buffer, offset, range }) => {
                                let start = offset + extra;
                                let size = if *range == vk::WHOLE_SIZE { get::<Buffer>(*buffer).size.saturating_sub(start) } else { *range };
                                let id = blobs.buffer(*buffer, true)?;
                                if kind == "storage" {
                                    storage_bound[bp].insert((set_index, b.binding), *buffer);
                                }
                                entries.push(json!({ "kind": kind, "binding": b.binding, "buffer": id, "offset": start, "size": size }));
                            }
                            Some(Entry::Image { view }) => {
                                let v = get::<ImageView>(*view);
                                if wgpu_format(get::<Image>(v.image).format).is_none() {
                                    // e.g. BC-compressed textures: the phone marks this group unusable and skips its draws
                                    entries.push(json!({ "kind": "missing", "binding": b.binding }));
                                    continue;
                                }
                                let id = add_image(v.image)?;
                                let mut e = json!({ "kind": kind, "binding": b.binding, "image": id,
                                    "baseMip": v.base_mip, "mips": v.mips, "baseLayer": v.base_layer, "layers": v.layers });
                                if let (Some(sw), "texture") = (&v.swizzle, kind) {
                                    e["swizzle"] = json!(sw);
                                }
                                if v.format != get::<Image>(v.image).format {
                                    if let Some(f) = wgpu_format(v.format) {
                                        e["format"] = json!(f);
                                    }
                                }
                                entries.push(e);
                            }
                            Some(Entry::Sampler { desc }) => entries.push(json!({ "kind": "sampler", "binding": b.binding, "desc": desc })),
                            None => entries.push(json!({ "kind": "missing", "binding": b.binding })),
                        }
                    }
                    ops.push(json!({ "op": "setBindGroup", "compute": *compute, "layout": layout_id, "set": set_index, "entries": entries }));
                }
            }
            Cmd::CopyBufferToImage { buffer, image, regions } => {
                let im = get::<Image>(*image);
                if compat() && wgpu_format(im.format).is_none() {
                    continue;
                }
                let fmt = im.format;
                let (bpp, bw, bh) = crate::resources::format_block(fmt);
                for r in regions {
                    let (layer, layers) = if im.three_d { (0, 1) } else { resolve_range(r.layer, r.layers, im.array_layers) };
                    let depth = if im.three_d { r.extent[2].max(1) } else { 1 };
                    let row_length = if r.row_length == 0 { r.extent[0] } else { r.row_length };
                    let image_height = if r.image_height == 0 { r.extent[1] } else { r.image_height };
                    let id = add_image(*image)?;
                    let mut op = json!({ "op": "copyBufferToImage", "image": id, "mip": r.mip, "x": r.offset[0], "y": r.offset[1],
                        "z": r.offset[2], "width": r.extent[0], "height": r.extent[1], "depth": depth, "layer": layer, "layers": layers });
                    if crate::bc::is_decoded(fmt) {
                        let b = get::<Buffer>(*buffer);
                        if b.memory == 0 {
                            return Err("buffer used before memory was bound".into());
                        }
                        let mem = &get::<Memory>(b.memory).data;
                        let slice_bytes = (row_length.div_ceil(bw) as u64) * (image_height.div_ceil(bh) as u64) * bpp;
                        let mut rgba = vec![];
                        for s in 0..(layers * depth) as u64 {
                            let start = ((b.offset + r.buffer_offset + s * slice_bytes) as usize).min(mem.len());
                            rgba.extend(crate::bc::decode(fmt, &mem[start..], r.extent[0], r.extent[1]));
                        }
                        op["data"] = json!(blobs.raw(rgba));
                        op["offset"] = json!(0);
                        op["bpp"] = json!(4);
                        op["rowLength"] = json!(r.extent[0]);
                        op["imageHeight"] = json!(r.extent[1]);
                    } else {
                        // Send exactly the bytes this copy reads, as its own blob. (Reusing the buffer's
                        // job blob broke when the buffer also lives on the phone: that blob then holds
                        // only the changed pages, so text atlases got garbage and lost letters.)
                        let bf = get::<Buffer>(*buffer);
                        if bf.memory == 0 {
                            return Err("buffer used before memory was bound".into());
                        }
                        let mem = &get::<Memory>(bf.memory).data;
                        let end_of_buffer = ((bf.offset + bf.size) as usize).min(mem.len());
                        let start = ((bf.offset + r.buffer_offset) as usize).min(end_of_buffer);
                        let need = row_length as u64 * image_height as u64 * bpp * (layers * depth) as u64;
                        let end = (start as u64 + need).min(end_of_buffer as u64) as usize;
                        op["data"] = json!(blobs.raw(mem[start..end].to_vec()));
                        op["offset"] = json!(0);
                        op["bpp"] = json!(bpp);
                        op["rowLength"] = json!(row_length);
                        op["imageHeight"] = json!(image_height);
                    }
                    ops.push(op);
                }
            }
            Cmd::CopyBuffer { src, dst, regions } => {
                let (sb, db) = (get::<Buffer>(*src), get::<Buffer>(*dst));
                if sb.memory == 0 || db.memory == 0 {
                    return Err("buffer copy before memory was bound".into());
                }
                if blobs.on_phone(*src) || blobs.on_phone(*dst) || written.contains(src) || written.contains(dst) {
                    // One of them already lives on the phone in this job, so the copy has to happen there, in order.
                    let (s, d) = (blobs.buffer(*src, true)?, blobs.buffer(*dst, true)?);
                    ops.push(json!({ "op": "copyBuffer", "src": s, "dst": d, "regions": regions.iter().map(|(a, b, n)| json!([a, b, n])).collect::<Vec<_>>() }));
                    written.insert(*dst);
                }
                // The laptop's copy of the memory does the same copy (in order), so it keeps matching
                // the phone. Otherwise a later upload of these pages sends the old bytes back and the
                // phone draws with stale data for a frame (textures / colours that flicker).
                for (so, d_o, size) in regions {
                    let chunk = get::<Memory>(sb.memory).data[(sb.offset + so) as usize..(sb.offset + so + size) as usize].to_vec();
                    get::<Memory>(db.memory).data[(db.offset + d_o) as usize..(db.offset + d_o + size) as usize].copy_from_slice(&chunk);
                }
            }
            Cmd::FillBuffer { dst, offset, size, value } => {
                let b = get::<Buffer>(*dst);
                if b.memory == 0 {
                    return Err("buffer fill before memory was bound".into());
                }
                let size = if *size == vk::WHOLE_SIZE { b.size - offset } else { *size };
                if blobs.on_phone(*dst) || written.contains(dst) {
                    let id = blobs.buffer(*dst, true)?;
                    ops.push(json!({ "op": "fillBuffer", "buffer": id, "offset": offset, "size": size, "value": value }));
                    written.insert(*dst);
                }
                let region = &mut get::<Memory>(b.memory).data[(b.offset + offset) as usize..(b.offset + offset + size) as usize];
                for (k, byte) in region.iter_mut().enumerate() {
                    *byte = value.to_le_bytes()[k % 4];
                }
            }
            Cmd::UpdateBuffer { dst, offset, data } => {
                let b = get::<Buffer>(*dst);
                if b.memory == 0 {
                    return Err("buffer update before memory was bound".into());
                }
                if blobs.on_phone(*dst) || written.contains(dst) {
                    let id = blobs.buffer(*dst, true)?;
                    let name = blobs.raw(data.clone());
                    ops.push(json!({ "op": "updateBuffer", "buffer": id, "offset": offset, "data": name }));
                    written.insert(*dst);
                }
                let start = (b.offset + offset) as usize;
                get::<Memory>(b.memory).data[start..start + data.len()].copy_from_slice(data);
            }
            Cmd::ClearImage { image, color, range } => {
                let im = get::<Image>(*image);
                if compat() && wgpu_format(im.format).is_none() {
                    continue;
                }
                let id = add_image(*image)?;
                let ((bm, mips), (bl, layers)) = (resolve_range(range.base_mip, range.mips, im.mip_levels), resolve_range(range.base_layer, range.layers, im.array_layers));
                ops.push(json!({ "op": "clearImage", "image": id, "color": color, "baseMip": bm, "mips": mips, "baseLayer": bl, "layers": layers }));
            }
            Cmd::ClearDepthImage { image, depth, stencil, range } => {
                let im = get::<Image>(*image);
                if wgpu_format(im.format).is_none() {
                    continue;
                }
                let id = add_image(*image)?;
                let ((bm, mips), (bl, layers)) = (resolve_range(range.base_mip, range.mips, im.mip_levels), resolve_range(range.base_layer, range.layers, im.array_layers));
                ops.push(json!({ "op": "clearDepth", "image": id, "depth": depth, "stencil": stencil, "baseMip": bm, "mips": mips, "baseLayer": bl, "layers": layers }));
            }
            Cmd::CopyImage { src, dst, regions } => {
                let (si, di) = (get::<Image>(*src), get::<Image>(*dst));
                if wgpu_format(si.format).is_none() || wgpu_format(di.format).is_none() {
                    continue;
                }
                let (s, d) = (add_image(*src)?, add_image(*dst)?);
                let rs: Vec<Value> = regions.iter().map(|r| {
                    let layers = resolve_range(r.src_layer, r.layers, si.array_layers).1.min(resolve_range(r.dst_layer, r.layers, di.array_layers).1);
                    json!({ "srcMip": r.src_mip, "srcLayer": r.src_layer, "srcX": r.src[0], "srcY": r.src[1], "srcZ": r.src[2],
                        "dstMip": r.dst_mip, "dstLayer": r.dst_layer, "dstX": r.dst[0], "dstY": r.dst[1], "dstZ": r.dst[2],
                        "width": r.size[0], "height": r.size[1], "depth": r.size[2].max(1), "layers": layers })
                }).collect();
                ops.push(json!({ "op": "copyImage", "src": s, "dst": d, "regions": rs }));
            }
            Cmd::BlitImage { src, dst, regions, linear } => {
                let (si, di) = (get::<Image>(*src), get::<Image>(*dst));
                if wgpu_format(si.format).is_none() || wgpu_format(di.format).is_none() {
                    continue;
                }
                let (s, d) = (add_image(*src)?, add_image(*dst)?);
                let rs: Vec<Value> = regions.iter().map(|r| {
                    let layers = resolve_range(r.src_layer, r.layers, si.array_layers).1.min(resolve_range(r.dst_layer, r.layers, di.array_layers).1);
                    json!({ "srcMip": r.src_mip, "srcLayer": r.src_layer, "src": r.src, "dstMip": r.dst_mip, "dstLayer": r.dst_layer, "dst": r.dst, "layers": layers })
                }).collect();
                ops.push(json!({ "op": "blit", "src": s, "dst": d, "linear": linear, "regions": rs }));
            }
            Cmd::CopyQueryResults { pool, count, buffer, offset, stride, flags, .. } => {
                let b = get::<Buffer>(*buffer);
                if b.memory == 0 {
                    continue;
                }
                let mem = &mut get::<Memory>(b.memory).data;
                let start = (b.offset + offset) as usize;
                let width = if flags.contains(vk::QueryResultFlags::TYPE_64) { 8 } else { 4 } * if flags.contains(vk::QueryResultFlags::WITH_AVAILABILITY) { 2 } else { 1 };
                let need = (count.saturating_sub(1) as u64 * stride) as usize + width;
                if start + need <= mem.len() {
                    write_query_results(get::<QueryPool>(*pool), *count, mem.as_mut_ptr().add(start), *stride, *flags);
                }
            }
            Cmd::CopyImageToBuffer { image, buffer, regions } => {
                let im = get::<Image>(*image);
                if compat() && wgpu_format(im.format).is_none() {
                    continue;
                }
                let bpp = crate::resources::format_block(im.format).0;
                let b = get::<Buffer>(*buffer);
                if b.memory == 0 {
                    return Err("readback buffer has no memory".into());
                }
                for r in regions {
                    let (layer, layers) = if im.three_d { (0, 1) } else { resolve_range(r.layer, r.layers, im.array_layers) };
                    let depth = if im.three_d { r.extent[2].max(1) } else { 1 };
                    let id = add_image(*image)?;
                    let name = format!("rb{}", readbacks.len());
                    ops.push(json!({ "op": "copyImageToBuffer", "image": id, "target": name, "mip": r.mip, "x": r.offset[0], "y": r.offset[1],
                        "z": r.offset[2], "width": r.extent[0], "height": r.extent[1], "depth": depth, "layer": layer, "layers": layers, "bpp": bpp }));
                    readbacks.push(Readback {
                        name, memory: b.memory, start: (b.offset + r.buffer_offset) as usize, width: r.extent[0], height: r.extent[1],
                        slices: layers * depth, bpp,
                        row_length: if r.row_length == 0 { r.extent[0] } else { r.row_length },
                        image_height: if r.image_height == 0 { r.extent[1] } else { r.image_height },
                    });
                }
            }
        }
    }
    if ops.is_empty() {
        let mut q = RELEASE_QUEUES.lock().unwrap();
        let e = q.entry(worker_id).or_default();
        e.0.extend(released);
        e.1.extend(released_buffers);
        return Ok(None);
    }
    let mut writebacks = vec![];
    let mut writeback_jobs = vec![];
    for h in written {
        SHADOW.lock().unwrap().entry(worker_id).or_default().remove(&h); // the phone is about to change it
        let id = blobs.buffer(h, true)?;
        let name = format!("wb{h}");
        writeback_jobs.push(json!({ "buffer": id, "name": name }));
        writebacks.push((name, h));
    }
    defs_lock.entry(worker_id).or_default().extend(new_defs.take());
    drop(defs_lock);
    let job = json!({ "type": "render", "worker": worker_id, "images": images, "shaders": shaders, "pipelines": pipelines,
        "computePipelines": compute_pipelines, "layouts": layouts, "release": released, "releaseBuffers": released_buffers, "uploads": blobs.uploads,
        "writebacks": writeback_jobs, "ops": ops });
    Ok(Some(Pending { worker: worker_id, job, data: blobs.data, readbacks, writebacks }))
}

/// Ask the phone to also send back this image once the job finishes (for the window).
unsafe fn attach_present(p: &mut Pending, image: u64) {
    let im = get::<Image>(image);
    let id = image.to_string();
    let images = p.job["images"].as_array_mut().unwrap();
    if !images.iter().any(|v| v["id"] == id) {
        if let Some(format) = wgpu_format(im.format) {
            images.push(image_json(image, format));
        }
    }
    let (codec, quality) = frame_codec();
    let bgra = matches!(im.format, vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB);
    // Frames come back at the game's own size. PHONEGPU_STREAM_HEIGHT=<lines> (e.g. 720) caps
    // them: the phone then scales on its GPU, and encoding, the cable and decoding get cheaper.
    let (w, h) = (im.extent.width, im.extent.height);
    let cap = std::env::var("PHONEGPU_STREAM_HEIGHT").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
    let (ow, oh) = if cap > 0 && h > cap { (((w as u64 * cap as u64 / h as u64) as u32 + 1) & !1, cap) } else { (w, h) };
    p.job["present"] = json!({ "image": id, "width": w, "height": h, "outWidth": ow, "outHeight": oh, "bgra": bgra, "codec": codec, "quality": quality });
}

/// Send everything queued so far to the phone. With `present`, that image's frame comes back.
// ------------------------------------------------------------------ pipelined presents

/// Frames whose results the app never reads back (the usual case for a game) don't have to be
/// waited for: they are queued to one background thread, which sends them to the phone in order
/// and shows each frame when it arrives. The app can then record frame N+1 while the phone
/// renders frame N. Work that reads results back drains the queue first, so order is kept.
/// PHONEGPU_PIPELINE=<n> sets how many frames may be in flight (default 2, 0 turns this off).
/// Dropped when a frame's last reply has been handled.
struct FrameGuard;
impl Drop for FrameGuard {
    fn drop(&mut self) {
        *INFLIGHT.0.lock().unwrap() -= 1;
        INFLIGHT.1.notify_all();
    }
}
type Task = Box<dyn FnOnce(Arc<FrameGuard>) + Send>;
static QUEUE: Mutex<Option<std::sync::mpsc::Sender<Task>>> = Mutex::new(None);
static INFLIGHT: (Mutex<usize>, std::sync::Condvar) = (Mutex::new(0), std::sync::Condvar::new());
static JOB_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SHOW_TICKET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SHOW_NEXT: (Mutex<u64>, std::sync::Condvar) = (Mutex::new(0), std::sync::Condvar::new());

/// Frames come back from the phone in bursts (several land together after a slow one). Showing
/// each the moment it lands looks like stutter, so frames are spread out to the recent average
/// pace, never holding one back by more than 40 ms. PHONEGPU_PACING=0 turns this off.
fn pace_frame() {
    use std::time::{Duration, Instant};
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("PHONEGPU_PACING").map(|v| v != "0").unwrap_or(true)) {
        return;
    }
    // (last frame ready, last frame shown, average time between frames being ready, in ms)
    static PACE: Mutex<(Option<Instant>, Option<Instant>, f64)> = Mutex::new((None, None, 0.0));
    let now = Instant::now();
    let wait = {
        let mut p = PACE.lock().unwrap();
        if let Some(prev) = p.0 {
            let gap = now.duration_since(prev).as_secs_f64() * 1000.0;
            if gap < 250.0 {
                p.2 = if p.2 == 0.0 { gap } else { p.2 * 0.9 + gap * 0.1 };
            }
        }
        p.0 = Some(now);
        let target = p.1.map(|s| s + Duration::from_secs_f64(p.2 * 0.85 / 1000.0));
        match target {
            Some(t) if t > now => (t - now).min(Duration::from_millis(40)),
            _ => Duration::ZERO,
        }
    };
    if !wait.is_zero() {
        std::thread::sleep(wait);
    }
    PACE.lock().unwrap().1 = Some(Instant::now());
}

fn pipeline_depth() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("PHONEGPU_PIPELINE").ok().and_then(|v| v.parse().ok()).unwrap_or(8))
}

pub(crate) fn drain() {
    let mut n = INFLIGHT.0.lock().unwrap();
    while *n > 0 {
        n = INFLIGHT.1.wait(n).unwrap();
    }
}

fn enqueue(task: Task) {
    let mut n = INFLIGHT.0.lock().unwrap();
    while *n >= pipeline_depth().max(1) {
        n = INFLIGHT.1.wait(n).unwrap();
    }
    *n += 1;
    drop(n);
    let guard = Arc::new(FrameGuard);
    let mut q = QUEUE.lock().unwrap();
    let tx = q.get_or_insert_with(|| {
        if std::env::var_os("PHONEGPU_ICD_LOG").is_some() {
            // Every 3 s: where is the pipeline? (frames in flight, jobs sent, next frame to show)
            std::thread::spawn(|| loop {
                std::thread::sleep(std::time::Duration::from_secs(3));
                log(&format!(
                    "pipeline: {} frame(s) in flight, {} job(s) sent, {} frame(s) shown, {} presented",
                    *INFLIGHT.0.lock().unwrap(),
                    JOB_SEQ.load(std::sync::atomic::Ordering::SeqCst),
                    *SHOW_NEXT.0.lock().unwrap(),
                    SHOW_TICKET.load(std::sync::atomic::Ordering::SeqCst)
                ));
            });
        }
        let (tx, rx) = std::sync::mpsc::channel::<Task>();
        std::thread::spawn(move || {
            for task in rx {
                task(guard_for_next());
            }
        });
        tx
    });
    NEXT_GUARDS.lock().unwrap().push(guard);
    let _ = tx.send(task);
}
static NEXT_GUARDS: Mutex<Vec<Arc<FrameGuard>>> = Mutex::new(Vec::new());
fn guard_for_next() -> Arc<FrameGuard> {
    NEXT_GUARDS.lock().unwrap().remove(0)
}

fn nothing_to_read_back(list: &[Pending]) -> bool {
    pipeline_depth() > 0 && list.iter().all(|p| p.readbacks.is_empty() && p.writebacks.is_empty())
}

/// Shaders the phone refused to compile: log why, and keep the WGSL next to the log file.
pub(crate) fn report_shader_errors(reply: &Value) {
    if let Some(lines) = reply["phoneLog"].as_array() {
        for l in lines {
            log(&format!("phone says: {}", l.as_str().unwrap_or("")));
        }
    }
    let Some(list) = reply["shaderErrors"].as_array() else { return };
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    for e in list {
        let n = N.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if n >= 40 {
            return;
        }
        log(&format!(
            "phone could not compile shader {}: {}\n    at: {}",
            e["id"].as_str().unwrap_or("?"),
            e["message"].as_str().unwrap_or(""),
            e["line"].as_str().unwrap_or("").trim()
        ));
        let dir = std::env::var_os("PHONEGPU_LOG_FILE").and_then(|f| std::path::PathBuf::from(f).parent().map(|p| p.join("shader-errors")));
        if let (Some(dir), Some(wgsl)) = (dir, e["wgsl"].as_str()) {
            let _ = std::fs::create_dir_all(&dir);
            let _ = std::fs::write(dir.join(format!("{n:03}-{}.wgsl", e["id"].as_str().unwrap_or("x"))), wgsl);
        }
    }
}

/// Send `list` in the background. All of a frame's jobs go out back to back (numbered, so the
/// daemon keeps their order) and their replies are collected in parallel; `show` gets the
/// finished frame of job `present_at`, frames being shown in the order they were presented.
fn json_empty(v: &Value) -> bool {
    v.as_array().is_none_or(|a| a.is_empty())
}

/// Fold jobs that carry no data into the job before them: each job costs a round trip and the
/// phone's fixed per-job work, and a third of a game's jobs are just commands. Only jobs without
/// uploads, releases or read-backs are folded, so nothing can happen in a different order.
fn merge_light_jobs(list: Vec<Pending>, present_at: Option<usize>) -> (Vec<Pending>, Option<usize>) {
    if std::env::var_os("PHONEGPU_NO_MERGE").is_some() {
        return (list, present_at);
    }
    let mut out: Vec<Pending> = Vec::with_capacity(list.len());
    let mut new_present = None;
    for (k, p) in list.into_iter().enumerate() {
        let light = p.data.is_empty()
            && p.readbacks.is_empty()
            && p.writebacks.is_empty()
            && ["uploads", "release", "releaseBuffers", "writebacks"].iter().all(|f| json_empty(&p.job[*f]));
        if let Some(prev) = out.last_mut() {
            // (never when both define the same id differently: a reused handle must keep its new definition)
            let clash = ["images", "shaders", "pipelines", "computePipelines", "layouts"].iter().any(|f| {
                p.job[*f].as_array().into_iter().flatten().any(|v| {
                    prev.job[*f].as_array().into_iter().flatten().any(|w| w["id"] == v["id"] && w != v)
                })
            }) || ["pipelines", "computePipelines"].iter().any(|f| {
                // (a pipeline handle reused for a new pipeline: the earlier draws keep the old one)
                p.job[*f].as_array().into_iter().flatten().any(|v| {
                    prev.job["ops"].as_array().into_iter().flatten().any(|o| (o["op"] == "setPipeline" || o["op"] == "setComputePipeline") && o["pipeline"] == v["id"])
                })
            });
            if light && !clash && prev.worker == p.worker && prev.readbacks.is_empty() && prev.writebacks.is_empty() && prev.job["present"].is_null() {
                let job = p.job;
                for field in ["images", "shaders", "pipelines", "computePipelines", "layouts"] {
                    let Some(items) = job[field].as_array() else { continue };
                    if !prev.job[field].is_array() {
                        prev.job[field] = json!([]);
                    }
                    let have: std::collections::HashSet<String> =
                        prev.job[field].as_array().unwrap().iter().map(|v| v["id"].to_string()).collect();
                    let add: Vec<Value> = items.iter().filter(|v| !have.contains(&v["id"].to_string())).cloned().collect();
                    prev.job[field].as_array_mut().unwrap().extend(add);
                }
                if let Some(ops) = job["ops"].as_array() {
                    let ops = ops.clone();
                    prev.job["ops"].as_array_mut().unwrap().extend(ops);
                }
                if !job["present"].is_null() {
                    prev.job["present"] = job["present"].clone();
                }
                if present_at == Some(k) {
                    new_present = Some(out.len() - 1);
                }
                continue;
            }
        }
        if present_at == Some(k) {
            new_present = Some(out.len());
        }
        out.push(p);
    }
    (out, new_present)
}

/// Pack the whole job (its command list too, which is most of its size) with LZ4 here, fast and
/// on the game's side, so the PhoneGPU app passes it straight on instead of compressing it while
/// later jobs wait in line. The outside keeps only what the app routes by.
/// PHONEGPU_LZ4=0 turns this off (the app then compresses as before).
fn pack_job(job: Value, data: Vec<(String, Vec<u8>)>) -> (Value, Vec<(String, Vec<u8>)>, usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("PHONEGPU_LZ4").map(|v| v != "0").unwrap_or(true)) {
        let raw = data.iter().map(|d| d.1.len()).sum();
        return (job, data, raw);
    }
    let mut outer = json!({ "type": job["type"].clone(), "worker": job["worker"].clone(), "noCompress": true });
    let inner = crate::phone::encode(job, &data).unwrap_or_default();
    outer["packed"] = json!(inner.len());
    (outer, vec![("job".to_string(), crate::lz4::compress(&inner))], inner.len())
}

fn send_in_background(list: Vec<Pending>, present_at: Option<usize>, show: Option<Box<dyn FnOnce(Frame) + Send>>) {
    use std::sync::atomic::Ordering::SeqCst;
    let (list, present_at) = merge_light_jobs(list, present_at);
    let jobs: Vec<(Value, Vec<(String, Vec<u8>)>)> = list.into_iter().map(|p| (p.job, p.data)).collect();
    if let Some(at) = present_at {
        if let Some(w) = jobs.get(at).and_then(|j| j.0["worker"].as_u64()) {
            *FRAMES_OUT.lock().unwrap().entry(w).or_default() += 1;
        }
    }
    enqueue(Box::new(move |guard| {
        let mut show = show;
        for (k, (job, data)) in jobs.into_iter().enumerate() {
            let seq = JOB_SEQ.fetch_add(1, SeqCst);
            let job_worker = job["worker"].as_u64().unwrap_or(0);
            if let Some(dir) = std::env::var_os("PHONEGPU_DUMP_JOBS") {
                if seq < 400 {
                    let _ = std::fs::write(std::path::Path::new(&dir).join(format!("async{seq:04}.json")), serde_json::to_string_pretty(&job).unwrap_or_default());
                }
            }
            let t0 = std::time::Instant::now();
            let (job, data, raw_bytes) = pack_job(job, data);
            let bytes: usize = data.iter().map(|d| d.1.len()).sum();
            let sent = crate::phone::start_job(job, &data, Some(seq));
            if std::env::var_os("PHONEGPU_ICD_LOG").is_some() {
                log(&format!("job {seq}: {} KB sent in {:.0} ms ({} KB before packing)", bytes / 1024, t0.elapsed().as_secs_f64() * 1000.0, raw_bytes / 1024));
            }
            let is_present = present_at == Some(k);
            let show = if is_present { show.take() } else { None };
            let ticket = if is_present { Some(SHOW_TICKET.fetch_add(1, SeqCst)) } else { None };
            let guard = guard.clone();
            std::thread::spawn(move || {
                let _guard = guard;
                let result = sent.and_then(crate::phone::finish_job);
                if is_present {
                    *FRAMES_OUT.lock().unwrap().entry(job_worker).or_default() -= 1;
                }
                if std::env::var_os("PHONEGPU_ICD_LOG").is_some() {
                    let detail = match &result {
                        Ok((r, _)) => format!(
                            "phone {:.0} ms (queued there {:.0} ms), of which {} new pipeline(s) took {:.0} ms; in daemon {:.0} ms, of which waiting for the phone {:.0} ms and {:.0} ms there and back",
                            r["phoneMs"].as_f64().unwrap_or(0.0), r["queuedOnPhoneMs"].as_f64().unwrap_or(0.0), r["newPipelines"].as_u64().unwrap_or(0), r["pipeMs"].as_f64().unwrap_or(0.0),
                            r["timing"]["daemonMs"].as_f64().unwrap_or(0.0), r["timing"]["queueMs"].as_f64().unwrap_or(0.0), r["timing"]["phoneRoundTripMs"].as_f64().unwrap_or(0.0)
                        ),
                        Err(e) => format!("error: {e}"),
                    };
                    log(&format!("job {seq}: reply after {:.0} ms ({detail})", t0.elapsed().as_secs_f64() * 1000.0));
                }
                if let Ok((reply, _)) = &result {
                    note_reply_worker(job_worker, reply);
                    report_shader_errors(reply);
                }
                let frame = match result {
                    // decoded here, in parallel with other frames; only showing waits for its turn
                    Ok((reply, bufs)) if is_present => bufs.into_iter().find(|(n, _)| n == "present").map(|(_, data)| Frame {
                        codec: reply["presentCodec"].as_str().unwrap_or("jpeg").to_string(),
                        width: reply["presentWidth"].as_u64().unwrap_or(0) as u32,
                        height: reply["presentHeight"].as_u64().unwrap_or(0) as u32,
                        data,
                    }).map(crate::swapchain::predecode),
                    Ok(_) => None,
                    Err(e) => {
                        log(&format!("dropped a batch of work: {e}"));
                        forget_phone_buffers();
                        None
                    }
                };
                if let Some(t) = ticket {
                    let mut next = SHOW_NEXT.0.lock().unwrap();
                    while *next != t {
                        next = SHOW_NEXT.1.wait(next).unwrap();
                    }
                    drop(next);
                    pace_frame();
                    if let (Some(show), Some(frame)) = (show, frame) {
                        show(frame);
                    }
                    *SHOW_NEXT.0.lock().unwrap() = t + 1;
                    SHOW_NEXT.1.notify_all();
                }
            });
        }
    }));
}

/// Present `image`: pipelined when possible, otherwise the frame is fetched now and shown at once.
pub(crate) unsafe fn present_flush(base: u64, image: u64, show: Box<dyn FnOnce(Frame) + Send>) -> Result<(), String> {
    let worker = frame_worker(base);
    let r = present_on(worker, image, show);
    choose_next_frame_gpu(base, worker);
    r
}

/// Taking work out of PENDING and queueing it for the phone is one step, in order: several game
/// threads flush (fence polls, presents). When the phone falls behind (a lag spike) each of them
/// waits for a free frame slot, and before this whichever woke first was sent first, so a later
/// batch could reach the phone before an earlier one: its buffer changes landed in the wrong
/// order and definitions it relied on hadn't arrived yet (a car drawn with a tree's data).
static SEND_ORDER: Mutex<()> = Mutex::new(());

unsafe fn present_on(worker: u64, image: u64, show: Box<dyn FnOnce(Frame) + Send>) -> Result<(), String> {
    {
        let _order = SEND_ORDER.lock().unwrap_or_else(|e| e.into_inner());
        let mut pending = PENDING.lock().unwrap();
        if nothing_to_read_back(&pending) {
            let mut list = std::mem::take(&mut *pending);
            drop(pending);
            let at = match list.iter().rposition(|p| p.worker == worker) {
                Some(at) => at,
                None => {
                    let job = json!({ "type": "render", "worker": worker, "images": [], "shaders": [], "pipelines": [], "layouts": [],
                        "release": [], "uploads": [], "ops": [] });
                    list.push(Pending { worker, job, data: vec![], readbacks: vec![], writebacks: vec![] });
                    list.len() - 1
                }
            };
            attach_present(&mut list[at], image);
            send_in_background(list, Some(at), Some(show));
            return Ok(());
        }
    }
    if let Some(frame) = flush(Some((worker, image)))? {
        show(frame);
    }
    Ok(())
}

pub(crate) unsafe fn flush(present: Option<(u64, u64)>) -> Result<Option<Frame>, String> {
    let _order = SEND_ORDER.lock().unwrap_or_else(|e| e.into_inner());
    if present.is_none() {
        let mut pending = PENDING.lock().unwrap();
        if nothing_to_read_back(&pending) {
            let list = std::mem::take(&mut *pending);
            drop(pending);
            if !list.is_empty() {
                send_in_background(list, None, None);
            }
            return Ok(None);
        }
    }
    drain();
    let mut list = std::mem::take(&mut *PENDING.lock().unwrap());
    let mut present_at = None;
    if let Some((worker, image)) = present {
        let at = match list.iter().rposition(|p| p.worker == worker) {
            Some(at) => at,
            None => {
                let job = json!({ "type": "render", "worker": worker, "images": [], "shaders": [], "pipelines": [], "layouts": [],
                    "release": [], "uploads": [], "ops": [] });
                list.push(Pending { worker, job, data: vec![], readbacks: vec![], writebacks: vec![] });
                list.len() - 1
            }
        };
        attach_present(&mut list[at], image);
        present_at = Some(at);
    }
    let mut frame = None;
    for (k, p) in list.into_iter().enumerate() {
        // Debug: PHONEGPU_DUMP_JOBS=<dir> saves the first 40 jobs' JSON (no buffer data).
        if let Some(dir) = std::env::var_os("PHONEGPU_DUMP_JOBS") {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n < 40 {
                let _ = std::fs::write(std::path::Path::new(&dir).join(format!("job{n:03}.json")), serde_json::to_string_pretty(&p.job).unwrap_or_default());
            }
        }
        let t = std::time::Instant::now();
        let (reply, bufs) = match crate::phone::run_job(p.job, &p.data) {
            Ok(r) => r,
            Err(e) if e.starts_with("phone:") => {
                // The phone rejected this batch (something it can't draw yet). Drop it, keep going.
                log(&format!("dropped a batch of work: {e}"));
                forget_phone_buffers();
                continue;
            }
            Err(e) => return Err(e),
        };
        note_reply_worker(p.worker, &reply);
        report_shader_errors(&reply);
        if std::env::var_os("PHONEGPU_ICD_LOG").is_some() {
            log(&format!(
                "phone: gpu {:.1} ms, encode {:.1} ms, phone total {:.1} ms, round trip {:.1} ms, skipped draws {}",
                reply["gpuMs"].as_f64().unwrap_or(0.0),
                reply["encodeMs"].as_f64().unwrap_or(0.0),
                reply["phoneMs"].as_f64().unwrap_or(0.0),
                t.elapsed().as_secs_f64() * 1000.0,
                reply["skippedDraws"].as_u64().unwrap_or(0)
            ));
        }
        for r in p.readbacks {
            let Some((_, pixels)) = bufs.iter().find(|(n, _)| *n == r.name) else { continue };
            let mem = get::<Memory>(r.memory);
            // The phone sends tightly packed rows; the app may want them with a different stride.
            let row = (r.width as u64 * r.bpp) as usize;
            let stride = r.row_length.max(r.width) as usize * r.bpp as usize;
            let slice_stride = stride * r.image_height.max(r.height) as usize;
            for s in 0..r.slices as usize {
                for y in 0..r.height as usize {
                    let from = (s * r.height as usize + y) * row;
                    let to = r.start + s * slice_stride + y * stride;
                    if from + row <= pixels.len() && to + row <= mem.data.len() {
                        mem.data[to..to + row].copy_from_slice(&pixels[from..from + row]);
                    }
                }
            }
        }
        for (name, buffer) in p.writebacks {
            let Some((_, data)) = bufs.iter().find(|(n, _)| *n == name) else { continue };
            let b = get::<Buffer>(buffer);
            if b.memory == 0 {
                continue;
            }
            let mem = get::<Memory>(b.memory);
            let start = (b.offset as usize).min(mem.data.len());
            let end = (start + data.len()).min(mem.data.len());
            mem.data[start..end].copy_from_slice(&data[..end - start]);
        }
        if present_at == Some(k) {
            if let Some((_, data)) = bufs.into_iter().find(|(n, _)| n == "present") {
                frame = Some(Frame {
                    codec: reply["presentCodec"].as_str().unwrap_or("jpeg").to_string(),
                    width: reply["presentWidth"].as_u64().unwrap_or(0) as u32,
                    height: reply["presentHeight"].as_u64().unwrap_or(0) as u32,
                    data,
                });
            }
        }
    }
    Ok(frame)
}

unsafe extern "system" fn queue_submit(queue: vk::Queue, n: u32, submits: *const vk::SubmitInfo<'_>, fence: vk::Fence) -> vk::Result {
    let worker_id = frame_worker(live_worker(obj::<Queue>(queue.as_raw()).worker_id));
    for s in std::slice::from_raw_parts(submits, n as usize) {
        if s.command_buffer_count == 0 {
            continue;
        }
        for c in std::slice::from_raw_parts(s.p_command_buffers, s.command_buffer_count as usize) {
            let cmds = cb(*c).cmds.clone();
            match build_job(worker_id, &cmds) {
                Ok(Some(p)) => {
                    let mirror = other_gpu(worker_id).filter(|_| needs_both_gpus(&p.job));
                    PENDING.lock().unwrap().push(p);
                    if let Some(o) = mirror {
                        match build_job(o, &cmds) {
                            Ok(Some(mut m)) => {
                                mirror_only(&mut m);
                                PENDING.lock().unwrap().push(m);
                            }
                            Ok(None) => {}
                            Err(e) => log(&format!("dual GPU: could not copy a batch to the other GPU: {e}")),
                        }
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    log(&format!("submit failed: {e}"));
                    return vk::Result::ERROR_DEVICE_LOST;
                }
            }
        }
    }
    if fence != vk::Fence::null() {
        get::<Fence>(fence.as_raw()).signaled = true;
    }
    vk::Result::SUCCESS
}

#[cfg(test)]
mod tests {
    #[test]
    fn vertex_positions_are_invariant() {
        // Both ways a vertex shader can return its position: in a struct, or directly.
        for src in [
            "struct O { @builtin(position) p: vec4<f32>, @location(0) c: vec4<f32> }
@vertex fn main(@location(0) x: vec4<f32>) -> O { return O(sin(x) * 2.0, x); }
",
            "@vertex fn main(@location(0) x: vec4<f32>) -> @builtin(position) vec4<f32> { return sin(x); }
",
        ] {
            let mut m = naga::front::wgsl::parse_str(src).unwrap();
            super::invariant_position(&mut m);
            let (_, wgsl) = super::finish_wgsl(m, None, &[]).unwrap();
            assert!(wgsl.contains("@invariant"), "{wgsl}");
            naga::front::wgsl::parse_str(&wgsl).expect("the result is valid WGSL");
        }
    }

    #[test]
    fn nan_bitcasts_become_runtime_values() {
        let src = "fn f() -> vec2<f32> {\n    let a = bitcast<f32>(0x7fc00000u);\n    let b = bitcast<vec2<f32>>(vec2<u32>(4294967295u, 4294967295u));\n    let c = bitcast<u32>(a);\n    return b + vec2(a, bitcast<f32>(c));\n}\n";
        let out = format!("var<private> pg_false: bool = false;\n{}", super::guard_const_bitcasts(src));
        assert!(out.contains("bitcast<vec2<f32>>(select(vec2<u32>(4294967295u, 4294967295u), vec2<u32>(4294967295u, 4294967295u), pg_false))"), "{out}");
        assert!(out.contains("bitcast<f32>(select(0x7fc00000u, 0x7fc00000u, pg_false))"), "{out}");
        assert!(out.contains("bitcast<u32>(a)"), "{out}");
        assert!(out.contains("bitcast<f32>(c)"), "{out}");
    }

    fn job(ops: &[&str], uploads: bool, release: bool) -> super::Pending {
        super::Pending {
            worker: 1,
            job: serde_json::json!({ "type": "render", "images": [{ "id": ops[0] }], "shaders": [], "pipelines": [], "layouts": [],
                "release": if release { serde_json::json!(["9"]) } else { serde_json::json!([]) },
                "uploads": if uploads { serde_json::json!([{ "id": "5", "name": "ub5" }]) } else { serde_json::json!([]) },
                "ops": ops.iter().map(|o| serde_json::json!({ "op": o })).collect::<Vec<_>>() }),
            data: if uploads { vec![("ub5".into(), vec![1, 2, 3])] } else { vec![] },
            readbacks: vec![],
            writebacks: vec![],
        }
    }

    #[test]
    fn data_less_jobs_fold_into_the_previous_one() {
        let list = vec![job(&["a1", "a2"], true, false), job(&["b1"], false, false), job(&["c1"], true, false), job(&["d1"], false, true), job(&["e1"], false, false)];
        let (out, present) = super::merge_light_jobs(list, Some(4));
        let ops: Vec<Vec<String>> = out.iter().map(|p| p.job["ops"].as_array().unwrap().iter().map(|o| o["op"].as_str().unwrap().to_string()).collect()).collect();
        // b folds into a; c has uploads; d releases something; e folds into d
        assert_eq!(ops, vec![vec!["a1", "a2", "b1"], vec!["c1"], vec!["d1", "e1"]]);
        assert_eq!(present, Some(2));
        assert_eq!(out[0].job["images"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn dual_gpu_copies_only_what_both_need() {
        use serde_json::json;
        let mk = |ops: serde_json::Value, images: serde_json::Value| json!({ "ops": ops, "images": images });
        // new image: both GPUs; the same image again: only one; a texture upload: both
        assert!(super::needs_both_gpus(&mk(json!([{ "op": "draw" }]), json!([{ "id": "990001" }]))));
        assert!(!super::needs_both_gpus(&mk(json!([{ "op": "draw" }]), json!([{ "id": "990001" }]))));
        assert!(super::needs_both_gpus(&mk(json!([{ "op": "copyBufferToImage" }]), json!([{ "id": "990001" }]))));
        let mut p = job(&["draw", "copyImageToBuffer"], true, false);
        p.job["writebacks"] = json!([{ "buffer": "1", "name": "wb1" }]);
        super::mirror_only(&mut p);
        assert_eq!(p.job["ops"].as_array().unwrap().len(), 1);
        assert_eq!(p.job["writebacks"], json!([]));
        assert_eq!(p.job["mirror"], json!(true));
    }

    /// PHONEGPU_LZ4_OUT=<dir>: a whole packed job, for the JavaScript unpacking test.
    #[test]
    fn whole_job_packs() {
        let mut p = job(&["draw", "draw", "beginPass"], true, false);
        p.data[0].1 = (0..100_000u32).map(|i| (i % 251) as u8).collect();
        let (outer, data, raw) = super::pack_job(p.job, p.data);
        assert_eq!(outer["type"], "render");
        assert_eq!(outer["packed"].as_u64(), Some(raw as u64));
        assert!(data.len() == 1 && data[0].1.len() < raw / 4, "{} of {raw}", data[0].1.len());
        if let Some(dir) = std::env::var_os("PHONEGPU_LZ4_OUT") {
            std::fs::write(std::path::Path::new(&dir).join("job.msg"), crate::phone::encode(outer, &data).unwrap()).unwrap();
        }
    }

    /// PHONEGPU_TEST_WGSL=<a shader the phone rejected>: after the rewrite it is still valid WGSL.
    #[test]
    fn rejected_shader_still_parses() {
        let Some(path) = std::env::var_os("PHONEGPU_TEST_WGSL") else { return };
        let src = std::fs::read_to_string(path).unwrap();
        let body = src.replacen("diagnostic(off, derivative_uniformity);
", "", 1);
        // saved shaders are cut at 20 000 characters: keep the complete functions
        let body = &body[..body.rfind("
}
").map(|i| i + 3).unwrap_or(body.len())];
        let fixed = format!("var<private> pg_false: bool = false;
{}", super::guard_const_bitcasts(body));
        let m = naga::front::wgsl::parse_str(&fixed).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&fixed)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&m).expect("valid");
    }

    #[test]
    fn msaa_reads_become_plain_loads() {
        let src = "@group(0) @binding(0) var t: texture_multisampled_2d<f32>;\n@group(0) @binding(1) var d: texture_depth_multisampled_2d;\nfn f(p: vec2<i32>, s: i32) -> vec4<f32> { let n = textureNumSamples(t); return textureLoad(t, vec2<i32>(p.x, min(p.y, 3i)), s) + vec4<f32>(textureLoad(d, p, (s + 1i))); }\n";
        let out = super::single_sampled(src);
        assert!(out.contains("var t: texture_2d<f32>") && out.contains("var d: texture_depth_2d;"), "{out}");
        assert!(out.contains("textureLoad(t, vec2<i32>(p.x, min(p.y, 3i)), 0i)") && out.contains("textureLoad(d, p, 0i)") && out.contains("let n = 1u"), "{out}");
        naga::front::wgsl::parse_str(&out).unwrap_or_else(|e| panic!("{}\n{out}", e.emit_to_string(&out)));
    }

    #[test]
    fn vertex_outputs_take_fragment_interpolation() {
        let vs = "struct VertexOutput {\n    @builtin(position) p: vec4<f32>,\n    @location(3) a: vec4<f32>,\n    @location(4) @interpolate(linear) b: f32,\n    @location(5) c: f32,\n}\n@vertex \nfn main(@location(3) x: vec4<f32>) -> VertexOutput {\n    return VertexOutput(x, x, 1.0, 2.0);\n}\n";
        let out = super::match_interpolation(vs, &[(3, "@interpolate(flat) ".into()), (4, String::new())]);
        assert!(out.contains("@location(3) @interpolate(flat) a") && out.contains("@location(4)  b") && out.contains("@location(5) c"), "{out}");
        assert!(out.contains("fn main(@location(3) x"), "{out}");
        naga::front::wgsl::parse_str(&out).unwrap_or_else(|e| panic!("{}\n{out}", e.emit_to_string(&out)));
    }

    /// The phone's integer-to-float copy shader (web/worker.js getSwizzleBlit), all variants.
    #[test]
    fn phone_reinterpret_copy_shader_is_valid() {
        for (ty, conv, out, one) in [("u32", "bitcast<vec4f>", "f", "1.0"), ("i32", "bitcast<vec4f>", "f", "1.0"), ("u32", "vec4f", "f", "1.0"),
            ("f32", "", "f", "1.0"), ("f32", "bitcast<vec4u>", "u", "1u"), ("f32", "bitcast<vec4i>", "i", "1i")] {
            let src = format!("@group(0) @binding(0) var t: texture_2d<{ty}>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {{
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}}
@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4{out} {{
  let c = {conv}(textureLoad(t, vec2i(p.xy), 0));
  return vec4{out}(c.r, {one}, c.b, c.a);
}}");
            let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}\n{src}", e.emit_to_string(&src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&m).unwrap_or_else(|e| panic!("{e:?}\n{src}"));
        }
    }
}
