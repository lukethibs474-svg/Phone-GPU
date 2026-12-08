//! Live window test: a spinning cube in a normal Windows window, rendered on the phone GPU
//! and presented through the PhoneGPU swapchain. Uses push constants (the MVP matrix), a depth
//! buffer, vertex + index buffers. The window title shows the frame rate.
//!
//!   cargo run --release --example cube              (runs until you close the window)
//!   $env:CUBE_FRAMES = 120; cargo run --release --example cube   (self-test, then exits)

use ash::vk;
use std::ffi::CStr;
use std::ptr::{null, null_mut};
use windows_sys::Win32::Foundation::*;
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::WindowsAndMessaging::*;

const W: u32 = 640;
const H: u32 = 480;

const SHADERS: &str = r#"
struct PC { mvp: mat4x4<f32> };
var<push_constant> pc: PC;
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) color: vec3<f32> };
@vertex fn vs(@location(0) p: vec3<f32>, @location(1) c: vec3<f32>) -> VOut {
    var o: VOut;
    o.pos = pc.mvp * vec4(p, 1.0);
    o.color = c;
    return o;
}
@fragment fn fs(@location(0) c: vec3<f32>) -> @location(0) vec4<f32> { return vec4(c, 1.0); }
"#;

fn spirv(stage: naga::ShaderStage, entry: &str) -> Vec<u32> {
    let module = naga::front::wgsl::parse_str(SHADERS).unwrap();
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap();
    let opts = naga::back::spv::Options { flags: naga::back::spv::WriterFlags::empty(), ..Default::default() };
    let pipe = naga::back::spv::PipelineOptions { shader_stage: stage, entry_point: entry.into() };
    naga::back::spv::write_vec(&module, &info, &opts, Some(&pipe)).unwrap()
}

// ---- column-major 4x4 matrices (m[col * 4 + row])
type M4 = [f32; 16];
fn mul(a: &M4, b: &M4) -> M4 {
    let mut r = [0.0; 16];
    for c in 0..4 {
        for row in 0..4 {
            r[c * 4 + row] = (0..4).map(|k| a[k * 4 + row] * b[c * 4 + k]).sum();
        }
    }
    r
}
fn perspective(fovy: f32, aspect: f32, near: f32, far: f32) -> M4 {
    // Vulkan clip space: depth 0..1, +Y down.
    let f = 1.0 / (fovy / 2.0).tan();
    [f / aspect, 0.0, 0.0, 0.0, 0.0, -f, 0.0, 0.0, 0.0, 0.0, far / (near - far), -1.0, 0.0, 0.0, near * far / (near - far), 0.0]
}
fn translate(x: f32, y: f32, z: f32) -> M4 {
    [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, x, y, z, 1.0]
}
fn rot_y(a: f32) -> M4 {
    let (s, c) = a.sin_cos();
    [c, 0.0, -s, 0.0, 0.0, 1.0, 0.0, 0.0, s, 0.0, c, 0.0, 0.0, 0.0, 0.0, 1.0]
}
fn rot_x(a: f32) -> M4 {
    let (s, c) = a.sin_cos();
    [1.0, 0.0, 0.0, 0.0, 0.0, c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, 1.0]
}

unsafe extern "system" fn wndproc(h: HWND, m: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    match m {
        WM_DESTROY => {
            PostQuitMessage(0);
            0
        }
        WM_ERASEBKGND => 1, // the phone's frames fill the window
        _ => DefWindowProcW(h, m, w, l),
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn main() {
    let self_test: u32 = std::env::var("CUBE_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    unsafe {
        // ---- window
        let hinst = GetModuleHandleW(null());
        let class = wide("PhoneGPUCube");
        let wc = WNDCLASSW {
            style: CS_HREDRAW | CS_VREDRAW,
            lpfnWndProc: Some(wndproc),
            hInstance: hinst,
            hCursor: LoadCursorW(null_mut(), IDC_ARROW),
            lpszClassName: class.as_ptr(),
            ..std::mem::zeroed()
        };
        RegisterClassW(&wc);
        let mut r = RECT { left: 0, top: 0, right: W as i32, bottom: H as i32 };
        let style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | WS_VISIBLE; // fixed size
        AdjustWindowRect(&mut r, style, 0);
        let title = wide("PhoneGPU cube");
        let hwnd = CreateWindowExW(0, class.as_ptr(), title.as_ptr(), style, CW_USEDEFAULT, CW_USEDEFAULT, r.right - r.left, r.bottom - r.top, null_mut(), null_mut(), hinst, null());
        assert!(!hwnd.is_null(), "CreateWindowExW failed");

        // ---- Vulkan instance + phone device
        let entry = ash::Entry::load().expect("vulkan-1.dll");
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
        let exts = [ash::khr::surface::NAME.as_ptr(), ash::khr::win32_surface::NAME.as_ptr()];
        let instance = entry
            .create_instance(&vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(&exts), None)
            .expect("instance (are the surface extensions available?)");
        let Some(pd) = instance.enumerate_physical_devices().unwrap().into_iter().find(|pd| {
            let p = instance.get_physical_device_properties(*pd);
            CStr::from_ptr(p.device_name.as_ptr()).to_string_lossy().starts_with("PhoneGPU")
        }) else {
            println!("No PhoneGPU device: start PhoneGPU and connect the phone first.");
            std::process::exit(2);
        };
        let props = instance.get_physical_device_properties(pd);
        let gpu_name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned();
        println!("Rendering on: {gpu_name}");

        let surface_i = ash::khr::surface::Instance::new(&entry, &instance);
        let win32_i = ash::khr::win32_surface::Instance::new(&entry, &instance);
        let surface = win32_i
            .create_win32_surface(&vk::Win32SurfaceCreateInfoKHR::default().hinstance(hinst as isize).hwnd(hwnd as isize), None)
            .unwrap();
        assert!(surface_i.get_physical_device_surface_support(pd, 0, surface).unwrap(), "surface not supported");

        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&prio)];
        let dexts = [ash::khr::swapchain::NAME.as_ptr()];
        let device = instance
            .create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_extension_names(&dexts), None)
            .unwrap();
        let queue = device.get_device_queue(0, 0);
        let swapchain_d = ash::khr::swapchain::Device::new(&instance, &device);

        // ---- swapchain
        let format = vk::Format::B8G8R8A8_UNORM;
        let swapchain = swapchain_d
            .create_swapchain(
                &vk::SwapchainCreateInfoKHR::default()
                    .surface(surface)
                    .min_image_count(2)
                    .image_format(format)
                    .image_color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR)
                    .image_extent(vk::Extent2D { width: W, height: H })
                    .image_array_layers(1)
                    .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
                    .pre_transform(vk::SurfaceTransformFlagsKHR::IDENTITY)
                    .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
                    .present_mode(vk::PresentModeKHR::FIFO)
                    .clipped(true),
                None,
            )
            .unwrap();
        let images = swapchain_d.get_swapchain_images(swapchain).unwrap();

        // ---- depth buffer
        let depth = device
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::D32_SFLOAT)
                    .extent(vk::Extent3D { width: W, height: H, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT),
                None,
            )
            .unwrap();
        let req = device.get_image_memory_requirements(depth);
        let dmem = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(0), None).unwrap();
        device.bind_image_memory(depth, dmem, 0).unwrap();
        let view = |image: vk::Image, fmt: vk::Format, aspect: vk::ImageAspectFlags| {
            device
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(fmt)
                        .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, level_count: 1, layer_count: 1, ..Default::default() }),
                    None,
                )
                .unwrap()
        };
        let depth_view = view(depth, vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH);

        // ---- render pass + framebuffers
        let attach = [
            vk::AttachmentDescription::default()
                .format(format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .final_layout(vk::ImageLayout::PRESENT_SRC_KHR),
            vk::AttachmentDescription::default()
                .format(vk::Format::D32_SFLOAT)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let color_ref = [vk::AttachmentReference { attachment: 0, layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL }];
        let depth_ref = vk::AttachmentReference { attachment: 1, layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)
            .depth_stencil_attachment(&depth_ref)];
        let render_pass = device.create_render_pass(&vk::RenderPassCreateInfo::default().attachments(&attach).subpasses(&subpass), None).unwrap();
        let framebuffers: Vec<_> = images
            .iter()
            .map(|img| {
                let views = [view(*img, format, vk::ImageAspectFlags::COLOR), depth_view];
                device
                    .create_framebuffer(&vk::FramebufferCreateInfo::default().render_pass(render_pass).attachments(&views).width(W).height(H).layers(1), None)
                    .unwrap()
            })
            .collect();

        // ---- geometry: 8 corners (position, color) and 36 indices
        let mut verts = vec![];
        for i in 0..8u32 {
            let (x, y, z) = ((i & 1) as f32, ((i >> 1) & 1) as f32, ((i >> 2) & 1) as f32);
            verts.extend_from_slice(&[x - 0.5, y - 0.5, z - 0.5, x, y, 0.3 + 0.7 * z]);
        }
        let idx: [u16; 36] = [0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3, 0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6];
        let vbytes = verts.len() * 4;
        let total = (vbytes + 72) as u64;
        let geo = device.create_buffer(&vk::BufferCreateInfo::default().size(total).usage(vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER), None).unwrap();
        let req = device.get_buffer_memory_requirements(geo);
        let gmem = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(1), None).unwrap();
        device.bind_buffer_memory(geo, gmem, 0).unwrap();
        let p = device.map_memory(gmem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *mut u8;
        std::ptr::copy_nonoverlapping(verts.as_ptr() as *const u8, p, vbytes);
        std::ptr::copy_nonoverlapping(idx.as_ptr() as *const u8, p.add(vbytes), 72);
        device.unmap_memory(gmem);

        // ---- pipeline (MVP via push constants)
        let vs_code = spirv(naga::ShaderStage::Vertex, "vs");
        let fs_code = spirv(naga::ShaderStage::Fragment, "fs");
        let vs = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vs_code), None).expect("vertex shader");
        let fs = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fs_code), None).expect("fragment shader");
        let stages = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"vs"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"fs"),
        ];
        let pc_range = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::VERTEX, offset: 0, size: 64 }];
        let layout = device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc_range), None).unwrap();
        let vb = [vk::VertexInputBindingDescription { binding: 0, stride: 24, input_rate: vk::VertexInputRate::VERTEX }];
        let va = [
            vk::VertexInputAttributeDescription { location: 0, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 0 },
            vk::VertexInputAttributeDescription { location: 1, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 12 },
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default().vertex_binding_descriptions(&vb).vertex_attribute_descriptions(&va);
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(true).depth_write_enable(true).depth_compare_op(vk::CompareOp::LESS);
        let blend_att = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cbs = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
        let pinfo = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .dynamic_state(&dynamic)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cbs)
            .layout(layout)
            .render_pass(render_pass)];
        let pipeline = device.create_graphics_pipelines(vk::PipelineCache::null(), &pinfo, None).map_err(|e| e.1).expect("pipeline")[0];

        let pool = device
            .create_command_pool(&vk::CommandPoolCreateInfo::default().flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
            .unwrap();
        let cmd = device
            .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))
            .unwrap()[0];
        let fence = device.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None).unwrap();
        let acquired = device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).unwrap();
        let rendered = device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).unwrap();

        // ---- frame loop
        let dc = GetDC(hwnd);
        let sample_points = [(320, 240), (260, 200), (380, 200), (260, 280), (380, 280), (320, 170), (320, 310)];
        let sample = || sample_points.iter().map(|(x, y)| GetPixel(dc, *x, *y)).collect::<Vec<u32>>();
        let mut early = vec![];
        let start = std::time::Instant::now();
        let mut frames = 0u32;
        let mut fps_t = std::time::Instant::now();
        let mut fps_n = 0;
        let mut msg: MSG = std::mem::zeroed();
        'run: loop {
            while PeekMessageW(&mut msg, null_mut(), 0, 0, PM_REMOVE) != 0 {
                if msg.message == WM_QUIT {
                    break 'run;
                }
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            device.reset_fences(&[fence]).unwrap();
            let (index, _) = swapchain_d.acquire_next_image(swapchain, u64::MAX, acquired, vk::Fence::null()).unwrap();

            let t = start.elapsed().as_secs_f32();
            let model = mul(&rot_y(t * 1.2), &rot_x(t * 0.8));
            let mvp = mul(&perspective(1.0, W as f32 / H as f32, 0.1, 10.0), &mul(&translate(0.0, 0.0, -2.6), &model));

            device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
            device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
            let clear = [
                vk::ClearValue { color: vk::ClearColorValue { float32: [0.05, 0.05, 0.15, 1.0] } },
                vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } },
            ];
            let area = vk::Rect2D { extent: vk::Extent2D { width: W, height: H }, ..Default::default() };
            device.cmd_begin_render_pass(
                cmd,
                &vk::RenderPassBeginInfo::default().render_pass(render_pass).framebuffer(framebuffers[index as usize]).render_area(area).clear_values(&clear),
                vk::SubpassContents::INLINE,
            );
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            device.cmd_set_viewport(cmd, 0, &[vk::Viewport { width: W as f32, height: H as f32, max_depth: 1.0, ..Default::default() }]);
            device.cmd_set_scissor(cmd, 0, &[area]);
            device.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::VERTEX, 0, std::slice::from_raw_parts(mvp.as_ptr() as *const u8, 64));
            device.cmd_bind_vertex_buffers(cmd, 0, &[geo], &[0]);
            device.cmd_bind_index_buffer(cmd, geo, vbytes as u64, vk::IndexType::UINT16);
            device.cmd_draw_indexed(cmd, 36, 1, 0, 0, 0);
            device.cmd_end_render_pass(cmd);
            device.end_command_buffer(cmd).unwrap();

            let cmds = [cmd];
            let waits = [acquired];
            let stages_w = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let signals = [rendered];
            device
                .queue_submit(queue, &[vk::SubmitInfo::default().wait_semaphores(&waits).wait_dst_stage_mask(&stages_w).command_buffers(&cmds).signal_semaphores(&signals)], fence)
                .expect("vkQueueSubmit");
            let chains = [swapchain];
            let indices = [index];
            swapchain_d
                .queue_present(queue, &vk::PresentInfoKHR::default().wait_semaphores(&signals).swapchains(&chains).image_indices(&indices))
                .expect("vkQueuePresentKHR");

            frames += 1;
            fps_n += 1;
            if fps_t.elapsed().as_secs_f32() >= 1.0 {
                let fps = fps_n as f32 / fps_t.elapsed().as_secs_f32();
                let t = wide(&format!("PhoneGPU cube - {fps:.1} FPS on {gpu_name}"));
                SetWindowTextW(hwnd, t.as_ptr());
                fps_t = std::time::Instant::now();
                fps_n = 0;
            }
            if self_test > 0 {
                if frames == 10 {
                    early = sample();
                }
                if frames >= self_test {
                    break;
                }
            }
        }

        if self_test > 0 {
            let secs = start.elapsed().as_secs_f32();
            let late = sample();
            let rgb = |c: u32| [(c & 0xff) as u8, ((c >> 8) & 0xff) as u8, ((c >> 16) & 0xff) as u8];
            let is_bg = |c: u32| {
                let p = rgb(c);
                (p[0] as i32 - 13).abs() < 12 && (p[1] as i32 - 13).abs() < 12 && (p[2] as i32 - 38).abs() < 12
            };
            let centre = late[0];
            let moved = early.iter().zip(&late).filter(|(a, b)| a != b).count();
            println!("{frames} frames in {secs:.1} s = {:.1} FPS", frames as f32 / secs);
            println!("centre pixel {:?} (background is [13, 13, 38]); {moved}/{} sample points changed as it spun", rgb(centre), late.len());
            let ok = centre != CLR_INVALID && !is_bg(centre) && moved > 0;
            println!("{}", if ok { "PASS: live cube rendered on the phone GPU and shown in a Windows window" } else { "FAIL: window does not show the spinning cube" });
            ReleaseDC(hwnd, dc);
            device.device_wait_idle().unwrap();
            std::process::exit(if ok { 0 } else { 1 });
        }
        ReleaseDC(hwnd, dc);
        device.device_wait_idle().unwrap();
    }
}
