//! Fourth milestone: depth testing and alpha blending.
//! Blue quad (near, z=0.2) is drawn BEFORE the red quad (far, z=0.7) and must still win where
//! they overlap. A half-transparent green quad (z=0.1, no depth write) blends over both.
//!
//!   cargo run --release --example depth_blend

use ash::vk;
use std::ffi::CStr;

const W: u32 = 256;
const H: u32 = 256;

const SHADERS: &str = r#"
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) color: vec4<f32> };
@vertex fn vs(@location(0) p: vec3<f32>, @location(1) c: vec4<f32>) -> VOut {
    var o: VOut;
    o.pos = vec4(p, 1.0);
    o.color = c;
    return o;
}
@fragment fn fs(@location(0) c: vec4<f32>) -> @location(0) vec4<f32> { return c; }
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

fn save_bmp(path: &str, rgba: &[u8]) {
    let mut f = Vec::new();
    f.extend_from_slice(b"BM");
    for v in [54 + rgba.len() as u32, 0, 54, 40] {
        f.extend_from_slice(&v.to_le_bytes());
    }
    f.extend_from_slice(&(W as i32).to_le_bytes());
    f.extend_from_slice(&(-(H as i32)).to_le_bytes());
    f.extend_from_slice(&1u16.to_le_bytes());
    f.extend_from_slice(&32u16.to_le_bytes());
    for v in [0u32, rgba.len() as u32, 2835, 2835, 0, 0] {
        f.extend_from_slice(&v.to_le_bytes());
    }
    for px in rgba.chunks(4) {
        f.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
    }
    std::fs::write(path, f).unwrap();
}

fn main() {
    unsafe {
        let entry = ash::Entry::load().expect("vulkan-1.dll");
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).unwrap();
        let Some(pd) = instance.enumerate_physical_devices().unwrap().into_iter().find(|pd| {
            let p = instance.get_physical_device_properties(*pd);
            CStr::from_ptr(p.device_name.as_ptr()).to_string_lossy().starts_with("PhoneGPU")
        }) else {
            println!("No PhoneGPU device: start PhoneGPU and connect the phone first.");
            std::process::exit(2);
        };
        let props = instance.get_physical_device_properties(pd);
        println!("Rendering on: {}", CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy());

        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&prio)];
        let device = instance.create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qci), None).unwrap();
        let queue = device.get_device_queue(0, 0);

        // Helpers for host-visible buffers.
        let make_buffer = |size: u64, usage: vk::BufferUsageFlags| {
            let b = device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None).unwrap();
            let req = device.get_buffer_memory_requirements(b);
            let m = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(1), None).unwrap();
            device.bind_buffer_memory(b, m, 0).unwrap();
            (b, m)
        };
        let write = |m: vk::DeviceMemory, at: usize, bytes: &[u8]| {
            let p = device.map_memory(m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *mut u8;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.add(at), bytes.len());
            device.unmap_memory(m);
        };
        let make_image = |w: u32, h: u32, fmt: vk::Format, aspect: vk::ImageAspectFlags, usage: vk::ImageUsageFlags| {
            let i = device
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(fmt)
                        .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(usage),
                    None,
                )
                .unwrap();
            let req = device.get_image_memory_requirements(i);
            let m = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(0), None).unwrap();
            device.bind_image_memory(i, m, 0).unwrap();
            let v = device
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(i)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(fmt)
                        .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, level_count: 1, layer_count: 1, ..Default::default() }),
                    None,
                )
                .unwrap();
            (i, v)
        };

        let format = vk::Format::R8G8B8A8_UNORM;
        let (target, target_view) = make_image(W, H, format, vk::ImageAspectFlags::COLOR, vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC);
        let (_depth, depth_view) = make_image(W, H, vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT);

        // 3 quads x 6 vertices, each vertex: x y z r g b a.
        let quad = |x0: f32, y0: f32, x1: f32, y1: f32, z: f32, c: [f32; 4]| -> Vec<f32> {
            [(x0, y0), (x1, y0), (x1, y1), (x0, y0), (x1, y1), (x0, y1)]
                .iter()
                .flat_map(|(x, y)| [*x, *y, z, c[0], c[1], c[2], c[3]])
                .collect()
        };
        let mut verts = quad(-0.2, -0.5, 0.8, 0.5, 0.2, [0.0, 0.0, 1.0, 1.0]); // blue, near, drawn first
        verts.extend(quad(-0.8, -0.5, 0.2, 0.5, 0.7, [1.0, 0.0, 0.0, 1.0])); // red, far, drawn second
        verts.extend(quad(0.4, -0.9, 0.9, -0.2, 0.1, [0.0, 1.0, 0.0, 0.5])); // green, 50% alpha, nearest
        let bytes = verts.len() * 4;
        let (geo, geo_mem) = make_buffer(bytes as u64, vk::BufferUsageFlags::VERTEX_BUFFER);
        write(geo_mem, 0, std::slice::from_raw_parts(verts.as_ptr() as *const u8, bytes));
        let (readback, readback_mem) = make_buffer((W * H * 4) as u64, vk::BufferUsageFlags::TRANSFER_DST);

        let attach = [
            vk::AttachmentDescription::default()
                .format(format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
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
        let views = [target_view, depth_view];
        let framebuffer = device
            .create_framebuffer(&vk::FramebufferCreateInfo::default().render_pass(render_pass).attachments(&views).width(W).height(H).layers(1), None)
            .unwrap();

        let vs_code = spirv(naga::ShaderStage::Vertex, "vs");
        let fs_code = spirv(naga::ShaderStage::Fragment, "fs");
        let vs = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vs_code), None).expect("vertex shader");
        let fs = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fs_code), None).expect("fragment shader");
        let stages = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"vs"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"fs"),
        ];
        let layout = device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None).unwrap();
        let vb = [vk::VertexInputBindingDescription { binding: 0, stride: 28, input_rate: vk::VertexInputRate::VERTEX }];
        let va = [
            vk::VertexInputAttributeDescription { location: 0, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 0 },
            vk::VertexInputAttributeDescription { location: 1, binding: 0, format: vk::Format::R32G32B32A32_SFLOAT, offset: 12 },
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default().vertex_binding_descriptions(&vb).vertex_attribute_descriptions(&va);
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = [vk::Viewport { width: W as f32, height: H as f32, max_depth: 1.0, ..Default::default() }];
        let scissor = [vk::Rect2D { extent: vk::Extent2D { width: W, height: H }, ..Default::default() }];
        let vp = vk::PipelineViewportStateCreateInfo::default().viewports(&viewport).scissors(&scissor);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        // Opaque: depth test LESS, depth write on, no blending.
        let opaque_att = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let opaque_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&opaque_att);
        let opaque_depth = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS);
        // Transparent: depth test LESS, no depth write, src-alpha blending.
        let clear_att = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let clear_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&clear_att);
        let clear_depth = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(false)
            .depth_compare_op(vk::CompareOp::LESS);
        let base = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .layout(layout)
            .render_pass(render_pass);
        let pinfo = [
            base.depth_stencil_state(&opaque_depth).color_blend_state(&opaque_blend),
            base.depth_stencil_state(&clear_depth).color_blend_state(&clear_blend),
        ];
        let pipes = device.create_graphics_pipelines(vk::PipelineCache::null(), &pinfo, None).map_err(|e| e.1).expect("pipelines");

        let pool = device.create_command_pool(&vk::CommandPoolCreateInfo::default(), None).unwrap();
        let cmd = device
            .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))
            .unwrap()[0];
        device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
        let clear = [
            vk::ClearValue { color: vk::ClearColorValue { float32: [0.05, 0.05, 0.15, 1.0] } },
            vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } },
        ];
        device.cmd_begin_render_pass(
            cmd,
            &vk::RenderPassBeginInfo::default().render_pass(render_pass).framebuffer(framebuffer).render_area(scissor[0]).clear_values(&clear),
            vk::SubpassContents::INLINE,
        );
        device.cmd_bind_vertex_buffers(cmd, 0, &[geo], &[0]);
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipes[0]);
        device.cmd_draw(cmd, 12, 1, 0, 0); // blue then red
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipes[1]);
        device.cmd_draw(cmd, 6, 1, 12, 0); // transparent green
        device.cmd_end_render_pass(cmd);
        let region = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, layer_count: 1, ..Default::default() })
            .image_extent(vk::Extent3D { width: W, height: H, depth: 1 })];
        device.cmd_copy_image_to_buffer(cmd, target, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, readback, &region);
        device.end_command_buffer(cmd).unwrap();

        let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        let cmds = [cmd];
        let t = std::time::Instant::now();
        device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence).expect("vkQueueSubmit");
        device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
        println!("Frame round trip: {:.1} ms", t.elapsed().as_secs_f64() * 1000.0);

        let size = (W * H * 4) as usize;
        let p = device.map_memory(readback_mem, 0, size as u64, vk::MemoryMapFlags::empty()).unwrap() as *const u8;
        let px = std::slice::from_raw_parts(p, size).to_vec();
        device.unmap_memory(readback_mem);
        save_bmp("depth_blend.bmp", &px);

        let at = |x: u32, y: u32| px[((y * W + x) * 4) as usize..][..4].to_vec();
        let near = |a: u8, b: u8| (a as i32 - b as i32).abs() <= 8;
        let is = |p: &[u8], c: [u8; 3]| near(p[0], c[0]) && near(p[1], c[1]) && near(p[2], c[2]);
        let checks = [
            ("overlap (near blue must beat later red)", at(128, 128), [0, 0, 255]),
            ("red only", at(64, 128), [255, 0, 0]),
            ("blue only", at(192, 166), [0, 0, 255]),
            ("green 50% over blue", at(205, 83), [0, 128, 128]),
            ("green 50% over background", at(205, 38), [6, 134, 19]),
            ("background", at(10, 10), [13, 13, 38]),
        ];
        let mut ok = true;
        for (name, got, want) in &checks {
            let pass = is(got, *want);
            ok &= pass;
            println!("  {:<42} got {:?} want {:?} {}", name, &got[..3], want, if pass { "ok" } else { "WRONG" });
        }
        println!("{}", if ok { "PASS: depth testing and alpha blending work on the phone GPU. Saved depth_blend.bmp" } else { "FAIL: picture is wrong (see depth_blend.bmp)" });

        device.destroy_device(None);
        instance.destroy_instance(None);
        std::process::exit(if ok { 0 } else { 1 });
    }
}
