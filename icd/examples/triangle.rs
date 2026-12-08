//! First rendering milestone: an ordinary Vulkan program draws a triangle on the PhoneGPU
//! device, copies the picture into a buffer and saves it as triangle.bmp.
//!
//!   $env:VK_ADD_DRIVER_FILES = (Resolve-Path icd\phonegpu_icd.json).Path
//!   cargo run --release --example triangle

use ash::vk;
use std::ffi::CStr;

const W: u32 = 256;
const H: u32 = 256;

const SHADERS: &str = r#"
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    // Vulkan clip space: +Y is DOWN, so this triangle points up on screen.
    var p = array<vec2<f32>, 3>(vec2(0.0, -0.7), vec2(-0.7, 0.7), vec2(0.7, 0.7));
    return vec4(p[i], 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> { return vec4(1.0, 0.2, 0.1, 1.0); }
"#;

/// The test's own shaders are written in WGSL and compiled to SPIR-V, like a game ships them.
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
    let size = 54 + rgba.len() as u32;
    f.extend_from_slice(b"BM");
    for v in [size, 0, 54, 40] {
        f.extend_from_slice(&v.to_le_bytes());
    }
    f.extend_from_slice(&(W as i32).to_le_bytes());
    f.extend_from_slice(&(-(H as i32)).to_le_bytes()); // top-down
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

        // Render target + readback buffer.
        let format = vk::Format::R8G8B8A8_UNORM;
        let image = device
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D { width: W, height: H, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC),
                None,
            )
            .unwrap();
        let req = device.get_image_memory_requirements(image);
        let img_mem = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(0), None).unwrap();
        device.bind_image_memory(image, img_mem, 0).unwrap();

        let size = (W * H * 4) as u64;
        let buffer = device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::TRANSFER_DST), None).unwrap();
        let req = device.get_buffer_memory_requirements(buffer);
        let buf_mem = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(1), None).unwrap();
        device.bind_buffer_memory(buffer, buf_mem, 0).unwrap();

        let view = device
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, level_count: 1, layer_count: 1, ..Default::default() }),
                None,
            )
            .unwrap();

        let attach = [vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)];
        let color_ref = [vk::AttachmentReference { attachment: 0, layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL }];
        let subpass = [vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS).color_attachments(&color_ref)];
        let render_pass = device.create_render_pass(&vk::RenderPassCreateInfo::default().attachments(&attach).subpasses(&subpass), None).unwrap();
        let views = [view];
        let framebuffer = device
            .create_framebuffer(&vk::FramebufferCreateInfo::default().render_pass(render_pass).attachments(&views).width(W).height(H).layers(1), None)
            .unwrap();

        // Pipeline.
        let vs_code = spirv(naga::ShaderStage::Vertex, "vs");
        let fs_code = spirv(naga::ShaderStage::Fragment, "fs");
        let vs = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vs_code), None).expect("vertex shader");
        let fs = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fs_code), None).expect("fragment shader");
        let stages = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"vs"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"fs"),
        ];
        let layout = device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None).unwrap();
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = [vk::Viewport { width: W as f32, height: H as f32, max_depth: 1.0, ..Default::default() }];
        let scissor = [vk::Rect2D { extent: vk::Extent2D { width: W, height: H }, ..Default::default() }];
        let vp = vk::PipelineViewportStateCreateInfo::default().viewports(&viewport).scissors(&scissor);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend_att = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
        let pinfo = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .color_blend_state(&cb)
            .layout(layout)
            .render_pass(render_pass)];
        let pipeline = device.create_graphics_pipelines(vk::PipelineCache::null(), &pinfo, None).map_err(|e| e.1).expect("pipeline")[0];

        // Record + submit.
        let pool = device.create_command_pool(&vk::CommandPoolCreateInfo::default(), None).unwrap();
        let cmd = device
            .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))
            .unwrap()[0];
        device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
        let clear = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.05, 0.05, 0.15, 1.0] } }];
        device.cmd_begin_render_pass(
            cmd,
            &vk::RenderPassBeginInfo::default().render_pass(render_pass).framebuffer(framebuffer).render_area(scissor[0]).clear_values(&clear),
            vk::SubpassContents::INLINE,
        );
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
        device.cmd_draw(cmd, 3, 1, 0, 0);
        device.cmd_end_render_pass(cmd);
        let region = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, layer_count: 1, ..Default::default() })
            .image_extent(vk::Extent3D { width: W, height: H, depth: 1 })];
        device.cmd_copy_image_to_buffer(cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer, &region);
        device.end_command_buffer(cmd).unwrap();

        let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        let cmds = [cmd];
        let t = std::time::Instant::now();
        device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence).expect("vkQueueSubmit");
        device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
        println!("Frame round trip: {:.1} ms", t.elapsed().as_secs_f64() * 1000.0);

        let ptr = device.map_memory(buf_mem, 0, size, vk::MemoryMapFlags::empty()).unwrap() as *const u8;
        let px = std::slice::from_raw_parts(ptr, size as usize).to_vec();
        device.unmap_memory(buf_mem);
        save_bmp("triangle.bmp", &px);

        let at = |x: u32, y: u32| &px[((y * W + x) * 4) as usize..][..4];
        let center = at(W / 2, H / 2 + 20);
        let corner = at(5, 5);
        let top_mid = at(W / 2, 50); // inside the triangle's tip only if orientation is right
        println!("center {:?}  corner {:?}  near top {:?}", center, corner, top_mid);
        let red = |p: &[u8]| p[0] > 200 && p[1] < 100;
        let ok = red(center) && corner[2] > 20 && corner[0] < 30 && red(top_mid) && !red(at(W / 2, H - 20));
        println!("{}", if ok { "PASS: triangle drawn on the phone GPU, right way up. Saved triangle.bmp" } else { "FAIL: picture is wrong (see triangle.bmp)" });

        device.destroy_device(None);
        instance.destroy_instance(None);
        std::process::exit(if ok { 0 } else { 1 });
    }
}
