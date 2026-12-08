//! Third milestone: a quad textured from a 2x2 image, tinted by a uniform buffer.
//! Frame 1 uploads the texture and uses tint (0.5, 1, 1, 1); frame 2 reuses the texture that
//! is already on the phone and changes the tint to white, proving persistence and re-upload.
//!
//!   cargo run --release --example textured

use ash::vk;
use std::ffi::CStr;

const W: u32 = 256;
const H: u32 = 256;

const SHADERS: &str = r#"
struct Tint { color: vec4<f32> };
@group(0) @binding(0) var<uniform> tint: Tint;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@location(0) p: vec2<f32>, @location(1) uv: vec2<f32>) -> VOut {
    var o: VOut;
    o.pos = vec4(p, 0.0, 1.0);
    o.uv = uv;
    return o;
}
@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return textureSample(tex, samp, uv) * tint.color;
}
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
        let make_image = |w: u32, h: u32, usage: vk::ImageUsageFlags| {
            let i = device
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(vk::Format::R8G8B8A8_UNORM)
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
                        .format(vk::Format::R8G8B8A8_UNORM)
                        .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, level_count: 1, layer_count: 1, ..Default::default() }),
                    None,
                )
                .unwrap();
            (i, v)
        };

        let format = vk::Format::R8G8B8A8_UNORM;
        let (target, target_view) = make_image(W, H, vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC);
        let (texture, texture_view) = make_image(2, 2, vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST);

        // Geometry: x, y, u, v per vertex; 6 u16 indices at byte 64.
        let (geo, geo_mem) = make_buffer(96, vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER);
        let verts: [f32; 16] = [-0.6, -0.6, 0.0, 0.0, 0.6, -0.6, 1.0, 0.0, 0.6, 0.6, 1.0, 1.0, -0.6, 0.6, 0.0, 1.0];
        let idx: [u16; 6] = [0, 1, 2, 0, 2, 3];
        write(geo_mem, 0, std::slice::from_raw_parts(verts.as_ptr() as *const u8, 64));
        write(geo_mem, 64, std::slice::from_raw_parts(idx.as_ptr() as *const u8, 12));

        // Texture pixels: TL red, TR green, BL blue, BR white.
        let (staging, staging_mem) = make_buffer(16, vk::BufferUsageFlags::TRANSFER_SRC);
        write(staging_mem, 0, &[255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255]);

        let (ubo, ubo_mem) = make_buffer(256, vk::BufferUsageFlags::UNIFORM_BUFFER);
        let set_tint = |c: [f32; 4]| write(ubo_mem, 0, std::slice::from_raw_parts(c.as_ptr() as *const u8, 16));

        let (readback, readback_mem) = make_buffer((W * H * 4) as u64, vk::BufferUsageFlags::TRANSFER_DST);

        let sampler = device
            .create_sampler(&vk::SamplerCreateInfo::default().mag_filter(vk::Filter::NEAREST).min_filter(vk::Filter::NEAREST), None)
            .unwrap();

        // Descriptors: uniform buffer, sampled image, sampler.
        let bindings = [
            vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default().binding(2).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let set_layout = device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).unwrap();
        let pool_sizes = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_BUFFER, descriptor_count: 1 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: 1 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: 1 },
        ];
        let dpool = device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&pool_sizes), None).unwrap();
        let layouts = [set_layout];
        let set = device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&layouts)).unwrap()[0];
        let buf_info = [vk::DescriptorBufferInfo { buffer: ubo, offset: 0, range: 16 }];
        let img_info = [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: texture_view, image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL }];
        let samp_info = [vk::DescriptorImageInfo { sampler, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED }];
        device.update_descriptor_sets(
            &[
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&buf_info),
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(1).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&img_info),
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(2).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&samp_info),
            ],
            &[],
        );

        // Render pass, pipeline.
        let attach = [vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)];
        let color_ref = [vk::AttachmentReference { attachment: 0, layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL }];
        let subpass = [vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS).color_attachments(&color_ref)];
        let render_pass = device.create_render_pass(&vk::RenderPassCreateInfo::default().attachments(&attach).subpasses(&subpass), None).unwrap();
        let views = [target_view];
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
        let layout = device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts), None).unwrap();
        let vb = [vk::VertexInputBindingDescription { binding: 0, stride: 16, input_rate: vk::VertexInputRate::VERTEX }];
        let va = [
            vk::VertexInputAttributeDescription { location: 0, binding: 0, format: vk::Format::R32G32_SFLOAT, offset: 0 },
            vk::VertexInputAttributeDescription { location: 1, binding: 0, format: vk::Format::R32G32_SFLOAT, offset: 8 },
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default().vertex_binding_descriptions(&vb).vertex_attribute_descriptions(&va);
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = [vk::Viewport { width: W as f32, height: H as f32, max_depth: 1.0, ..Default::default() }];
        let scissor = [vk::Rect2D { extent: vk::Extent2D { width: W, height: H }, ..Default::default() }];
        let vp = vk::PipelineViewportStateCreateInfo::default().viewports(&viewport).scissors(&scissor);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend_att = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cbs = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
        let pinfo = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .color_blend_state(&cbs)
            .layout(layout)
            .render_pass(render_pass)];
        let pipeline = device.create_graphics_pipelines(vk::PipelineCache::null(), &pinfo, None).map_err(|e| e.1).expect("pipeline")[0];

        // One frame: optionally upload the texture, then draw, then read back.
        let pool = device.create_command_pool(&vk::CommandPoolCreateInfo::default(), None).unwrap();
        let frame = |upload: bool, tint: [f32; 4]| -> Vec<u8> {
            set_tint(tint);
            let cmd = device
                .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))
                .unwrap()[0];
            device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
            if upload {
                let region = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, layer_count: 1, ..Default::default() })
                    .image_extent(vk::Extent3D { width: 2, height: 2, depth: 1 })];
                device.cmd_copy_buffer_to_image(cmd, staging, texture, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &region);
            }
            let clear = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.05, 0.05, 0.15, 1.0] } }];
            device.cmd_begin_render_pass(
                cmd,
                &vk::RenderPassBeginInfo::default().render_pass(render_pass).framebuffer(framebuffer).render_area(scissor[0]).clear_values(&clear),
                vk::SubpassContents::INLINE,
            );
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &[]);
            device.cmd_bind_vertex_buffers(cmd, 0, &[geo], &[0]);
            device.cmd_bind_index_buffer(cmd, geo, 64, vk::IndexType::UINT16);
            device.cmd_draw_indexed(cmd, 6, 1, 0, 0, 0);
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
            println!("  frame round trip: {:.1} ms", t.elapsed().as_secs_f64() * 1000.0);
            let size = (W * H * 4) as usize;
            let p = device.map_memory(readback_mem, 0, size as u64, vk::MemoryMapFlags::empty()).unwrap() as *const u8;
            let px = std::slice::from_raw_parts(p, size).to_vec();
            device.unmap_memory(readback_mem);
            px
        };

        println!("frame 1: upload texture, tint (0.5, 1, 1, 1)");
        let f1 = frame(true, [0.5, 1.0, 1.0, 1.0]);
        println!("frame 2: texture already on the phone, tint white");
        let f2 = frame(false, [1.0, 1.0, 1.0, 1.0]);
        save_bmp("textured.bmp", &f2);

        let at = |px: &[u8], x: u32, y: u32| px[((y * W + x) * 4) as usize..][..4].to_vec();
        let spots = [(80, 80), (176, 80), (176, 176), (80, 176)]; // TL TR BR BL of the quad
        let p1: Vec<_> = spots.iter().map(|s| at(&f1, s.0, s.1)).collect();
        let p2: Vec<_> = spots.iter().map(|s| at(&f2, s.0, s.1)).collect();
        println!("frame 1 TL/TR/BR/BL: {:?}", p1);
        println!("frame 2 TL/TR/BR/BL: {:?}", p2);
        let near = |a: u8, b: u8| (a as i32 - b as i32).abs() <= 6;
        let px_is = |p: &[u8], c: [u8; 3]| near(p[0], c[0]) && near(p[1], c[1]) && near(p[2], c[2]);
        // Frame 1: red channel halved (255 -> ~127). Frame 2: full colors.
        let ok1 = px_is(&p1[0], [127, 0, 0]) && px_is(&p1[1], [0, 255, 0]) && px_is(&p1[2], [127, 255, 255]) && px_is(&p1[3], [0, 0, 255]);
        let ok2 = px_is(&p2[0], [255, 0, 0]) && px_is(&p2[1], [0, 255, 0]) && px_is(&p2[2], [255, 255, 255]) && px_is(&p2[3], [0, 0, 255]);
        println!(
            "{}",
            if ok1 && ok2 {
                "PASS: texture sampled and uniform tint applied on the phone GPU; texture persisted across frames. Saved textured.bmp"
            } else {
                "FAIL: picture is wrong (see textured.bmp)"
            }
        );

        device.destroy_device(None);
        instance.destroy_instance(None);
        std::process::exit(if ok1 && ok2 { 0 } else { 1 });
    }
}
