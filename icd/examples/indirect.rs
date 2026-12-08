//! Indirect dispatch and indirect draw: the arguments come from a buffer, not from the command.
//!
//!   cargo run --release --example indirect

use ash::vk;
use std::ffi::CStr;

const SRC: &str = r#"
@group(0) @binding(0) var<storage, read_write> d: array<u32>;
@compute @workgroup_size(64) fn cs(@builtin(global_invocation_id) g: vec3<u32>) { d[g.x] = g.x + 100u; }
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.0, 1.0, 0.0, 1.0); }
"#;

fn spirv(stage: naga::ShaderStage, entry: &str) -> Vec<u32> {
    let module = naga::front::wgsl::parse_str(SRC).unwrap();
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap();
    let pipe = naga::back::spv::PipelineOptions { shader_stage: stage, entry_point: entry.into() };
    naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), Some(&pipe)).unwrap()
}

fn main() {
    unsafe {
        let entry = ash::Entry::load().expect("vulkan-1.dll");
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).unwrap();
        let pd = instance
            .enumerate_physical_devices()
            .unwrap()
            .into_iter()
            .find(|pd| CStr::from_ptr(instance.get_physical_device_properties(*pd).device_name.as_ptr()).to_string_lossy().starts_with("PhoneGPU"))
            .expect("no PhoneGPU device: start PhoneGPU and connect the phone first");
        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&prio)];
        let device = instance.create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qci), None).unwrap();
        let queue = device.get_device_queue(0, 0);

        let buffer = |size: u64, usage: vk::BufferUsageFlags| {
            let b = device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None).unwrap();
            let r = device.get_buffer_memory_requirements(b);
            let m = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(r.size).memory_type_index(1), None).unwrap();
            device.bind_buffer_memory(b, m, 0).unwrap();
            (b, m)
        };
        let put = |m: vk::DeviceMemory, words: &[u32]| {
            let p = device.map_memory(m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *mut u32;
            std::ptr::copy_nonoverlapping(words.as_ptr(), p, words.len());
            device.unmap_memory(m);
        };
        let (store, store_mem) = buffer(1024, vk::BufferUsageFlags::STORAGE_BUFFER);
        let (dispatch_args, dispatch_mem) = buffer(16, vk::BufferUsageFlags::INDIRECT_BUFFER);
        let (draw_args, draw_mem) = buffer(16, vk::BufferUsageFlags::INDIRECT_BUFFER);
        let (readback, readback_mem) = buffer(64, vk::BufferUsageFlags::TRANSFER_DST);
        put(store_mem, &[0; 256]);
        put(dispatch_mem, &[2, 1, 1]); // 2 workgroups of 64 = 128 invocations
        put(draw_mem, &[3, 1, 0, 0]); // 3 vertices, 1 instance

        let target = device
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .extent(vk::Extent3D { width: 4, height: 4, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC),
                None,
            )
            .unwrap();
        let r = device.get_image_memory_requirements(target);
        let tm = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(r.size).memory_type_index(0), None).unwrap();
        device.bind_image_memory(target, tm, 0).unwrap();
        let view = device
            .create_image_view(
                &vk::ImageViewCreateInfo::default().image(target).view_type(vk::ImageViewType::TYPE_2D).format(vk::Format::R8G8B8A8_UNORM).subresource_range(
                    vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 },
                ),
                None,
            )
            .unwrap();
        let att = [vk::AttachmentDescription::default()
            .format(vk::Format::R8G8B8A8_UNORM)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)];
        let cref = [vk::AttachmentReference { attachment: 0, layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL }];
        let sp = [vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS).color_attachments(&cref)];
        let rp = device.create_render_pass(&vk::RenderPassCreateInfo::default().attachments(&att).subpasses(&sp), None).unwrap();
        let fb = device.create_framebuffer(&vk::FramebufferCreateInfo::default().render_pass(rp).attachments(&[view]).width(4).height(4).layers(1), None).unwrap();

        let bind = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let sl = device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bind), None).unwrap();
        let pool = device
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&[vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1 }]),
                None,
            )
            .unwrap();
        let set = device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[sl])).unwrap()[0];
        let bi = [vk::DescriptorBufferInfo { buffer: store, offset: 0, range: vk::WHOLE_SIZE }];
        device.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi)], &[]);
        let layout = device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[sl]), None).unwrap();
        let empty = device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None).unwrap();

        let (cs_c, vs_c, fs_c) = (spirv(naga::ShaderStage::Compute, "cs"), spirv(naga::ShaderStage::Vertex, "vs"), spirv(naga::ShaderStage::Fragment, "fs"));
        let module = |c: &Vec<u32>| device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(c), None).unwrap();
        let (cs, vs, fs) = (module(&cs_c), module(&vs_c), module(&fs_c));
        let cp = device
            .create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(cs).name(c"cs")).layout(layout)],
                None,
            )
            .map_err(|e| e.1)
            .unwrap();
        let stages = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"vs"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"fs"),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = [vk::Viewport { width: 4.0, height: 4.0, max_depth: 1.0, ..Default::default() }];
        let scissor = [vk::Rect2D { extent: vk::Extent2D { width: 4, height: 4 }, ..Default::default() }];
        let vp = vk::PipelineViewportStateCreateInfo::default().viewports(&viewport).scissors(&scissor);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let batt = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&batt);
        let gp = device
            .create_graphics_pipelines(
                vk::PipelineCache::null(),
                &[vk::GraphicsPipelineCreateInfo::default()
                    .stages(&stages).vertex_input_state(&vi).input_assembly_state(&ia).viewport_state(&vp).rasterization_state(&rs)
                    .multisample_state(&ms).color_blend_state(&cb).layout(empty).render_pass(rp)],
                None,
            )
            .map_err(|e| e.1)
            .unwrap();

        let pool = device.create_command_pool(&vk::CommandPoolCreateInfo::default(), None).unwrap();
        let cmd = device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).unwrap()[0];
        device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, cp[0]);
        device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
        device.cmd_dispatch_indirect(cmd, dispatch_args, 0);
        let clear = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } }];
        device.cmd_begin_render_pass(
            cmd,
            &vk::RenderPassBeginInfo::default().render_pass(rp).framebuffer(fb).render_area(vk::Rect2D { extent: vk::Extent2D { width: 4, height: 4 }, ..Default::default() }).clear_values(&clear),
            vk::SubpassContents::INLINE,
        );
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, gp[0]);
        device.cmd_draw_indirect(cmd, draw_args, 0, 1, 16);
        device.cmd_end_render_pass(cmd);
        device.cmd_copy_image_to_buffer(
            cmd, target, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, readback,
            &[vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                .image_extent(vk::Extent3D { width: 4, height: 4, depth: 1 })],
        );
        device.end_command_buffer(cmd).unwrap();
        let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], fence).expect("vkQueueSubmit");
        device.wait_for_fences(&[fence], true, u64::MAX).unwrap();

        let p = device.map_memory(store_mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *const u32;
        let words = std::slice::from_raw_parts(p, 256).to_vec();
        device.unmap_memory(store_mem);
        let p = device.map_memory(readback_mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *const u8;
        let px = std::slice::from_raw_parts(p, 64).to_vec();
        device.unmap_memory(readback_mem);

        let dispatch_ok = (0..128).all(|i| words[i] == i as u32 + 100) && words[128..].iter().all(|w| *w == 0);
        let draw_ok = px[(2 * 4 + 2) * 4..][..4] == [0, 255, 0, 255];
        println!("  indirect dispatch (2 groups = 128 values, none past them): {}", if dispatch_ok { "ok" } else { "WRONG" });
        println!("  indirect draw (arguments read from a buffer): centre pixel {:?} {}", &px[(2 * 4 + 2) * 4..][..4], if draw_ok { "ok" } else { "WRONG" });
        println!("{}", if dispatch_ok && draw_ok { "PASS: indirect dispatch and indirect draw work" } else { "FAIL" });
        let ok = dispatch_ok && draw_ok;
        device.destroy_device(None);
        instance.destroy_instance(None);
        std::process::exit(if ok { 0 } else { 1 });
    }
}
