//! Feature test: compute + storage buffer, a depth-only (shadow) pass sampled with a comparison
//! sampler, five render targets in one pass, a cube map, a texture array, mip levels above 0
//! (uploaded and generated with vkCmdBlitImage).
//!
//!   cargo run --release --example features

use ash::vk;
use std::ffi::CStr;

const GFX: &str = r#"
@group(0) @binding(0) var cube: texture_cube<f32>;
@group(0) @binding(1) var arr: texture_2d_array<f32>;
@group(0) @binding(2) var mipu: texture_2d<f32>;
@group(0) @binding(3) var smp: sampler;
@group(0) @binding(4) var shadow: texture_depth_2d;
@group(0) @binding(5) var cmp: sampler_comparison;
@group(0) @binding(6) var mipb: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.3, 1.0);
}
struct Out { @location(0) a: vec4<f32>, @location(1) b: vec4<f32>, @location(2) c: vec4<f32>, @location(3) d: vec4<f32>, @location(4) e: vec4<f32> }
@fragment fn fs() -> Out {
    var o: Out;
    let uv = vec2<f32>(0.5, 0.5);
    o.a = textureSampleLevel(cube, smp, vec3<f32>(0.0, 1.0, 0.0), 0.0);
    o.b = textureSampleLevel(arr, smp, uv, 1, 0.0);
    o.c = textureSampleLevel(mipu, smp, uv, 1.0);
    o.d = vec4<f32>(textureSampleCompareLevel(shadow, cmp, uv, 0.2), textureSampleCompareLevel(shadow, cmp, uv, 0.5), 0.0, 1.0);
    o.e = textureSampleLevel(mipb, smp, uv, 1.0);
    return o;
}
"#;

const COMPUTE: &str = r#"
@group(0) @binding(0) var<storage, read_write> d: array<u32>;
@compute @workgroup_size(64) fn cs(@builtin(global_invocation_id) g: vec3<u32>) { d[g.x] = g.x * 3u + 1u; }
"#;

fn spirv(src: &str, stage: naga::ShaderStage, entry: &str) -> Vec<u32> {
    let module = naga::front::wgsl::parse_str(src).unwrap();
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap();
    let opts = naga::back::spv::Options { flags: naga::back::spv::WriterFlags::empty(), ..Default::default() };
    let pipe = naga::back::spv::PipelineOptions { shader_stage: stage, entry_point: entry.into() };
    naga::back::spv::write_vec(&module, &info, &opts, Some(&pipe)).unwrap()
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
        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&prio)];
        let device = instance.create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qci), None).unwrap();
        let queue = device.get_device_queue(0, 0);

        let make_buffer = |size: u64, usage: vk::BufferUsageFlags| {
            let b = device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None).unwrap();
            let req = device.get_buffer_memory_requirements(b);
            let m = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(1), None).unwrap();
            device.bind_buffer_memory(b, m, 0).unwrap();
            (b, m)
        };
        let make_image = |w: u32, mips: u32, layers: u32, fmt: vk::Format, usage: vk::ImageUsageFlags, flags: vk::ImageCreateFlags| {
            let i = device
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .flags(flags)
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(fmt)
                        .extent(vk::Extent3D { width: w, height: w, depth: 1 })
                        .mip_levels(mips)
                        .array_layers(layers)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(usage),
                    None,
                )
                .unwrap();
            let req = device.get_image_memory_requirements(i);
            let m = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(0), None).unwrap();
            device.bind_image_memory(i, m, 0).unwrap();
            i
        };
        let make_view = |i: vk::Image, ty: vk::ImageViewType, fmt: vk::Format, aspect: vk::ImageAspectFlags, mips: u32, layers: u32| {
            device
                .create_image_view(
                    &vk::ImageViewCreateInfo::default().image(i).view_type(ty).format(fmt).subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: aspect, base_mip_level: 0, level_count: mips, base_array_layer: 0, layer_count: layers,
                    }),
                    None,
                )
                .unwrap()
        };

        const RGBA: vk::Format = vk::Format::R8G8B8A8_UNORM;
        let sampled = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        let cube = make_image(4, 1, 6, RGBA, sampled, vk::ImageCreateFlags::CUBE_COMPATIBLE);
        let arr = make_image(4, 1, 3, RGBA, sampled, vk::ImageCreateFlags::empty());
        let mipu = make_image(8, 2, 1, RGBA, sampled, vk::ImageCreateFlags::empty());
        let mipb = make_image(8, 2, 1, RGBA, sampled | vk::ImageUsageFlags::TRANSFER_SRC, vk::ImageCreateFlags::empty());
        let shadow = make_image(8, 1, 1, vk::Format::D32_SFLOAT, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED, vk::ImageCreateFlags::empty());
        let targets: Vec<vk::Image> = (0..5)
            .map(|_| make_image(8, 1, 1, RGBA, vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC, vk::ImageCreateFlags::empty()))
            .collect();
        let color = vk::ImageAspectFlags::COLOR;
        let v_cube = make_view(cube, vk::ImageViewType::CUBE, RGBA, color, 1, 6);
        let v_arr = make_view(arr, vk::ImageViewType::TYPE_2D_ARRAY, RGBA, color, 1, 3);
        let v_mipu = make_view(mipu, vk::ImageViewType::TYPE_2D, RGBA, color, 2, 1);
        let v_mipb = make_view(mipb, vk::ImageViewType::TYPE_2D, RGBA, color, 2, 1);
        let v_shadow = make_view(shadow, vk::ImageViewType::TYPE_2D, vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH, 1, 1);
        let t_views: Vec<vk::ImageView> = targets.iter().map(|t| make_view(*t, vk::ImageViewType::TYPE_2D, RGBA, color, 1, 1)).collect();

        // Texture data: one staging buffer, copied into every mip / layer.
        let mut data = vec![];
        let mut regions = vec![];
        let mut add = |image: vk::Image, mip: u32, layer: u32, w: u32, px: [u8; 4]| {
            regions.push((image, vk::BufferImageCopy::default()
                .buffer_offset(data.len() as u64)
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: color, mip_level: mip, base_array_layer: layer, layer_count: 1 })
                .image_extent(vk::Extent3D { width: w, height: w, depth: 1 })));
            for _ in 0..w * w {
                data.extend_from_slice(&px);
            }
        };
        for k in 0..6u32 {
            add(cube, 0, k, 4, [((k + 1) * 40) as u8, (255 - k * 40) as u8, 100, 255]);
        }
        for l in 0..3u32 {
            add(arr, 0, l, 4, [(l * 100 + 20) as u8, 50, 200, 255]);
        }
        add(mipu, 0, 0, 8, [255, 0, 0, 255]);
        add(mipu, 1, 0, 4, [0, 255, 0, 255]);
        add(mipb, 0, 0, 8, [255, 0, 255, 255]);
        let (staging, staging_mem) = make_buffer(data.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC);
        let p = device.map_memory(staging_mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *mut u8;
        std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len());
        device.unmap_memory(staging_mem);
        let readbacks: Vec<_> = (0..5).map(|_| make_buffer(256, vk::BufferUsageFlags::TRANSFER_DST)).collect();
        let (storage, storage_mem) = make_buffer(256 * 4, vk::BufferUsageFlags::STORAGE_BUFFER);

        let make_sampler = |compare: bool| {
            device
                .create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(vk::Filter::LINEAR)
                        .min_filter(vk::Filter::LINEAR)
                        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .compare_enable(compare)
                        .compare_op(vk::CompareOp::LESS_OR_EQUAL)
                        .max_lod(4.0),
                    None,
                )
                .unwrap()
        };
        let (smp, cmp) = (make_sampler(false), make_sampler(true));

        // Render passes: depth-only shadow pass, then five colour targets.
        let rp1 = {
            let att = [vk::AttachmentDescription::default()
                .format(vk::Format::D32_SFLOAT)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)];
            let dref = vk::AttachmentReference { attachment: 0, layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
            let sp = [vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS).depth_stencil_attachment(&dref)];
            device.create_render_pass(&vk::RenderPassCreateInfo::default().attachments(&att).subpasses(&sp), None).unwrap()
        };
        let rp2 = {
            let att: Vec<_> = (0..5)
                .map(|_| {
                    vk::AttachmentDescription::default()
                        .format(RGBA)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                })
                .collect();
            let refs: Vec<_> = (0..5).map(|i| vk::AttachmentReference { attachment: i, layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL }).collect();
            let sp = [vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS).color_attachments(&refs)];
            device.create_render_pass(&vk::RenderPassCreateInfo::default().attachments(&att).subpasses(&sp), None).unwrap()
        };
        let fb1 = device.create_framebuffer(&vk::FramebufferCreateInfo::default().render_pass(rp1).attachments(&[v_shadow]).width(8).height(8).layers(1), None).unwrap();
        let fb2 = device.create_framebuffer(&vk::FramebufferCreateInfo::default().render_pass(rp2).attachments(&t_views).width(8).height(8).layers(1), None).unwrap();

        // Descriptors.
        let stage = vk::ShaderStageFlags::FRAGMENT;
        let b = |i: u32, t: vk::DescriptorType| vk::DescriptorSetLayoutBinding::default().binding(i).descriptor_type(t).descriptor_count(1).stage_flags(stage);
        let bindings = [
            b(0, vk::DescriptorType::SAMPLED_IMAGE), b(1, vk::DescriptorType::SAMPLED_IMAGE), b(2, vk::DescriptorType::SAMPLED_IMAGE),
            b(3, vk::DescriptorType::SAMPLER), b(4, vk::DescriptorType::SAMPLED_IMAGE), b(5, vk::DescriptorType::SAMPLER), b(6, vk::DescriptorType::SAMPLED_IMAGE),
        ];
        let gfx_set_layout = device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).unwrap();
        let cbind = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let cs_set_layout = device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&cbind), None).unwrap();
        let pool = device
            .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(2).pool_sizes(&[
                vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: 5 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: 2 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1 },
            ]), None)
            .unwrap();
        let sets = device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[gfx_set_layout, cs_set_layout])).unwrap();
        let ro = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let img = |v: vk::ImageView| [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: v, image_layout: ro }];
        let smp_info = |s: vk::Sampler| [vk::DescriptorImageInfo { sampler: s, image_view: vk::ImageView::null(), image_layout: ro }];
        let (i0, i1, i2, i3, i4, i5, i6) = (img(v_cube), img(v_arr), img(v_mipu), smp_info(smp), img(v_shadow), smp_info(cmp), img(v_mipb));
        let buf_info = [vk::DescriptorBufferInfo { buffer: storage, offset: 0, range: vk::WHOLE_SIZE }];
        fn wr<'a>(set: vk::DescriptorSet, binding: u32, t: vk::DescriptorType, i: &'a [vk::DescriptorImageInfo]) -> vk::WriteDescriptorSet<'a> {
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(binding).descriptor_type(t).image_info(i)
        }
        let set0 = sets[0];
        device.update_descriptor_sets(
            &[
                wr(set0, 0, vk::DescriptorType::SAMPLED_IMAGE, &i0), wr(set0, 1, vk::DescriptorType::SAMPLED_IMAGE, &i1), wr(set0, 2, vk::DescriptorType::SAMPLED_IMAGE, &i2),
                wr(set0, 3, vk::DescriptorType::SAMPLER, &i3), wr(set0, 4, vk::DescriptorType::SAMPLED_IMAGE, &i4), wr(set0, 5, vk::DescriptorType::SAMPLER, &i5),
                wr(set0, 6, vk::DescriptorType::SAMPLED_IMAGE, &i6),
                vk::WriteDescriptorSet::default().dst_set(sets[1]).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buf_info),
            ],
            &[],
        );

        // Pipelines.
        let gfx_code = |s, e| spirv(GFX, s, e);
        let (vs_code, fs_code, cs_code) = (gfx_code(naga::ShaderStage::Vertex, "vs"), gfx_code(naga::ShaderStage::Fragment, "fs"), spirv(COMPUTE, naga::ShaderStage::Compute, "cs"));
        let vs = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vs_code), None).unwrap();
        let fs = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fs_code), None).unwrap();
        let cs = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&cs_code), None).unwrap();
        let empty_layout = device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None).unwrap();
        let gfx_layout = device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[gfx_set_layout]), None).unwrap();
        let cs_layout = device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[cs_set_layout]), None).unwrap();
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = [vk::Viewport { width: 8.0, height: 8.0, max_depth: 1.0, ..Default::default() }];
        let scissor = [vk::Rect2D { extent: vk::Extent2D { width: 8, height: 8 }, ..Default::default() }];
        let vp = vk::PipelineViewportStateCreateInfo::default().viewports(&viewport).scissors(&scissor);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(true).depth_write_enable(true).depth_compare_op(vk::CompareOp::LESS);
        let none = vk::PipelineColorBlendStateCreateInfo::default();
        let att: Vec<_> = (0..5).map(|_| vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)).collect();
        let five = vk::PipelineColorBlendStateCreateInfo::default().attachments(&att);
        let stages1 = [vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"vs")];
        let stages2 = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"vs"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"fs"),
        ];
        let base = vk::GraphicsPipelineCreateInfo::default().vertex_input_state(&vi).input_assembly_state(&ia).viewport_state(&vp).rasterization_state(&rs).multisample_state(&ms);
        let gp = device
            .create_graphics_pipelines(
                vk::PipelineCache::null(),
                &[
                    base.stages(&stages1).depth_stencil_state(&depth).color_blend_state(&none).layout(empty_layout).render_pass(rp1),
                    base.stages(&stages2).color_blend_state(&five).layout(gfx_layout).render_pass(rp2),
                ],
                None,
            )
            .map_err(|e| e.1)
            .expect("graphics pipelines");
        let cp = device
            .create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(cs).name(c"cs")).layout(cs_layout)],
                None,
            )
            .map_err(|e| e.1)
            .expect("compute pipeline");

        // Record.
        let cpool = device.create_command_pool(&vk::CommandPoolCreateInfo::default(), None).unwrap();
        let cmd = device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cpool).command_buffer_count(1)).unwrap()[0];
        device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
        for (image, r) in &regions {
            device.cmd_copy_buffer_to_image(cmd, staging, *image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, std::slice::from_ref(r));
        }
        let sub = |mip| vk::ImageSubresourceLayers { aspect_mask: color, mip_level: mip, base_array_layer: 0, layer_count: 1 };
        let off = |n: i32| [vk::Offset3D::default(), vk::Offset3D { x: n, y: n, z: 1 }];
        device.cmd_blit_image(
            cmd, mipb, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, mipb, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[vk::ImageBlit { src_subresource: sub(0), src_offsets: off(8), dst_subresource: sub(1), dst_offsets: off(4) }],
            vk::Filter::LINEAR,
        );
        let area = vk::Rect2D { extent: vk::Extent2D { width: 8, height: 8 }, ..Default::default() };
        // 1) depth-only pass: a triangle at z = 0.3 covering the whole shadow map
        device.cmd_begin_render_pass(
            cmd,
            &vk::RenderPassBeginInfo::default().render_pass(rp1).framebuffer(fb1).render_area(area)
                .clear_values(&[vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } }]),
            vk::SubpassContents::INLINE,
        );
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, gp[0]);
        device.cmd_draw(cmd, 3, 1, 0, 0);
        device.cmd_end_render_pass(cmd);
        // 2) five render targets, sampling everything
        let clears = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } }; 5];
        device.cmd_begin_render_pass(cmd, &vk::RenderPassBeginInfo::default().render_pass(rp2).framebuffer(fb2).render_area(area).clear_values(&clears), vk::SubpassContents::INLINE);
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, gp[1]);
        device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, gfx_layout, 0, &[sets[0]], &[]);
        device.cmd_draw(cmd, 3, 1, 0, 0);
        device.cmd_end_render_pass(cmd);
        let copy = vk::BufferImageCopy::default().image_subresource(sub(0)).image_extent(vk::Extent3D { width: 8, height: 8, depth: 1 });
        for (t, (rb, _)) in targets.iter().zip(&readbacks) {
            device.cmd_copy_image_to_buffer(cmd, *t, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, *rb, &[copy]);
        }
        // 3) compute writes the storage buffer
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, cp[0]);
        device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, cs_layout, 0, &[sets[1]], &[]);
        device.cmd_dispatch(cmd, 4, 1, 1);
        device.end_command_buffer(cmd).unwrap();

        let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], fence).expect("vkQueueSubmit");
        device.wait_for_fences(&[fence], true, u64::MAX).unwrap();

        let read = |m: vk::DeviceMemory, n: usize| {
            let p = device.map_memory(m, 0, n as u64, vk::MemoryMapFlags::empty()).unwrap() as *const u8;
            let v = std::slice::from_raw_parts(p, n).to_vec();
            device.unmap_memory(m);
            v
        };
        let mut ok = true;
        let mut check = |name: &str, got: Vec<u8>, want: [u8; 3]| {
            let good = (0..3).all(|k| (got[k] as i32 - want[k] as i32).abs() <= 6);
            ok &= good;
            println!("  {:<44} got {:?} want {:?} {}", name, &got[..3], want, if good { "ok" } else { "WRONG" });
        };
        let names = ["cube map (+Y face = layer 2)", "texture array layer 1", "mip level 1, uploaded", "depth-only pass + comparison (0.2 lit, 0.5 shadowed)", "mip level 1, made with vkCmdBlitImage"];
        let wants = [[120, 175, 100], [120, 50, 200], [0, 255, 0], [255, 0, 0], [255, 0, 255]];
        for k in 0..5 {
            let px = read(readbacks[k].1, 256);
            check(names[k], px[(4 * 8 + 4) * 4..][..4].to_vec(), wants[k]);
        }
        let s = read(storage_mem, 1024);
        let words: Vec<u32> = s.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let compute_ok = words.iter().enumerate().all(|(i, v)| *v == i as u32 * 3 + 1);
        ok &= compute_ok;
        println!("  {:<44} first {:?} last {} {}", "compute shader wrote a storage buffer", &words[..4], words[255], if compute_ok { "ok" } else { "WRONG" });
        println!("{}", if ok { "PASS: compute, depth-only pass, 5 render targets, cube map, array, and mip levels all work" } else { "FAIL: see lines marked WRONG" });
        device.destroy_device(None);
        instance.destroy_instance(None);
        std::process::exit(if ok { 0 } else { 1 });
    }
}
