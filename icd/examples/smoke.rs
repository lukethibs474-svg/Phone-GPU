//! Smoke test for the PhoneGPU driver: goes through the Vulkan setup steps one at a time and
//! prints each, so a failure points at the exact step.
//!
//!   $env:VK_ADD_DRIVER_FILES = (Resolve-Path icd\phonegpu_icd.json).Path
//!   cargo run --release --example smoke

use ash::vk;
use std::ffi::CStr;
use std::io::Write;

fn step(msg: &str) {
    print!("{msg} … ");
    std::io::stdout().flush().ok();
}

fn main() {
    unsafe {
        step("load Vulkan");
        let entry = ash::Entry::load().expect("vulkan-1.dll");
        println!("ok");

        step("create instance");
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
        let instance = entry
            .create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
            .expect("vkCreateInstance");
        println!("ok");

        step("list GPUs");
        let gpus = instance.enumerate_physical_devices().expect("vkEnumeratePhysicalDevices");
        println!("{} found", gpus.len());

        let mut tested = 0;
        for pd in gpus {
            let props = instance.get_physical_device_properties(pd);
            let name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned();
            let is_phone = name.starts_with("PhoneGPU");
            println!("  {name}{}", if is_phone { "  <- PhoneGPU" } else { "" });
            if !is_phone {
                continue;
            }
            tested += 1;

            let l = props.limits;
            println!(
                "    API {}.{}, max 2D texture {}, max storage buffer {} MB, compute workgroup {:?}",
                vk::api_version_major(props.api_version),
                vk::api_version_minor(props.api_version),
                l.max_image_dimension2_d,
                l.max_storage_buffer_range >> 20,
                l.max_compute_work_group_size
            );
            let mem = instance.get_physical_device_memory_properties(pd);
            println!("    memory heap {} MB", mem.memory_heaps[0].size >> 20);
            let f = instance.get_physical_device_format_properties(pd, vk::Format::R8G8B8A8_UNORM);
            println!("    RGBA8 render target: {}", f.optimal_tiling_features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT));

            step("    properties2 / features2");
            let mut p2 = vk::PhysicalDeviceProperties2::default();
            instance.get_physical_device_properties2(pd, &mut p2);
            let mut f2 = vk::PhysicalDeviceFeatures2::default();
            instance.get_physical_device_features2(pd, &mut f2);
            println!("ok");

            step("    create device");
            let prio = [1.0f32];
            let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&prio)];
            let device = instance
                .create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qci), None)
                .expect("vkCreateDevice");
            println!("ok");

            step("    get queue");
            let q = device.get_device_queue(0, 0);
            println!("{}", if q == vk::Queue::null() { "NULL" } else { "ok" });

            step("    wait idle + destroy device");
            device.device_wait_idle().expect("vkDeviceWaitIdle");
            device.destroy_device(None);
            println!("ok");
        }

        step("destroy instance");
        instance.destroy_instance(None);
        println!("ok");

        if tested == 0 {
            println!("\nNo PhoneGPU device. Is phonegpud running with a phone (or test tab) connected,");
            println!("and VK_ADD_DRIVER_FILES pointing at icd\\phonegpu_icd.json?");
            std::process::exit(2);
        }
        println!("\nPASS: {tested} PhoneGPU device(s) went through instance/device setup.");
    }
}
