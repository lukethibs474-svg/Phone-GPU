fn main() {
    // On 32-bit Windows stdcall decorates names (`_name@bytes`), but the Vulkan loader looks the
    // entry points up by their plain names, so export them undecorated.
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86") && std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        for (name, bytes) in [("vk_icdNegotiateLoaderICDInterfaceVersion", 4), ("vk_icdGetInstanceProcAddr", 8), ("vk_icdGetPhysicalDeviceProcAddr", 8)] {
            println!("cargo:rustc-link-arg-cdylib=/EXPORT:{name}=_{name}@{bytes}");
        }
    }
}
