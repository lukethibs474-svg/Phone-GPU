//! PHONEGPU_CRASH_LOG=1: print where a crash happened (32-bit builds), with the module that
//! owns each return address on the stack. Debug aid only.

#[cfg(target_arch = "x86")]
mod imp {
    use std::ffi::c_void;
    use std::sync::Once;

    #[link(name = "kernel32")]
    extern "system" {
        fn AddVectoredExceptionHandler(first: u32, h: unsafe extern "system" fn(*mut *mut u8) -> i32) -> *mut c_void;
        fn GetModuleHandleExA(flags: u32, addr: *const c_void, out: *mut *mut c_void) -> i32;
        fn GetModuleFileNameA(m: *mut c_void, buf: *mut u8, n: u32) -> u32;
    }

    unsafe fn module_of(addr: usize) -> String {
        let mut m = std::ptr::null_mut();
        if GetModuleHandleExA(4 | 2, addr as *const c_void, &mut m) == 0 {
            return "?".into();
        }
        let mut buf = [0u8; 260];
        let n = GetModuleFileNameA(m, buf.as_mut_ptr(), 260) as usize;
        let name = String::from_utf8_lossy(&buf[..n]).into_owned();
        format!("{}+{:#x}", name.rsplit('\\').next().unwrap_or(""), addr - m as usize)
    }

    unsafe extern "system" fn handler(ptrs: *mut *mut u8) -> i32 {
        let rec = *ptrs;
        let ctx = *ptrs.add(1);
        let code = *(rec as *const u32);
        if code == 0xC000_0005 || code == 0xC000_001D {
            let eip = *(ctx.add(0xB8) as *const usize);
            let esp = *(ctx.add(0xC4) as *const usize);
            eprintln!("[phonegpu_icd] CRASH {code:#x} at eip {eip:#x} ({})", module_of(eip));
            for i in 0..48 {
                let v = *((esp + i * 4) as *const usize);
                let m = module_of(v);
                if m != "?" {
                    eprintln!("[phonegpu_icd]   esp+{:#x}: {v:#x} {m}", i * 4);
                }
            }
        }
        0
    }

    pub fn install() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| unsafe {
            if std::env::var_os("PHONEGPU_CRASH_LOG").is_some() {
                AddVectoredExceptionHandler(1, handler);
            }
        });
    }
}

pub fn install() {
    redirect_stderr();
    #[cfg(target_arch = "x86")]
    imp::install();
}

/// Some games (Unity) close or replace stderr, so the launcher's log file stays empty.
/// PHONEGPU_LOG_FILE=<path> makes the driver write its messages to that file instead.
fn redirect_stderr() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let Some(path) = std::env::var_os("PHONEGPU_LOG_FILE") else { return };
        let Ok(file) = std::fs::OpenOptions::new().create(true).append(true).open(path) else { return };
        #[link(name = "kernel32")]
        extern "system" {
            fn SetStdHandle(which: u32, h: *mut std::ffi::c_void) -> i32;
        }
        use std::os::windows::io::IntoRawHandle;
        unsafe {
            SetStdHandle(-12i32 as u32, file.into_raw_handle());
        }
    });
}

/// PHONEGPU_ARITY_LOG=1 (32-bit): print how many argument bytes each returned function pops
/// (the `ret N` of its stdcall epilogue), to check against the Vulkan signature.
pub fn arity(name: &[u8], f: Option<crate::VoidFn>) {
    #[cfg(target_arch = "x86")]
    unsafe {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("PHONEGPU_ARITY_LOG").is_some()) {
            return;
        }
        let Some(f) = f else { return };
        let p = f as usize as *const u8;
        // first `ret imm16` (C2 nn 00) or plain `ret` (C3) within the function body
        for i in 0..4096usize {
            let b = *p.add(i);
            if b == 0xC2 && *p.add(i + 2) == 0 && *p.add(i + 1) % 4 == 0 && *p.add(i + 1) <= 160 {
                eprintln!("[arity] {} {}", String::from_utf8_lossy(name), *p.add(i + 1));
                return;
            }
        }
    }

    #[cfg(not(target_arch = "x86"))]
    let _ = (name, f);
}
