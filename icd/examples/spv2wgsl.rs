//! Debug tool: translate a SPIR-V file the way the driver does and print the WGSL or the error.
//! Usage: spv2wgsl <file.spv> [entry]   (PHONEGPU_DUMP_SPV=<dir> makes the driver save failures)

#[path = "../src/spirv.rs"]
#[allow(dead_code)]
mod spirv;

fn main() {
    let path = std::env::args().nth(1).expect("usage: spv2wgsl <file.spv> [entry]");
    let entry = std::env::args().nth(2).unwrap_or_else(|| "main".into());
    let bytes = spirv::prepare(&std::fs::read(&path).unwrap(), &[]);
    let opts = naga::front::spv::Options { adjust_coordinate_space: true, ..Default::default() };
    let mut module = match naga::front::spv::parse_u8_slice(&bytes, &opts) {
        Ok(m) => m,
        Err(e) => {
            println!("parse error: {e:?}");
            // Print the instruction stream around the failure for a manual look.
            let w: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let mut i = 5;
            while i < w.len() {
                let (op, n) = (w[i] & 0xFFFF, (w[i] >> 16) as usize);
                println!("op {op:4} {:?}", &w[i + 1..(i + n).min(w.len())]);
                if n == 0 { break; }
                i += n;
            }
            return;
        }
    };
    println!("overrides: {}", module.overrides.len());
    module.entry_points.retain(|ep| ep.name == entry);
    let stage = module.entry_points[0].stage;
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .expect("validate");
    let consts = naga::back::PipelineConstants::default();
    let (m2, i2) = naga::back::pipeline_constants::process_overrides(&module, &info, Some((stage, &entry)), &consts).expect("overrides");
    println!("overrides before: {:?}", module.overrides.iter().map(|(_, o)| (o.name.clone(), o.id, o.init.map(|h| module.global_expressions[h].clone()))).collect::<Vec<_>>());
    println!("overrides after: {:?}", m2.overrides.iter().map(|(_, o)| (o.name.clone(), o.id, o.init)).collect::<Vec<_>>());
    match naga::back::wgsl::write_string(&m2, &i2, naga::back::wgsl::WriterFlags::empty()) {
        Ok(w) => println!("{w}"),
        Err(e) => println!("WGSL error: {e:?}"),
    }
}
