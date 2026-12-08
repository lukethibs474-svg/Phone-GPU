//! SPIR-V rewrites that run before naga translates a shader to WGSL.
//!
//! - Unsupported capability/extension declarations are dropped (naga rejects whole shaders over
//!   them even when nothing uses them).
//! - Specialization constants are replaced by plain constants with the pipeline's values.
//! - Combined image samplers (one Vulkan binding holding a texture *and* a sampler, which WebGPU
//!   doesn't have) are split into a texture at binding `b` and a sampler at `b + SAMPLER_OFFSET`.
//!   The driver splits the matching descriptors the same way (render.rs).
//! - Fragment shaders that read gl_Layer / gl_ViewportIndex (DXVK's copy and clear shaders do)
//!   read 0 instead: WGSL has neither, and every render target here is a single layer.

/// Where the sampler half of a combined image sampler lives (WebGPU allows bindings < 1000).
pub(crate) const SAMPLER_OFFSET: u32 = 512;

const OP_EXTENSION: u32 = 10;
const OP_ENTRY_POINT: u32 = 15;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_SAMPLER: u32 = 26;
const OP_TYPE_SAMPLED_IMAGE: u32 = 27;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT_TRUE: u32 = 41;
const OP_CONSTANT_FALSE: u32 = 42;
const OP_CONSTANT: u32 = 43;
const OP_CONSTANT_COMPOSITE: u32 = 44;
const OP_SPEC_CONSTANT_TRUE: u32 = 48;
const OP_SPEC_CONSTANT_FALSE: u32 = 49;
const OP_SPEC_CONSTANT: u32 = 50;
const OP_SPEC_CONSTANT_COMPOSITE: u32 = 51;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_DECORATE: u32 = 71;
const OP_COPY_OBJECT: u32 = 83;
const OP_SAMPLED_IMAGE: u32 = 86;
const OP_IMAGE: u32 = 100;
const DEC_SPEC_ID: u32 = 1;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const UNIFORM_CONSTANT: u32 = 0;

fn ins(op: u32, operands: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(operands.len() + 1);
    v.push(((operands.len() as u32 + 1) << 16) | op);
    v.extend_from_slice(operands);
    v
}

fn string_of(words: &[u32]) -> String {
    let bytes: Vec<u8> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
    String::from_utf8_lossy(&bytes[..bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len())]).into_owned()
}

/// Apply all rewrites. `spec` is (constant id, raw 32-bit value) for this pipeline stage.
pub(crate) fn prepare(bytes: &[u8], spec: &[(u32, u32)]) -> Vec<u8> {
    if bytes.len() < 20 || bytes.len() % 4 != 0 {
        return bytes.to_vec();
    }
    let w: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if w[0] != 0x0723_0203 {
        return bytes.to_vec();
    }
    let mut header = w[..5].to_vec();
    let mut code: Vec<Vec<u32>> = vec![];
    let mut i = 5;
    while i < w.len() {
        let n = (w[i] >> 16) as usize;
        if n == 0 || i + n > w.len() {
            return bytes.to_vec(); // malformed; let naga report it
        }
        code.push(w[i..i + n].to_vec());
        i += n;
    }

    strip_unsupported(&mut code);
    specialize(&mut code, spec);
    split_combined_samplers(&mut code, &mut header);
    zero_fragment_layer(&mut code, &mut header);

    header.iter().chain(code.iter().flatten()).flat_map(|x| x.to_le_bytes()).collect()
}

fn strip_unsupported(code: &mut Vec<Vec<u32>>) {
    use naga::front::spv::{SUPPORTED_CAPABILITIES, SUPPORTED_EXTENSIONS};
    code.retain(|c| match c[0] & 0xFFFF {
        OP_CAPABILITY => SUPPORTED_CAPABILITIES.iter().any(|cap| *cap as u32 == c[1]),
        OP_EXTENSION => SUPPORTED_EXTENSIONS.contains(&string_of(&c[1..]).as_str()),
        _ => true,
    });
}

fn specialize(code: &mut Vec<Vec<u32>>, spec: &[(u32, u32)]) {
    let mut spec_id = std::collections::HashMap::new();
    for c in code.iter() {
        if c[0] & 0xFFFF == OP_DECORATE && c.len() >= 4 && c[2] == DEC_SPEC_ID {
            spec_id.insert(c[1], c[3]);
        }
    }
    let value = |result: u32| spec_id.get(&result).and_then(|id| spec.iter().find(|(s, _)| s == id)).map(|(_, v)| *v);
    for c in code.iter_mut() {
        let op = c[0] & 0xFFFF;
        let n = c[0] & 0xFFFF_0000;
        match op {
            OP_SPEC_CONSTANT_TRUE | OP_SPEC_CONSTANT_FALSE => {
                let on = value(c[2]).map(|v| v != 0).unwrap_or(op == OP_SPEC_CONSTANT_TRUE);
                c[0] = n | if on { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE };
            }
            OP_SPEC_CONSTANT => {
                if let Some(v) = value(c[2]) {
                    c[3] = v;
                }
                c[0] = n | OP_CONSTANT;
            }
            OP_SPEC_CONSTANT_COMPOSITE => c[0] = n | OP_CONSTANT_COMPOSITE,
            _ => {}
        }
    }
    code.retain(|c| !(c[0] & 0xFFFF == OP_DECORATE && c.len() >= 3 && c[2] == DEC_SPEC_ID));
}

fn split_combined_samplers(code: &mut Vec<Vec<u32>>, header: &mut [u32]) {
    use std::collections::HashMap;
    let mut sampled_image: HashMap<u32, u32> = HashMap::new(); // sampled-image type -> image type
    let mut pointers: HashMap<(u32, u32), u32> = HashMap::new(); // (storage, pointee) -> pointer type
    let mut pointee: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut sampler_type = None;
    let mut combined: HashMap<u32, (u32, u32)> = HashMap::new(); // variable -> (sampled type, image type)
    for c in code.iter() {
        match c[0] & 0xFFFF {
            OP_TYPE_SAMPLED_IMAGE => {
                sampled_image.insert(c[1], c[2]);
            }
            OP_TYPE_SAMPLER => sampler_type = Some(c[1]),
            OP_TYPE_POINTER => {
                pointers.insert((c[2], c[3]), c[1]);
                pointee.insert(c[1], (c[2], c[3]));
            }
            OP_VARIABLE => {
                if let Some(&(UNIFORM_CONSTANT, t)) = pointee.get(&c[1]) {
                    if let Some(&img) = sampled_image.get(&t) {
                        combined.insert(c[2], (t, img));
                    }
                }
            }
            _ => {}
        }
    }
    if combined.is_empty() {
        return;
    }
    let mut bound = header[3];
    let mut fresh = || {
        bound += 1;
        bound - 1
    };
    // Sampler type + pointer go in front of the first combined variable; each image pointer type
    // goes right in front of its own variable (the image type may be declared late).
    let mut new_types: Vec<Vec<u32>> = vec![];
    let sampler_ty = *sampler_type.get_or_insert_with(|| {
        let id = fresh();
        new_types.push(ins(OP_TYPE_SAMPLER, &[id]));
        id
    });
    let sampler_ptr = *pointers.entry((UNIFORM_CONSTANT, sampler_ty)).or_insert_with(|| {
        let id = fresh();
        new_types.push(ins(OP_TYPE_POINTER, &[id, UNIFORM_CONSTANT, sampler_ty]));
        id
    });
    // variable -> its new sampler variable
    let split: HashMap<u32, (u32, ())> = combined.keys().map(|&v| (v, (fresh(), ()))).collect();

    let version = header[1];
    let mut out: Vec<Vec<u32>> = Vec::with_capacity(code.len() + 16);
    let mut img_of: HashMap<u32, u32> = HashMap::new(); // sampled-image value -> image value
    let mut types_done = false;
    for c in code.drain(..) {
        let op = c[0] & 0xFFFF;
        match op {
            OP_ENTRY_POINT if version >= 0x0001_0400 => {
                // From SPIR-V 1.4 the interface lists every global the entry point uses.
                let mut c = c;
                let extra: Vec<u32> = split.iter().filter(|(v, _)| c[3..].contains(*v)).map(|(_, (s, _))| *s).collect();
                c.extend(extra);
                c[0] = ((c.len() as u32) << 16) | op;
                out.push(c);
            }
            OP_DECORATE if c.len() >= 4 && (c[2] == DEC_BINDING || c[2] == DEC_DESCRIPTOR_SET) && split.contains_key(&c[1]) => {
                let s = split[&c[1]].0;
                let v = if c[2] == DEC_BINDING { c[3] + SAMPLER_OFFSET } else { c[3] };
                out.push(c.clone());
                out.push(ins(OP_DECORATE, &[s, c[2], v]));
            }
            OP_VARIABLE if split.contains_key(&c[2]) => {
                if !types_done {
                    out.append(&mut new_types);
                    types_done = true;
                }
                let s = split[&c[2]].0;
                let img = combined[&c[2]].1;
                let img_ptr = match pointers.get(&(UNIFORM_CONSTANT, img)) {
                    Some(&p) => p,
                    None => {
                        let p = fresh();
                        out.push(ins(OP_TYPE_POINTER, &[p, UNIFORM_CONSTANT, img]));
                        pointers.insert((UNIFORM_CONSTANT, img), p);
                        p
                    }
                };
                let mut c = c;
                c[1] = img_ptr;
                out.push(c);
                out.push(ins(OP_VARIABLE, &[sampler_ptr, s, UNIFORM_CONSTANT]));
            }
            OP_LOAD if split.contains_key(&c[3]) => {
                // %r = OpLoad %sampledTy %var  ->  load image + sampler, recombine as %r
                let (s, _) = split[&c[3]];
                let (sampled_ty, img_ty) = combined[&c[3]];
                let (img_val, smp_val) = (fresh(), fresh());
                out.push(ins(OP_LOAD, &[img_ty, img_val, c[3]]));
                out.push(ins(OP_LOAD, &[sampler_ty, smp_val, s]));
                out.push(ins(OP_SAMPLED_IMAGE, &[sampled_ty, c[2], img_val, smp_val]));
                img_of.insert(c[2], img_val);
            }
            OP_IMAGE if img_of.contains_key(&c[3]) => {
                // %i = OpImage %imgTy %sampled  ->  the image we loaded
                out.push(ins(OP_COPY_OBJECT, &[c[1], c[2], img_of[&c[3]]]));
            }
            _ => out.push(c),
        }
    }
    *code = out;
    header[3] = bound;
}

const OP_DECORATE_BUILTIN: u32 = 11;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;
const STORAGE_INPUT: u32 = 1;
const STORAGE_PRIVATE: u32 = 6;
const EXEC_FRAGMENT: u32 = 4;

/// In a fragment shader, turn `Input` variables decorated `BuiltIn Layer` / `ViewportIndex` into
/// `Private` variables holding 0.
fn zero_fragment_layer(code: &mut Vec<Vec<u32>>, header: &mut [u32]) {
    let fragment = code.iter().any(|c| c[0] & 0xFFFF == OP_ENTRY_POINT && c.len() > 1 && c[1] == EXEC_FRAGMENT);
    if !fragment {
        return;
    }
    let vars: Vec<u32> = code
        .iter()
        .filter(|c| {
            c[0] & 0xFFFF == OP_DECORATE && c.len() >= 4 && c[2] == OP_DECORATE_BUILTIN && (c[3] == BUILTIN_LAYER || c[3] == BUILTIN_VIEWPORT_INDEX)
        })
        .map(|c| c[1])
        .collect();
    if vars.is_empty() {
        return;
    }
    // pointer type id -> pointee type id
    let mut pointee = std::collections::HashMap::new();
    for c in code.iter() {
        if c[0] & 0xFFFF == OP_TYPE_POINTER && c.len() >= 4 {
            pointee.insert(c[1], c[3]);
        }
    }
    let version = header[1];
    let mut bound = header[3];
    // original pointer type -> (new Private pointer type, zero constant), inserted after it
    let mut made: std::collections::HashMap<u32, (u32, u32)> = std::collections::HashMap::new();
    let mut retyped = std::collections::HashMap::new();
    for c in code.iter() {
        if c[0] & 0xFFFF == OP_VARIABLE && c.len() >= 4 && vars.contains(&c[2]) && c[3] == STORAGE_INPUT {
            let ptr = c[1];
            if pointee.get(&ptr).is_none() {
                continue;
            }
            let e = *made.entry(ptr).or_insert_with(|| {
                bound += 2;
                (bound - 2, bound - 1)
            });
            retyped.insert(c[2], e);
        }
    }
    if retyped.is_empty() {
        return;
    }
    header[3] = bound;
    let mut out = Vec::with_capacity(code.len() + made.len() * 2);
    for c in code.drain(..) {
        let op = c[0] & 0xFFFF;
        match op {
            OP_DECORATE if c.len() >= 2 && retyped.contains_key(&c[1]) => continue,
            OP_ENTRY_POINT if version < 0x0001_0400 => {
                // interface lists hold only Input/Output variables before SPIR-V 1.4
                let name_end = 3 + c[3..].iter().position(|w| w.to_le_bytes().contains(&0)).map(|p| p + 1).unwrap_or(0);
                let mut e: Vec<u32> = c[1..name_end.min(c.len())].to_vec();
                e.extend(c.iter().skip(name_end).filter(|id| !retyped.contains_key(id)));
                out.push(ins(OP_ENTRY_POINT, &e));
            }
            OP_VARIABLE if c.len() >= 4 && retyped.contains_key(&c[2]) => {
                let (ptr, zero) = retyped[&c[2]];
                out.push(ins(OP_VARIABLE, &[ptr, c[2], STORAGE_PRIVATE, zero]));
            }
            OP_TYPE_POINTER if made.contains_key(&c[1]) => {
                let (ptr, zero) = made[&c[1]];
                let ty = c[3];
                out.push(c);
                out.push(ins(OP_TYPE_POINTER, &[ptr, STORAGE_PRIVATE, ty]));
                out.push(ins(OP_CONSTANT, &[ty, zero, 0]));
            }
            _ => out.push(c),
        }
    }
    *code = out;
}

#[cfg(test)]
mod tests {
    fn s(text: &str) -> Vec<u32> {
        let mut b = text.as_bytes().to_vec();
        b.push(0);
        while b.len() % 4 != 0 {
            b.push(0);
        }
        b.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }
    fn op(code: u32, a: &[u32]) -> Vec<u32> {
        super::ins(code, a)
    }

    /// A fragment shader writing vec4(float(gl_Layer)) translates once gl_Layer becomes 0.
    #[test]
    fn fragment_layer_becomes_zero() {
        let mut w = vec![0x0723_0203, 0x0001_0000, 0, 15, 0];
        w.extend(op(17, &[1])); // Capability Shader
        w.extend(op(17, &[2])); // Capability Geometry
        w.extend(op(14, &[0, 1]));
        let mut ep = vec![4, 10];
        ep.extend(s("main"));
        ep.extend([8, 9]);
        w.extend(op(15, &ep));
        w.extend(op(16, &[10, 7]));
        w.extend(op(71, &[8, 11, 9])); // BuiltIn Layer
        w.extend(op(71, &[8, 14])); // Flat
        w.extend(op(71, &[9, 30, 0])); // Location 0
        w.extend(op(19, &[1]));
        w.extend(op(33, &[2, 1]));
        w.extend(op(21, &[3, 32, 1]));
        w.extend(op(22, &[4, 32]));
        w.extend(op(23, &[5, 4, 4]));
        w.extend(op(32, &[6, 1, 3]));
        w.extend(op(32, &[7, 3, 5]));
        w.extend(op(59, &[6, 8, 1]));
        w.extend(op(59, &[7, 9, 3]));
        w.extend(op(54, &[1, 10, 0, 2]));
        w.extend(op(248, &[11]));
        w.extend(op(61, &[3, 12, 8]));
        w.extend(op(111, &[4, 13, 12]));
        w.extend(op(80, &[5, 14, 13, 13, 13, 13]));
        w.extend(op(62, &[9, 14]));
        w.extend(op(253, &[]));
        w.extend(op(56, &[]));
        let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert!(naga::front::spv::parse_u8_slice(&bytes, &Default::default()).is_err(), "naga should reject the original");
        let fixed = super::prepare(&bytes, &[]);
        let m = naga::front::spv::parse_u8_slice(&fixed, &Default::default()).expect("parse after rewrite");
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&m).expect("valid");
        let wgsl = naga::back::wgsl::write_string(&m, &info, naga::back::wgsl::WriterFlags::empty()).expect("wgsl");
        assert!(wgsl.contains("@fragment"), "{wgsl}");
    }
}
