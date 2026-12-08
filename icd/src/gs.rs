//! Geometry shader emulation. WebGPU has no geometry stage, so a pipeline with one runs in three
//! steps on the phone:
//! 1. the vertex shader as a compute shader: one invocation per vertex of the draw, writing the
//!    vertex's outputs to a buffer ("records", one vec4<u32> slot per output);
//! 2. the geometry shader as a compute shader: one invocation per input primitive (times the
//!    shader's invocation count). Each EmitVertex appends finished triangles (or lines / points)
//!    to an output buffer and counts their vertices in a draw-indirect argument buffer;
//! 3. a pass-through vertex shader that reads that output buffer, drawn indirectly with the
//!    pipeline's own fragment shader.
//! Steps 1-2 run before the render pass that holds the draw (web/worker.js), so the pass isn't
//! split.
//!
//! The shaders are rewritten at the SPIR-V level: the entry point becomes a compute entry point,
//! its Input / Output variables become Private ones with known names, and EmitVertex /
//! EndPrimitive become calls to functions whose WGSL bodies are written here.

use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

const OP_NAME: u32 = 5;
const OP_MEMBER_NAME: u32 = 6;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_EMIT_VERTEX: u32 = 218;
const OP_END_PRIMITIVE: u32 = 219;
const OP_EMIT_STREAM_VERTEX: u32 = 220;
const OP_END_STREAM_PRIMITIVE: u32 = 221;
const OP_LABEL: u32 = 248;
const OP_RETURN: u32 = 253;
const OP_MODULE_PROCESSED: u32 = 330;
const OP_EXECUTION_MODE_ID: u32 = 331;

const DEC_BLOCK: u32 = 2;
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_COMPONENT: u32 = 31;

const BI_POSITION: u32 = 0;
const BI_PRIMITIVE_ID: u32 = 7;
const BI_LAYER: u32 = 9;
const BI_INVOCATION_ID: u32 = 8;
const BI_VERTEX_INDEX: u32 = 42;
const BI_INSTANCE_INDEX: u32 = 43;

const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_PRIVATE: u32 = 6;

const MODEL_VERTEX: u32 = 0;
const MODEL_GEOMETRY: u32 = 3;
const MODEL_GLCOMPUTE: u32 = 5;

/// Threads per row of a 2D dispatch (65535 workgroups of 64).
const ROW: u32 = 65535 * 64;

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

fn words_of(text: &str) -> Vec<u32> {
    let mut b = text.as_bytes().to_vec();
    b.push(0);
    while b.len() % 4 != 0 {
        b.push(0);
    }
    b.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// naga renames identifiers that end in a digit, so numbers are spelled with letters (0 = a).
fn letters(n: u32) -> String {
    n.to_string().bytes().map(|d| (b'a' + (d - b'0')) as char).collect()
}

/// Where a stage's position lives: a plain variable, or the `pgpos` member of a block variable.
#[derive(Debug, Clone)]
enum Pos {
    Var(String),
    Member(String),
}

#[derive(Debug, Default)]
struct Rewritten {
    model: u32,
    inputs: Vec<(u32, String)>,
    outputs: Vec<(u32, String)>,
    pos_in: Option<Pos>,
    pos_out: Option<Pos>,
    builtins: Vec<(u32, String)>,
    // geometry shaders only
    in_verts: u32,
    max_verts: u32,
    invocations: u32,
    /// 0 points, 1 line strip, 2 triangle strip
    out_prim: u32,
}

/// Turn a vertex or geometry entry point into a compute one (see the module comment).
fn rewrite(w: &[u32], entry: &str) -> Result<(Vec<u32>, Rewritten), String> {
    if w.len() < 5 || w[0] != 0x0723_0203 {
        return Err("not SPIR-V".into());
    }
    let mut header = w[..5].to_vec();
    let mut code: Vec<Vec<u32>> = vec![];
    let mut i = 5;
    while i < w.len() {
        let n = (w[i] >> 16) as usize;
        if n == 0 || i + n > w.len() {
            return Err("malformed SPIR-V".into());
        }
        code.push(w[i..i + n].to_vec());
        i += n;
    }
    let opc = |c: &Vec<u32>| c[0] & 0xFFFF;
    let ep = code
        .iter()
        .find(|c| opc(c) == OP_ENTRY_POINT && c.len() > 3 && string_of(&c[3..]) == entry)
        .or_else(|| code.iter().find(|c| opc(c) == OP_ENTRY_POINT))
        .ok_or("no entry point")?;
    let (model, fid) = (ep[1], ep[2]);
    if model != MODEL_VERTEX && model != MODEL_GEOMETRY {
        return Err(format!("unexpected execution model {model}"));
    }
    let mut rw = Rewritten { model, invocations: 1, ..Default::default() };

    let mut ptr: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut arr: HashMap<u32, u32> = HashMap::new();
    let mut structs: HashSet<u32> = HashSet::new();
    let mut vars: Vec<(u32, u32, u32)> = vec![];
    let mut dec: HashMap<u32, Vec<Vec<u32>>> = HashMap::new();
    let mut member_builtin: HashMap<(u32, u32), u32> = HashMap::new();
    let mut consts: HashMap<u32, u32> = HashMap::new();
    let (mut void_ty, mut fn_ty) = (None, None);
    for c in &code {
        match opc(c) {
            OP_TYPE_POINTER if c.len() >= 4 => {
                ptr.insert(c[1], (c[2], c[3]));
            }
            OP_TYPE_ARRAY if c.len() >= 4 => {
                arr.insert(c[1], c[2]);
            }
            OP_TYPE_STRUCT => {
                structs.insert(c[1]);
            }
            OP_VARIABLE if c.len() >= 4 && (c[3] == SC_INPUT || c[3] == SC_OUTPUT) => vars.push((c[1], c[2], c[3])),
            OP_DECORATE if c.len() >= 3 => dec.entry(c[1]).or_default().push(c[2..].to_vec()),
            OP_MEMBER_DECORATE if c.len() >= 5 && c[3] == DEC_BUILTIN => {
                member_builtin.insert((c[1], c[2]), c[4]);
            }
            OP_CONSTANT if c.len() >= 4 => {
                consts.insert(c[2], c[3]);
            }
            OP_FUNCTION if c.len() >= 5 && c[2] == fid => {
                void_ty = Some(c[1]);
                fn_ty = Some(c[4]);
            }
            OP_EXECUTION_MODE if c.len() >= 3 && c[1] == fid => match c[2] {
                0 if c.len() >= 4 => rw.invocations = c[3].max(1),
                19 => rw.in_verts = 1,
                20 => rw.in_verts = 2,
                22 => rw.in_verts = 3,
                21 | 23 => return Err("its geometry shader reads adjacency primitives".into()),
                26 if c.len() >= 4 => rw.max_verts = c[3],
                27 => rw.out_prim = 0,
                28 => rw.out_prim = 1,
                29 => rw.out_prim = 2,
                _ => {}
            },
            _ => {}
        }
    }
    let (void_ty, fn_ty) = (void_ty.ok_or("entry function not found")?, fn_ty.ok_or("entry function not found")?);

    // Name the interface variables (and position members) so the glue code can find them.
    let mut renames: HashMap<u32, String> = HashMap::new();
    let mut member_renames: Vec<(u32, u32)> = vec![];
    let mut io_vars: HashSet<u32> = HashSet::new();
    let mut io_structs: HashSet<u32> = HashSet::new();
    for &(ty, id, sc) in &vars {
        io_vars.insert(id);
        let input = sc == SC_INPUT;
        let pointee = ptr.get(&ty).map(|p| p.1).unwrap_or(0);
        let base = *arr.get(&pointee).unwrap_or(&pointee);
        if structs.contains(&base) {
            io_structs.insert(base);
        }
        let d = dec.get(&id).cloned().unwrap_or_default();
        if d.iter().any(|x| x[0] == DEC_COMPONENT) {
            return Err("its shaders pack several outputs into one location".into());
        }
        let location = d.iter().find(|x| x[0] == DEC_LOCATION && x.len() > 1).map(|x| x[1]);
        let builtin = d.iter().find(|x| x[0] == DEC_BUILTIN && x.len() > 1).map(|x| x[1]);
        let name = if let Some(l) = location {
            let name = format!("pg{}L{}", if input { "i" } else { "o" }, letters(l));
            let list = if input { &mut rw.inputs } else { &mut rw.outputs };
            if list.iter().any(|(x, _)| *x == l) {
                return Err("two variables share a location".into());
            }
            list.push((l, name.clone()));
            name
        } else if builtin == Some(BI_POSITION) {
            let name = if input { "pgposi" } else { "pgposo" }.to_string();
            let slot = if input { &mut rw.pos_in } else { &mut rw.pos_out };
            slot.get_or_insert(Pos::Var(name.clone()));
            name
        } else if let Some(b @ (BI_PRIMITIVE_ID | BI_INVOCATION_ID | BI_VERTEX_INDEX | BI_INSTANCE_INDEX)) = builtin.filter(|_| input) {
            let name = match b {
                BI_PRIMITIVE_ID => "pgprimid",
                BI_INVOCATION_ID => "pginvid",
                BI_VERTEX_INDEX => "pgvid",
                _ => "pginst",
            }
            .to_string();
            rw.builtins.push((b, name.clone()));
            name
        } else if builtin == Some(BI_LAYER) && !input {
            rw.builtins.push((BI_LAYER, "pglayer".into()));
            "pglayer".to_string()
        } else if let Some(m) = structs.contains(&base).then(|| member_builtin.iter().find(|((s, _), b)| *s == base && **b == BI_POSITION).map(|((_, m), _)| *m)).flatten() {
            let name = if input { "pgblki" } else { "pgblko" }.to_string();
            member_renames.push((base, m));
            let slot = if input { &mut rw.pos_in } else { &mut rw.pos_out };
            slot.get_or_insert(Pos::Member(name.clone()));
            name
        } else {
            continue;
        };
        renames.insert(id, name);
    }
    if model == MODEL_GEOMETRY && (rw.in_verts == 0 || rw.max_verts == 0) {
        return Err("its geometry shader has no input primitive or vertex count".into());
    }

    let mut bound = header[3];
    let mut fresh = || {
        bound += 1;
        bound - 1
    };
    let (emit_fn, end_fn, skip_fn) = (fresh(), fresh(), fresh());
    let mut helpers = vec![];
    for f in [emit_fn, end_fn, skip_fn] {
        let label = fresh();
        helpers.push(ins(OP_FUNCTION, &[void_ty, f, 0, fn_ty]));
        helpers.push(ins(OP_LABEL, &[label]));
        helpers.push(ins(OP_RETURN, &[]));
        helpers.push(ins(OP_FUNCTION_END, &[]));
    }
    let mut names = vec![];
    for (id, n) in &renames {
        let mut o = vec![*id];
        o.extend(words_of(n));
        names.push(ins(OP_NAME, &o));
    }
    for &(s, m) in &member_renames {
        let mut o = vec![s, m];
        o.extend(words_of("pgpos"));
        names.push(ins(OP_MEMBER_NAME, &o));
    }
    for (id, n) in [(fid, "pgxbody"), (emit_fn, "pgemit"), (end_fn, "pgend"), (skip_fn, "pgskip")] {
        let mut o = vec![id];
        o.extend(words_of(n));
        names.push(ins(OP_NAME, &o));
    }

    let mut out: Vec<Vec<u32>> = Vec::with_capacity(code.len() + 32);
    let mut helpers_added = false;
    for c in code {
        let op = opc(&c);
        match op {
            OP_CAPABILITY if matches!(c[1], 2 | 24 | 54) => {} // Geometry, GeometryPointSize, GeometryStreams
            OP_ENTRY_POINT => {
                if c[2] == fid {
                    let mut o = vec![MODEL_GLCOMPUTE, fid];
                    o.extend(words_of("pgxunused"));
                    out.push(ins(OP_ENTRY_POINT, &o));
                    out.push(ins(OP_EXECUTION_MODE, &[fid, 17, 64, 1, 1])); // LocalSize
                }
            }
            OP_EXECUTION_MODE | OP_EXECUTION_MODE_ID => {}
            OP_NAME if renames.contains_key(&c[1]) || c[1] == fid => {}
            OP_MEMBER_NAME if member_renames.contains(&(c[1], c[2])) => {}
            OP_DECORATE if io_vars.contains(&c[1]) || (io_structs.contains(&c[1]) && c[2] == DEC_BLOCK) => {}
            OP_MEMBER_DECORATE if io_structs.contains(&c[1]) => {}
            OP_TYPE_POINTER if c[2] == SC_INPUT || c[2] == SC_OUTPUT => out.push(ins(OP_TYPE_POINTER, &[c[1], SC_PRIVATE, c[3]])),
            OP_VARIABLE if c.len() >= 4 && (c[3] == SC_INPUT || c[3] == SC_OUTPUT) => {
                let mut o = c[1..].to_vec();
                o[2] = SC_PRIVATE;
                out.push(ins(OP_VARIABLE, &o));
            }
            OP_FUNCTION => {
                if !helpers_added {
                    out.append(&mut helpers);
                    helpers_added = true;
                }
                out.push(c);
            }
            OP_EMIT_VERTEX | OP_END_PRIMITIVE | OP_EMIT_STREAM_VERTEX | OP_END_STREAM_PRIMITIVE => {
                let stream0 = op < OP_EMIT_STREAM_VERTEX || consts.get(&c[1]) == Some(&0);
                let target = match (op, stream0) {
                    (_, false) => skip_fn,
                    (OP_EMIT_VERTEX | OP_EMIT_STREAM_VERTEX, _) => emit_fn,
                    _ => end_fn,
                };
                let r = fresh();
                out.push(ins(OP_FUNCTION_CALL, &[void_ty, r, target]));
            }
            _ => out.push(c),
        }
    }
    // Debug names go after the existing ones (or after the preamble when there are none).
    let at = out
        .iter()
        .rposition(|c| matches!(opc(c), OP_NAME | OP_MEMBER_NAME))
        .or_else(|| out.iter().rposition(|c| matches!(opc(c), 2 | 3 | 4 | 7 | 10 | 11 | 14 | OP_ENTRY_POINT | OP_EXECUTION_MODE | OP_CAPABILITY)))
        .map(|p| p + 1)
        .unwrap_or(0);
    let at = at.min(out.iter().position(|c| opc(c) == OP_MODULE_PROCESSED).unwrap_or(usize::MAX));
    out.splice(at..at, names);
    header[3] = bound;
    Ok((header.into_iter().chain(out.into_iter().flatten()).collect(), rw))
}

/// A scalar or vector of 32-bit numbers: kind 'f' / 'i' / 'u' and 1-4 components.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Ty {
    kind: char,
    n: u32,
}

impl Ty {
    fn scalar(&self) -> &'static str {
        match self.kind {
            'f' => "f32",
            'i' => "i32",
            _ => "u32",
        }
    }
    fn wgsl(&self) -> String {
        if self.n == 1 { self.scalar().to_string() } else { format!("vec{}<{}>", self.n, self.scalar()) }
    }
    fn uvec(&self) -> String {
        if self.n == 1 { "u32".into() } else { format!("vec{}<u32>", self.n) }
    }
    /// expression → vec4<u32>
    fn pack(&self, e: &str) -> String {
        let pad = ["", ", 0u, 0u, 0u", ", 0u, 0u", ", 0u", ""][self.n as usize];
        if self.n == 4 { format!("bitcast<vec4<u32>>({e})") } else { format!("vec4<u32>(bitcast<{}>({e}){pad})", self.uvec()) }
    }
    /// vec4<u32> expression → this type
    fn unpack(&self, r: &str) -> String {
        let sw = ["", ".x", ".xy", ".xyz", ""][self.n as usize];
        format!("bitcast<{}>({r}{sw})", self.wgsl())
    }
}

fn ty_inner(m: &naga::Module, h: naga::Handle<naga::Type>) -> Option<Ty> {
    let sc = |s: naga::Scalar| -> Option<char> {
        if s.width != 4 {
            return None;
        }
        match s.kind {
            naga::ScalarKind::Float => Some('f'),
            naga::ScalarKind::Sint => Some('i'),
            naga::ScalarKind::Uint => Some('u'),
            _ => None,
        }
    };
    match m.types[h].inner {
        naga::TypeInner::Scalar(s) => Some(Ty { kind: sc(s)?, n: 1 }),
        naga::TypeInner::Vector { size, scalar } => Some(Ty { kind: sc(scalar)?, n: size as u32 }),
        _ => None,
    }
}

fn global(m: &naga::Module, name: &str) -> Option<naga::Handle<naga::Type>> {
    m.global_variables.iter().find(|(_, g)| g.name.as_deref() == Some(name)).map(|(_, g)| g.ty)
}

fn array_elem(m: &naga::Module, h: naga::Handle<naga::Type>) -> Option<naga::Handle<naga::Type>> {
    match m.types[h].inner {
        naga::TypeInner::Array { base, .. } => Some(base),
        _ => None,
    }
}

/// The type of a variable's position, and how to write it (`{}` is the array index if any).
fn pos_access(m: &naga::Module, pos: &Option<Pos>, arrayed: bool) -> Option<String> {
    let idx = if arrayed { "[{}]" } else { "" };
    match pos.as_ref()? {
        Pos::Var(n) => global(m, n).map(|_| format!("{n}{idx}")),
        Pos::Member(n) => {
            let t = global(m, n)?;
            let t = if arrayed { array_elem(m, t)? } else { t };
            match &m.types[t].inner {
                naga::TypeInner::Struct { members, .. } if members.iter().any(|x| x.name.as_deref() == Some("pgpos")) => Some(format!("{n}{idx}.pgpos")),
                _ => None,
            }
        }
    }
}

struct Stage {
    module: naga::Module,
    wgsl: String,
    bindings: Value,
    rw: Rewritten,
}

fn compile(spirv: &[u8], spec: &[(u32, u32)], entry: &str) -> Result<Stage, String> {
    let prepared = crate::spirv::prepare(spirv, spec);
    let words: Vec<u32> = prepared.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let (words, rw) = rewrite(&words, entry)?;
    let bytes: Vec<u8> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut module = naga::front::spv::parse_u8_slice(&bytes, &Default::default()).map_err(|e| format!("SPIR-V: {e:?}"))?;
    crate::render::replace_isnan(&mut module);
    module.entry_points.clear();
    let (module, wgsl) = crate::render::finish_wgsl(module, None, spec)?;
    let bindings = crate::render::binding_types(&module);
    Ok(Stage { module, wgsl, bindings, rw })
}

/// The fragment shader's inputs: (location, type, WGSL attributes).
/// The interpolation attribute text of each fragment input location (any type).
pub(crate) fn fs_interp(spirv: &[u8], spec: &[(u32, u32)], entry: &str) -> Vec<(u32, String)> {
    let Ok(m) = naga::front::spv::parse_u8_slice(&crate::spirv::prepare(spirv, spec), &Default::default()) else { return vec![] };
    let Some(ep) = m.entry_points.iter().find(|e| e.name == entry).or(m.entry_points.first()) else { return vec![] };
    let mut out = vec![];
    let mut add = |b: &Option<naga::Binding>| {
        if let Some(naga::Binding::Location { location, interpolation, sampling, .. }) = b {
            out.push((*location, interp_attr(*interpolation, *sampling)));
        }
    };
    for a in &ep.function.arguments {
        if let naga::TypeInner::Struct { members, .. } = &m.types[a.ty].inner {
            for mb in members {
                add(&mb.binding);
            }
        } else {
            add(&a.binding);
        }
    }
    out
}

/// How naga's WGSL writer spells an interpolation (empty: the default, perspective at center).
fn interp_attr(interpolation: Option<naga::Interpolation>, sampling: Option<naga::Sampling>) -> String {
    if sampling.is_some() && sampling != Some(naga::Sampling::Center) {
        let i = match interpolation.unwrap_or(naga::Interpolation::Perspective) {
            naga::Interpolation::Perspective => "perspective",
            naga::Interpolation::Linear => "linear",
            naga::Interpolation::Flat => "flat",
        };
        let s = match sampling.unwrap() {
            naga::Sampling::Center => "center",
            naga::Sampling::Centroid => "centroid",
            naga::Sampling::Sample => "sample",
            naga::Sampling::First => "first",
            naga::Sampling::Either => "either",
        };
        format!("@interpolate({i}, {s}) ")
    } else {
        match interpolation {
            Some(naga::Interpolation::Linear) => "@interpolate(linear) ".into(),
            Some(naga::Interpolation::Flat) => "@interpolate(flat) ".into(),
            _ => String::new(),
        }
    }
}

fn fs_inputs(spirv: &[u8], spec: &[(u32, u32)], entry: &str) -> Result<Vec<(u32, Ty, String)>, String> {
    let m = naga::front::spv::parse_u8_slice(&crate::spirv::prepare(spirv, spec), &Default::default()).map_err(|e| format!("SPIR-V: {e:?}"))?;
    let ep = m.entry_points.iter().find(|e| e.name == entry).or(m.entry_points.first()).ok_or("no fragment entry point")?;
    let mut out = vec![];
    let mut add = |b: &Option<naga::Binding>, ty: naga::Handle<naga::Type>| -> Result<(), String> {
        if let Some(naga::Binding::Location { location, interpolation, sampling, .. }) = b {
            let t = ty_inner(&m, ty).ok_or("a fragment input of unusual type")?;
            // the same rule naga's WGSL writer uses, so both stages match
            let attr = if sampling.is_some() && *sampling != Some(naga::Sampling::Center) {
                let i = match interpolation.unwrap_or(naga::Interpolation::Perspective) {
                    naga::Interpolation::Perspective => "perspective",
                    naga::Interpolation::Linear => "linear",
                    naga::Interpolation::Flat => "flat",
                };
                let s = match sampling.unwrap() {
                    naga::Sampling::Center => "center",
                    naga::Sampling::Centroid => "centroid",
                    naga::Sampling::Sample => "sample",
                    naga::Sampling::First => "first",
                    naga::Sampling::Either => "either",
                };
                format!("@interpolate({i}, {s}) ")
            } else {
                match interpolation {
                    Some(naga::Interpolation::Linear) => "@interpolate(linear) ".into(),
                    Some(naga::Interpolation::Flat) => "@interpolate(flat) ".into(),
                    _ => String::new(),
                }
            };
            out.push((*location, t, attr));
        }
        Ok(())
    };
    for a in &ep.function.arguments {
        if let naga::TypeInner::Struct { members, .. } = &m.types[a.ty].inner {
            for mb in members {
                add(&mb.binding, mb.ty)?;
            }
        } else {
            add(&a.binding, a.ty)?;
        }
    }
    Ok(out)
}

fn glue_decl(group: u32, nvb: usize) -> String {
    let mut s = format!(
        "
struct PgxParams {{ count: u32, instances: u32, first: u32, base_vertex: i32, first_instance: u32, indexed: u32, index_offset: u32, prims: u32, cap: u32, row: u32, pad0: u32, pad1: u32, vb: array<vec4<u32>, 4>, }}
@group({group}) @binding(0) var<uniform> pgxP: PgxParams;
@group({group}) @binding(1) var<storage, read_write> pgxRec: array<vec4<u32>>;
@group({group}) @binding(2) var<storage, read_write> pgxOut: array<vec4<u32>>;
@group({group}) @binding(3) var<storage, read_write> pgxArgs: array<atomic<u32>>;
@group({group}) @binding(4) var<storage, read> pgxIdx: array<u32>;
"
    );
    for k in 0..nvb {
        s += &format!("@group({group}) @binding({}) var<storage, read> pgxVb{k}: array<u32>;\n", 5 + k);
        // a 32-bit read at any byte address
        s += &format!(
            "fn pgxRd{k}(a: u32) -> u32 {{ let w = a >> 2u; let s = (a & 3u) * 8u; if (s == 0u) {{ return pgxVb{k}[w]; }} return (pgxVb{k}[w] >> s) | (pgxVb{k}[w + 1u] << (32u - s)); }}\n"
        );
    }
    s
}

/// A vertex attribute read as vec4 of its base kind.
fn decode(fmt: &str, rd: &str, a: &str) -> Option<(String, char)> {
    let word = |k: u32| if k == 0 { format!("{rd}({a})") } else { format!("{rd}({a} + {}u)", 4 * k) };
    let list = |kind: char, n: u32| {
        let (pad0, pad1, wrap): (&str, &str, fn(String) -> String) = match kind {
            'f' => ("0.0", "1.0", |w| format!("bitcast<f32>({w})")),
            'i' => ("0i", "1i", |w| format!("bitcast<i32>({w})")),
            _ => ("0u", "1u", |w| w),
        };
        let mut c: Vec<String> = (0..n).map(|k| wrap(word(k))).collect();
        while c.len() < 3 {
            c.push(pad0.into());
        }
        if c.len() < 4 {
            c.push(pad1.into());
        }
        let t = match kind { 'f' => "f32", 'i' => "i32", _ => "u32" };
        format!("vec4<{t}>({})", c.join(", "))
    };
    Some(match fmt {
        "float32" => (list('f', 1), 'f'),
        "float32x2" => (list('f', 2), 'f'),
        "float32x3" => (list('f', 3), 'f'),
        "float32x4" => (list('f', 4), 'f'),
        "uint32" => (list('u', 1), 'u'),
        "uint32x2" => (list('u', 2), 'u'),
        "uint32x3" => (list('u', 3), 'u'),
        "uint32x4" => (list('u', 4), 'u'),
        "sint32" => (list('i', 1), 'i'),
        "sint32x2" => (list('i', 2), 'i'),
        "sint32x3" => (list('i', 3), 'i'),
        "sint32x4" => (list('i', 4), 'i'),
        "unorm8x4" => (format!("unpack4x8unorm({})", word(0)), 'f'),
        "uint8x4" => (format!("((vec4<u32>({}) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(255u))", word(0)), 'u'),
        "float16x2" => (format!("vec4<f32>(unpack2x16float({}), 0.0, 1.0)", word(0)), 'f'),
        "float16x4" => (format!("vec4<f32>(unpack2x16float({}), unpack2x16float({}))", word(0), word(1)), 'f'),
        _ => return None,
    })
}

/// vec4 of kind `from` → a value of type `t`.
fn convert(e: &str, from: char, t: Ty) -> String {
    let v = if from == t.kind {
        e.to_string()
    } else if t.kind == 'f' || from == 'f' {
        format!("vec4<{}>({e})", t.scalar())
    } else {
        format!("bitcast<vec4<{}>>({e})", t.scalar())
    };
    let sw = ["", ".x", ".xy", ".xyz", ""][t.n as usize];
    format!("({v}){sw}")
}

fn replace_fn(src: &str, name: &str, body: &str) -> Result<String, String> {
    let head = format!("fn {name}() {{");
    let start = src.find(&head).ok_or(format!("{name} missing"))?;
    let end = src[start..].find("\n}\n").ok_or(format!("{name} has no end"))? + start + 3;
    Ok(format!("{}fn {name}() {{\n{body}}}\n{}", &src[..start], &src[end..]))
}

pub(crate) struct GsBuilt {
    pub vsc: String,
    pub gsc: String,
    pub pass_flip: String,
    pub pass_noflip: String,
    pub meta: Value,
    pub bindings: Value,
    pub topology: &'static str,
}

type Src<'a> = (&'a [u8], &'a [(u32, u32)], &'a str);

/// Build the three shaders for a pipeline with a geometry shader. `ia` is the input-assembly
/// topology, `vbufs` the WebGPU vertex buffer layouts, `group` a free bind group for the glue.
pub(crate) fn build(vs: Src, gs: Src, fs: Option<Src>, ia: &str, vbufs: &Value, group: u32) -> Result<GsBuilt, String> {
    let v = compile(vs.0, vs.1, vs.2).map_err(|e| format!("vertex shader: {e}"))?;
    let g = compile(gs.0, gs.1, gs.2).map_err(|e| format!("geometry shader: {e}"))?;
    if v.rw.model != MODEL_VERTEX || g.rw.model != MODEL_GEOMETRY {
        return Err("unexpected shader stages".into());
    }
    let (vm, gm) = (&v.module, &g.module);

    // ---- vertex shader as compute: pull the attributes, run, write the outputs
    let s = 1 + v.rw.outputs.iter().map(|(l, _)| l + 1).max().unwrap_or(0);
    let slots: Vec<usize> = vbufs
        .as_array()
        .map(|a| a.iter().enumerate().filter(|(_, b)| b["attributes"].as_array().is_some_and(|x| !x.is_empty())).map(|(i, _)| i).collect())
        .unwrap_or_default();
    let mut body = String::new();
    for (b, name) in &v.rw.builtins {
        let Some(t) = global(vm, name).and_then(|h| ty_inner(vm, h)) else { continue };
        let src = match *b {
            BI_VERTEX_INDEX => "pgxVid",
            BI_INSTANCE_INDEX => "pgxIid",
            _ => continue,
        };
        body += &format!("    {name} = bitcast<{}>({src});\n", t.wgsl());
    }
    for (loc, name) in &v.rw.inputs {
        let Some(h) = global(vm, name) else { continue };
        let t = ty_inner(vm, h).ok_or(format!("vertex input {loc} has an unusual type"))?;
        let found = slots.iter().enumerate().find_map(|(k, &slot)| {
            let b = &vbufs[slot];
            b["attributes"].as_array()?.iter().find(|a| a["shaderLocation"].as_u64() == Some(*loc as u64)).map(|a| (k, b.clone(), a.clone()))
        });
        let Some((k, b, a)) = found else { continue };
        let stride = b["arrayStride"].as_u64().unwrap_or(0);
        let elem = if b["stepMode"] == "instance" { "pgxIid" } else { "pgxVid" };
        let addr = format!("(pgxP.vb[{}].{} + {elem} * {stride}u + {}u)", k / 4, ["x", "y", "z", "w"][k % 4], a["offset"].as_u64().unwrap_or(0));
        let fmt = a["format"].as_str().unwrap_or("");
        let (e, kind) = decode(fmt, &format!("pgxRd{k}"), &addr).ok_or(format!("vertex format {fmt}"))?;
        body += &format!("    {name} = {};\n", convert(&e, kind, t));
    }
    let mut outs = String::new();
    if let Some(p) = pos_access(vm, &v.rw.pos_out, false) {
        outs += &format!("    pgxRec[pgxR] = bitcast<vec4<u32>>({p});\n");
    }
    for (loc, name) in &v.rw.outputs {
        let Some(h) = global(vm, name) else { continue };
        let Some(t) = ty_inner(vm, h) else { continue };
        outs += &format!("    pgxRec[pgxR + {}u] = {};\n", loc + 1, t.pack(name));
    }
    let vsc = format!(
        "{}{}
@compute @workgroup_size(64, 1, 1)
fn pgxmain(@builtin(global_invocation_id) pgxGid: vec3<u32>) {{
    let pgxT = pgxGid.x + pgxGid.y * pgxP.row;
    if (pgxT >= pgxP.count * pgxP.instances) {{ return; }}
    let pgxInst = pgxT / pgxP.count;
    var pgxVid = pgxP.first + (pgxT - pgxInst * pgxP.count);
    if (pgxP.indexed != 0u) {{
        let pgxA = pgxP.index_offset + pgxVid * pgxP.indexed;
        var pgxIx = pgxIdx[pgxA >> 2u];
        if (pgxP.indexed == 2u) {{ pgxIx = (pgxIx >> ((pgxA & 2u) * 8u)) & 0xffffu; }}
        pgxVid = u32(i32(pgxIx) + pgxP.base_vertex);
    }}
    let pgxIid = pgxP.first_instance + pgxInst;
{body}    pgxbody();
    let pgxR = pgxT * {s}u;
{outs}}}
",
        v.wgsl,
        glue_decl(group, slots.len())
    );

    // ---- geometry shader as compute
    let n = g.rw.in_verts;
    let verts: Vec<&str> = match (ia, n) {
        ("point-list", 1) => vec!["pgxPrim"],
        ("line-list", 2) => vec!["pgxPrim * 2u", "pgxPrim * 2u + 1u"],
        ("line-strip", 2) => vec!["pgxPrim", "pgxPrim + 1u"],
        ("triangle-list", 3) => vec!["pgxPrim * 3u", "pgxPrim * 3u + 1u", "pgxPrim * 3u + 2u"],
        ("triangle-strip", 3) => vec!["pgxPrim + (pgxPrim & 1u)", "pgxPrim + 1u - (pgxPrim & 1u)", "pgxPrim + 2u"],
        _ => return Err(format!("its geometry shader takes {n}-vertex primitives but draws {ia}")),
    };
    let inv = g.rw.invocations;
    let mut load = String::new();
    let pin = pos_access(gm, &g.rw.pos_in, true);
    for (k, e) in verts.iter().enumerate() {
        load += &format!("    let pgxV{k} = (pgxInst * pgxP.count + {e}) * {s}u;\n");
        if let Some(p) = &pin {
            load += &format!("    {} = bitcast<vec4<f32>>(pgxRec[pgxV{k}]);\n", p.replace("{}", &k.to_string()));
        }
        for (loc, name) in &g.rw.inputs {
            if loc + 1 >= s {
                continue;
            }
            let Some(t) = global(gm, name).and_then(|h| array_elem(gm, h)).and_then(|h| ty_inner(gm, h)) else { continue };
            load += &format!("    {name}[{k}] = {};\n", t.unpack(&format!("pgxRec[pgxV{k} + {}u]", loc + 1)));
        }
    }
    for (b, name) in &g.rw.builtins {
        let Some(t) = global(gm, name).and_then(|h| ty_inner(gm, h)) else { continue };
        let src = match *b {
            BI_PRIMITIVE_ID => "pgxPrim",
            BI_INVOCATION_ID => "pgxInv",
            _ => continue,
        };
        load += &format!("    {name} = bitcast<{}>({src});\n", t.wgsl());
    }
    let layered = g.rw.builtins.iter().any(|(b, _)| *b == BI_LAYER) && global(gm, "pglayer").is_some();
    let so_attrs = 1 + g.rw.outputs.iter().map(|(l, _)| l + 1).max().unwrap_or(0);
    // A geometry shader that picks the layer (DXVK's cube map / array copies) stores it in an
    // extra slot; the pass-through shader then drops what isn't for the layer being drawn.
    let so = so_attrs + u32::from(layered);
    let mut pack = format!("    var pgxC: array<vec4<u32>, {so}>;\n");
    if layered {
        pack += &format!("    pgxC[{so_attrs}] = vec4<u32>(bitcast<u32>(pglayer), 0u, 0u, 0u);\n");
    }
    if let Some(p) = pos_access(gm, &g.rw.pos_out, false) {
        pack += &format!("    pgxC[0] = bitcast<vec4<u32>>({p});\n");
    }
    for (loc, name) in &g.rw.outputs {
        let Some(t) = global(gm, name).and_then(|h| ty_inner(gm, h)) else { continue };
        pack += &format!("    pgxC[{}] = {};\n", loc + 1, t.pack(name));
    }
    let (per, emit, topology) = match g.rw.out_prim {
        2 => (
            3 * g.rw.max_verts.saturating_sub(2),
            "    if (pgxN >= 2u) {
        let pgxB = atomicAdd(&pgxArgs[0], 3u);
        if (pgxB + 3u <= pgxP.cap) {
            if ((pgxN & 1u) == 0u) { pgxW(pgxB, pgxS[0]); pgxW(pgxB + 1u, pgxS[1]); } else { pgxW(pgxB, pgxS[1]); pgxW(pgxB + 1u, pgxS[0]); }
            pgxW(pgxB + 2u, pgxC);
        } else { atomicSub(&pgxArgs[0], 3u); }
    }
    pgxS[0] = pgxS[1]; pgxS[1] = pgxC; pgxN = pgxN + 1u;
",
            "triangle-list",
        ),
        1 => (
            2 * g.rw.max_verts.saturating_sub(1),
            "    if (pgxN >= 1u) {
        let pgxB = atomicAdd(&pgxArgs[0], 2u);
        if (pgxB + 2u <= pgxP.cap) { pgxW(pgxB, pgxS[1]); pgxW(pgxB + 1u, pgxC); } else { atomicSub(&pgxArgs[0], 2u); }
    }
    pgxS[1] = pgxC; pgxN = pgxN + 1u;
",
            "line-list",
        ),
        _ => (
            g.rw.max_verts,
            "    let pgxB = atomicAdd(&pgxArgs[0], 1u);
    if (pgxB < pgxP.cap) { pgxW(pgxB, pgxC); } else { atomicSub(&pgxArgs[0], 1u); }
",
            "point-list",
        ),
    };
    if per == 0 {
        return Err("its geometry shader can't emit a whole primitive".into());
    }
    let gw = replace_fn(&g.wgsl, "pgemit", &format!("{pack}{emit}"))?;
    let gw = replace_fn(&gw, "pgend", "    pgxN = 0u;\n")?;
    let writes: String = (0..so).map(|i| format!(" pgxOut[pgxO + {i}u] = v[{i}];")).collect();
    let gsc = format!(
        "{gw}{}
var<private> pgxS: array<array<vec4<u32>, {so}>, 2>;
var<private> pgxN: u32;
fn pgxW(b: u32, v: array<vec4<u32>, {so}>) {{ let pgxO = b * {so}u;{writes} }}
@compute @workgroup_size(64, 1, 1)
fn pgxmain(@builtin(global_invocation_id) pgxGid: vec3<u32>) {{
    let pgxT = pgxGid.x + pgxGid.y * pgxP.row;
    let pgxPer = pgxP.prims * {inv}u;
    if (pgxT >= pgxPer * pgxP.instances) {{ return; }}
    let pgxInst = pgxT / pgxPer;
    let pgxRem = pgxT - pgxInst * pgxPer;
    let pgxPrim = pgxRem / {inv}u;
    let pgxInv = pgxRem - pgxPrim * {inv}u;
{load}    pgxbody();
}}
",
        glue_decl(group, slots.len())
    );

    // ---- pass-through vertex shader, shaped like the fragment shader's inputs
    let fins = match fs {
        Some(f) => fs_inputs(f.0, f.1, f.2).map_err(|e| format!("fragment shader: {e}"))?,
        None => vec![],
    };
    let mut fields = String::new();
    let mut sets = String::new();
    for (loc, t, attr) in &fins {
        fields += &format!("    @location({loc}) {attr}v{loc}: {},\n", t.wgsl());
        if loc + 1 < so_attrs {
            sets += &format!("    o.v{loc} = {};\n", t.unpack(&format!("pgxOut[r + {}u]", loc + 1)));
        }
    }
    let (layer_decl, layer_test) = if layered {
        (
            format!("@group({group}) @binding(1) var<uniform> pgxLy: vec4<u32>;\n"),
            format!("    if (pgxOut[r + {so_attrs}u].x != pgxLy.x) {{ o.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0); }}\n"),
        )
    } else {
        (String::new(), String::new())
    };
    let pass = |flip: bool| {
        format!(
            "@group({group}) @binding(0) var<storage, read> pgxOut: array<vec4<u32>>;
{layer_decl}struct PgxVo {{
    @builtin(position) pos: vec4<f32>,
{fields}}}
@vertex
fn pgxvs(@builtin(vertex_index) pgxV: u32) -> PgxVo {{
    var o: PgxVo;
    let r = pgxV * {so}u;
    let p = bitcast<vec4<f32>>(pgxOut[r]);
    o.pos = vec4<f32>(p.x, {}p.y, p.z, p.w);
{sets}{layer_test}    return o;
}}
",
            if flip { "-" } else { "" }
        )
    };
    let mut bindings = v.bindings.clone();
    crate::render::merge_bindings(&mut bindings, &g.bindings);
    Ok(GsBuilt {
        vsc,
        gsc,
        pass_flip: pass(true),
        pass_noflip: pass(false),
        meta: json!({
            "group": group, "s": s, "so": so, "layered": layered, "vbSlots": slots, "topo": ia, "inv": inv, "outPer": per, "row": ROW,
        }),
        bindings,
        topology,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(code: u32, a: &[u32]) -> Vec<u32> {
        ins(code, a)
    }
    fn s(t: &str) -> Vec<u32> {
        words_of(t)
    }
    fn bytes(w: &[u32]) -> Vec<u8> {
        w.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// points in → a 3-vertex triangle strip out, reading gl_in[0].gl_Position and a location.
    fn geometry_spirv() -> Vec<u8> {
        let mut w = vec![0x0723_0203, 0x0001_0000, 0, 31, 0];
        w.extend(op(17, &[1]));
        w.extend(op(17, &[2]));
        w.extend(op(14, &[0, 1]));
        let mut ep = vec![3, 24];
        ep.extend(s("main"));
        ep.extend([10, 14, 16, 20]);
        w.extend(op(15, &ep));
        w.extend(op(16, &[24, 19]));
        w.extend(op(16, &[24, 0, 1]));
        w.extend(op(16, &[24, 29]));
        w.extend(op(16, &[24, 26, 4]));
        let mut nm = vec![24];
        nm.extend(s("main"));
        w.extend(op(5, &nm));
        w.extend(op(71, &[10, 30, 0]));
        w.extend(op(72, &[11, 0, 11, 0]));
        w.extend(op(71, &[11, 2]));
        w.extend(op(71, &[16, 30, 0]));
        w.extend(op(72, &[18, 0, 11, 0]));
        w.extend(op(71, &[18, 2]));
        w.extend(op(19, &[2]));
        w.extend(op(33, &[3, 2]));
        w.extend(op(22, &[4, 32]));
        w.extend(op(23, &[5, 4, 4]));
        w.extend(op(21, &[6, 32, 0]));
        w.extend(op(43, &[6, 7, 1]));
        w.extend(op(28, &[8, 5, 7]));
        w.extend(op(32, &[9, 1, 8]));
        w.extend(op(59, &[9, 10, 1]));
        w.extend(op(30, &[11, 5]));
        w.extend(op(28, &[12, 11, 7]));
        w.extend(op(32, &[13, 1, 12]));
        w.extend(op(59, &[13, 14, 1]));
        w.extend(op(32, &[15, 3, 5]));
        w.extend(op(59, &[15, 16, 3]));
        w.extend(op(30, &[18, 5]));
        w.extend(op(32, &[19, 3, 18]));
        w.extend(op(59, &[19, 20, 3]));
        w.extend(op(21, &[21, 32, 1]));
        w.extend(op(43, &[21, 22, 0]));
        w.extend(op(32, &[23, 1, 5]));
        w.extend(op(54, &[2, 24, 0, 3]));
        w.extend(op(248, &[25]));
        w.extend(op(65, &[23, 26, 14, 22, 22]));
        w.extend(op(61, &[5, 27, 26]));
        w.extend(op(65, &[15, 28, 20, 22]));
        w.extend(op(62, &[28, 27]));
        w.extend(op(65, &[23, 29, 10, 22]));
        w.extend(op(61, &[5, 30, 29]));
        w.extend(op(62, &[16, 30]));
        w.extend(op(218, &[]));
        w.extend(op(62, &[28, 30]));
        w.extend(op(218, &[]));
        w.extend(op(62, &[28, 27]));
        w.extend(op(218, &[]));
        w.extend(op(219, &[]));
        w.extend(op(253, &[]));
        w.extend(op(56, &[]));
        bytes(&w)
    }

    fn spirv_of(wgsl: &str) -> Vec<u8> {
        let m = naga::front::wgsl::parse_str(wgsl).unwrap();
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&m).unwrap();
        bytes(&naga::back::spv::write_vec(&m, &info, &Default::default(), None).unwrap())
    }

    fn check(wgsl: &str) {
        let m = naga::front::wgsl::parse_str(wgsl).unwrap_or_else(|e| panic!("{}\n{wgsl}", e.emit_to_string(wgsl)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{e:?}\n{wgsl}"));
    }

    #[test]
    fn geometry_pipeline_becomes_valid_wgsl() {
        let vs = spirv_of(
            "struct O { @builtin(position) p: vec4<f32>, @location(0) c: vec4<f32>, @location(2) @interpolate(flat) k: u32 }
             @vertex fn main(@location(0) pos: vec3<f32>, @location(1) col: vec4<f32>, @builtin(vertex_index) vi: u32) -> O {
                 return O(vec4<f32>(pos, 1.0), col, vi);
             }",
        );
        let fs = spirv_of("@fragment fn main(@location(0) c: vec4<f32>) -> @location(0) vec4<f32> { return c; }");
        let gs = geometry_spirv();
        let vb = json!([
            { "arrayStride": 16, "stepMode": "vertex", "attributes": [{ "shaderLocation": 0, "offset": 0, "format": "float32x3" }, { "shaderLocation": 1, "offset": 12, "format": "unorm8x4" }] }
        ]);
        let b = build((&vs, &[], "main"), (&gs, &[], "main"), Some((&fs, &[], "main")), "point-list", &vb, 4).unwrap_or_else(|e| panic!("{e}"));
        for w in [&b.vsc, &b.gsc, &b.pass_flip, &b.pass_noflip] {
            check(w);
        }
        assert!(b.vsc.contains("pgiLa = ") && b.vsc.contains("pgiLb = ") && b.vsc.contains("pgvid = "), "{}", b.vsc);
        assert!(b.gsc.contains("pgblki[0].pgpos = ") && b.gsc.contains("pgiLa[0] = ") && b.gsc.contains("atomicAdd"), "{}", b.gsc);
        if std::env::var_os("PHONEGPU_GS_SHOW").is_some() { eprintln!("{}
-----
{}
-----
{}", b.vsc, b.gsc, b.pass_flip); }
        assert_eq!(b.topology, "triangle-list");
        assert_eq!(b.meta["outPer"], 6);
        assert_eq!(b.meta["s"], 4);
        assert!(b.pass_flip.contains("@location(0) v0: vec4<f32>"), "{}", b.pass_flip);
    }

    /// DXVK's layered copy (gl_Layer = instance) taken from a Nightlap run, if the dump is there.
    #[test]
    fn dxvk_layered_copy() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../logs/gs");
        let base = dir.join("5e006ff897316e57-3f0316eac896aa8c");
        let read = |ext: &str| std::fs::read(base.with_extension(ext)).ok();
        let (Some(vs), Some(gs), Some(fs)) = (read("vs.spv"), read("gs.spv"), read("fs.spv")) else { return };
        let b = build((&vs, &[], "main"), (&gs, &[], "main"), Some((&fs, &[], "main")), "triangle-list", &json!([]), 4).unwrap_or_else(|e| panic!("{e}"));
        for w in [&b.vsc, &b.gsc, &b.pass_flip, &b.pass_noflip] {
            check(w);
        }
        assert_eq!(b.meta["layered"], true);
        assert!(b.gsc.contains("bitcast<u32>(pglayer)"), "{}", b.gsc);
        assert!(b.pass_flip.contains("pgxLy"), "{}", b.pass_flip);
        if std::env::var_os("PHONEGPU_GS_SHOW").is_some() { eprintln!("{}\n-----\n{}", b.gsc, b.pass_flip); }
    }
}
