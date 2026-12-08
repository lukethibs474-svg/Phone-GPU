fn shader(body: &str) -> String {
    format!(r#"
@group(0) @binding(0) var t: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {{
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}}
@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {{
  let c = textureLoad(t, vec2i(p.xy), 0);
  return vec4f({body});
}}"#)
}

#[test]
fn swizzle_blit_shaders_are_valid_wgsl() {
    // same generator as web/worker.js getSwizzleBlit
    for sw in ["000r", "rgb1", "bgra", "rrr1"] {
        let pick = |c: char| match c { '0' => "0.0".to_string(), '1' => "1.0".to_string(), c => format!("c.{c}") };
        let body = sw.chars().map(pick).collect::<Vec<_>>().join(", ");
        let src = shader(&body);
        let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{sw}: {}", e.emit_to_string(&src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&m).expect(sw);
    }
}
