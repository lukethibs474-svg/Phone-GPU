#[test]
fn depth_blit_shader_is_valid_wgsl() {
    let src = r#"
@group(0) @binding(0) var d: texture_depth_2d;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
  return vec4f(textureLoad(d, vec2i(p.xy), 0), 0.0, 0.0, 1.0);
}"#;
    let m = naga::front::wgsl::parse_str(src).expect("parse");
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&m).expect("valid");
}
