"""Built-in WGSL compute kernels. All run on the phone's GPU through WebGPU."""

# C = A @ B, float32, row-major.
# 64x64 output tile per workgroup, 16x16 threads, each thread computes 4x4 outputs.
MATMUL = """
struct Params { M: u32, N: u32, K: u32, _pad: u32 }
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 16u;
var<workgroup> As: array<array<f32, 64>, 16>;   // [k][m]
var<workgroup> Bs: array<array<f32, 64>, 16>;   // [k][n]

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tx = lid.x;
  let ty = lid.y;
  let tid = ty * 16u + tx;
  let m0 = wg.y * BM;
  let n0 = wg.x * BN;

  var acc: array<vec4f, 4>;
  for (var i = 0u; i < 4u; i++) { acc[i] = vec4f(0.0); }

  let tiles = (p.K + BK - 1u) / BK;
  for (var t = 0u; t < tiles; t++) {
    let k0 = t * BK;
    for (var i = 0u; i < 4u; i++) {
      let l = tid + 256u * i;
      // A tile: 64 rows x 16 cols
      let ar = l / BK;
      let ac = l % BK;
      let am = m0 + ar;
      let ak = k0 + ac;
      var av = 0.0;
      if (am < p.M && ak < p.K) { av = A[am * p.K + ak]; }
      As[ac][ar] = av;
      // B tile: 16 rows x 64 cols
      let br = l / BN;
      let bc = l % BN;
      let bk = k0 + br;
      let bn = n0 + bc;
      var bv = 0.0;
      if (bk < p.K && bn < p.N) { bv = B[bk * p.N + bn]; }
      Bs[br][bc] = bv;
    }
    workgroupBarrier();
    for (var k = 0u; k < BK; k++) {
      let b = vec4f(Bs[k][tx], Bs[k][tx + 16u], Bs[k][tx + 32u], Bs[k][tx + 48u]);
      acc[0] += As[k][ty] * b;
      acc[1] += As[k][ty + 16u] * b;
      acc[2] += As[k][ty + 32u] * b;
      acc[3] += As[k][ty + 48u] * b;
    }
    workgroupBarrier();
  }

  for (var i = 0u; i < 4u; i++) {
    let m = m0 + ty + 16u * i;
    if (m >= p.M) { continue; }
    let v = acc[i];
    for (var j = 0u; j < 4u; j++) {
      let n = n0 + tx + 16u * j;
      if (n < p.N) { C[m * p.N + n] = v[j]; }
    }
  }
}
"""

# Gaussian blur on packed RGBA8 pixels.
BLUR = """
struct Params { w: u32, h: u32, r: i32, sigma: f32 }
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= p.w || g.y >= p.h) { return; }
  var sum = vec4f(0.0);
  var wsum = 0.0;
  let s2 = 2.0 * p.sigma * p.sigma;
  for (var dy = -p.r; dy <= p.r; dy++) {
    for (var dx = -p.r; dx <= p.r; dx++) {
      let x = clamp(i32(g.x) + dx, 0, i32(p.w) - 1);
      let y = clamp(i32(g.y) + dy, 0, i32(p.h) - 1);
      let wgt = exp(-f32(dx * dx + dy * dy) / s2);
      sum += unpack4x8unorm(src[u32(y) * p.w + u32(x)]) * wgt;
      wsum += wgt;
    }
  }
  dst[g.y * p.w + g.x] = pack4x8unorm(sum / wsum);
}
"""

# y = f(x) elementwise on float32. EXPR is substituted with a WGSL expression in x.
MAP_TEMPLATE = """
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) n: vec3u) {
  let i = g.x + g.y * n.x * 256u;
  if (i >= arrayLength(&Y)) { return; }
  let x = X[i];
  Y[i] = EXPR;
}
"""
