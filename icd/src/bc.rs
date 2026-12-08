//! BC1/BC2/BC3 (a.k.a. DXT1/DXT3/DXT5) texture decoding.
//!
//! DirectX games store most textures in these block-compressed formats. Apple GPUs can't
//! sample them, so the driver unpacks them to plain RGBA while uploading.

use ash::vk;

pub(crate) fn is_decoded(f: vk::Format) -> bool {
    use vk::Format as F;
    matches!(
        f,
        F::BC1_RGB_UNORM_BLOCK | F::BC1_RGB_SRGB_BLOCK | F::BC1_RGBA_UNORM_BLOCK | F::BC1_RGBA_SRGB_BLOCK
            | F::BC2_UNORM_BLOCK | F::BC2_SRGB_BLOCK | F::BC3_UNORM_BLOCK | F::BC3_SRGB_BLOCK
    )
}

pub(crate) fn is_srgb(f: vk::Format) -> bool {
    use vk::Format as F;
    matches!(f, F::BC1_RGB_SRGB_BLOCK | F::BC1_RGBA_SRGB_BLOCK | F::BC2_SRGB_BLOCK | F::BC3_SRGB_BLOCK)
}

fn rgb565(c: u16) -> [u32; 3] {
    let r = ((c >> 11) & 31) as u32;
    let g = ((c >> 5) & 63) as u32;
    let b = (c & 31) as u32;
    [(r * 255 + 15) / 31, (g * 255 + 31) / 63, (b * 255 + 15) / 31]
}

fn color_block(b: &[u8], four_colors: bool) -> [[u8; 4]; 16] {
    let c0 = u16::from_le_bytes([b[0], b[1]]);
    let c1 = u16::from_le_bytes([b[2], b[3]]);
    let (p0, p1) = (rgb565(c0), rgb565(c1));
    let mix = |a: u32, b: u32, wa: u32, wb: u32, d: u32| ((a * wa + b * wb) / d) as u8;
    let mut pal = [[0u8; 4]; 4];
    pal[0] = [p0[0] as u8, p0[1] as u8, p0[2] as u8, 255];
    pal[1] = [p1[0] as u8, p1[1] as u8, p1[2] as u8, 255];
    if c0 > c1 || four_colors {
        for k in 0..3 {
            pal[2][k] = mix(p0[k], p1[k], 2, 1, 3);
            pal[3][k] = mix(p0[k], p1[k], 1, 2, 3);
        }
        pal[2][3] = 255;
        pal[3][3] = 255;
    } else {
        for k in 0..3 {
            pal[2][k] = mix(p0[k], p1[k], 1, 1, 2);
        }
        pal[2][3] = 255;
        pal[3] = [0, 0, 0, 0]; // transparent black
    }
    let idx = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    let mut out = [[0u8; 4]; 16];
    for (i, px) in out.iter_mut().enumerate() {
        *px = pal[((idx >> (2 * i)) & 3) as usize];
    }
    out
}

fn bc3_alpha(b: &[u8]) -> [u8; 16] {
    let (a0, a1) = (b[0] as u32, b[1] as u32);
    let mut pal = [0u8; 8];
    pal[0] = a0 as u8;
    pal[1] = a1 as u8;
    if a0 > a1 {
        for i in 1..7u32 {
            pal[i as usize + 1] = (((7 - i) * a0 + i * a1) / 7) as u8;
        }
    } else {
        for i in 1..5u32 {
            pal[i as usize + 1] = (((5 - i) * a0 + i * a1) / 5) as u8;
        }
        pal[6] = 0;
        pal[7] = 255;
    }
    let mut bits = 0u64;
    for k in 0..6 {
        bits |= (b[2 + k] as u64) << (8 * k);
    }
    let mut out = [0u8; 16];
    for (i, a) in out.iter_mut().enumerate() {
        *a = pal[((bits >> (3 * i)) & 7) as usize];
    }
    out
}

/// Decode a tightly packed run of blocks covering `width` x `height` texels into RGBA8.
pub(crate) fn decode(f: vk::Format, src: &[u8], width: u32, height: u32) -> Vec<u8> {
    use vk::Format as F;
    let block_bytes = if matches!(f, F::BC1_RGB_UNORM_BLOCK | F::BC1_RGB_SRGB_BLOCK | F::BC1_RGBA_UNORM_BLOCK | F::BC1_RGBA_SRGB_BLOCK) { 8 } else { 16 };
    let (bw, bh) = (width.div_ceil(4) as usize, height.div_ceil(4) as usize);
    let mut out = vec![0u8; (width * height * 4) as usize];
    for by in 0..bh {
        for bx in 0..bw {
            let at = (by * bw + bx) * block_bytes;
            if at + block_bytes > src.len() {
                return out;
            }
            let b = &src[at..at + block_bytes];
            let texels = match f {
                F::BC2_UNORM_BLOCK | F::BC2_SRGB_BLOCK => {
                    let mut t = color_block(&b[8..], true);
                    for (i, px) in t.iter_mut().enumerate() {
                        let nib = (b[i / 2] >> (4 * (i % 2))) & 15;
                        px[3] = nib * 17;
                    }
                    t
                }
                F::BC3_UNORM_BLOCK | F::BC3_SRGB_BLOCK => {
                    let mut t = color_block(&b[8..], true);
                    let a = bc3_alpha(b);
                    for (i, px) in t.iter_mut().enumerate() {
                        px[3] = a[i];
                    }
                    t
                }
                F::BC1_RGB_UNORM_BLOCK | F::BC1_RGB_SRGB_BLOCK => {
                    let mut t = color_block(b, false);
                    for px in t.iter_mut() {
                        px[3] = 255;
                    }
                    t
                }
                _ => color_block(b, false),
            };
            for (i, px) in texels.iter().enumerate() {
                let (x, y) = (bx * 4 + i % 4, by * 4 + i / 4);
                if x < width as usize && y < height as usize {
                    let o = (y * width as usize + x) * 4;
                    out[o..o + 4].copy_from_slice(px);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bc1_solid_red() {
        // c0 = c1 = pure red (0xF800), all indices 0
        let block = [0x00, 0xF8, 0x00, 0xF8, 0, 0, 0, 0];
        let px = decode(vk::Format::BC1_RGBA_UNORM_BLOCK, &block, 4, 4);
        assert_eq!(&px[0..4], &[255, 0, 0, 255]);
        assert_eq!(&px[60..64], &[255, 0, 0, 255]);
    }

    #[test]
    fn bc3_alpha_ramp_ends() {
        // alpha a0=255, a1=0; texel 0 index 0 (255), texel 1 index 1 (0); color white
        let mut block = [0u8; 16];
        block[0] = 255;
        block[1] = 0;
        block[2] = 0b0000_1000; // texel0 idx0, texel1 idx1
        block[8] = 0xFF;
        block[9] = 0xFF;
        block[10] = 0xFF;
        block[11] = 0xFF;
        let px = decode(vk::Format::BC3_UNORM_BLOCK, &block, 4, 4);
        assert_eq!(&px[0..4], &[255, 255, 255, 255]);
        assert_eq!(px[7], 0);
    }
}
