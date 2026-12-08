//! LZ4 block compression (standard block format, no frame header), done here in the driver so
//! big jobs reach the phone smaller without the PhoneGPU app having to compress them (which held
//! every later job in line). The phone page unpacks it (lz4Unpack in web/protocol.js).

const MIN_MATCH: usize = 4;
const LAST_LITERALS: usize = 5; // the block format ends with at least 5 literal bytes
const MF_LIMIT: usize = 12; // no match may start in the last 12 bytes
const HASH_BITS: u32 = 14;

fn push_len(out: &mut Vec<u8>, mut n: usize) {
    while n >= 255 {
        out.push(255);
        n -= 255;
    }
    out.push(n as u8);
}

fn sequence(out: &mut Vec<u8>, literals: &[u8], m: Option<(usize, usize)>) {
    let lit = literals.len();
    let ml = m.map(|(_, len)| len - MIN_MATCH).unwrap_or(0);
    out.push(((lit.min(15) as u8) << 4) | ml.min(15) as u8);
    if lit >= 15 {
        push_len(out, lit - 15);
    }
    out.extend_from_slice(literals);
    if let Some((offset, _)) = m {
        out.extend_from_slice(&(offset as u16).to_le_bytes());
        if ml >= 15 {
            push_len(out, ml - 15);
        }
    }
}

pub fn compress(src: &[u8]) -> Vec<u8> {
    let n = src.len();
    let mut out = Vec::with_capacity(n / 2 + 16);
    let mut anchor = 0;
    if n > MF_LIMIT {
        let mut table = vec![0u32; 1 << HASH_BITS]; // position + 1
        let limit = n - MF_LIMIT;
        let mut i = 0;
        while i < limit {
            let seq = u32::from_le_bytes([src[i], src[i + 1], src[i + 2], src[i + 3]]);
            let h = (seq.wrapping_mul(2_654_435_761) >> (32 - HASH_BITS)) as usize;
            let cand = table[h] as usize;
            table[h] = (i + 1) as u32;
            if cand > 0 {
                let c = cand - 1;
                if i - c <= 65_535 && src[c..c + 4] == src[i..i + 4] {
                    let mut len = MIN_MATCH;
                    let end = n - LAST_LITERALS;
                    while i + len < end && src[c + len] == src[i + len] {
                        len += 1;
                    }
                    sequence(&mut out, &src[anchor..i], Some((i - c, len)));
                    // keep the table fresh at the end of the match (helps runs and repeats)
                    let j = i + len - 2;
                    if j + 4 <= n {
                        let s2 = u32::from_le_bytes([src[j], src[j + 1], src[j + 2], src[j + 3]]);
                        table[(s2.wrapping_mul(2_654_435_761) >> (32 - HASH_BITS)) as usize] = (j + 1) as u32;
                    }
                    i += len;
                    anchor = i;
                    continue;
                }
            }
            // skip faster through data that doesn't compress
            i += 1 + ((i - anchor) >> 6);
        }
    }
    sequence(&mut out, &src[anchor..], None);
    out
}

#[cfg(test)]
pub fn decompress(src: &[u8], raw_len: usize) -> Option<Vec<u8>> {
    let mut out: Vec<u8> = Vec::with_capacity(raw_len);
    let mut i = 0;
    let read_len = |i: &mut usize, mut n: usize| -> Option<usize> {
        loop {
            let b = *src.get(*i)? as usize;
            *i += 1;
            n += b;
            if b != 255 {
                return Some(n);
            }
        }
    };
    while i < src.len() {
        let t = src[i] as usize;
        i += 1;
        let mut lit = t >> 4;
        if lit == 15 {
            lit = read_len(&mut i, lit)?;
        }
        out.extend_from_slice(src.get(i..i + lit)?);
        i += lit;
        if i >= src.len() {
            break;
        }
        let off = u16::from_le_bytes([src[i], *src.get(i + 1)?]) as usize;
        i += 2;
        let mut ml = t & 15;
        if ml == 15 {
            ml = read_len(&mut i, ml)?;
        }
        ml += MIN_MATCH;
        let start = out.len().checked_sub(off)?;
        for k in 0..ml {
            out.push(out[start + k]);
        }
    }
    (out.len() == raw_len).then_some(out)
}

#[cfg(test)]
mod tests {
    fn samples() -> Vec<Vec<u8>> {
        let mut v = vec![vec![], vec![7], b"hello hello hello hello hello!".to_vec(), vec![0; 70_000]];
        // constant-buffer-like: floats with repeats and small changes
        let mut cb = vec![];
        for k in 0..20_000u32 {
            let f = ((k % 64) as f32 * 0.25).to_le_bytes();
            cb.extend_from_slice(&f);
            if k % 7 == 0 {
                cb.extend_from_slice(&k.to_le_bytes());
            }
        }
        v.push(cb);
        // noise
        let mut x = 12345u32;
        v.push((0..50_000).map(|_| { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x as u8 }).collect());
        v
    }

    #[test]
    fn round_trips() {
        for s in samples() {
            let c = super::compress(&s);
            assert_eq!(super::decompress(&c, s.len()).as_deref(), Some(&s[..]), "len {}", s.len());
        }
        assert!(super::compress(&vec![0; 70_000]).len() < 400);
    }

    /// PHONEGPU_LZ4_FUZZ=<dir>: many varied inputs (and their packed form) for the JS unpacker.
    #[test]
    fn fuzz_samples_for_js() {
        let Some(dir) = std::env::var_os("PHONEGPU_LZ4_FUZZ") else { return };
        let mut x = 0x9e3779b9u32;
        let mut rnd = move || { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x };
        for k in 0..300 {
            let len = match k % 4 { 0 => (rnd() % 64) as usize, 1 => (rnd() % 5000) as usize, 2 => (rnd() % 300_000) as usize, _ => (rnd() % 3_000_000) as usize };
            let mut v = Vec::with_capacity(len);
            while v.len() < len {
                match rnd() % 6 {
                    0 => { let n = rnd() % 300; for _ in 0..n { v.push(rnd() as u8); } }
                    1 => { let n = rnd() % 70_000; let b = rnd() as u8; v.extend(std::iter::repeat(b).take(n as usize)); }
                    2 if v.len() > 10 => { let back = 1 + (rnd() as usize % v.len().min(70_000)); let n = rnd() % 2000; let s = v.len() - back; for i in 0..n as usize { let c = v[s + i]; v.push(c); } }
                    3 => { let f = (rnd() % 100) as f32 * 0.5; for _ in 0..(rnd() % 200) { v.extend_from_slice(&f.to_le_bytes()); } }
                    4 => v.extend_from_slice(br#"{"op":"draw","vertexCount":36,"instanceCount":1,"firstVertex":0},"#),
                    _ => { let n = rnd() % 20; for _ in 0..n { v.push((rnd() % 4) as u8); } }
                }
            }
            v.truncate(len);
            let c = super::compress(&v);
            assert_eq!(super::decompress(&c, v.len()).as_deref(), Some(&v[..]), "sample {k}");
            std::fs::write(std::path::Path::new(&dir).join(format!("{k}.raw")), &v).unwrap();
            std::fs::write(std::path::Path::new(&dir).join(format!("{k}.lz4")), &c).unwrap();
        }
    }

    /// PHONEGPU_LZ4_OUT=<dir>: writes samples for the JavaScript unpacker test.
    #[test]
    fn write_samples_for_js() {
        let Some(dir) = std::env::var_os("PHONEGPU_LZ4_OUT") else { return };
        for (k, s) in samples().iter().enumerate() {
            std::fs::write(std::path::Path::new(&dir).join(format!("{k}.raw")), s).unwrap();
            std::fs::write(std::path::Path::new(&dir).join(format!("{k}.lz4")), super::compress(s)).unwrap();
        }
    }
}
