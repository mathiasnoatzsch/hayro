//! Lossless insertion of restart markers at every MCU row of a baseline JPEG.
//!
//! JPEGs without restart markers can only be decoded from the start. This
//! module reads the entropy-coded data once, notes for every MCU row where it
//! starts and what the DC predictors are at that point, and writes a new
//! JPEG with a restart marker after each row. Only the first DC difference of
//! each component in a row has to be re-encoded (the predictors are reset at
//! a restart marker); all other bits are copied unchanged. The decoded pixels
//! are identical.

use alloc::vec;
use alloc::vec::Vec;

struct HuffTable {
    /// 9-bit lookup: `symbol << 8 | length`, 0 if the code is longer.
    fast: [u16; 512],
    maxcode: [i32; 18],
    valptr: [i32; 17],
    mincode: [i32; 17],
    values: Vec<u8>,
    /// For encoding: (code, length) per symbol.
    codes: [(u16, u8); 256],
}

impl HuffTable {
    fn new(counts: &[u8; 16], values: &[u8]) -> Option<Self> {
        let mut t = Self {
            fast: [0; 512],
            maxcode: [-1; 18],
            valptr: [0; 17],
            mincode: [0; 17],
            values: values.to_vec(),
            codes: [(0, 0); 256],
        };
        let mut code: u32 = 0;
        let mut k = 0_usize;
        for len in 1..=16_usize {
            let n = counts[len - 1] as usize;
            t.valptr[len] = k as i32;
            t.mincode[len] = code as i32;
            for _ in 0..n {
                let sym = *values.get(k)?;
                if code >= (1 << len) {
                    return None;
                }
                t.codes[sym as usize] = (code as u16, len as u8);
                if len <= 9 {
                    let shift = 9 - len;
                    let first = (code << shift) as usize;
                    for e in &mut t.fast[first..first + (1 << shift)] {
                        *e = (u16::from(sym) << 8) | len as u16;
                    }
                }
                code += 1;
                k += 1;
            }
            t.maxcode[len] = if n > 0 { code as i32 - 1 } else { -1 };
            code <<= 1;
        }
        t.maxcode[17] = i32::MAX;
        Some(t)
    }
}

/// Reads bits from unstuffed entropy data (padded with zeros at the end).
struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    /// Number of real bits.
    len: usize,
}

impl Bits<'_> {
    #[inline]
    fn peek(&self, n: u32) -> u32 {
        let byte = self.pos >> 3;
        let mut w = [0_u8; 8];
        let avail = self.data.len().saturating_sub(byte).min(8);
        w[..avail].copy_from_slice(&self.data[byte..byte + avail]);
        let v = u64::from_be_bytes(w) << (self.pos & 7);
        (v >> (64 - n)) as u32
    }

    #[inline]
    fn read(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek(n);
        self.pos += n as usize;
        v
    }

    #[inline]
    fn decode(&mut self, t: &HuffTable) -> Option<u8> {
        let e = t.fast[self.peek(9) as usize];
        if e != 0 {
            self.pos += (e & 0xFF) as usize;
            return Some((e >> 8) as u8);
        }
        for len in 10..=16_u32 {
            let code = self.peek(len) as i32;
            if code <= t.maxcode[len as usize] {
                self.pos += len as usize;
                let i = t.valptr[len as usize] + code - t.mincode[len as usize];
                return t.values.get(i as usize).copied();
            }
        }
        None
    }
}

/// Writes bits with byte stuffing.
struct Writer {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl Writer {
    #[inline]
    fn put(&mut self, v: u32, n: u32) {
        if n == 0 {
            return;
        }
        self.acc = (self.acc << n) | (v as u64 & ((1_u64 << n) - 1));
        self.n += n;
        while self.n >= 8 {
            self.n -= 8;
            let b = (self.acc >> self.n) as u8;
            self.out.push(b);
            if b == 0xFF {
                self.out.push(0);
            }
        }
    }

    /// Pads the last byte with 1 bits.
    fn align(&mut self) {
        if self.n > 0 {
            let pad = 8 - self.n;
            self.put((1 << pad) - 1, pad);
        }
    }

    fn copy(&mut self, bits: &Bits<'_>, from: usize, to: usize) {
        let mut reader = Bits {
            data: bits.data,
            pos: from,
            len: bits.len,
        };
        let mut left = to - from;
        while left > 0 {
            let n = left.min(24) as u32;
            let v = reader.read(n);
            self.put(v, n);
            left -= n as usize;
        }
    }
}

struct Component {
    id: u8,
    h: u8,
    v: u8,
}

fn be16(d: &[u8], i: usize) -> Option<usize> {
    Some(((*d.get(i)? as usize) << 8) | *d.get(i + 1)? as usize)
}

/// Returns a copy of `data` with a restart marker after every MCU row, or
/// `None` if the JPEG is not a single-scan baseline Huffman JPEG without
/// restart markers.
pub(crate) fn transcode(data: &[u8]) -> Option<Vec<u8>> {
    if data.get(..2)? != [0xFF, 0xD8] {
        return None;
    }
    let mut dc: [Option<HuffTable>; 4] = [None, None, None, None];
    let mut ac: [Option<HuffTable>; 4] = [None, None, None, None];
    let mut comps: Vec<Component> = Vec::new();
    let (mut width, mut height) = (0_usize, 0_usize);
    let mut header = Vec::with_capacity(4096);
    header.extend_from_slice(&data[..2]);
    let mut i = 2;
    // (component index, dc table, ac table) in scan order
    let scan: Vec<(usize, usize, usize)>;
    let scan_header: &[u8];
    loop {
        if *data.get(i)? != 0xFF {
            return None;
        }
        let m = *data.get(i + 1)?;
        if m == 0xFF {
            i += 1;
            continue;
        }
        let len = be16(data, i + 2)?;
        let seg = data.get(i..i + 2 + len)?;
        match m {
            0xC0 | 0xC1 => {
                if seg[4] != 8 {
                    return None;
                }
                height = be16(seg, 5)?;
                width = be16(seg, 7)?;
                let n = seg[9] as usize;
                for c in 0..n {
                    let b = 10 + 3 * c;
                    let s = *seg.get(b + 1)?;
                    comps.push(Component {
                        id: seg[b],
                        h: s >> 4,
                        v: s & 15,
                    });
                }
            }
            0xC2 | 0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => return None,
            0xC4 => {
                let mut p = 4;
                while p < seg.len() {
                    let tc_th = seg[p];
                    let counts: [u8; 16] = seg.get(p + 1..p + 17)?.try_into().ok()?;
                    let n: usize = counts.iter().map(|&c| c as usize).sum();
                    let values = seg.get(p + 17..p + 17 + n)?;
                    let table = HuffTable::new(&counts, values)?;
                    let slot = (tc_th & 3) as usize;
                    if tc_th >> 4 == 0 {
                        dc[slot] = Some(table);
                    } else {
                        ac[slot] = Some(table);
                    }
                    p += 17 + n;
                }
            }
            0xDD => {
                // Existing restart intervals: not handled here.
                if be16(seg, 4)? != 0 {
                    return None;
                }
                i += 2 + len;
                continue; // dropped, a new DRI is written below
            }
            0xDA => {
                let ns = seg[4] as usize;
                if ns != comps.len() || ns == 0 {
                    return None;
                }
                let mut s = Vec::with_capacity(ns);
                for k in 0..ns {
                    let sel = *seg.get(5 + 2 * k)?;
                    let tables = *seg.get(6 + 2 * k)?;
                    let ci = comps.iter().position(|c| c.id == sel)?;
                    s.push((ci, (tables >> 4) as usize & 3, tables as usize & 3));
                }
                let tail = seg.get(5 + 2 * ns..5 + 2 * ns + 3)?;
                if tail != [0, 63, 0] {
                    return None;
                }
                scan = s;
                scan_header = seg;
                i += 2 + len;
                break;
            }
            _ => {}
        }
        header.extend_from_slice(seg);
        i += 2 + len;
    }
    if width == 0 || height == 0 || comps.is_empty() {
        return None;
    }

    // Unstuff the entropy-coded data up to the next marker (must be EOI).
    let mut bits_data = Vec::with_capacity(data.len() - i);
    let mut p = i;
    loop {
        let b = *data.get(p)?;
        if b == 0xFF {
            match *data.get(p + 1)? {
                0x00 => {
                    bits_data.push(0xFF);
                    p += 2;
                    continue;
                }
                0xFF => {
                    p += 1;
                    continue;
                }
                0xD9 => break,
                _ => return None,
            }
        }
        bits_data.push(b);
        p += 1;
    }
    let total_bits = bits_data.len() * 8;
    bits_data.extend_from_slice(&[0; 8]);
    let mut bits = Bits {
        data: &bits_data,
        pos: 0,
        len: total_bits,
    };

    let single = comps.len() == 1;
    let h_max = comps.iter().map(|c| c.h).max()? as usize;
    let v_max = comps.iter().map(|c| c.v).max()? as usize;
    let (mcu_w, mcu_h) = if single {
        (8, 8)
    } else {
        (8 * h_max, 8 * v_max)
    };
    let mcus_per_row = width.div_ceil(mcu_w);
    let mcu_rows = height.div_ceil(mcu_h);
    if mcus_per_row > u16::MAX as usize {
        return None;
    }
    let blocks: Vec<usize> = scan
        .iter()
        .map(|&(ci, _, _)| {
            if single {
                1
            } else {
                comps[ci].h as usize * comps[ci].v as usize
            }
        })
        .collect();
    for &(_, td, ta) in &scan {
        dc[td].as_ref()?;
        ac[ta].as_ref()?;
    }

    // Pass 1: positions of every row and of the first DC code of each
    // component in it, plus the predictors before the row.
    struct Row {
        start: usize,
        preds: Vec<i32>,
        /// (start, end, diff) of each scan component's first DC code.
        first_dc: Vec<(usize, usize, i32)>,
    }
    let mut rows = Vec::with_capacity(mcu_rows);
    let mut preds = vec![0_i32; scan.len()];
    for _ in 0..mcu_rows {
        let mut row = Row {
            start: bits.pos,
            preds: preds.clone(),
            first_dc: vec![(0, 0, 0); scan.len()],
        };
        for mcu in 0..mcus_per_row {
            for (k, &(_, td, ta)) in scan.iter().enumerate() {
                let (dct, act) = (dc[td].as_ref()?, ac[ta].as_ref()?);
                for b in 0..blocks[k] {
                    let start = bits.pos;
                    let s = bits.decode(dct)? as u32;
                    if s > 11 {
                        return None;
                    }
                    let diff = extend(bits.read(s), s);
                    preds[k] += diff;
                    if mcu == 0 && b == 0 {
                        row.first_dc[k] = (start, bits.pos, diff);
                    }
                    let mut z = 1;
                    while z < 64 {
                        let rs = bits.decode(act)?;
                        let (r, s) = ((rs >> 4) as usize, (rs & 15) as u32);
                        if s == 0 {
                            if r == 15 {
                                z += 16;
                                continue;
                            }
                            break;
                        }
                        z += r;
                        bits.read(s);
                        z += 1;
                    }
                    if bits.pos > total_bits {
                        return None;
                    }
                }
            }
        }
        rows.push(row);
    }
    let end = bits.pos;

    // Pass 2: write the new file.
    let mut w = Writer {
        out: header,
        acc: 0,
        n: 0,
    };
    w.out.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04]);
    w.out
        .extend_from_slice(&(mcus_per_row as u16).to_be_bytes());
    w.out.extend_from_slice(scan_header);
    for (r, row) in rows.iter().enumerate() {
        let row_end = rows.get(r + 1).map_or(end, |n| n.start);
        let mut cursor = row.start;
        for (k, &(start, stop, diff)) in row.first_dc.iter().enumerate() {
            w.copy(&bits, cursor, start);
            let value = diff + row.preds[k];
            let (code, bits_v, s) = encode_dc(value);
            let (c, l) = dc[scan[k].1].as_ref()?.codes[code as usize];
            if l == 0 {
                return None;
            }
            w.put(c as u32, l as u32);
            w.put(bits_v, s);
            cursor = stop;
        }
        w.copy(&bits, cursor, row_end);
        w.align();
        if r + 1 < rows.len() {
            w.out.extend_from_slice(&[0xFF, 0xD0 + (r % 8) as u8]);
        }
    }
    w.out.extend_from_slice(&[0xFF, 0xD9]);
    Some(w.out)
}

fn extend(v: u32, s: u32) -> i32 {
    if s == 0 {
        0
    } else if v < 1 << (s - 1) {
        v as i32 - (1 << s) + 1
    } else {
        v as i32
    }
}

/// (category, additional bits, number of bits) of a DC difference.
fn encode_dc(v: i32) -> (u8, u32, u32) {
    let s = 32 - v.unsigned_abs().leading_zeros();
    let bits = if v < 0 {
        (v - 1) as u32 & ((1 << s) - 1)
    } else {
        v as u32
    };
    (s as u8, bits, s)
}

#[cfg(test)]
mod tests {
    use super::{encode_dc, extend, transcode};
    use jpeg_encoder::{ColorType, Encoder, SamplingFactor};
    use zune_jpeg::zune_core::bytestream::ZCursor;

    #[test]
    fn dc_roundtrip() {
        for v in -2047..=2047 {
            let (s, bits, n) = encode_dc(v);
            assert_eq!(s as u32, n);
            assert_eq!(extend(bits, n), v, "{v}");
        }
    }

    fn check(components: usize, sampling: SamplingFactor, mcu_h: usize) {
        let (w, h) = (531_u16, 377_u16);
        let mut pixels = Vec::new();
        for y in 0..h as u32 {
            for x in 0..w as u32 {
                let v = (x * 7 + y * 3) ^ (x * y / 31);
                pixels.extend(
                    [v as u8, (v >> 2) as u8 ^ y as u8, (x + 2 * y) as u8][..components].iter(),
                );
            }
        }
        let mut data = Vec::new();
        let mut enc = Encoder::new(&mut data, 80);
        enc.set_sampling_factor(sampling);
        let color = if components == 3 {
            ColorType::Rgb
        } else {
            ColorType::Luma
        };
        enc.encode(&pixels, w, h, color).unwrap();

        let out = transcode(&data).expect("transcode");
        let decode = |d: &[u8]| {
            zune_jpeg::JpegDecoder::new(ZCursor::new(d))
                .decode()
                .unwrap()
        };
        assert!(decode(&data) == decode(&out), "pixels differ");
        // A restart marker after every row: rows - 1 markers.
        let markers = out
            .windows(2)
            .filter(|p| p[0] == 0xFF && (0xD0..=0xD7).contains(&p[1]))
            .count();
        assert_eq!(markers, (h as usize).div_ceil(mcu_h) - 1);
    }

    #[test]
    fn rgb_444() {
        check(3, SamplingFactor::F_1_1, 8);
    }

    #[test]
    fn rgb_420() {
        check(3, SamplingFactor::F_2_2, 16);
    }

    #[test]
    fn gray() {
        check(1, SamplingFactor::F_1_1, 8);
    }
}
