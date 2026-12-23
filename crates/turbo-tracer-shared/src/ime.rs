//! The integrated matrix extension (IME: `Zvvmm`/`Zvvfmm`/`Zvvmtls`/`Zvvmttls`)
//! as both sides of the trace need it: which words are IME instructions, which
//! `vtype` fields they depend on, and what one execution does with them.
//!
//! IME instructions reinterpret vector registers as 2D tiles whose shape is
//! `lambda`, a field of `vtype` that only the register form of `vsetvl` can
//! write and that the implementation may clamp. So neither the encoding nor
//! the operands of the preceding `vsetvl*` tell the consumer the shape: the
//! tracer reads `vtype` when the instruction executes and ships it as a
//! `VTYPE` record (see [`crate::bbt`]).
//!
//! The formulas here were checked against QEMU 11.1.2 (openchip IME SDK
//! 2026.12.10): the multiply count by summing the accumulator after
//! multiplying all-ones inputs, the tile layout by comparing stored bytes, for
//! every legal SEW, LMUL, lambda and widening at VLEN 128 to 16384.

use crate::vmem::{lane_active, lines_of};

/// `vtype.altfmt`, legal with IME for SEW below 32.
const VTYPE_ALTFMT: u64 = 1 << 8;
/// `altfmt_B`, `altfmt_A`, `bs` and the three `lambda` bits: bits 57 to 62.
const VTYPE_IME_HIGH: u64 = 0x3f << 57;

/// The `vtype` bits (beyond `vma`) that are legal at `vsew` when the CPU has
/// IME. None of them affects `vl`.
pub fn ime_vtype_bits(vsew: u32) -> u64 {
    VTYPE_IME_HIGH | if vsew < 2 { VTYPE_ALTFMT } else { 0 }
}

/// Whether a QEMU `-cpu` argument enables IME, i.e. any `x-zvv*` property.
pub fn cpu_spec_has_ime(spec: &str) -> bool {
    spec.split(',').any(|prop| {
        let (name, value) = prop.split_once('=').unwrap_or((prop, "true"));
        name.trim().starts_with("x-zvv") && !matches!(value.trim(), "false" | "off" | "no" | "0")
    })
}

/// Whether `insn` is a tile load/store: a vector load/store with the `mew` bit
/// that RVV reserves, `mop` 0 (order-preserving) or 1 (transposing), and
/// `width` 7.
pub fn is_tile_mem(insn: u32) -> bool {
    matches!(insn & 0x7f, 0b000_0111 | 0b010_0111)
        && (insn >> 28) & 1 == 1
        && (insn >> 27) & 1 == 0
        && (insn >> 12) & 0x7 == 0b111
}

/// Whether `insn` is a matrix multiply-accumulate (`v*mmacc.vv`).
///
/// With `vm = 0` these take block scale factors from `v0`. That is a data
/// operand, not a mask: no part of the tile is turned off.
pub fn is_mmacc(insn: u32) -> bool {
    if insn & 0x7f != 0x57 {
        return false;
    }
    let (funct3, funct6) = ((insn >> 12) & 0x7, insn >> 26);
    let unscaled = (insn >> 25) & 1 == 1;
    let family =
        (funct3 == 0b000 && funct6 >> 2 == 0b1110) || (funct3 == 0b001 && funct6 >> 2 == 0b0101);
    // Only the widening forms (funct6[1:0] != 0) can be scaled.
    family && (unscaled || funct6 & 0b11 != 0)
}

/// Whether `insn` is the register form `vsetvl`, whose new `vtype` is a
/// runtime value.
fn is_vsetvl_reg(insn: u32) -> bool {
    insn & 0x7f == 0x57 && (insn >> 12) & 0x7 == 0x7 && insn >> 25 == 0b100_0000
}

/// Whether every execution of `insn` carries a `VTYPE` record: the IME
/// instructions, and the register form `vsetvl`.
pub fn needs_vtype(insn: u32) -> bool {
    is_tile_mem(insn) || is_mmacc(insn) || is_vsetvl_reg(insn)
}

/// The `vtype` fields a `VTYPE` record carries, in their raw encodings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VtypeFields {
    /// `vsew`: 0..=3 for e8..e64.
    pub sew: u8,
    /// `vlmul`: 0..=3 for m1..m8, 5..=7 for mf8..mf2.
    pub lmul: u8,
    /// `lambda`: 0 for not configured, else `log2(lambda) + 1`.
    pub lambda: u8,
}

impl VtypeFields {
    pub fn from_vtype(vtype: u64) -> Self {
        Self {
            sew: ((vtype >> 3) & 0x7) as u8,
            lmul: (vtype & 0x7) as u8,
            lambda: ((vtype >> 60) & 0x7) as u8,
        }
    }

    /// The value of a `VTYPE` record.
    pub fn pack(self) -> u32 {
        u32::from(self.lmul) | u32::from(self.sew) << 3 | u32::from(self.lambda) << 6
    }

    pub fn unpack(value: u32) -> Self {
        Self {
            sew: ((value >> 3) & 0x7) as u8,
            lmul: (value & 0x7) as u8,
            lambda: ((value >> 6) & 0x7) as u8,
        }
    }

    /// Multiply-accumulates one `v*mmacc.vv` with widening factor `widen`
    /// performs at `vl`.
    ///
    /// The tile has `M = VLEN / (SEW * lambda)` rows, `vl / (lambda * LMUL)`
    /// active columns, and sums `K = lambda * widen * LMUL` products per
    /// element, so LMUL cancels. 0 if `lambda` is not configured, where the
    /// instruction is illegal.
    pub fn macs(self, vl: u64, widen: u32, vlenb: u64) -> u64 {
        if self.lambda == 0 || self.sew > 3 {
            return 0;
        }
        let rows = (vlenb >> self.sew) >> (self.lambda - 1);
        vl * u64::from(widen) * rows
    }
}

/// Expand one tile load/store into the sorted, deduplicated set of cache lines
/// it touched, written into `out` (cleared first).
///
/// `lambda_imm` is the instruction's immediate and overrides `vtype`'s lambda
/// when non-zero. `ld` is the leading dimension `x[rs2]`, in elements. `mask`
/// is `v0`'s bytes for a masked op.
#[allow(clippy::too_many_arguments)]
pub fn tile_lines(
    base: u64,
    ld: i64,
    fields: VtypeFields,
    lambda_imm: u8,
    transposing: bool,
    vl: u64,
    mask: Option<&[u8]>,
    out: &mut Vec<u64>,
) {
    out.clear();
    let lambda = if lambda_imm != 0 {
        lambda_imm
    } else {
        fields.lambda
    };
    if lambda == 0 {
        return; // Not configured: the instruction is illegal and will trap.
    }
    // linesize = lambda * LMUL
    let line = match fields.lmul {
        m @ 0..=3 => 1u64 << (lambda - 1) << m,
        m => (1u64 << (lambda - 1) >> (8 - m)).max(1),
    };
    let bytes = 1u64 << fields.sew;
    let mut push = |row: u64, col: u64, len: u64| {
        let off = (row as i64).wrapping_mul(ld).wrapping_add(col as i64);
        let addr = base.wrapping_add(off.wrapping_mul(bytes as i64) as u64);
        out.extend(lines_of(addr, len * bytes));
    };
    if mask.is_none() && !transposing {
        // Whole rows are contiguous: one run each.
        for row in 0..vl.div_ceil(line) {
            push(row, 0, line.min(vl - row * line));
        }
    } else {
        for i in (0..vl).filter(|&i| mask.is_none_or(|m| lane_active(m, i))) {
            let (row, col) = (i / line, i % line);
            if transposing {
                push(col, row, 1);
            } else {
                push(row, col, 1);
            }
        }
    }
    out.sort_unstable();
    out.dedup();
}

#[cfg(test)]
mod tests {
    use super::*;

    // Encodings from the IME SDK's assembler.
    const VMTL: u32 = 0x12b5_7407; // vmtl.v v8,(a0),a1
    const VMTTS: u32 = 0x16b5_7427; // vmtts.v v8,(a0),a1
    const VMTL_L4: u32 = 0x72b5_7407; // vmtl.v v8,(a0),a1,L4
    const MMACCS: [u32; 14] = [
        0xe220_8457,
        0xe620_8457,
        0xea20_8457,
        0xee20_8457, // v{,w,q,8w}mmacc
        0x5220_9457,
        0x5620_9457,
        0x5a20_9457,
        0x5e20_9457, // vf{,w,q,8w}mmacc
        0x5420_9457,
        0x5820_9457,
        0x5c20_9457, // same, v0.scale
        0xe420_8457,
        0xe820_8457,
        0xec20_8457, // vf{w,q,8w}immacc, v0.scale
    ];

    #[test]
    fn classifies_the_assembler_encodings() {
        for w in [VMTL, VMTTS, VMTL_L4] {
            assert!(is_tile_mem(w) && !is_mmacc(w) && needs_vtype(w), "{w:#x}");
        }
        for w in MMACCS {
            assert!(is_mmacc(w) && !is_tile_mem(w) && needs_vtype(w), "{w:#x}");
        }
        assert!(needs_vtype(0x8114_f557), "vsetvl a0,s1,a7");
        // vsetvli, vsetivli, vle64.v, vfmacc.vv, vwredsum.vs, and the
        // unassigned scaled non-widening slots.
        for w in [
            0x0d07_f057,
            0xcd80_f057,
            0x0205_7407,
            0xb220_9457,
            0xc620_8457,
            0xe020_8457,
            0x5020_9457,
        ] {
            assert!(!needs_vtype(w), "{w:#x}");
        }
    }

    #[test]
    fn vtype_fields_round_trip() {
        let vtype = 5 << 60 | 2 << 3 | 1; // lambda 16, e32, m2
        let f = VtypeFields::from_vtype(vtype);
        assert_eq!((f.sew, f.lmul, f.lambda), (2, 1, 5));
        assert_eq!(VtypeFields::unpack(f.pack()), f);
    }

    /// The sgemm demo's kernel at VLEN 16384: a 32x32 tile, K = 32, computed
    /// by one `vfwmmacc.vv` at e32/m1, lambda 16, vl 512.
    #[test]
    fn macs_match_m_n_k() {
        let f = VtypeFields {
            sew: 2,
            lmul: 0,
            lambda: 5,
        };
        assert_eq!(f.macs(512, 2, 2048), 32 * 32 * 32);
        // One active column of 32.
        assert_eq!(f.macs(16, 2, 2048), 32 * 32);
        assert_eq!(VtypeFields { lambda: 0, ..f }.macs(512, 2, 2048), 0);
    }

    #[test]
    fn tile_lines_follow_the_layout() {
        // e64, lambda 4, m1: 4 elements (32 bytes) per row.
        let f = VtypeFields {
            sew: 3,
            lmul: 0,
            lambda: 3,
        };
        let mut out = Vec::new();
        // Two rows, 16 elements (128 bytes) apart.
        tile_lines(0x1000, 16, f, 0, false, 8, None, &mut out);
        assert_eq!(out, [0x1000, 0x1080]);
        // Transposed: 4 rows of 2 elements.
        tile_lines(0x1000, 16, f, 0, true, 8, None, &mut out);
        assert_eq!(out, [0x1000, 0x1080, 0x1100, 0x1180]);
        // The immediate (lambda 1) wins: 8 rows of one element.
        tile_lines(0x1000, 8, f, 1, false, 8, None, &mut out);
        assert_eq!(out.len(), 8);
        // Only element 4, the start of row 1, is active.
        tile_lines(0x1000, 16, f, 0, false, 8, Some(&[0x10]), &mut out);
        assert_eq!(out, [0x1080]);
        // A negative leading dimension walks down.
        tile_lines(0x1000, -8, f, 0, false, 8, None, &mut out);
        assert_eq!(out, [0xfc0, 0x1000]);
    }

    #[test]
    fn ime_is_read_from_the_cpu_spec() {
        assert!(cpu_spec_has_ime("max,v=true,vlen=16384,x-zvvm=true"));
        assert!(cpu_spec_has_ime("max,x-zvvmtls"));
        assert!(!cpu_spec_has_ime("max,v=true,vlen=1024"));
        assert!(!cpu_spec_has_ime("max,x-zvvm=false"));
    }
}
