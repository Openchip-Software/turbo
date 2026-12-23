//! Decoding RISC-V vector load/store instructions, and turning one into the set
//! of bytes it touches.
//!
//! # Why this is shared
//!
//! Both sides of the trace need the same answer about the same instruction: the
//! tracer, at translate time, to decide what a callback must read
//! ([`VecMemOp::group_kind`]); the consumer, offline, to expand a captured base
//! address back into a byte range ([`VecMemOp::segments`]). Two independent
//! decoders of one field layout is how the two sides drift apart, so there is
//! one, here.
//!
//! # What is decoded
//!
//! The vector load/store major opcodes are `LOAD-FP` (`0b0000111`) and
//! `STORE-FP` (`0b0100111`), which they share with the scalar `flw`/`fld`/`flq`
//! family. The `width` field separates them: the scalar widths are `0b010`,
//! `0b011` and `0b100`, and everything else in that field is a vector op (the V
//! spec, section 7.3). The remaining fields are `nf` (31:29), `mew` (28), `mop`
//! (27:26), `vm` (25), `lumop`/`rs2`/`vs2` (24:20), `rs1` (19:15) and
//! `vd`/`vs3` (11:7).
//!
//! `mew` (the "extended" width bit, reserved for 128-bit elements) is decoded
//! and rejected rather than ignored: `mew = 1` would change the element width
//! this module reports, and a wrong element width is a wrong footprint.

/// Cache line size, in bytes, that line addresses in the trace are aligned to.
///
/// A single constant rather than a parameter because it is baked into what the
/// producer emits for indexed ops (it deduplicates by line *at capture time*,
/// which is the only place the index vector exists). A simulator for a machine
/// with a different line size can still split these, but not join them, so this
/// is deliberately the smallest line size worth modelling.
pub const CACHE_LINE_BYTES: u64 = 64;

/// The cache line containing `addr`.
#[inline(always)]
pub fn line_of(addr: u64) -> u64 {
    addr & !(CACHE_LINE_BYTES - 1)
}

/// The `SEW` in bits that a `vsetvli`/`vsetivli` sets, from its `vtype`
/// immediate. `None` for `vsetvl` (whose `vtype` is a register) and for anything
/// that is not a `vsetvl*`.
///
/// Lives here, next to the memory decode, because `SEW` is what an *indexed*
/// memory op's data width is: its own `width` field describes its indices
/// instead (V spec 7.6). The tracer needs it to expand a gather at runtime and
/// the consumer needs it to expand everything else offline, so — like
/// [`VecMemOp`] — there is one decoder of it.
pub fn vsetvl_static_sew_bits(insn: u32) -> Option<u16> {
    // OP-V (0b1010111) with funct3 = 0b111 (OPCFG) is the vsetvl* group.
    if insn & 0x7f != 0x57 || (insn >> 12) & 0x7 != 0x7 {
        return None;
    }
    let vtype = if insn >> 31 == 0 {
        // vsetvli: zimm11 = insn[30:20].
        (insn >> 20) & 0x7ff
    } else if insn >> 30 == 0b11 {
        // vsetivli: zimm10 = insn[29:20].
        (insn >> 20) & 0x3ff
    } else {
        return None;
    };
    Some(sew_bits_from_vtype(u64::from(vtype)))
}

/// `SEW` in bits for a `vtype`, i.e. `8 << vsew`.
///
/// Defined for every `vtype`, including illegal (`vill`) ones: those yield
/// `vl == 0`, so the width is only ever multiplied by zero.
#[inline]
pub fn sew_bits_from_vtype(vtype: u64) -> u16 {
    8u16 << ((vtype >> 3) & 0x7)
}

/// How a vector memory instruction forms its addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VecMemMode {
    /// `vle*`/`vse*` and their segment forms: one contiguous run from the base.
    UnitStride,
    /// `vle*ff`: unit-stride, but `vl` may be trimmed by a fault on any element
    /// after the first. Addressing is identical; the trimmed `vl` is captured
    /// like a `vsetvl*`'s (see [`VecMemOp::writes_vl`]), so
    /// it is the `vl` [`VecMemOp::segments`] is given for the ff itself.
    FaultOnlyFirst,
    /// `vl<n>r`/`vs<n>r`: `nf` whole registers, `VLEN/8` bytes each, contiguous
    /// from the base, independent of `vl` and `vtype`.
    WholeRegister,
    /// `vlm`/`vsm`: `ceil(vl/8)` contiguous bytes from the base.
    Mask,
    /// `vlse*`/`vsse*`: `vl` segments, `x[rs2]` bytes apart.
    Strided,
    /// `vluxei*`/`vloxei*`/`vsuxei*`/`vsoxei*`: one segment per element, at
    /// `base + v[vs2][i]`.
    Indexed,
    /// `vmtl`/`vmts`, or `vmttl`/`vmtts` when `transposing`: a 2D tile (see
    /// [`crate::ime`]). Its shape comes from the runtime `vtype`, so the tracer
    /// expands its footprint into lines, like an indexed op's.
    Tile { transposing: bool },
}

/// A decoded vector load or store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VecMemOp {
    /// `STORE-FP` rather than `LOAD-FP`.
    pub is_store: bool,
    pub mode: VecMemMode,
    /// Base address register.
    pub rs1: u8,
    /// Stride register, for [`VecMemMode::Strided`]; the leading dimension in
    /// elements, for [`VecMemMode::Tile`].
    pub rs2: u8,
    /// Index vector register, for [`VecMemMode::Indexed`] only.
    pub vs2: u8,
    /// `NFIELDS`, i.e. the encoded `nf` plus one: fields per segment, or whole
    /// registers transferred. 1 for a non-segment op.
    pub nf: u8,
    /// The lambda immediate of a [`VecMemMode::Tile`] op (0: use `vtype`'s).
    pub lambda_imm: u8,
    /// The `width` field's element width in **bits**. For non-indexed ops this
    /// is the data EEW; for indexed ops it is the *index* EEW and the data
    /// width is `SEW` (V spec 7.6 — the mismatch
    /// `test_bins/asm_validation/memory/vindexed_eew_mismatch.S` exists for).
    pub width_bits: u16,
    /// `vm = 0`: element `i` is accessed only if bit `i` of `v0` is set. Never
    /// set for whole-register ops, which have no mask (their `vm` must be 1).
    pub masked: bool,
}

/// Whether a 32-bit instruction word is a masked (`vm = 0`) **compute** vector
/// op -- an `OP-V` (opcode `0b1010111`, `funct3 != 0b111` so not a `vsetvl*`)
/// whose `vm` bit is `0`.
///
/// This is deliberately the weak predicate, not a decode: the element-wise and
/// reduction compute forms all share the encoding, and none of them can be
/// mistaken for the memory family (which lives under the load/store opcodes).
/// The tail-agnostic policy writes inactive lanes but never *turns them off*
/// execution-wise, and an op with `vl = 0` turns off nothing -- both are
/// handled by the caller's `vl` and the popcount itself. A `mew`-set word
/// cannot be a compute op this predicate misjudges: the count only ever
/// reports lanes, never widths.
///
/// Excludes the ops whose `vm = 0` form reads `v0` as a *data* operand rather
/// than a lane gate (see [`is_v0_operand_compute`]): every one of their `vl`
/// lanes executes, so they turn nothing off.
pub fn is_masked_compute_vec(insn: u32) -> bool {
    insn & 0x7f == 0x57
        && (insn >> 12) & 0x7 != 0x7
        && (insn >> 25) & 1 == 0
        && !is_v0_operand_compute(insn)
        && !crate::ime::is_mmacc(insn)
}

/// Where the tracer emits the BBT `MASK` record for an instruction, if at all.
///
/// The tracer's single decision about the `MASK` protocol: it registers its
/// callbacks from this *and* flags the same slots in each block's dictionary
/// entry (`bbt::BBT_DESC_MASK_SLOT`), from which the consumer pairs records.
/// The consumer never evaluates this itself, so the two cannot disagree on
/// which instructions carry a record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskSite {
    /// No `v0` lane gate: unmasked, a whole-register or mask load/store, a
    /// carry/merge op, or not a vector op at all.
    None,
    /// A masked vector memory op in a run with `mem_capture` on: its address
    /// capture callback already reads `v0` and emits the record after the
    /// op's `MEM` group.
    MemCapture,
    /// Any other masked op -- a compute op, or a masked memory op with
    /// `mem_capture` off -- gets a callback of its own that reads `v0`.
    Own,
}

/// [`MaskSite`] for the instruction word `insn`, given the run's `mem_capture`.
///
/// Never panics on an arbitrary word (the tracer evaluates every instruction it
/// translates, data included): a load/store word with the reserved `mew` bit set is
/// refused here rather than handed to [`VecMemOp::decode`], which asserts on it.
pub fn mask_site(insn: u32, mem_capture: bool) -> MaskSite {
    let opcode = insn & 0x7f;
    if opcode == 0b000_0111 || opcode == 0b010_0111 {
        if (insn >> 28) & 1 == 1 && !crate::ime::is_tile_mem(insn) {
            return MaskSite::None;
        }
        return match VecMemOp::decode(insn) {
            Some(op) if op.masked && op.mode != VecMemMode::Mask => {
                if mem_capture {
                    MaskSite::MemCapture
                } else {
                    MaskSite::Own
                }
            }
            _ => MaskSite::None,
        };
    }
    if is_masked_compute_vec(insn) {
        MaskSite::Own
    } else {
        MaskSite::None
    }
}

/// Whether an `OP-V` word is one of the ops whose `vm = 0` encoding makes `v0`
/// a carry/borrow or select *input* instead of a mask: `vadc`, `vmadc`, `vsbc`,
/// `vmsbc`, `vmerge` and `vfmerge` (RVV 1.0 sections 11.4, 11.15 and 13.15).
/// All `vl` body lanes of these execute whatever `v0` holds, so counting the
/// clear bits of `v0` as lanes turned off would invent inactive elements.
///
/// Matched by `funct6` *and* operand category, because the same `funct6`
/// values mean unrelated, genuinely maskable ops under `OPMVV`/`OPMVX`/`OPFVV`
/// (`vcpop.m`, `vzext.vf2`, `vfsqrt.v`, ...): the carry/merge group lives
/// under the integer categories `OPIVV`/`OPIVX`/`OPIVI`, plus `vfmerge.vfm`
/// at `funct6 = 010111` under `OPFVF`.
pub fn is_v0_operand_compute(insn: u32) -> bool {
    if insn & 0x7f != 0x57 {
        return false;
    }
    let funct3 = (insn >> 12) & 0x7;
    let funct6 = insn >> 26;
    let opi = matches!(funct3, 0b000 | 0b011 | 0b100); // OPIVV, OPIVI, OPIVX
    (opi && matches!(funct6, 0b010000..=0b010011 | 0b010111))
        || (funct3 == 0b101 && funct6 == 0b010111) // OPFVF: vfmerge.vfm
}

impl VecMemOp {
    /// Decode a 32-bit instruction word, or `None` if it is not a vector
    /// load/store.
    pub fn decode(insn: u32) -> Option<Self> {
        let is_store = match insn & 0x7f {
            0b000_0111 => false,
            0b010_0111 => true,
            _ => return None,
        };

        let width = (insn >> 12) & 0x7;
        let width_bits: u16 = match width {
            0b000 => 8,
            0b101 => 16,
            0b110 => 32,
            0b111 => 64,
            // 010/011/100 are the scalar flw/fld/flq family; 001 is reserved.
            _ => return None,
        };

        if crate::ime::is_tile_mem(insn) {
            let rs2 = ((insn >> 20) & 0x1f) as u8;
            return Some(Self {
                is_store,
                mode: VecMemMode::Tile {
                    transposing: (insn >> 26) & 1 == 1,
                },
                rs1: ((insn >> 15) & 0x1f) as u8,
                rs2,
                vs2: rs2,
                nf: 1,
                lambda_imm: (insn >> 29) as u8,
                width_bits,
                masked: (insn >> 25) & 1 == 0,
            });
        }

        let mew = (insn >> 28) & 1;
        assert!(
            mew == 0,
            "instruction {insn:#010x} sets the reserved `mew` bit (128-bit vector \
             elements). Its element width is not what this decoder reports, so its \
             memory footprint would be wrong."
        );

        let nf = ((insn >> 29) & 0x7) as u8 + 1;
        let vm = (insn >> 25) & 1;
        let mop = (insn >> 26) & 0x3;
        let field20 = ((insn >> 20) & 0x1f) as u8;
        let rs1 = ((insn >> 15) & 0x1f) as u8;

        let mode = match mop {
            // Unit-stride: the 24:20 field is `lumop`/`sumop`, selecting the
            // plain, whole-register, mask and fault-only-first variants.
            0b00 => match field20 {
                0b00000 => VecMemMode::UnitStride,
                0b01000 => VecMemMode::WholeRegister,
                0b01011 => VecMemMode::Mask,
                0b10000 if !is_store => VecMemMode::FaultOnlyFirst,
                _ => return None,
            },
            0b10 => VecMemMode::Strided,
            // 01 unordered, 11 ordered: same addressing, and ordering does not
            // change which lines are touched.
            _ => VecMemMode::Indexed,
        };

        Some(Self {
            is_store,
            mode,
            rs1,
            rs2: field20,
            vs2: field20,
            nf,
            lambda_imm: 0,
            width_bits,
            masked: vm == 0 && mode != VecMemMode::WholeRegister,
        })
    }

    /// Whether `vl` bounds the elements this op accesses. Everything except the
    /// whole-register forms, which move `nf * VLEN/8` bytes regardless.
    pub const fn uses_vl(&self) -> bool {
        !matches!(self.mode, VecMemMode::WholeRegister)
    }

    /// Whether this execution accesses no element at all: `vl = 0`, or masked
    /// with every one of the first `vl` bits of `v0` clear.
    ///
    /// Both happen in compiled code -- loop tails, and guarded loads in
    /// if-converted loops -- and in both the address registers are free to hold
    /// anything, since nothing dereferences them. `mask` is `v0`'s bytes; it is
    /// only consulted for a masked op, so an unmasked one can pass `&[]`.
    pub fn accesses_nothing(&self, vl: u64, mask: &[u8]) -> bool {
        self.uses_vl() && (vl == 0 || (self.masked && !any_active(mask, vl)))
    }

    /// Whether this op writes the `vl` CSR, i.e. is a fault-only-first load.
    ///
    /// The `vl*ff` family is the only thing besides a `vsetvl*` that changes
    /// `vl`: a fault on any element after the first trims `vl` to that element's
    /// index (V spec 8.2 "Vector Unit-Stride Fault-Only-First Loads"; QEMU's
    /// `vext_ldff` does exactly `env->vl = i`). So both sides of the trace have
    /// to treat one of these as a `vl` producer -- the tracer emits a `VL`
    /// record for it, the consumer consumes one at it -- and they agree by both
    /// asking this.
    ///
    /// True for the segment forms (`vlseg<nf>e<eew>ff.v`) too: they share the
    /// `lumop` that selects fault-only-first, and they trim `vl` the same way.
    pub const fn writes_vl(&self) -> bool {
        matches!(self.mode, VecMemMode::FaultOnlyFirst)
    }

    /// Which capture this op needs at runtime, i.e. the group its callback
    /// emits.
    pub fn group_kind(&self) -> crate::bbt::MemGroupKind {
        use crate::bbt::MemGroupKind;
        match self.mode {
            VecMemMode::Strided => MemGroupKind::BaseStride,
            VecMemMode::Indexed | VecMemMode::Tile { .. } => MemGroupKind::Lines,
            _ => MemGroupKind::Base,
        }
    }

    /// Bytes transferred per element step: `nf` fields of the *data* element
    /// width. `sew_bits` is only consulted for indexed ops, whose `width` field
    /// describes their indices instead.
    pub fn segment_bytes(&self, sew_bits: u16) -> u64 {
        let data_bits = match self.mode {
            VecMemMode::Indexed | VecMemMode::Tile { .. } => sew_bits,
            _ => self.width_bits,
        };
        u64::from(self.nf) * u64::from(data_bits) / 8
    }

    /// The `(address, length)` byte runs this execution touched, for every mode
    /// whose footprint is derivable offline.
    ///
    /// Returns `None` for [`VecMemMode::Indexed`] and [`VecMemMode::Tile`],
    /// whose footprint is carried explicitly as a line set instead — there is no analytic form, which is
    /// the whole reason that group kind exists.
    ///
    /// `vl` is the architectural vector length in force, `sew_bits` the `SEW`,
    /// `vlenb` the `VLEN` in bytes. For [`VecMemMode::FaultOnlyFirst`] the `vl`
    /// to pass is the *trimmed* one the instruction left behind, not the one
    /// requested: the elements at and past the fault are never accessed, so
    /// they are not part of the footprint. The tracer captures that value (see
    /// [`VecMemOp::writes_vl`]) and the consumer applies it to the ff itself.
    ///
    /// A *partially* masked op is expanded as if unmasked: an over-approximation
    /// (lines between active elements), never a missed line, and it keeps the
    /// trace free of `v0`. An op that accessed nothing at all is the one masked
    /// case that is exact: the tracer sends an empty group for it (see
    /// [`VecMemOp::accesses_nothing`]) and the consumer passes `vl = 0` here.
    pub fn segments(
        &self,
        base: u64,
        stride: i64,
        vl: u64,
        sew_bits: u16,
        vlenb: u64,
    ) -> Option<Segments> {
        let seg = self.segment_bytes(sew_bits);
        let (count, step, len) = match self.mode {
            VecMemMode::UnitStride | VecMemMode::FaultOnlyFirst => (1, 0, vl * seg),
            VecMemMode::WholeRegister => (1, 0, u64::from(self.nf) * vlenb),
            VecMemMode::Mask => (1, 0, vl.div_ceil(8)),
            VecMemMode::Strided => (vl, stride, seg),
            VecMemMode::Indexed | VecMemMode::Tile { .. } => return None,
        };
        Some(Segments {
            base,
            step,
            len,
            count,
            next: 0,
        })
    }
}

/// The shape of a [`Segments`] run list, without iterating it.
///
/// Exists so a consumer can pass a strided footprint on *as* a stride —
/// `vl` runs described by four numbers — instead of unrolling it into `vl`
/// separate ranges. A cache model that takes a strided access directly is then
/// called once per instruction rather than once per element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentShape {
    /// One contiguous run.
    Contiguous { addr: u64, len: u64 },
    /// `count` runs of `len` bytes, `stride` apart.
    Strided {
        base: u64,
        stride: i64,
        count: u64,
        len: u64,
    },
}

/// The byte runs of one vector memory execution, as produced by
/// [`VecMemOp::segments`]. An iterator rather than a `Vec` because a strided op
/// at a large `vl` has one run per element and none of them need to be stored.
#[derive(Debug, Clone, Copy)]
pub struct Segments {
    base: u64,
    step: i64,
    len: u64,
    count: u64,
    next: u64,
}

impl Segments {
    /// Describe the run list without walking it.
    ///
    /// A single run reports as [`SegmentShape::Contiguous`] whatever its step,
    /// because a stride is meaningless with nothing to stride between — and a
    /// consumer that special-cases the contiguous form should see it here
    /// rather than have to check `count == 1` itself.
    pub fn shape(&self) -> SegmentShape {
        if self.count == 1 {
            SegmentShape::Contiguous {
                addr: self.base,
                len: self.len,
            }
        } else {
            SegmentShape::Strided {
                base: self.base,
                stride: self.step,
                count: self.count,
                len: self.len,
            }
        }
    }
}

impl Iterator for Segments {
    /// `(address, length in bytes)`.
    type Item = (u64, u64);

    fn next(&mut self) -> Option<Self::Item> {
        if self.next >= self.count {
            return None;
        }
        let addr = self
            .base
            .wrapping_add((self.next as i64).wrapping_mul(self.step) as u64);
        self.next += 1;
        Some((addr, self.len))
    }
}

/// Expand an indexed (gather/scatter) execution into the **sorted, deduplicated**
/// set of cache lines it touched, written into `out` (cleared first).
///
/// This is the one expansion that has to happen inside the tracer, because its
/// input — the index vector's bytes — exists only while the guest is running.
///
/// * `index_bytes` is the raw little-endian content of `v[vs2]` and, when the
///   index EMUL spans a register group, the registers following it.
/// * `index_bits` is the *index* element width (the instruction's `width`
///   field), which need not equal `SEW`.
/// * `segment_bytes` is what one element step moves — `nf * SEW/8`, from
///   [`VecMemOp::segment_bytes`].
///
/// Indices are unsigned and added to the base modulo the address width, per V
/// spec 7.6.
///
/// `mask` is `v0`'s bytes for a masked (`vm = 0`) op, `None` for an unmasked
/// one. Masked-off elements are skipped: they are never accessed, and their
/// index lanes routinely hold stale data -- often FP bit patterns -- so
/// `base + index` for them is not an address at all, let alone one that fits
/// the trace encoding.
///
/// Returns `false` if `index_bytes` is too short for `vl` elements, which means
/// the register read came up short and the line set would be silently partial.
pub fn indexed_lines(
    base: u64,
    index_bytes: &[u8],
    index_bits: u16,
    segment_bytes: u64,
    vl: u64,
    mask: Option<&[u8]>,
    out: &mut Vec<u64>,
) -> bool {
    out.clear();
    let stride = usize::from(index_bits) / 8;
    let needed = (vl as usize).saturating_mul(stride);
    if index_bytes.len() < needed {
        return false;
    }
    for i in 0..vl as usize {
        if mask.is_some_and(|m| !lane_active(m, i as u64)) {
            continue;
        }
        let mut idx = [0u8; 8];
        idx[..stride].copy_from_slice(&index_bytes[i * stride..(i + 1) * stride]);
        let addr = base.wrapping_add(u64::from_le_bytes(idx));
        out.extend(lines_of(addr, segment_bytes));
    }
    out.sort_unstable();
    out.dedup();
    true
}

/// Whether element `i` is active under mask register bytes `mask` (bit `i` of
/// `v0`). A lane past the bytes given reads as inactive.
#[inline(always)]
pub fn lane_active(mask: &[u8], i: u64) -> bool {
    mask.get((i / 8) as usize)
        .is_some_and(|b| b >> (i % 8) & 1 != 0)
}

/// Whether any of the first `vl` elements is active under `mask`.
pub fn any_active(mask: &[u8], vl: u64) -> bool {
    let full = ((vl / 8) as usize).min(mask.len());
    if mask[..full].iter().any(|&b| b != 0) {
        return true;
    }
    let rem = vl % 8;
    rem != 0 && mask.get(full).is_some_and(|&b| b & ((1u8 << rem) - 1) != 0)
}

/// Number of active lanes among the first `vl` mask bits (bit `i` of `v0`,
/// LSB-first within each byte -- the architectural element order). Bits past
/// `vl` -- the tail lanes a `ta`/`tu` policy leaves whatever it leaves -- are
/// not counted. A bit past the bytes given reads inactive, which is
/// [`lane_active`]'s degenerate reading.
pub fn active_count(mask: &[u8], vl: u64) -> u64 {
    let full = ((vl / 8) as usize).min(mask.len());
    let mut n = mask[..full]
        .iter()
        .map(|&b| b.count_ones() as u64)
        .sum::<u64>();
    let rem = vl % 8;
    if rem != 0 {
        n += mask
            .get(full)
            .map_or(0, |&b| (b & ((1u8 << rem) - 1)).count_ones() as u64);
    }
    n
}

/// Lanes `v0.t` turns *off* among the first `vl` of a masked op -- the
/// quantity that does not execute. Callers pass this only for a masked
/// (`vm = 0`) op; an unmasked op has no `v0` gate and turns off nothing, and
/// `vl = 0` turns off nothing (there is no lane to turn off).
pub fn inactive_lanes(mask: &[u8], vl: u64) -> u64 {
    vl - active_count(mask, vl)
}

/// The cache lines a `(address, length)` run covers.
pub fn lines_of(addr: u64, len: u64) -> impl Iterator<Item = u64> {
    let first = line_of(addr);
    let n = if len == 0 {
        0
    } else {
        (line_of(addr + len - 1) - first) / CACHE_LINE_BYTES + 1
    };
    (0..n).map(move |i| first + i * CACHE_LINE_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bbt::MemGroupKind;

    /// Assemble a vector load/store word from its fields, so the tests below
    /// state the encoding they mean rather than a hex literal nobody can check.
    fn enc(opcode: u32, nf: u32, mop: u32, field20: u32, rs1: u32, width: u32) -> u32 {
        (nf << 29) | (mop << 26) | (field20 << 20) | (rs1 << 15) | (width << 12) | opcode
    }
    const LOAD_FP: u32 = 0b000_0111;
    const STORE_FP: u32 = 0b010_0111;

    #[test]
    fn masked_compute_ops_are_recognised_by_the_weak_predicate() {
        // vadd.vv vm=0: funct6=0, vs2=1, vs1=2, vd=3, vm=0, funct3=0 (OPIVV), op=0x57.
        let vadd_masked: u32 = (1 << 20) | (2 << 15) | (3 << 7) | 0x57;
        assert!(is_masked_compute_vec(vadd_masked));
        // Same op unmasked (bit 25 set): never gated by v0.
        assert!(!is_masked_compute_vec(vadd_masked | (1 << 25)));
        // A vsetvli is OP-V with funct3 = 7 and must not match even though
        // several of its immediate bits sit under the vm position.
        let vsetvli = (0b011 << 3 << 20) | (5 << 15) | (0b111 << 12) | (6 << 7) | 0x57;
        assert!(!is_masked_compute_vec(vsetvli));
        // A masked unit-stride *load* is not a compute op: the memory path
        // emits from its own capture callback, and double-counting there would
        // shift every later record.
        // `vle64.v v0.t`: LOAD-FP opcode, width 0b111 (e64), vm = 0.
        let vle_masked = (5 << 15) | (0b111 << 12) | LOAD_FP;
        assert!(VecMemOp::decode(vle_masked).is_some_and(|op| op.masked));
        assert!(!is_masked_compute_vec(vle_masked));
        // Neither does any non-OP-V word, nor a masked scalar add (`addi`).
        assert!(!is_masked_compute_vec(0x0000_0013));
    }

    /// The record site moves with `mem_capture` for a masked memory op and
    /// for nothing else, and the gated set never depends on it.
    #[test]
    fn mask_site_covers_every_masked_op_in_both_capture_modes() {
        let vle_masked = (5 << 15) | (0b111 << 12) | LOAD_FP; // vle64.v v0.t
        let vse_masked = (5 << 15) | (0b111 << 12) | STORE_FP; // vse64.v v0.t
        let vlse_masked = (0b10 << 26) | (6 << 20) | (5 << 15) | (0b111 << 12) | LOAD_FP;
        let vluxei_masked = (0b01 << 26) | (8 << 20) | (5 << 15) | (0b111 << 12) | LOAD_FP;
        let vadd_masked: u32 = (1 << 20) | (2 << 15) | (3 << 7) | 0x57;
        for w in [vle_masked, vse_masked, vlse_masked, vluxei_masked] {
            assert_eq!(mask_site(w, true), MaskSite::MemCapture, "{w:#010x}");
            assert_eq!(mask_site(w, false), MaskSite::Own, "{w:#010x}");
            assert_eq!(
                mask_site(w | (1 << 25), false),
                MaskSite::None,
                "{w:#010x} unmasked"
            );
        }
        assert_eq!(mask_site(vadd_masked, true), MaskSite::Own);
        assert_eq!(mask_site(vadd_masked, false), MaskSite::Own);
        // vlm.v with the vm position clear, vl1r.v likewise, a vsetvli, a
        // vmerge, and a scalar fld: no record either way.
        let vlm = (0b01011 << 20) | (5 << 15) | LOAD_FP;
        let vl1r = (0b01000 << 20) | (5 << 15) | LOAD_FP;
        let vsetvli = (5 << 15) | (0b111 << 12) | (6 << 7) | 0x57;
        let vmerge = (0b010111 << 26) | (1 << 20) | (2 << 15) | (3 << 7) | 0x57;
        let fld = (5 << 15) | (0b011 << 12) | LOAD_FP;
        for w in [vlm, vl1r, vsetvli, vmerge, fld] {
            assert_eq!(mask_site(w, true), MaskSite::None, "{w:#010x}");
            assert_eq!(mask_site(w, false), MaskSite::None, "{w:#010x}");
        }
        // A matrix tile load (`mew` with width 7) is masked like any other; a
        // `mew` word that is still reserved is refused, not a panic.
        assert_eq!(
            mask_site(vle_masked | (1 << 28), true),
            MaskSite::MemCapture
        );
        let reserved = (1 << 28) | (5 << 15) | (0b110 << 12) | LOAD_FP;
        assert_eq!(mask_site(reserved, true), MaskSite::None);
        // The scaled multiply-accumulates (`vm = 0`) read `v0` as data.
        assert_eq!(mask_site(0x5420_9457, true), MaskSite::None);
    }

    /// `vm = 0` on a carry/merge op reads `v0` as data: every lane runs. The
    /// same `funct6` under a non-integer category is an unrelated op that
    /// really is masked, and must stay counted.
    #[test]
    fn carry_and_merge_ops_are_not_masked() {
        // vd=3, vs1=2, vs2=1, vm=0.
        let op_v = |funct6: u32, funct3: u32| {
            (funct6 << 26) | (1 << 20) | (2 << 15) | (funct3 << 12) | (3 << 7) | 0x57
        };
        let (opivv, opfvv, opmvv, opivi, opivx, opfvf, opmvx) = (0, 1, 2, 3, 4, 5, 6);
        for (name, word) in [
            ("vadc.vvm", op_v(0b010000, opivv)),
            ("vadc.vxm", op_v(0b010000, opivx)),
            ("vadc.vim", op_v(0b010000, opivi)),
            ("vmadc.vvm", op_v(0b010001, opivv)),
            ("vsbc.vvm", op_v(0b010010, opivv)),
            ("vmsbc.vxm", op_v(0b010011, opivx)),
            ("vmerge.vvm", op_v(0b010111, opivv)),
            ("vmerge.vxm", op_v(0b010111, opivx)),
            ("vmerge.vim", op_v(0b010111, opivi)),
            ("vfmerge.vfm", op_v(0b010111, opfvf)),
        ] {
            assert!(is_v0_operand_compute(word), "{name}");
            assert!(
                !is_masked_compute_vec(word),
                "{name}: v0 is an operand, not a mask"
            );
        }
        for (name, word) in [
            ("vcpop.m v0.t", op_v(0b010000, opmvv)),
            ("vmv.s.x-shaped OPMVX", op_v(0b010000, opmvx)),
            ("vzext.vf2 v0.t", op_v(0b010010, opmvv)),
            ("vfcvt v0.t (VFUNARY0)", op_v(0b010010, opfvv)),
            ("vfsqrt.v v0.t (VFUNARY1)", op_v(0b010011, opfvv)),
            ("vadd.vv v0.t", op_v(0b000000, opivv)),
            ("vredsum.vs v0.t", op_v(0b000000, opmvv)),
        ] {
            assert!(!is_v0_operand_compute(word), "{name}");
            assert!(is_masked_compute_vec(word), "{name}: a real v0.t mask");
        }
    }

    #[test]
    fn active_count_pops_only_the_lane_bits() {
        // 0b1011: lanes 0, 1 and 3 active. 3 execute, 1 is turned off.
        let m = [0b1011];
        assert_eq!(active_count(&m, 4), 3);
        assert_eq!(inactive_lanes(&m, 4), 1);
        // Bits past vl are tail lanes and are not counted either way.
        assert_eq!(active_count(&m, 2), 2);
        assert_eq!(inactive_lanes(&m, 2), 0);
        assert_eq!(active_count(&m, 0), 0);
        assert_eq!(inactive_lanes(&m, 0), 0);
        // Multi-byte, with the partial last byte masked off.
        let m = [0xFF, 0b0011];
        assert_eq!(active_count(&m, 10), 10);
        assert_eq!(active_count(&m, 12), 10);
        assert_eq!(inactive_lanes(&m, 12), 2);
        // A lane past the bytes reads inactive: a v0 shorter than ceil(vl/8)
        // is a producer bug, and degrades to "nothing executed" rather than
        // silently claiming lanes ran.
        assert_eq!(active_count(&[], 8), 0);
        assert_eq!(inactive_lanes(&[], 8), 8);
    }

    #[test]
    fn vsetvl_immediate_forms_carry_their_sew() {
        // vtype immediate with vsew = 3, i.e. `vsetvli rd, rs1, e64, ...` --
        // the configuration `vindexed_eew_mismatch.S` runs its loop under.
        let vsetvli = (0b011 << 3 << 20) | (5 << 15) | (0b111 << 12) | (6 << 7) | 0x57;
        assert_eq!(vsetvl_static_sew_bits(vsetvli), Some(64));
        // vsetivli sets bits 31:30, and its vtype is one bit narrower.
        let vsetivli = (0b11 << 30) | (0b010 << 3 << 20) | (4 << 15) | (0b111 << 12) | 0x57;
        assert_eq!(vsetvl_static_sew_bits(vsetivli), Some(32));
        // vsetvl takes its vtype from a register, so nothing is knowable here.
        let vsetvl = (0b1000000 << 25) | (0b111 << 12) | 0x57;
        assert_eq!(vsetvl_static_sew_bits(vsetvl), None);
        // Not a vsetvl* at all.
        assert_eq!(vsetvl_static_sew_bits(0x0000_0013), None);
    }

    #[test]
    fn scalar_fp_loads_are_not_vector_ops() {
        // flw/fld/flq share the major opcode and must not be picked up.
        for width in [0b010, 0b011, 0b100] {
            assert_eq!(VecMemOp::decode(enc(LOAD_FP, 0, 0, 0, 5, width)), None);
        }
        // Not a load/store opcode at all.
        assert_eq!(VecMemOp::decode(0x0000_0013), None); // addi
    }

    #[test]
    fn unit_stride_forms_decode_by_lumop() {
        let of = |field20, width| VecMemOp::decode(enc(LOAD_FP, 0, 0b00, field20, 5, width));
        assert_eq!(of(0b00000, 0b111).unwrap().mode, VecMemMode::UnitStride);
        assert_eq!(of(0b01000, 0b000).unwrap().mode, VecMemMode::WholeRegister);
        assert_eq!(of(0b01011, 0b000).unwrap().mode, VecMemMode::Mask);
        assert_eq!(of(0b10000, 0b110).unwrap().mode, VecMemMode::FaultOnlyFirst);
        // A store has no fault-only-first form.
        assert_eq!(
            VecMemOp::decode(enc(STORE_FP, 0, 0b00, 0b10000, 5, 0b110)),
            None
        );
    }

    /// `writes_vl` is what both sides of the trace ask to decide whether a
    /// `VL` record belongs to this instruction, so it must be true for exactly
    /// the fault-only-first forms -- plain and segment -- and nothing else.
    #[test]
    fn only_fault_only_first_writes_vl() {
        // Every EEW of the plain form, and every NFIELDS of the segment form.
        for width in [0b000, 0b101, 0b110, 0b111] {
            for nf in 0..8 {
                let op = VecMemOp::decode(enc(LOAD_FP, nf, 0b00, 0b10000, 5, width)).unwrap();
                assert_eq!(op.mode, VecMemMode::FaultOnlyFirst);
                assert!(
                    op.writes_vl(),
                    "vlseg{}e{}ff must write vl",
                    nf + 1,
                    op.width_bits
                );
            }
        }
        // Nothing else in the family does. `field20` is the stride/index
        // register for the non-unit-stride modes, so 0b10000 is a legal value
        // there and must not be mistaken for `lumop = fault-only-first`.
        let others = [
            enc(LOAD_FP, 0, 0b00, 0b00000, 5, 0b111),  // vle64.v
            enc(LOAD_FP, 0, 0b00, 0b01000, 5, 0b000),  // vl1r.v
            enc(LOAD_FP, 0, 0b00, 0b01011, 5, 0b000),  // vlm.v
            enc(STORE_FP, 0, 0b00, 0b00000, 5, 0b111), // vse64.v
            enc(LOAD_FP, 0, 0b10, 0b10000, 5, 0b111),  // vlse64.v v?, (x5), x16
            enc(LOAD_FP, 0, 0b01, 0b10000, 5, 0b111),  // vluxei64.v v?, (x5), v16
            enc(LOAD_FP, 0, 0b11, 0b10000, 5, 0b111),  // vloxei64.v v?, (x5), v16
            enc(STORE_FP, 0, 0b10, 0b10000, 5, 0b111), // vsse64.v v?, (x5), x16
        ];
        for insn in others {
            let op = VecMemOp::decode(insn).unwrap();
            assert!(
                !op.writes_vl(),
                "{insn:#010x} ({:?}) must not write vl",
                op.mode
            );
        }
    }

    #[test]
    fn width_field_is_the_element_width() {
        for (width, bits) in [(0b000, 8), (0b101, 16), (0b110, 32), (0b111, 64)] {
            let op = VecMemOp::decode(enc(LOAD_FP, 0, 0b00, 0, 5, width)).unwrap();
            assert_eq!(op.width_bits, bits);
        }
    }

    #[test]
    fn nf_is_the_encoded_field_plus_one() {
        // vlseg8e8.v: nf field 7 means eight fields.
        let op = VecMemOp::decode(enc(LOAD_FP, 7, 0b00, 0, 5, 0b000)).unwrap();
        assert_eq!(op.nf, 8);
        // A non-segment op transfers one field per element step.
        let op = VecMemOp::decode(enc(LOAD_FP, 0, 0b00, 0, 5, 0b000)).unwrap();
        assert_eq!(op.nf, 1);
    }

    #[test]
    fn addressing_mode_picks_the_capture() {
        let unit = VecMemOp::decode(enc(LOAD_FP, 0, 0b00, 0, 5, 0b111)).unwrap();
        let strided = VecMemOp::decode(enc(LOAD_FP, 0, 0b10, 9, 5, 0b111)).unwrap();
        let unordered = VecMemOp::decode(enc(LOAD_FP, 0, 0b01, 8, 5, 0b110)).unwrap();
        let ordered = VecMemOp::decode(enc(STORE_FP, 0, 0b11, 8, 5, 0b110)).unwrap();

        assert_eq!(unit.group_kind(), MemGroupKind::Base);
        assert_eq!(strided.group_kind(), MemGroupKind::BaseStride);
        assert_eq!(strided.rs2, 9);
        // Both index orderings touch the same lines, so both capture a line set.
        assert_eq!(unordered.mode, VecMemMode::Indexed);
        assert_eq!(ordered.mode, VecMemMode::Indexed);
        assert_eq!(unordered.group_kind(), MemGroupKind::Lines);
        assert_eq!(unordered.vs2, 8);
        assert!(ordered.is_store);
    }

    #[test]
    fn indexed_data_width_is_sew_not_the_width_field() {
        // vluxseg2ei16.v at SEW=64: indices are 16-bit, data elements 64-bit, so
        // each element step moves nf * 8 = 16 bytes. This is exactly the case
        // `vindexed_eew_mismatch.S` covers.
        let op = VecMemOp::decode(enc(LOAD_FP, 1, 0b01, 8, 5, 0b101)).unwrap();
        assert_eq!(op.width_bits, 16);
        assert_eq!(op.segment_bytes(64), 16);
        // A non-indexed op's data width *is* its width field, whatever SEW says.
        let unit = VecMemOp::decode(enc(LOAD_FP, 1, 0b00, 0, 5, 0b101)).unwrap();
        assert_eq!(unit.segment_bytes(64), 4);
    }

    #[test]
    fn unit_stride_footprint_is_one_contiguous_run() {
        // vlseg2e64.v at vl=64: 2 * 8 * 64 = 1024 contiguous bytes.
        let op = VecMemOp::decode(enc(LOAD_FP, 1, 0b00, 0, 5, 0b111)).unwrap();
        let segs: Vec<_> = op.segments(0x1000, 0, 64, 64, 16).unwrap().collect();
        assert_eq!(segs, vec![(0x1000, 1024)]);
    }

    #[test]
    fn strided_footprint_is_one_run_per_element_and_strides_backwards() {
        // vlsseg2e64.v, vl=3, stride 64: three 16-byte runs, 64 bytes apart.
        let op = VecMemOp::decode(enc(LOAD_FP, 1, 0b10, 9, 5, 0b111)).unwrap();
        let segs: Vec<_> = op.segments(0x1000, 64, 3, 64, 16).unwrap().collect();
        assert_eq!(segs, vec![(0x1000, 16), (0x1040, 16), (0x1080, 16)]);

        // A negative stride is a legal, and used, way to walk an array backwards.
        let segs: Vec<_> = op.segments(0x1000, -64, 3, 64, 16).unwrap().collect();
        assert_eq!(segs, vec![(0x1000, 16), (0x0fc0, 16), (0x0f80, 16)]);
    }

    #[test]
    fn whole_register_and_mask_footprints_ignore_vl() {
        // vl4r.v moves 4 * VLENB bytes whatever vl and vtype say.
        let whole = VecMemOp::decode(enc(LOAD_FP, 3, 0b00, 0b01000, 5, 0b000)).unwrap();
        let segs: Vec<_> = whole.segments(0x2000, 0, 1, 8, 16).unwrap().collect();
        assert_eq!(segs, vec![(0x2000, 64)]);

        // vlm.v moves ceil(vl/8) bytes -- one bit per element, rounded up.
        let mask = VecMemOp::decode(enc(LOAD_FP, 0, 0b00, 0b01011, 5, 0b000)).unwrap();
        let segs: Vec<_> = mask.segments(0x2000, 0, 17, 32, 16).unwrap().collect();
        assert_eq!(segs, vec![(0x2000, 3)]);
    }

    #[test]
    fn indexed_has_no_derivable_footprint() {
        let op = VecMemOp::decode(enc(LOAD_FP, 0, 0b01, 8, 5, 0b110)).unwrap();
        assert!(op.segments(0x1000, 0, 64, 64, 16).is_none());
    }

    #[test]
    fn indexed_expansion_dedups_by_line() {
        // Four 32-bit indices into the same 64-byte line, 8-byte elements: one
        // line, reported once, however many elements land in it.
        let indices: Vec<u8> = [0u32, 8, 16, 24]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        let mut out = Vec::new();
        assert!(indexed_lines(0x1000, &indices, 32, 8, 4, None, &mut out));
        assert_eq!(out, vec![0x1000]);

        // Spread across three lines, out of order, one of them revisited.
        let indices: Vec<u8> = [128u32, 0, 64, 8]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        assert!(indexed_lines(0x1000, &indices, 32, 8, 4, None, &mut out));
        assert_eq!(out, vec![0x1000, 0x1040, 0x1080]);
    }

    #[test]
    fn indexed_expansion_covers_a_segment_that_straddles_a_line() {
        // vluxseg2ei16.v at SEW=64: each index reaches nf * 8 = 16 bytes, and an
        // index landing 56 bytes into a line spills into the next one.
        let indices: Vec<u8> = [56u16].iter().flat_map(|i| i.to_le_bytes()).collect();
        let mut out = Vec::new();
        assert!(indexed_lines(0x1000, &indices, 16, 16, 1, None, &mut out));
        assert_eq!(out, vec![0x1000, 0x1040]);
    }

    #[test]
    fn indexed_expansion_reads_indices_at_their_own_width() {
        // The same bytes read as e16 and as e32 are different index vectors; the
        // width field, not SEW, decides. All-zero indices are what
        // `vindexed_eew_mismatch.S` uses precisely because they survive being
        // reinterpreted at any width.
        let bytes = [0x40u8, 0x00, 0x80, 0x00];
        let mut out = Vec::new();
        // As e16: two indices, 0x0040 and 0x0080.
        assert!(indexed_lines(0x1000, &bytes, 16, 8, 2, None, &mut out));
        assert_eq!(out, vec![0x1040, 0x1080]);
        // As e32: one index, 0x0080_0040 -- a different address entirely.
        assert!(indexed_lines(0x1000, &bytes, 32, 8, 1, None, &mut out));
        assert_eq!(out, vec![0x1000 + 0x0080_0040]);
    }

    #[test]
    fn a_short_index_read_is_a_failure_not_a_short_line_set() {
        // Two elements' worth of bytes, four elements asked for: reporting the
        // two lines it could see would silently understate the footprint.
        let mut out = Vec::new();
        assert!(!indexed_lines(0x1000, &[0; 8], 32, 8, 4, None, &mut out));
    }

    #[test]
    fn a_run_covers_every_line_it_straddles() {
        assert_eq!(lines_of(0x1000, 64).collect::<Vec<_>>(), vec![0x1000]);
        // Unaligned by one byte, so the run spills into the next line.
        assert_eq!(
            lines_of(0x1001, 64).collect::<Vec<_>>(),
            vec![0x1000, 0x1040]
        );
        assert_eq!(
            lines_of(0x1000, 129).collect::<Vec<_>>(),
            vec![0x1000, 0x1040, 0x1080]
        );
        // A zero-length run touches nothing -- `vlm.v` at vl=0, say.
        assert_eq!(lines_of(0x1000, 0).count(), 0);
    }

    #[test]
    fn masked_off_index_lanes_are_not_addresses() {
        // Lane 1's index is an FP bit pattern, as cloudsc leaves behind; only
        // lane 0 is active, so it must not reach the line set.
        let mut idx = Vec::new();
        idx.extend_from_slice(&0x40u64.to_le_bytes());
        idx.extend_from_slice(&0x42d6_bcc4_1e90_0000u64.to_le_bytes());
        let mut out = Vec::new();
        assert!(indexed_lines(
            0x1000,
            &idx,
            64,
            8,
            2,
            Some(&[0b01]),
            &mut out
        ));
        assert_eq!(out, vec![0x1040]);
        // Unmasked, both lanes count (the pre-existing behaviour).
        assert!(indexed_lines(0x1000, &idx, 64, 8, 2, None, &mut out));
        assert_eq!(out.len(), 2);
        // Every lane off: nothing.
        assert!(indexed_lines(0x1000, &idx, 64, 8, 2, Some(&[0]), &mut out));
        assert!(out.is_empty());
    }

    #[test]
    fn any_active_honours_vl() {
        assert!(!any_active(&[], 0));
        assert!(!any_active(&[0b1000_0000], 7));
        assert!(any_active(&[0b1000_0000], 8));
        assert!(any_active(&[0, 0b1], 9));
        assert!(!any_active(&[0, 0b10], 9));
        assert!(!any_active(&[0xff], 0));
    }

    #[test]
    fn accesses_nothing_covers_vl0_and_all_masked() {
        // vle64.v v4, (t5)           unmasked
        let um = VecMemOp::decode(enc(0b000_0111, 0, 0, 0, 30, 0b111) | 1 << 25).unwrap();
        // vle64.v v4, (t5), v0.t     masked
        let m = VecMemOp::decode(enc(0b000_0111, 0, 0, 0, 30, 0b111)).unwrap();
        assert!(!um.masked && m.masked);
        assert!(um.accesses_nothing(0, &[]));
        assert!(!um.accesses_nothing(4, &[]));
        assert!(m.accesses_nothing(4, &[0b1111_0000]));
        assert!(!m.accesses_nothing(4, &[0b0000_0100]));
        // vl1r.v ignores vl: never "nothing".
        let wr = VecMemOp::decode(enc(0b000_0111, 0, 0, 0b01000, 30, 0b111) | 1 << 25).unwrap();
        assert!(!wr.masked && !wr.accesses_nothing(0, &[]));
    }
}
