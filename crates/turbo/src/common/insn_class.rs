//! Per-encoding instruction classification and per-execution deltas.
//!
//! [`InsnClass`] is the VL-independent, once-per-PC classification of an
//! instruction encoding; [`InsnDelta`] resolves one against the live
//! `vtype` state to give the counter contribution of a single execution.
//! The free functions here are the `riscv_isa` predicates both are built on.

use super::vector::Lmul;

/// Memory/compute elements touched per unit of VL: `nf` for a segment
/// load/store, `1` for everything else. Mirror of [`InsnClass::elem_mult`] for
/// callers that have an `Instruction` but no cached class.
pub fn elem_mult(ins: &riscv_isa::Instruction) -> u32 {
    segment_nf_eew(ins).map_or(1, |(nf, _eew)| nf)
}

/// The `(NFIELDS, EEW)` of a whole-register load/store, or `None` otherwise.
///
/// Per the vector spec section 7.9, `nf` on these encodes *how many vector
/// registers to transfer* (1, 2, 4 or 8), and they run at an effective vector
/// length `evl = NFIELDS * VLEN / EEW` "regardless of current settings in
/// vtype and vl". The whole-register stores are encoded as EEW=8.
///
/// EEW is only a rearrangement hint here -- every variant moves the same
/// `NFIELDS * VLEN/8` bytes -- but it does set how many *elements* that is.
pub fn whole_reg_nreg_eew(ins: &riscv_isa::Instruction) -> Option<(u32, u32)> {
    use riscv_isa::Instruction as I;
    Some(match ins {
        I::VL1RE8_V { .. } => (1, 8),
        I::VL1RE16_V { .. } => (1, 16),
        I::VL1RE32_V { .. } => (1, 32),
        I::VL1RE64_V { .. } => (1, 64),
        I::VL2RE8_V { .. } => (2, 8),
        I::VL2RE16_V { .. } => (2, 16),
        I::VL2RE32_V { .. } => (2, 32),
        I::VL2RE64_V { .. } => (2, 64),
        I::VL4RE8_V { .. } => (4, 8),
        I::VL4RE16_V { .. } => (4, 16),
        I::VL4RE32_V { .. } => (4, 32),
        I::VL4RE64_V { .. } => (4, 64),
        I::VL8RE8_V { .. } => (8, 8),
        I::VL8RE16_V { .. } => (8, 16),
        I::VL8RE32_V { .. } => (8, 32),
        I::VL8RE64_V { .. } => (8, 64),
        I::VS1R_V { .. } => (1, 8),
        I::VS2R_V { .. } => (2, 8),
        I::VS4R_V { .. } => (4, 8),
        I::VS8R_V { .. } => (8, 8),
        _ => return None,
    })
}

// Elements moved/processed by one execution of `ins` at vector length `vl`.
//
// Four cases, all from the vector spec:
//
// * whole-register load/store: `evl = NFIELDS * VLEN / EEW`, which ignores
//   `vl` entirely (section 7.9);
// * mask load/store: `evl = ceil(vl/8)` with EEW=8 -- they "operate as byte
//   loads and stores" (section 7.4);
// * segment load/store: `vl` counts *segments* of NFIELDS fields each, so
//   `NFIELDS * vl` elements (section 7.8);
// * everything else: `vl`.
//
// `InsnClass` caches the per-instruction parts of this.

/// Whether `ins` is a mask load/store (`vlm.v` / `vsm.v`).
///
/// Section 7.4: these are encoded like `vle8.v`/`vse8.v` but run at
/// `evl = ceil(vl/8)`, moving that many bytes. Counting them at `vl` elements
/// would put the element count 8x above the byte count.
pub fn is_mask_mem(ins: &riscv_isa::Instruction) -> bool {
    use riscv_isa::Instruction as I;
    matches!(ins, I::VLM_V { .. } | I::VSM_V { .. })
}

/// Whether `ins` is an indexed (gather/scatter) vector load or store.
///
/// These are the ops whose numeric suffix is the **index** element width, not
/// the data width: `vluxei32.v` under `SEW=64` reads 32-bit offsets to move
/// 64-bit data. `Instruction::bytes_moved` has no access to `vtype` and so
/// approximates the data width with the index width, which is only correct
/// when the two happen to match (documented on `bytes_moved` itself).
///
/// We *do* have the live SEW here, so `update_stats_cached` computes the byte
/// count directly for these instead of taking that approximation. The segment
/// forms are included: `nf` comes from [`elem_mult`], which is orthogonal to
/// the width confusion.
pub fn is_indexed_mem(ins: &riscv_isa::Instruction) -> bool {
    use riscv_isa::Instruction as I;
    matches!(
        ins,
        I::VLUXEI8_V { .. }
            | I::VLUXEI16_V { .. }
            | I::VLUXEI32_V { .. }
            | I::VLUXEI64_V { .. }
            | I::VLOXEI8_V { .. }
            | I::VLOXEI16_V { .. }
            | I::VLOXEI32_V { .. }
            | I::VLOXEI64_V { .. }
            | I::VSUXEI8_V { .. }
            | I::VSUXEI16_V { .. }
            | I::VSUXEI32_V { .. }
            | I::VSUXEI64_V { .. }
            | I::VSOXEI8_V { .. }
            | I::VSOXEI16_V { .. }
            | I::VSOXEI32_V { .. }
            | I::VSOXEI64_V { .. }
            | I::VLUXSEG_V { .. }
            | I::VLOXSEG_V { .. }
            | I::VSUXSEG_V { .. }
            | I::VSOXSEG_V { .. }
    )
}

/// The `(nf, eew)` of a segment load/store, or `None` for anything else.
///
/// Unlike `vle64.v`/`vle32.v`/... -- which are one enum variant each -- the
/// segment load/stores are nine variants that carry `nf` and `eew` as *fields*,
/// so a single variant spans a whole mnemonic family (`vlseg2e64.v` through
/// `vlseg8e8.v`). The element count needs those fields rather than just the
/// variant: a segment op transfers `nf` fields per element step, so it touches
/// `nf * vl` elements while VL stays `vl` ([`InsnClass::elem_mult`]).
///
/// Resolved once per unique PC in [`InsnClass::from_instruction`], so this match
/// never runs on the per-execution hot path.
pub fn segment_nf_eew(ins: &riscv_isa::Instruction) -> Option<(u32, u32)> {
    use riscv_isa::Instruction as I;
    match ins {
        I::VLSEG_V { nf, eew, .. }
        | I::VLSEGFF_V { nf, eew, .. }
        | I::VSSEG_V { nf, eew, .. }
        | I::VLSSEG_V { nf, eew, .. }
        | I::VSSSEG_V { nf, eew, .. }
        | I::VLUXSEG_V { nf, eew, .. }
        | I::VLOXSEG_V { nf, eew, .. }
        | I::VSUXSEG_V { nf, eew, .. }
        | I::VSOXSEG_V { nf, eew, .. } => Some((*nf, *eew)),
        _ => None,
    }
}

/// Precomputed, VL-independent classification of a single instruction encoding.
///
/// Every field here is a pure function of the instruction bytes (and the
/// run-fixed `SYSTEM_VLEN`), so it can be computed **once per unique PC** and
/// reused for every dynamic execution of that PC. This turns the per-instruction
/// hot path (`RoiInfo::update_stats_cached`) from ~9 enum-dispatch predicate
/// calls plus an atomic VLEN load into plain integer arithmetic on a cached
/// descriptor.
///
/// The classification is derived from the *same* `riscv_isa` predicates that
/// `update_stats` used directly, so results are identical by construction (see
/// `RoiInfo::update_stats`, which now builds an `InsnClass` and delegates).
#[derive(Clone, Copy, Debug)]
pub struct InsnClass {
    /// Bitset of `IC_*` classification flags.
    pub flags: u16,
    /// VL-independent byte contribution for load/store accounting:
    /// - whole-register vector ops: `vlen_bytes` (matches the historical
    ///   `is_whole_register` override in `update_stats`);
    /// - scalar loads/stores: the fixed transfer width;
    /// - everything else: 0 (unused, since only added on load/store).
    ///
    /// Not valid when `bytes_runtime` is set (VL-dependent vector mem ops).
    pub bytes_const: u32,
    /// When true, the byte count is VL-dependent (vector element/mask
    /// loads/stores that are not whole-register) and must be computed at
    /// runtime via `Instruction::bytes_moved(vlen, vl)`.
    pub bytes_runtime: bool,
    /// Memory/compute elements touched per unit of VL.
    ///
    /// `1` for every instruction except the segment load/stores. VL counts
    /// *segments* for those, and each segment is `nf` fields of `eew` bits, so
    /// the instruction touches `nf * vl` elements while VL itself stays `vl`.
    ///
    /// Multiply the element counters by this, but *not* the VL histograms (they
    /// report architectural VL) and not `bytes_moved` (it already accounts for
    /// `nf`). Doing so puts segment ops on the same footing as the element-wise
    /// vector memory ops, where `bytes == elements * eew/8`.
    ///
    /// Whole-register ops do not go through this multiplier at all -- they run
    /// at their own `evl` and use [`InsnClass::whole_reg_elems`] instead.
    pub elem_mult: u32,
    /// Element count for a whole-register load/store -- `evl = NFIELDS *
    /// VLEN / EEW`, which the spec defines independently of `vtype`/`vl`.
    /// `0` for every other instruction, where the count is `elem_mult * vl`.
    pub whole_reg_elems: u32,
    /// The `elem_mult` a traced mask count must be scaled by, i.e. whether
    /// this class runs `vl`-bounded steps at all (a whole-register or mask
    /// memory op runs at its own `evl` and is never `vm0`, so its traced mask
    /// lanes -- always 0 -- scale to 0 regardless; `vl = 0` is handled by
    /// `inactive_elems`). `0` when `vl` does not drive the element count.
    pub mask_scale: u32,
    /// Mask load/store (`vlm.v`/`vsm.v`), which runs at `evl = ceil(vl/8)`
    /// rather than `vl`. See [`is_mask_mem`].
    pub mask_mem: bool,
    /// `vm = 0` on a vector op whose lanes `v0` gates: never a whole-register
    /// op (its `vm` must be 1) and never a mask load/store (which *are* the `v0`
    /// accesses). The consumer's half of the BBT `MASK` protocol: only an op
    /// this flags may pop a `MASK` record, and an op the trace sent one for but
    /// that does not flag it is a hard desync error rather than a silent shift.
    ///
    /// Derived from the raw word's bit 25, which is only set when the caller
    /// had the instruction's bytes: `riscv_isa` exposes no mask predicate, and
    /// a byte-less classification (tests, `update_stats`) conservatively
    /// answers `false` -- see [`MASK_BYTES_LOST`].
    pub vm0: bool,
}

/// Count of classifications that had the instruction bytes *unavailable* and
/// so could not read the `vm` bit: every one of those masked ops leaves its
/// inactive lanes uncounted. Only the legacy byte-less constructors
/// ([`InsnClass::from_instruction`]) ever bump it; the enricher's decode table
/// always has the bytes. Monotonic for the process, so a caller reports the
/// difference across its own work.
pub static MASK_BYTES_LOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl InsnClass {
    /// Whether a traced `MASK` record may pair with an execution of this
    /// class: only a `vl`-bounded op whose lanes `v0` gates.
    #[inline(always)]
    pub fn mask_pops(self) -> bool {
        self.vm0 && self.mask_scale != 0
    }
}

// Classification flag bits for `InsnClass::flags`.
pub const IC_VECTOR: u16 = 1 << 0;
pub const IC_BRANCH: u16 = 1 << 1;
pub const IC_FLOAT: u16 = 1 << 2;
pub const IC_FMA: u16 = 1 << 3;
/// `int_arithmetic() && fma()` -- an integer fused-multiply-accumulate.
pub const IC_INT_FMA: u16 = 1 << 4;
pub const IC_LOAD: u16 = 1 << 5;
pub const IC_STORE: u16 = 1 << 6;
pub const IC_WHOLE_REG: u16 = 1 << 7;
/// Indexed (gather/scatter) vector load/store -- see [`is_indexed_mem`]. Its
/// byte count is computed from the live SEW rather than from `bytes_moved`,
/// whose numeric suffix is the index width.
pub const IC_INDEXED_MEM: u16 = 1 << 8;

/// Whether a 32-bit instruction word is a vector op whose lanes `v0` gates --
/// the `vm` bit clear on an op that really has one.
///
/// The consumer-side predicate of the BBT `MASK` protocol: it must cover
/// exactly the union of the producer's
/// [`turbo_tracer_shared::vmem::is_masked_compute_vec`] (its compute half) and
/// `VecMemOp::masked` (its memory half). It deliberately decodes the raw bytes
/// rather than asking `riscv_isa`, which exposes no mask predicate at all.
///
/// The word comes from the instruction's encoding, so a vector load/store
/// (`vm` at bit 25 under the load/store-FP opcodes) is covered by the same
/// test as an `OP-V` compute form. Two exclusions keep the producer and
/// consumer agreeing on which ops pair with a `MASK` record:
///
/// - OP-V (`opcode == 0x57`) with `funct3 == 0b111` is the `vsetvl*` group and
///   its `vm` position holds an immediate bit -- excluded, and excluded by the
///   producer too, which never emits a `MASK` for it (its callback emits `VL`).
/// - A mask load/store (`vlm.v`/`vsm.v`) leaves the `vm` position 0 (its
///   `lumop`/`sumop` lives at bits 24:20, below it), so the bit alone would
///   call it gated -- but it *is* the `v0` access and runs at `evl`, so it is
///   excluded by form and never pops.
#[inline(always)]
pub fn word_is_vm0(word: u32) -> bool {
    let opcode = word & 0x7f;
    let vm = (word >> 25) & 1 == 0;
    if opcode == 0x57 {
        // OP-V: exactly the producer's compute predicate. It excludes the
        // `vsetvl*` group (funct3 == 0b111, whose "vm" position holds an
        // immediate bit) and the carry/merge ops whose `vm = 0` makes `v0` a
        // data operand -- all of their lanes execute.
        turbo_tracer_shared::vmem::is_masked_compute_vec(word)
    } else if opcode == 0b000_0111 || opcode == 0b010_0111 {
        // The vector load/store family, whose `mew` bit this rejects for the
        // same reason `VecMemOp::decode` asserts on it.
        vm && (word >> 12) & 0x7 != 0b010
            && (word >> 12) & 0x7 != 0b011
            && (word >> 12) & 0x7 != 0b100
            && (word >> 28) & 1 == 0
            // Whole-register unit-stride form: `mop = 00`, `lumop/sumop =
            // 01000`. Its element count ignores `vl`, so lanes are not what
            // it turns off. Its encoding also sets the `vm` position to 1,
            // but the whole-register store's `sumop` leaves it 0, so the
            // exclusion here is by form, not by the bit.
            && !((word >> 26) & 0x3 == 0b00 && (word >> 20) & 0x1f == 0b01000)
            // Mask load/store: `mop = 00`, `lumop/sumop = 01011`, which never
            // reaches the `vm` position at bit 25, so without this form test
            // the cleared bit alone would wrongly call it gated.
            && !((word >> 26) & 0x3 == 0b00 && (word >> 20) & 0x1f == 0b01011)
    } else {
        false
    }
}

impl InsnClass {
    /// Classify an instruction once, reusing the exact `riscv_isa` predicates
    /// that `update_stats` previously called per execution. `vlen_bytes` is the
    /// run-fixed `SYSTEM_VLEN` (folded into `bytes_const` for whole-register and
    /// scalar memory ops so the hot path never touches the atomic).
    pub fn from_instruction(ins: &riscv_isa::Instruction, vlen_bytes: u16) -> Self {
        Self::from_instruction_at(ins, vlen_bytes, &[])
    }

    /// [`Self::from_instruction`] with the instruction's raw encoded bytes
    /// available, which is the form the decode table uses. The bytes are what
    /// set [`InsnClass::vm0`]: the `vm` bit is a position in the encoding, and
    /// the decoded variant's `vm` field is not something this crate exposes a
    /// predicate for. A caller without the bytes (tests, `update_stats`) gets
    /// `vm0: false` -- an op that cannot pop a `MASK` record -- and bumps
    /// [`InsnClass::MASK_BYTES_LOST`] so the caller can say how much of a
    /// stream could not be mask-accounted for want of bytes.
    pub fn from_instruction_at(
        ins: &riscv_isa::Instruction,
        vlen_bytes: u16,
        ins_bytes: &[u8],
    ) -> Self {
        let is_vector = ins.vector();
        let is_whole = ins.is_whole_register_instruction();
        // Whether the caller had the encoding. A vector op classified without
        // it cannot have its `vm` read, so count the lost mask information.
        let have_bytes = !ins_bytes.is_empty();
        if is_vector && !have_bytes {
            MASK_BYTES_LOST.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let is_load = ins.load();
        let is_store = ins.store();
        let is_mem = is_load || is_store;

        let mut flags = 0u16;
        if is_vector {
            flags |= IC_VECTOR;
        }
        // `conditional_branch()`, NOT `branch()`: the latter is riscv_isa's
        // "could branch or jump" and admits JAL/JALR, which would fold every
        // call and return into the ROI branch count. For the wider notion see
        // `pc_profile::is_control_flow`, which drives the annotate listing --
        // the two deliberately disagree about `jal`.
        if ins.conditional_branch() {
            flags |= IC_BRANCH;
        }
        if ins.float() {
            flags |= IC_FLOAT;
        }
        if ins.fma() {
            flags |= IC_FMA;
        }
        if ins.int_arithmetic() && ins.fma() {
            flags |= IC_INT_FMA;
        }
        if is_load {
            flags |= IC_LOAD;
        }
        if is_store {
            flags |= IC_STORE;
        }
        if is_whole {
            flags |= IC_WHOLE_REG;
        }
        if is_indexed_mem(ins) {
            flags |= IC_INDEXED_MEM;
        }

        // VL-dependent only for non-whole-register vector memory ops
        // (element/mask loads/stores). Everything else is a constant.
        let bytes_runtime = is_mem && is_vector && !is_whole;
        let bytes_const = if is_mem && !bytes_runtime {
            // Scalar and whole-register load/store: VL-independent, so vl=1
            // yields the exact constant `bytes_moved` would return for any vl.
            // For whole-register ops that is `NFIELDS * VLEN/8` -- the crate
            // already honours `nf`, so nothing here may override it.
            ins.bytes_moved(vlen_bytes, 1)
        } else {
            0
        };

        // Segment load/stores transfer `nf` fields per element step; every
        // other opcode moves one element per step.
        let elem_mult = elem_mult(ins);

        let whole_reg_elems =
            whole_reg_nreg_eew(ins).map_or(0, |(nreg, eew)| nreg * (vlen_bytes as u32 * 8) / eew);

        InsnClass {
            flags,
            bytes_const,
            bytes_runtime,
            elem_mult,
            whole_reg_elems,
            mask_scale: if whole_reg_elems != 0 || is_mask_mem(ins) {
                0
            } else {
                elem_mult
            },
            mask_mem: is_mask_mem(ins),
            // The raw word, not the decoded variant: see `word_is_vm0`. A
            // compressed instruction is never an OP-V word, so a 2-byte site
            // can only ever produce this by its first half matching a vector
            // encoding, which it cannot.
            vm0: is_vector
                && !is_whole
                && !is_mask_mem(ins)
                && have_bytes
                && ins_bytes
                    .get(..4)
                    .and_then(|b| <[u8; 4]>::try_from(b).ok())
                    .is_some_and(|w| word_is_vm0(u32::from_le_bytes(w))),
        }
    }

    /// Memory/compute elements touched by one execution at architectural `vl`.
    ///
    /// The cached equivalent of [`vector_elements_for`] -- same three cases, but
    /// read off the precomputed descriptor instead of re-running
    /// `whole_reg_nreg_eew`/`is_mask_mem`/`elem_mult` over the 690-variant
    /// `Instruction` enum.
    #[inline(always)]
    pub fn vector_elements(self, vl: u64) -> u64 {
        if self.whole_reg_elems != 0 {
            // Whole-register ops run at their own evl, not `vl`.
            self.whole_reg_elems as u64
        } else if self.mask_mem {
            // Mask ops run at evl = ceil(vl/8).
            vl.div_ceil(8)
        } else {
            vl * self.elem_mult as u64
        }
    }

    #[inline(always)]
    fn has(self, bit: u16) -> bool {
        self.flags & bit != 0
    }
}
/// The counter contribution of one *executed* instruction, derived once from
/// its cached [`InsnClass`] plus the live `vtype` state and then applied to
/// every scope it belongs to (see [`RoiInfo::apply_delta`]).
///
/// `InsnClass` is per-PC and VL-independent; this is the per-execution
/// resolution of it against the current VL/SEW/LMUL. It exists purely so that
/// the derivation is not repeated once per scope: `StatsAccumulator` updates
/// the function ROI, the global ROI, and every active ROI region from the
/// same instruction, so a 1-instruction/2-scope trace previously ran the whole
/// derivation twice.
#[derive(Clone, Copy, Debug, Default)]
pub struct InsnDelta {
    /// Copy of [`InsnClass::flags`], so applying a delta needs only one struct.
    pub flags: u16,
    /// Architectural vector length for this execution (1 for scalar ops).
    /// Drives the VL histograms and the float/FMA element counters.
    pub vl: u64,
    /// Memory/compute elements touched -- [`InsnClass::vector_elements`] for
    /// vector ops, 1 for scalar.
    pub elems: u64,
    /// Bytes loaded or stored by this execution.
    pub bytes_moved: u64,
    /// Lanes `v0.t` turned off on this execution, in **elements**: the traced
    /// lane count scaled by the same `elem_mult` as `elems` (a segment op
    /// leaves `nf` fields unexecuted per lane turned off), or 0 whenever the
    /// execution has no traced mask -- an unmasked op, a whole-register op, a
    /// mask memory op, or any op in a trace produced before the `MASK` record
    /// existed. `elems - inactive` are the elements that really executed.
    pub inactive: u64,
    /// Live SEW encoding (0..=3 for e8/e16/e32/e64), for histogram routing.
    pub sew: Option<u8>,
    /// Live LMUL in `vtype` encoding, for histogram routing.
    pub lmul: Option<u8>,
}

impl InsnDelta {
    /// Resolve `class` against the live `vtype` state. Only the rare VL-dependent
    /// vector-memory case (`IC_BYTES_RUNTIME`) touches `ins` at all.
    #[inline]
    pub fn new(
        class: &InsnClass,
        ins: &riscv_isa::Instruction,
        current_vl: Option<u32>,
        current_sew: Option<u8>,
        current_lmul: Option<Lmul>,
        vlen_bytes: u16,
    ) -> Self {
        let (vl, elems) = if class.has(IC_VECTOR) {
            let vl = current_vl.unwrap_or(1) as u64;
            (vl, class.vector_elements(vl))
        } else {
            (1, 1)
        };

        // Indexed loads/stores move `elem_mult * SEW/8 * vl` bytes. Their
        // mnemonic suffix is the *index* width, so `bytes_moved` -- which
        // cannot see `vtype` -- would substitute that for the data width and
        // be wrong whenever the two differ (e.g. `vluxei32.v` at SEW=64
        // undercounts 2x). We have the live SEW, so compute it directly.
        // `sew` is the vtype encoding: 0..=3 for e8/e16/e32/e64.
        let indexed_bytes = if class.has(IC_INDEXED_MEM) {
            current_sew
                .filter(|sew| *sew <= 3)
                .map(|sew| class.elem_mult as u64 * (1u64 << sew) * vl)
        } else {
            None
        };

        // Register operations aren't affected by VL or SEW.
        // `bytes_const` already folds in the whole-register override and the
        // scalar constant; only VL-dependent vector mem ops need a runtime call.
        let bytes_moved = match indexed_bytes {
            Some(bytes) => bytes,
            // Falls through for an unknown/oversized SEW, keeping the old
            // approximation rather than reporting nothing.
            None if class.bytes_runtime => ins.bytes_moved(vlen_bytes, vl as u32) as u64,
            None => class.bytes_const as u64,
        };

        InsnDelta {
            flags: class.flags,
            vl,
            elems,
            bytes_moved,
            // No traced mask at the per-instruction derivation site; the
            // commit paths fill this in when the stream carried one for this
            // execution (see the enricher's mask queue).
            inactive: 0,
            sew: current_sew,
            lmul: current_lmul.map(|l| l.to_vlmul()),
        }
    }
}

/// Lanes `v0.t` turned off, scaled to the same element units as
/// [`InsnDelta::elems`]: a segment op leaves `nf` fields unexecuted per lane
/// turned off, and nothing that does not run `vl`-bounded steps (whole-register
/// ops, which are never masked by encoding) can have a traced mask at all --
/// hence `vl = 0` contributing 0 whatever `inactive` claims.
///
/// Shared by the delta paths and both run caches so the scaling rule exists
/// exactly once and the fast and slow paths cannot drift on it.
#[inline(always)]
pub fn inactive_elems(class: &InsnClass, vl: u64, inactive_lanes: u64) -> u64 {
    if vl == 0 {
        0
    } else {
        inactive_lanes * class.mask_scale as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::SYSTEM_VLEN;

    fn target() -> riscv_isa::Target {
        use std::str::FromStr;
        riscv_isa::Target::from_str("RV64I").unwrap().full()
    }

    fn decode(word: u32) -> riscv_isa::Instruction {
        riscv_isa::decode_le_bytes(&word.to_le_bytes(), &target())
            .unwrap()
            .0
    }

    /// `vsetvli x0, x0, e32, m1` -- OP-V with `funct3 = 0b111`, whose `vm`
    /// position holds an immediate bit rather than a mask gate.
    const VSETVLI: u32 = 0x0100_7057;
    /// `vl1r.v v4, (a0)` (`VL1RE8_V`) -- the whole-register load form. Its
    /// encoding sets the `vm` position (bit 25), so a bit-only test would
    /// already refuse it; the *form* exclusion is what handles the wider
    /// whole-register family, which `whole_register_and_mask_mem_classes_
    /// never_scale_a_mask_count` exercises.
    const VL1R: u32 = 0x0285_0007;
    /// `vlm.v v4, (a0)` -- the canonical mask load. `lumop = 01011` at bits
    /// 24:20 leaves the `vm` position clear, so a bit-only test would wrongly
    /// call it gated; the form exclusion is what keeps it from ever popping.
    const VLM_V: u32 = 0x00b5_0007;
    /// The same compute op unmasked (`vm` set: no `v0` gate). Both spellings
    /// of this word are the same value; the alias is here so a reader of the
    /// vsetvl-toggle loop below cannot read the polarity wrong.
    const VADD_VMSET: u32 = 0x0211_01d7;
    /// `vadd.vv` masked (`vm` clear): the `v0.t` form that the trace pairs a
    /// `MASK` record with.
    const VADD_MASKED: u32 = 0x0011_01d7;
    /// The same compute op unmasked (`vm` set: no `v0` gate).
    const VADD_UNMASKED: u32 = VADD_MASKED | (1 << 25);
    /// `vle64.v v4, (a0)` masked, and its unmasked form (`vm` set).
    const VLE64_MASKED: u32 = 0x0005_7007;
    const VLE64_UNMASKED: u32 = VLE64_MASKED | (1 << 25);
    /// `vse64.v v4, (a0)` masked, and its unmasked form (`vm` set).
    const VSE64_MASKED: u32 = 0x0005_7027;
    const VSE64_UNMASKED: u32 = VSE64_MASKED | (1 << 25);
    /// `VLM_V`'s bit pattern *with* the `vm` position set (`(1 << 25)` added
    /// to `0x00b5_0007`). No mask load's canonical encoding sets it, so this
    /// is the worst case that proves the mask-memory exclusion is by *form*:
    /// neither predicate may call a mask load/store gated even when the raw
    /// vm bit says so.
    const VLM_V_VMSET: u32 = 0x02b5_0007;
    /// `vmerge.vvm v3, v1, v2, v0` (funct6 010111, OPIVV, vm = 0).
    const VMERGE_VVM: u32 = (0b010111 << 26) | (1 << 20) | (2 << 15) | (3 << 7) | 0x57;
    /// `vadc.vvm v3, v1, v2, v0` (funct6 010000, OPIVV, vm = 0).
    const VADC_VVM: u32 = (0b010000 << 26) | (1 << 20) | (2 << 15) | (3 << 7) | 0x57;
    /// `addi x1, x1, 1` -- not a vector op at all.
    const ADDI: u32 = 0x0010_8093;

    #[test]
    fn word_is_vm0_covers_exactly_the_maskable_vector_forms() {
        // Compute forms gate on v0.
        assert!(word_is_vm0(VADD_MASKED));
        assert!(!word_is_vm0(VADD_UNMASKED));
        // Memory forms, under both load and store opcodes.
        assert!(word_is_vm0(VLE64_MASKED));
        assert!(word_is_vm0(VSE64_MASKED));
        assert!(!word_is_vm0(VLE64_UNMASKED));
        // The exclusions: a vsetvl*'s "vm" is an immediate bit, a whole-register
        // op has no vl to gate (and carries vm = 1 anyway), and vlm.v/vsm.v
        // *are* the v0 access.
        assert!(!word_is_vm0(VSETVLI));
        assert!(!word_is_vm0(VSETVLI & !(1 << 25)));
        assert!(!word_is_vm0(VSETVLI | (1 << 25)));
        assert!(!word_is_vm0(VL1R));
        assert!(!word_is_vm0(VL1R & !(1 << 25)));
        assert!(!word_is_vm0(VLM_V));
        assert!(!word_is_vm0(VLM_V & !(1 << 25)));
        // Not vector at all.
        assert!(!word_is_vm0(ADDI));
        // `vmerge.vvm v3, v1, v2, v0` and `vadc.vvm v3, v1, v2, v0`: vm = 0,
        // but v0 is the select/carry input and every lane executes.
        assert!(!word_is_vm0(VMERGE_VVM));
        assert!(!word_is_vm0(VADC_VVM));
    }

    #[test]
    fn vm_polarity_matches_the_spec() {
        // The whole protocol turns on which way the `vm` bit reads, so pin it
        // down independent of every fixture derivation above:
        //  * `vm = 0` (bit 25 clear) is the *masked* form, gated by `v0.t`
        //    (riscv-v-spec: "The instructions with masked mapping have a
        //    mask bit in the instruction encoding (vm field)... when vm=0 the
        //    source and destination vector register lanes... are controlled by
        //    the mask register"),
        //  * so a *masked* fixture must have bit 25 clear, and the producer
        //    (is_masked_compute_vec / VecMemOp::masked) fires on the same bit
        //    being clear.
        use turbo_tracer_shared::vmem::is_masked_compute_vec;

        for w in [VADD_MASKED, VLE64_MASKED, VSE64_MASKED] {
            assert_eq!(
                (w >> 25) & 1,
                0,
                "{w:#010x}: a masked fixture must have vm clear"
            );
        }
        for w in [VADD_UNMASKED, VLE64_UNMASKED, VSE64_UNMASKED] {
            assert_eq!(
                (w >> 25) & 1,
                1,
                "{w:#010x}: an unmasked fixture must have vm set"
            );
        }
        // The producer agrees on the compute half (bit 25 clear == masked).
        assert!(is_masked_compute_vec(VADD_MASKED));
        assert!(!is_masked_compute_vec(VADD_UNMASKED));
        // And the vm-set spelling of the same compute op is exactly the
        // unmasked fixture, so the two derivations cannot drift.
        assert_eq!(VADD_VMSET, VADD_UNMASKED);
        // The canonical whole-register load sets the `vm` position exactly as
        // its encoding requires, and its decode is never masked.
        assert_eq!((VL1R >> 25) & 1, 1);
        assert!(!turbo_tracer_shared::vmem::VecMemOp::decode(VL1R).is_some_and(|op| op.masked));
    }

    #[test]
    fn word_is_vm0_agrees_with_the_producer_predicates() {
        use turbo_tracer_shared::vmem::{is_masked_compute_vec, VecMemMode, VecMemOp};

        // The consumer's predicate must match the producer's *poppable* set
        // exactly, so this mirrors the tracer's site-time gate (lib.rs, the
        // mask-capture condition) word for word:
        //
        //   mask_capture && vec_mem_op.as_ref().is_none_or(|op| !(mem_capture &&
        //   op.masked)) && is_masked_compute_vec(word)
        //
        // -- a compute-only trace (the BBT default, `mem_capture=off`) sends a
        // MASK for every masked compute op and none via the memory path -- or
        // a masked memory op the capture path skipped because it accessed
        // nothing. In both configs the producer never pops for a *mask* load/
        // store (`vlm.v`/`vsm.v`): it is the `v0` access itself, so its
        // cleared vm position must not read as gated -- hence the Mode::Mask
        // exclusion, shared with `riscv_isa`'s class in `mask_scale`.
        // Disagreement in either direction desynchronises the pairing, so
        // this runs over every word shape above plus each vm position toggled.
        for word in [
            VSETVLI,
            VL1R,
            VLM_V,
            VLM_V_VMSET,
            VADD_UNMASKED,
            VADD_MASKED,
            VLE64_UNMASKED,
            VLE64_MASKED,
            VSE64_UNMASKED,
            VSE64_MASKED,
            VMERGE_VVM,
            VADC_VVM,
            ADDI,
        ] {
            for w in [word, word | (1 << 25), word & !(1 << 25)] {
                let op = VecMemOp::decode(w);
                let poppable_mem = op.as_ref().is_some_and(|o| {
                    o.masked && o.mode != VecMemMode::Mask && o.accesses_nothing(8, &[0])
                });
                let producer = (op.is_none() && is_masked_compute_vec(w)) || poppable_mem;
                assert_eq!(
                    word_is_vm0(w),
                    producer,
                    "{w:#010x}: consumer and producer disagree on the mask pairing"
                );
            }
        }
    }

    #[test]
    fn classification_reads_vm_only_from_the_bytes() {
        SYSTEM_VLEN.set_bytes(16);
        let vadd_masked = decode(VADD_MASKED);

        // The fixtures that read a masked op's shape from the *encoding* must
        // actually carry the masked bit value, or every assertion below that
        // leans on them is vacuous.
        assert_eq!(
            VADD_MASKED >> 25 & 1,
            0,
            "a masked compute form has the vm bit clear"
        );
        assert_eq!(VLE64_MASKED >> 25 & 1, 0);
        assert_eq!(VSE64_MASKED >> 25 & 1, 0);

        // The byte-less constructor cannot read the vm bit, conservatively
        // answers "cannot pop", and says so through the loss counter. The
        // counter is process-wide and other tests bump it concurrently, so
        // only the *delta* across a call is meaningful.
        let lost = || MASK_BYTES_LOST.load(std::sync::atomic::Ordering::Relaxed);
        let before = lost();
        let blind = InsnClass::from_instruction(&vadd_masked, 16);
        assert!(
            !blind.vm0,
            "a classification without bytes cannot claim vm = 0"
        );
        assert!(!blind.mask_pops());
        assert!(
            lost() >= before + 1,
            "the lost mask information must be counted"
        );

        // A scalar op classified without bytes is not mask-relevant, so the
        // counter stays put.
        let addi = decode(ADDI);
        let before = lost();
        InsnClass::from_instruction(&addi, 16);
        assert_eq!(
            lost(),
            before,
            "a scalar classification must not count as lost lanes"
        );

        let bytes = VADD_MASKED.to_le_bytes();
        let w = decode(VADD_MASKED);
        let class = InsnClass::from_instruction_at(&w, 16, &bytes);
        assert!(class.vm0 && class.mask_pops());
        assert_eq!(class.mask_scale, class.elem_mult);
        assert_eq!(class.vector_elements(4), 4);

        // The masked memory form does pop, at one lane per element.
        let vle_masked = decode(VLE64_MASKED);
        let class = InsnClass::from_instruction_at(&vle_masked, 16, &VLE64_MASKED.to_le_bytes());
        assert!(class.vm0 && class.mask_pops());
        assert_eq!(inactive_elems(&class, 8, 5), 5);

        // A mask-memory op never pops, and the exclusion is by form, not by
        // the bit: even the vm-set spelling (which no canonical encoding
        // produces, but which is what a bit-only test would wrongly accept)
        // must not.
        for w in [VLM_V, VLM_V_VMSET] {
            let class = InsnClass::from_instruction_at(&decode(w), 16, &w.to_le_bytes());
            assert!(!class.mask_pops(), "{w:#010x} is the v0 access itself");
            assert_eq!(class.mask_scale, 0, "a mask op runs at evl, not vl");
        }

        // Same for an unmasked op: the bit says vm = 1, so nothing pops.
        let vle_unmasked = decode(VLE64_UNMASKED);
        let class =
            InsnClass::from_instruction_at(&vle_unmasked, 16, &VLE64_UNMASKED.to_le_bytes());
        assert!(!class.vm0 && !class.mask_pops());
    }

    #[test]
    fn whole_register_and_mask_mem_classes_never_scale_a_mask_count() {
        SYSTEM_VLEN.set_bytes(16);
        for word in [VL1R, VLM_V, VLM_V_VMSET] {
            let ins = decode(word);
            // The exclusion must live in the class computed from the *real*
            // encoding. The all-ones raw word cannot show that on its own:
            // its bit 25 (the vm position) is *set*, and the predicate reads a
            // set vm as "not gated", so vm0 is false for any class paired with
            // these bytes. Force the gate on, and the *form* exclusion is what
            // is tested: a class that cannot scale lanes must not pop under
            // any gate value.
            let mut class = InsnClass::from_instruction_at(&ins, 16, &u32::MAX.to_le_bytes());
            class.vm0 = true;
            assert_eq!(class.mask_scale, 0, "{word:#010x} must not scale lanes");
            assert!(!class.mask_pops(), "{word:#010x} must never pop a MASK");
            assert_eq!(inactive_elems(&class, 8, 8), 0);
        }
    }

    #[test]
    fn inactive_elems_scales_lanes_to_the_elems_units() {
        SYSTEM_VLEN.set_bytes(16);
        let plain =
            InsnClass::from_instruction_at(&decode(VADD_MASKED), 16, &VADD_MASKED.to_le_bytes());
        assert_eq!(plain.vector_elements(8), 8);
        assert_eq!(inactive_elems(&plain, 8, 3), 3, "one lane per element");
        assert_eq!(inactive_elems(&plain, 8, 0), 0);
        // vl = 0 counted nothing, so nothing may be subtracted from it.
        assert_eq!(inactive_elems(&plain, 0, 8), 0);

        // A segment op (vlseg2e64.v, elem_mult 2) leaves nf fields unexecuted
        // per lane turned off, in the same units elems reports.
        let seg_word = 0x2205_7207;
        let seg = InsnClass::from_instruction_at(&decode(seg_word), 16, &seg_word.to_le_bytes());
        assert_eq!(
            seg.elem_mult, 2,
            "the fixture must stay a 2-field segment op"
        );
        assert_eq!(seg.vector_elements(8), 16);
        assert_eq!(inactive_elems(&seg, 8, 3), 6, "2 fields per off lane");
    }
}
