//! End-to-end tests for the lanes `v0.t` turns off on masked vector ops.
//!
//! Each one records an `asm_validation` kernel whose mask register contents are
//! known from its `.S` source, and checks both accumulations of the traced
//! `MASK` records: `RoiInfo::vector_elements_inactive` per function, and
//! `PcRecord::vector_elems_inactive` per PC (read back from the annotate page's
//! `data-vinact` row attribute).
//!
//! These connect the producer's choice of which instructions get a `MASK`
//! record with the consumer's choice of which executions pop one. A
//! disagreement between the two shows up here as a count on the wrong PC, or a
//! count on an op that never turned anything off.

use std::collections::BTreeMap;

use turbo::common::RoiInfo;

use crate::harness::{TestRun, TurboTest};

/// Record one `asm_validation` kernel with the annotate pages on.
///
/// The output directory is named separately from the kernel so these runs never
/// share one with the `asm_validation` test of the same guest -- both wipe it.
fn run_kernel(name: &str, kernel: &str, tracer_args: &[&str]) -> TestRun {
    let mut t = TurboTest::new(
        &format!("mask_lanes_{name}"),
        format!("test_bins/asm_validation/bins/{kernel}.riscv"),
    )
    .process(|p| p.annotate = true);
    for a in tracer_args {
        t = t.tracer_arg(a);
    }
    t.run()
}

/// The `functions` entry named `name`.
fn function(run: &TestRun, name: &str) -> RoiInfo {
    run.perf_data()
        .functions
        .into_iter()
        .find(|r| &*r.name == name)
        .unwrap_or_else(|| panic!("no function ROI '{name}'"))
}

/// The tracer's record of its own settings, and the decoder's reading of it:
/// `(bbt_format, mask_capture, mem_capture)` from `turbo_metadata.json`, and
/// `PerformanceData::mask_capture` from the report.
fn capture_settings(run: &TestRun) -> ((u32, Option<bool>, Option<bool>), Option<bool>) {
    let meta = run
        .metadata()
        .expect("the tracer writes turbo_metadata.json");
    (
        (meta.bbt_format, meta.mask_capture, meta.mem_capture),
        run.perf_data().mask_capture,
    )
}

const BBT_FORMAT: u32 = turbo_tracer_shared::bbt::BBT_FORMAT_VERSION;

/// `(vector_elements, vector_elements_inactive)` of function `name`.
fn elems(run: &TestRun, name: &str) -> (u64, u64) {
    let f = function(run, name);
    (f.vector_elements, f.vector_elements_inactive)
}

/// Every PC on function `func`'s annotate page with a `data-vinact` attribute,
/// and its value. A PC with nothing turned off carries no attribute.
fn inactive_by_pc(run: &TestRun, func: &str) -> BTreeMap<u64, u64> {
    let page = run.annotate_page(&format!("annotate_{func}.html"));
    let mut out = BTreeMap::new();
    for row in page.split("<tr id=\"pc-").skip(1) {
        let tag = &row[..row.find('>').expect("row tag closes")];
        let pc = u64::from_str_radix(&tag[..tag.find('"').unwrap()], 16).expect("hex pc");
        if let Some(i) = tag.find("data-vinact=\"") {
            let v = &tag[i + "data-vinact=\"".len()..];
            out.insert(pc, v[..v.find('"').unwrap()].parse().expect("integer"));
        }
    }
    out
}

/// `vmerge`/`vfmerge`/`vadc`/`vmadc`/`vsbc`/`vmsbc` with `vm = 0` read `v0` as
/// a data operand: all their lanes execute, so they turn nothing off. The two
/// real `v0.t` ops beside them turn off 4 of 8 lanes each.
#[test]
fn carry_and_merge_ops_turn_no_lanes_off() {
    let run = run_kernel("carry_merge", "vmask_carry_merge", &[]);

    assert_eq!(
        elems(&run, "masked_ops"),
        (100 * 2 * 8, 100 * 2 * 4),
        "vadd.vv/vfadd.vv v0.t at vl = 8, v0 = 0x55: half the lanes are off"
    );
    assert_eq!(
        elems(&run, "carry_merge_ops"),
        (100 * 8 * 8, 0),
        "the carry/merge ops run every lane: v0 is an operand, not a mask"
    );

    let per_pc = inactive_by_pc(&run, "masked_ops");
    assert_eq!(
        per_pc.values().copied().collect::<Vec<_>>(),
        vec![400, 400],
        "each masked op carries its own 100 x 4 inactive elements: {per_pc:#x?}"
    );
    assert!(
        inactive_by_pc(&run, "carry_merge_ops").is_empty(),
        "no carry/merge PC may report inactive elements"
    );
}

/// The inactive counts `vmask_mem_compute` must report, per function, and the
/// one masked op's count at each function's own PC.
const MEM_COMPUTE_COUNTS: [(&str, u64); 3] = [
    ("masked_load", 100 * 4),
    ("masked_add", 100 * 7),
    ("masked_store", 100 * 4),
];

/// Assert `vmask_mem_compute`'s counts on `run`: each masked op's own count,
/// at its own PC and in its own function.
fn assert_mem_compute_counts(run: &TestRun, what: &str) {
    for (func, inactive) in MEM_COMPUTE_COUNTS {
        assert_eq!(
            function(run, func).vector_elements_inactive,
            inactive,
            "{what}: function {func}"
        );
        let per_pc = inactive_by_pc(run, func);
        assert_eq!(
            per_pc.values().copied().collect::<Vec<_>>(),
            vec![inactive],
            "{what}: the one masked op of {func} carries its count: {per_pc:#x?}"
        );
    }
}

/// A masked load, compute op and store in one block, under three different
/// `v0` values: each op's count lands on that op. With `mem_capture` on, the
/// load and store emit their records from the address capture callback and
/// the compute op from its own.
#[test]
fn masked_memory_and_compute_counts_land_on_their_own_ops() {
    let run = run_kernel("mem_compute", "vmask_mem_compute", &[]);
    assert_mem_compute_counts(&run, "mem_capture=on");
    assert_eq!(
        capture_settings(&run),
        ((BBT_FORMAT, Some(true), Some(true)), Some(true)),
        "the recording says lanes were captured, and the report carries it"
    );
}

/// The same kernel with address capture off. The masked load and store have no
/// capture callback to ride, so they need a `MASK` callback of their own --
/// without one, the load claimed the add's count (700) and the add and store
/// claimed nothing.
#[test]
fn masked_memory_counts_survive_mem_capture_off() {
    let run = run_kernel(
        "mem_compute_no_mem_capture",
        "vmask_mem_compute",
        &["mem_capture=off"],
    );
    assert_mem_compute_counts(&run, "mem_capture=off");
    assert_eq!(
        capture_settings(&run),
        ((BBT_FORMAT, Some(true), Some(false)), Some(true))
    );
}

/// With lane capture off no op may report anything -- in particular the
/// address capture callbacks must not keep emitting records for the memory
/// ops, which a compute op earlier in the block would then claim.
#[test]
fn mask_capture_off_reports_no_inactive_lanes() {
    let run = run_kernel(
        "mem_compute_no_mask_capture",
        "vmask_mem_compute",
        &["mask_capture=off"],
    );
    for (func, _) in MEM_COMPUTE_COUNTS {
        assert_eq!(function(&run, func).vector_elements_inactive, 0, "{func}");
        assert!(inactive_by_pc(&run, func).is_empty(), "{func}");
    }
    // ...and the report says those zeros are "not recorded", not "nothing
    // masked".
    assert_eq!(
        capture_settings(&run),
        ((BBT_FORMAT, Some(false), Some(true)), Some(false))
    );
}

/// Masked ops at `vl = 0` turn nothing off but still carry their record. The
/// block holding the `vl = 0` compute op and the `vl = 0` load must carry two
/// records, or the decoder refuses the trace as desynchronised -- which is
/// what the tracer's dropped compute-op record at `vl = 0` used to cause.
#[test]
fn masked_ops_at_vl_zero_still_carry_their_record() {
    let run = run_kernel("vl0", "vmask_vl0", &[]);
    assert_eq!(
        elems(&run, "vl0_ops"),
        (0, 0),
        "vl = 0: no elements, none turned off"
    );
    assert!(inactive_by_pc(&run, "vl0_ops").is_empty());
    assert_eq!(
        elems(&run, "vl8_ops"),
        (100 * 8, 100 * 4),
        "the vl = 8 op keeps its own count"
    );
    let per_pc = inactive_by_pc(&run, "vl8_ops");
    assert_eq!(per_pc.values().copied().collect::<Vec<_>>(), vec![400]);
}

/// A lane turned off on a segment op skips its whole segment: the inactive
/// count is scaled by `nf`, in the same units as `vector_elements`. An indexed
/// op beside it counts plain lanes.
#[test]
fn masked_segment_lanes_scale_by_nf() {
    let run = run_kernel("segment_indexed", "vmask_segment_indexed", &[]);
    assert_eq!(
        elems(&run, "masked_segment"),
        (100 * 2 * 8, 100 * 2 * 4),
        "vlseg2e64.v v0.t: 2 fields per lane, 4 lanes off"
    );
    assert_eq!(
        elems(&run, "masked_indexed"),
        (100 * 8, 100 * 4),
        "vluxei64.v v0.t: 4 lanes off"
    );
    for (func, inactive) in [("masked_segment", 800), ("masked_indexed", 400)] {
        let per_pc = inactive_by_pc(&run, func);
        assert_eq!(
            per_pc.values().copied().collect::<Vec<_>>(),
            vec![inactive],
            "{func}: {per_pc:#x?}"
        );
    }
}
