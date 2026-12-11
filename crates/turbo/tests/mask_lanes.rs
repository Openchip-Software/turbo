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
