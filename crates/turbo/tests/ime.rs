//! End-to-end counts for the integrated matrix extension (IME).
//!
//! `test_bins/ime/tile_ops.S` runs each matrix instruction 10 times at a known
//! `vtype`; the expectations are computed there by hand. They depend on lambda,
//! which reaches the decoder only through the tracer's `VTYPE` records, so this
//! covers the whole path: `vsetvl` arithmetic, records, decode and counters.

use crate::harness::{skip_unless_fixture_cpu, skip_unless_ime, FixtureCpu, TurboTest};

#[test]
fn tile_ops_have_the_hand_computed_counts() {
    const NAME: &str = "tile_ops_have_the_hand_computed_counts";
    if skip_unless_ime(NAME) || skip_unless_fixture_cpu(NAME, FixtureCpu::VlenAndCache) {
        return;
    }
    let run = TurboTest::new("ime_tile_ops", "test_bins/ime/tile_ops.riscv")
        .process(|p| p.cache_sim = true)
        .run();
    let functions = run.perf_data().functions;

    // (function, elements, inactive, MACs, flops, load bytes, store bytes,
    //  cache lines), per execution.
    const WORDS: u64 = 512 * 4;
    for (name, elems, inactive, macs, flops, load, store, lines) in [
        ("tile_load", 512, 0, 0, 0, WORDS, 0, 32),
        ("tile_load_t", 512, 0, 0, 0, WORDS, 0, 32),
        ("tile_masked", 512, 496, 0, 0, WORDS, 0, 1),
        ("tile_store", 512, 0, 0, 0, 0, WORDS, 32),
        ("mul_fp", 512, 0, 32 * 32 * 32, 2 * 32 * 32 * 32, 0, 0, 0),
        ("mul_int", 512, 0, 32 * 32 * 16, 0, 0, 0, 0),
        ("mul_partial", 16, 0, 32 * 32, 2 * 32 * 32, 0, 0, 0),
    ] {
        let f = functions
            .iter()
            .find(|f| &*f.name == name)
            .unwrap_or_else(|| panic!("no function {name}"));
        assert_eq!(f.vector_instructions, 10, "{name}: instructions");
        assert_eq!(f.vector_elements, 10 * elems, "{name}: elements");
        assert_eq!(
            f.vector_elements_inactive,
            10 * inactive,
            "{name}: inactive elements"
        );
        assert_eq!(f.fmacc_elements, 10 * macs, "{name}: MACs");
        assert_eq!(f.float_elements, 10 * flops, "{name}: flops");
        assert_eq!(f.load_bytes, 10 * load, "{name}: bytes loaded");
        assert_eq!(f.store_bytes, 10 * store, "{name}: bytes stored");
        assert_eq!(
            f.cache.l1_hits + f.cache.l1_misses,
            10 * lines,
            "{name}: cache lines"
        );
    }
}
