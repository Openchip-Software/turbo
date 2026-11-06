//! Shared objects mapped *after* the live trace's first memory map.
//!
//! On the live path (`turbo run`, `--overlap on`, the default) decoding starts
//! while the guest is still running, from the first `turbo_metadata.json` the
//! tracer writes -- typically before `ld.so` has mapped anything. Every object
//! mapped after that (each `DT_NEEDED` library, transitive dependencies, and
//! anything `dlopen()`ed) has to reach the enricher as a memory-map update
//! before the first batch that executes it, or the run dies with
//! `AddressNotCovered`.
//!
//! The record-then-process path never exercised this: it builds the map from
//! the *final* metadata, which already lists every object. That is why
//! `pc_equivalence::linker_flavour_dyn_dlopen` passed while live runs of the
//! same kind of binary failed. So each case here runs both ways and requires
//! identical results: the offline run is the reference, the live run is the
//! subject.

use turbo::main_interface::Overlap;
use turbo::workspace_root;

use crate::harness::{global_instructions, skip_if_missing, TestRun, TurboTest};

/// Run `bin` live and offline and return both runs.
fn live_and_offline(
    name: &str,
    bin: &str,
    configure: impl Fn(TurboTest) -> TurboTest,
) -> (TestRun, TestRun) {
    let live = configure(TurboTest::new(&format!("{name}_live"), bin))
        .overlap(Overlap::On)
        .run();
    let offline = configure(TurboTest::new(&format!("{name}_offline"), bin))
        .overlap(Overlap::Off)
        .run();
    (live, offline)
}

/// Names of every function the run attributed instructions to, sorted.
fn functions(run: &TestRun) -> Vec<String> {
    let mut names: Vec<String> = run
        .perf_data()
        .functions
        .iter()
        .filter(|f| f.instructions > 0)
        .map(|f| f.name.to_string())
        .collect();
    names.sort();
    names
}

fn assert_same_profile(live: &TestRun, offline: &TestRun, must_include: &str) {
    let (live_pd, offline_pd) = (live.perf_data(), offline.perf_data());
    assert_eq!(
        global_instructions(&live_pd),
        global_instructions(&offline_pd),
        "live and offline runs of the same guest retired different instruction counts"
    );
    let live_fns = functions(live);
    assert_eq!(live_fns, functions(offline), "function attribution differs");
    assert!(
        live_fns.iter().any(|f| f == must_include),
        "`{must_include}` (from a library mapped after startup) was not attributed: \
         {live_fns:?}"
    );
}

/// `dlopen()` in `main`: the library is mapped long after the first map.
#[test]
fn dlopen_after_startup_profiles_live() {
    const BIN: &str = "test_bins/linker_flavours/dyn_dlopen.riscv";
    if skip_if_missing(BIN) {
        return;
    }
    let (live, offline) = live_and_offline("dlopen_after_startup", BIN, |t| t);
    assert_same_profile(&live, &offline, "add");
}

/// A library only `LD_LIBRARY_PATH` can locate, mapped by `ld.so` after the
/// first metadata write.
#[test]
fn ld_library_path_library_profiles_live() {
    const BIN: &str = "test_bins/linker_flavours/dyn_addso_reloc.riscv";
    if skip_if_missing(BIN) {
        return;
    }
    let libs = workspace_root()
        .join("test_bins/linker_flavours/libs")
        .display()
        .to_string();
    let (live, offline) = live_and_offline("ld_library_path_live", BIN, |t| {
        t.guest_env("LD_LIBRARY_PATH", &libs)
    });
    assert_same_profile(&live, &offline, "add");
}

/// The original failure was timing-dependent: which object was missing from
/// the startup snapshot varied from run to run. Repeat the live run so a
/// regression that only loses the race sometimes still shows up.
#[test]
fn dlopen_live_is_stable_across_runs() {
    const BIN: &str = "test_bins/linker_flavours/dyn_dlopen.riscv";
    if skip_if_missing(BIN) {
        return;
    }
    let counts: Vec<u64> = (0..5)
        .map(|i| {
            TurboTest::new(&format!("dlopen_live_repeat_{i}"), BIN)
                .overlap(Overlap::On)
                .run()
                .global_instructions()
        })
        .collect();
    assert!(
        counts.windows(2).all(|w| w[0] == w[1]),
        "live runs disagree: {counts:?}"
    );
}
