//! JIT code end to end: code generated at run time is decoded, counted and
//! named per kernel.
//!
//! The guest, `test_bins/jit_concepts`, generates two kernels (one with an
//! `add`, one with a `sub`) in each of the ways real JITs do and runs each
//! once. Every mode must end up with one function per kernel, named the way
//! the guest published it, each with exactly its own instruction count and
//! mix:
//!
//! - `rewrite`: one RWX buffer, rewritten in place. Two kernels at one
//!   address, so the code bytes and names have to follow the block version.
//! - `remap`: the buffer is unmapped and a fresh one mapped, normally at the
//!   same address.
//! - `memfd`: W^X. Code is written through one view of a memfd and run
//!   through another, whose backing "file" is `/memfd:... (deleted)`.
//! - `jitdump`: names come from the guest's own perf jitdump, found through
//!   its `PROT_EXEC` marker mapping, instead of `/tmp/perf-<pid>.map`.
//! - `anon`: no names published at all; Turbo names the code by its mapping.

use std::path::PathBuf;

use turbo::processing::RoiInfo;

use crate::harness::{skip_if_missing, TestRun, TurboTest};

/// Built by `make -f Makefile.tests jit-concepts`.
const BIN: &str = "test_bins/jit_concepts/jit_concepts.riscv";

/// The guest's `N`: each kernel call retires `4N + 4` instructions, `N` of
/// them the kernel's `add`/`sub`.
const N: u64 = 100_000;
const PER_CALL: u64 = 4 * N + 4;

/// Run one mode. Returns `None` when the fixture was not built.
fn run(mode: &str) -> Option<TestRun> {
    if skip_if_missing(BIN) {
        return None;
    }
    let run = TurboTest::new(&format!("jit_{mode}"), BIN)
        .args(&[mode])
        .run();
    // The guest left its own perf map / jitdump in /tmp; the tracer kept a
    // copy in the run's `jit/` directory, so remove the originals.
    for kept in jit_files(&run) {
        let name = kept.file_name().unwrap().to_str().unwrap();
        if name.starts_with("perf-") || name.starts_with("jit-") {
            let _ = std::fs::remove_file(PathBuf::from("/tmp").join(name));
        }
    }
    Some(run)
}

/// The files in the run's `<workdir>/jit/`.
fn jit_files(run: &TestRun) -> Vec<PathBuf> {
    let dir = run.dir.join(turbo_tracer_shared::jitdump::JIT_DUMP_DIR);
    let mut v: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map(|d| d.flatten().map(|e| e.path()).collect())
        .unwrap_or_default();
    v.sort();
    v
}

/// The run's functions holding generated code (`[jit ...]` or `jit:...`).
fn jit_functions(run: &TestRun) -> Vec<RoiInfo> {
    run.perf_data()
        .functions
        .into_iter()
        .filter(|f| f.name.starts_with("[jit") || f.name.starts_with("jit:"))
        .collect()
}

fn mix(f: &RoiInfo, op: &str) -> u64 {
    f.instruction_mix.get(op).copied().unwrap_or(0)
}

/// The tracer wrote exactly one dump for the process (no per-block files),
/// and kept the guest's own `<kept_prefix>*` file next to it.
fn assert_jit_dir(run: &TestRun, kept_prefix: Option<&str>) {
    let names: Vec<String> = jit_files(run)
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    let dumps = names
        .iter()
        .filter(|n| turbo_tracer_shared::jitdump::is_turbo_jitdump_file_name(n))
        .count();
    assert_eq!(
        dumps, 1,
        "want one turbo-jit-<pid>.dump in jit/, got {names:?}"
    );
    if let Some(prefix) = kept_prefix {
        assert!(
            names.iter().any(|n| n.starts_with(prefix)),
            "the guest's {prefix}* file was not kept in jit/: {names:?}"
        );
    }
}

/// Both kernels as their own functions, under the names the guest gave them.
fn assert_named_kernels(run: &TestRun) {
    let funcs = jit_functions(run);
    let names: Vec<&str> = funcs.iter().map(|f| &*f.name).collect();
    let get = |name: &str| {
        funcs
            .iter()
            .find(|f| &*f.name == name)
            .unwrap_or_else(|| panic!("no function {name}; JIT functions: {names:?}"))
    };
    for (name, op, other) in [
        ("jit:kernel_add", "add", "sub"),
        ("jit:kernel_sub", "sub", "add"),
    ] {
        let f = get(name);
        assert_eq!(f.instructions, PER_CALL, "{name}: instructions");
        assert_eq!(mix(f, op), N, "{name}: {op} count");
        assert_eq!(mix(f, other), 0, "{name}: holds the other kernel's {other}");
    }
    assert_eq!(funcs.len(), 2, "unexpected JIT functions: {names:?}");
}

#[test]
fn rewrite_in_place_names_each_version() {
    let Some(run) = run("rewrite") else { return };
    assert_named_kernels(&run);
    assert_jit_dir(&run, Some("perf-"));
}

#[test]
fn remapped_buffer_at_the_same_address_names_each_kernel() {
    let Some(run) = run("remap") else { return };
    assert_named_kernels(&run);
    assert_jit_dir(&run, Some("perf-"));
}

#[test]
fn memfd_double_mapping_is_jit_memory() {
    let Some(run) = run("memfd") else { return };
    assert_named_kernels(&run);
    assert_jit_dir(&run, Some("perf-"));
}

#[test]
fn guest_jitdump_names_the_kernels() {
    let Some(run) = run("jitdump") else { return };
    assert_named_kernels(&run);
    assert_jit_dir(&run, Some("jit-"));
}

/// No names published: one function named by the mapping, holding both
/// kernels.
#[test]
fn unnamed_jit_code_is_named_by_its_mapping() {
    let Some(run) = run("anon") else { return };
    let funcs = jit_functions(&run);
    let names: Vec<&str> = funcs.iter().map(|f| &*f.name).collect();
    assert_eq!(
        funcs.len(),
        1,
        "want one mapping-named function, got {names:?}"
    );
    let f = &funcs[0];
    let rest = f
        .name
        .strip_prefix("[jit 0x")
        .and_then(|r| r.strip_suffix(']'))
        .unwrap_or_else(|| panic!("{:?} is not `[jit 0x<start>+0x<size>]`", f.name));
    assert!(rest.contains("+0x"), "{:?} has no mapping size", f.name);
    assert_eq!(f.instructions, 2 * PER_CALL);
    assert_eq!((mix(f, "add"), mix(f, "sub")), (N, N));
    assert_jit_dir(&run, None);
}
