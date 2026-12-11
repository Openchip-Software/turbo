use std::path::Path;

/// Metadata about the trace, in JSON format
use serde::{Deserialize, Serialize};

/// File name (within the working directory) that the turbo tracer plugin writes its
/// metadata (main-binary meminfo + discovered shared-object mappings) to, as
/// human-readable JSON.
pub const TURBO_METADATA_FILE: &str = "turbo_metadata.json";

/// Filename (within the working directory) of the vDSO memory dump the plugin
/// captures from guest memory. The plugin reads the guest's vDSO region (located
/// via `qemu_plugin_get_vdso_info`) and writes the raw bytes here; the in-memory
/// vDSO is a complete ELF image, so consumers load it for symbol resolution.
pub const VDSO_DUMP_FILE: &str = "vdso_mem.dump";

/// Main-binary memory-map info obtained from the QEMU plugin API. All addresses
/// are guest runtime addresses (already relocated for PIE/ET_DYN binaries).
///
/// The module load bias needed to relocate ELF vaddrs is recoverable exactly as
/// `entry_code - e_entry` (with `e_entry` read from the ELF header): for a PIE
/// this yields the load base, and for a static ET_EXEC binary it yields 0.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemMapInfo {
    /// Path to the main executable (from `qemu_plugin_path_to_binary`).
    pub binary_path: String,
    /// Runtime start of the main text segment (`qemu_plugin_start_code`).
    pub start_code: u64,
    /// Runtime end of the main text segment (`qemu_plugin_end_code`).
    pub end_code: u64,
    /// Runtime entry point of the main module (`qemu_plugin_entry_code`).
    pub entry_code: u64,
    /// Guest load address of the vDSO (`qemu_plugin_get_vdso_info`), or 0 if the
    /// target has no vDSO / the API is unavailable.
    pub vdso_addr: u64,
    /// Size of the vDSO region in bytes (`qemu_plugin_get_vdso_info`), or 0.
    pub vdso_size: u64,
}

/// One dynamically-loaded shared object: its guest path (as passed to `openat`)
/// and the runtime load base (the `mmap` return for the file-offset-0 segment,
/// == the module load bias). When the producer could identify it, `host_file`
/// names the exact host file QEMU mapped; otherwise the consumer resolves the
/// guest path to a host path (sysroot prefix, then verbatim) itself.
///
/// Discovered by the turbo tracer plugin observing the guest's `openat`/`mmap`
/// syscalls — authoritative, and (unlike scraping LD_DEBUG stderr) it also
/// captures `dlopen`'d libraries. Does NOT include the dynamic linker itself or
/// the VDSO, which QEMU maps before the guest runs (no observable syscall).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibMapping {
    pub path: String,
    pub base_address: u64,
    /// The host file behind the mapping, as the producer saw it at `mmap`
    /// time. `None` from producers that predate it, or when it could not be
    /// determined.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_file: Option<HostFile>,
}

/// The host file a guest mapping came from, and enough of its identity to
/// tell whether it has changed since: a consumer reading a recording later
/// must decode the same bytes QEMU executed, or every PC in that object is
/// attributed to the wrong instruction.
///
/// In QEMU user mode a guest file descriptor is a host file descriptor, so
/// the producer reads this straight off the descriptor being mapped
/// (`/proc/self/fd/<fd>` and `fstat`). That makes the path exact whatever led
/// the guest's loader to it -- QEMU's `-L` sysroot, an rpath, a relative
/// `LD_LIBRARY_PATH`, `openat` relative to a directory fd, or symlinks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostFile {
    /// Absolute host path, symlinks resolved.
    pub path: String,
    /// Size in bytes at `mmap` time.
    pub size: u64,
    /// Modification time at `mmap` time, in nanoseconds since the epoch.
    pub mtime_ns: i128,
}

/// Metadata the turbo tracer plugin emits for a run: the main-binary memory-map info
/// and the shared-object mappings discovered so far. Written as a single JSON
/// file so it is human-readable and there is one file to locate, rather than
/// several small binary sidecars.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TurboMetadata {
    /// Identifier of the run that wrote this file (see [`crate::RunId`]),
    /// passed to the QEMU plugin via its `run_id=` argument. This is used to
    /// ensure no stale metadata is being consumed when decoding traces.
    ///
    /// `None` -- absent, empty, or not an id -- means the plugin was invoked
    /// without one, i.e. by hand rather than by `turbo run`, and consumers skip
    /// the staleness check. Lenient by design: a run id is a hint, and losing
    /// it must not cost the caller the memory map recorded beside it. See
    /// [`crate::run_id::deserialize_optional`].
    #[serde(default, deserialize_with = "crate::run_id::deserialize_optional")]
    pub run_id: Option<crate::RunId>,
    /// VLEN in **bits**, as QEMU's `vlenb` CSR reported it. `u32`, not `u16`:
    /// the RVV maximum is 65536, which a `u16` cannot hold -- it used to be
    /// recorded as a saturated 65535, a VLEN no machine has.
    pub vlen_bits: u32,
    pub meminfo: Option<MemMapInfo>,
    pub libs: Vec<LibMapping>,
    /// Bumped by the producer on every write of this file (1 for the first).
    /// Every record-log batch carries the generation that was current when it
    /// was cut ([`crate::BatchExtras::map_generation`]); a consumer holding
    /// metadata of generation `g` can resolve every PC of a batch stamped `<= g`.
    ///
    /// `0` (absent) in files from older producers, which wrote it once and
    /// never published updates.
    #[serde(default)]
    pub map_generation: u64,
    /// BBT wire-format revision the trace logs beside this file were written
    /// in ([`crate::bbt::BBT_FORMAT_VERSION`]). `0` (absent) in files from
    /// producers that predate the field, whose traces are `BBT1`.
    #[serde(default)]
    pub bbt_format: u32,
    /// Whether the tracer recorded the lanes `v0.t` turns off (its
    /// `mask_capture` option). `Some(false)` means every inactive-lane counter
    /// is 0 because nothing was recorded, not because nothing was masked.
    /// `None` in files from older producers.
    #[serde(default)]
    pub mask_capture: Option<bool>,
    /// Whether the tracer captured vector memory addresses (its `mem_capture`
    /// option), which a cache simulation needs. `None` in files from older
    /// producers.
    #[serde(default)]
    pub mem_capture: Option<bool>,
}

impl TurboMetadata {
    /// Serialize (pretty JSON) and write to `<workdir>/TURBO_METADATA_FILE`,
    /// atomically so a concurrent reader never observes a partial file.
    pub fn write_to_workdir(&self, workdir: &Path) -> std::io::Result<()> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let tmp = workdir.join(TURBO_METADATA_FILE).with_extension("tmp");
        std::fs::write(&tmp, json)?;
        std::fs::rename(&tmp, workdir.join(TURBO_METADATA_FILE))
    }

    /// Read and deserialize from `<workdir>/TURBO_METADATA_FILE`. Returns
    /// `None` if the file is absent (e.g. the plugin did not run) or
    /// unparseable.
    pub fn read_from_workdir(workdir: &Path) -> Option<Self> {
        let json = std::fs::read_to_string(workdir.join(TURBO_METADATA_FILE)).ok()?;
        // nosemgrep: deserialization-from-untrusted-source -- our own workdir file; a parse failure is just None
        serde_json::from_str(&json).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_generation_round_trips_and_defaults_to_zero_when_absent() {
        let written = TurboMetadata {
            map_generation: 5,
            ..Default::default()
        };
        let json = serde_json::to_string(&written).unwrap();
        let read: TurboMetadata = serde_json::from_str(&json).unwrap();
        assert_eq!(read.map_generation, 5);

        // A file from a producer that predates generations has no such key.
        let legacy = r#"{ "vlen_bits": 128, "meminfo": null, "libs": [] }"#;
        let read: TurboMetadata = serde_json::from_str(legacy).unwrap();
        assert_eq!(read.map_generation, 0);
    }

    /// The trace-format revision and capture settings round-trip, and a file
    /// from a producer that predates them reads as format 0 with unknown
    /// capture settings -- never as "capture on".
    #[test]
    fn format_and_capture_settings_round_trip_and_default_to_unknown() {
        let written = TurboMetadata {
            bbt_format: crate::bbt::BBT_FORMAT_VERSION,
            mask_capture: Some(false),
            mem_capture: Some(true),
            ..Default::default()
        };
        let read: TurboMetadata =
            serde_json::from_str(&serde_json::to_string(&written).unwrap()).unwrap();
        assert_eq!(read.bbt_format, crate::bbt::BBT_FORMAT_VERSION);
        assert_eq!(
            (read.mask_capture, read.mem_capture),
            (Some(false), Some(true))
        );

        let legacy = r#"{ "vlen_bits": 128, "meminfo": null, "libs": [] }"#;
        let read: TurboMetadata = serde_json::from_str(legacy).unwrap();
        assert_eq!(read.bbt_format, 0);
        assert_eq!((read.mask_capture, read.mem_capture), (None, None));
    }

    #[test]
    fn host_file_is_optional_on_the_wire() {
        let legacy = r#"{ "path": "/lib/libc.so.6", "base_address": 4096 }"#;
        let read: LibMapping = serde_json::from_str(legacy).unwrap();
        assert_eq!(read.host_file, None);
        // ...and an absent one is not written, so older consumers see the
        // same shape as before.
        assert!(!serde_json::to_string(&read).unwrap().contains("host_file"));

        let with = LibMapping {
            host_file: Some(HostFile {
                path: "/sysroot/lib/libc.so.6".into(),
                size: 10,
                mtime_ns: 1_700_000_000_000_000_000,
            }),
            ..read
        };
        let back: LibMapping =
            serde_json::from_str(&serde_json::to_string(&with).unwrap()).unwrap();
        assert_eq!(back, with);
    }
}
