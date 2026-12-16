//! Guest code the program image does not hold (JIT buffers, anonymous
//! executable mappings), dumped to disk in the Linux perf **jitdump** format.
//!
//! The vDSO twin: the consumer has no guest-memory access, so the tracer
//! appends what QEMU translated from JIT memory to one file per process,
//! `<workdir>/jit/turbo-jit-<pid>.dump` (cleared at tracer start), and the
//! consumer reads it for the block's name, and for its bytes when the
//! dictionary entry brought none.
//!
//! The file is a standard jitdump (see `tools/perf/Documentation/jitdump-specification.txt`
//! in the Linux tree): the 40-byte file header, then one `JIT_CODE_LOAD`
//! record per translated block, whose `code_index` is the block's BBT
//! dictionary ID -- that is what keeps two versions of code at one address
//! apart -- and whose `vma` and `code_addr` are the guest address. The record
//! name is the guest JIT's own name for the code when it publishes one
//! ([`JitNamer`]: its `/tmp/perf-<pid>.map` or its own jitdump), else the
//! mapping the code lives in, `[jit 0x<start>+0x<size>]`. `pid`/`tid` are the QEMU process', which
//! is what `perf inject --jit` would expect for a natively-run JIT, but nothing
//! here relies on them.

use std::path::{Path, PathBuf};

/// Directory (under the tracer's workdir) the jitdump files go into.
pub const JIT_DUMP_DIR: &str = "jit";

/// `'JiTD'`, written in host byte order; a reader seeing `0x4454694A` has a
/// file from an opposite-endian host.
pub const JITDUMP_MAGIC: u32 = 0x4A69_5444;
/// jitdump format version.
pub const JITDUMP_VERSION: u32 = 1;
/// `EM_RISCV`.
pub const EM_RISCV: u32 = 243;
/// Record id of `JIT_CODE_LOAD`.
pub const JIT_CODE_LOAD: u32 = 0;

const FILE_HEADER_BYTES: u32 = 40;
const RECORD_HEADER_BYTES: u32 = 16;
/// `pid, tid, vma, code_addr, code_size, code_index` after the record header.
const CODE_LOAD_FIXED_BYTES: u32 = 4 + 4 + 8 * 4;

/// One `JIT_CODE_LOAD` record: `code` loaded at guest address `addr`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JitCode {
    pub addr: u64,
    /// The `code_index` field: the BBT dictionary ID of the block.
    pub index: u64,
    pub name: String,
    pub code: Vec<u8>,
}

impl JitCode {
    /// Whether `[pc, pc + len)` lies inside this code.
    pub fn covers(&self, pc: u64, len: u64) -> bool {
        pc >= self.addr && pc + len <= self.addr + self.code.len() as u64
    }

    /// The bytes at `[pc, pc + len)`, if covered.
    pub fn bytes_at(&self, pc: u64, len: u64) -> Option<&[u8]> {
        self.covers(pc, len)
            .then(|| &self.code[(pc - self.addr) as usize..(pc - self.addr + len) as usize])
    }
}

/// File name of the tracer's own dump for process `pid`: one file per run,
/// every translated JIT block appended as a `JIT_CODE_LOAD` record.
pub fn turbo_jitdump_file_name(pid: u32) -> String {
    format!("turbo-jit-{pid}.dump")
}

/// Whether `name` is a file written by [`JitDumpWriter`].
pub fn is_turbo_jitdump_file_name(name: &str) -> bool {
    name.starts_with("turbo-jit-") && name.ends_with(".dump")
}

fn now_ns() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64)
}

/// The 40-byte jitdump file header.
pub fn encode_header(pid: u32, timestamp: u64) -> Vec<u8> {
    // Constant 40-byte header size.
    // nosemgrep: tmp.global-rules.rules.dos-unbounded-memory-allocation
    let mut out = Vec::with_capacity(FILE_HEADER_BYTES as usize);
    out.extend_from_slice(&JITDUMP_MAGIC.to_le_bytes());
    out.extend_from_slice(&JITDUMP_VERSION.to_le_bytes());
    out.extend_from_slice(&FILE_HEADER_BYTES.to_le_bytes());
    out.extend_from_slice(&EM_RISCV.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // pad1
    out.extend_from_slice(&pid.to_le_bytes());
    out.extend_from_slice(&timestamp.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // flags
    out
}

/// One `JIT_CODE_LOAD` record.
pub fn encode_code_load(code: &JitCode, pid: u32, tid: u32, timestamp: u64) -> Vec<u8> {
    let name_len = code.name.len() as u32 + 1;
    let rec_size = RECORD_HEADER_BYTES + CODE_LOAD_FIXED_BYTES + name_len + code.code.len() as u32;
    // Encoder: sizes come from our own in-memory block.
    // nosemgrep: tmp.global-rules.rules.dos-unbounded-memory-allocation
    let mut out = Vec::with_capacity(rec_size as usize);
    out.extend_from_slice(&JIT_CODE_LOAD.to_le_bytes());
    out.extend_from_slice(&rec_size.to_le_bytes());
    out.extend_from_slice(&timestamp.to_le_bytes());
    out.extend_from_slice(&pid.to_le_bytes());
    out.extend_from_slice(&tid.to_le_bytes());
    out.extend_from_slice(&code.addr.to_le_bytes()); // vma
    out.extend_from_slice(&code.addr.to_le_bytes()); // code_addr
    out.extend_from_slice(&(code.code.len() as u64).to_le_bytes());
    out.extend_from_slice(&code.index.to_le_bytes());
    out.extend_from_slice(code.name.as_bytes());
    out.push(0);
    out.extend_from_slice(&code.code);
    out
}

/// Serialize `code` as a one-record jitdump file.
pub fn encode_jitdump(code: &JitCode, pid: u32, tid: u32, timestamp: u64) -> Vec<u8> {
    let mut out = encode_header(pid, timestamp);
    out.extend(encode_code_load(code, pid, tid, timestamp));
    out
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}
fn u64_at(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(at..at + 8)?.try_into().ok()?))
}

/// Check a jitdump file header; returns the offset of the first record.
fn check_header(bytes: &[u8]) -> Result<usize, String> {
    if u32_at(bytes, 0) != Some(JITDUMP_MAGIC) {
        return Err("not a little-endian jitdump file (bad magic)".into());
    }
    if u32_at(bytes, 12) != Some(EM_RISCV) {
        return Err(format!(
            "jitdump for e_machine {:?}, not RISC-V",
            u32_at(bytes, 12)
        ));
    }
    Ok(u32_at(bytes, 8).ok_or("truncated jitdump header")? as usize)
}

/// Parse the complete records of `bytes` (record stream, no file header).
/// Returns the `JIT_CODE_LOAD` records and how many bytes they spanned; a
/// truncated tail (a record still being written) is left unconsumed.
fn decode_records(bytes: &[u8]) -> Result<(Vec<JitCode>, usize), String> {
    let mut at = 0;
    let mut out = Vec::new();
    while let (Some(id), Some(size)) = (u32_at(bytes, at), u32_at(bytes, at + 4)) {
        let size = size as usize;
        if size < RECORD_HEADER_BYTES as usize {
            return Err(format!("jitdump record at {at} claims {size} bytes"));
        }
        let Some(rec) = bytes.get(at..at + size) else {
            break;
        };
        if id == JIT_CODE_LOAD {
            let f = RECORD_HEADER_BYTES as usize;
            let bad = || format!("malformed JIT_CODE_LOAD record at offset {at}");
            let addr = u64_at(rec, f + 16).ok_or_else(bad)?;
            let code_size = u64_at(rec, f + 24).ok_or_else(bad)? as usize;
            let index = u64_at(rec, f + 32).ok_or_else(bad)?;
            let name_at = f + CODE_LOAD_FIXED_BYTES as usize;
            let nul = rec
                .get(name_at..)
                .and_then(|r| r.iter().position(|&b| b == 0))
                .ok_or_else(bad)?;
            let name = String::from_utf8_lossy(&rec[name_at..name_at + nul]).into_owned();
            let code_at = name_at + nul + 1;
            let code = rec
                .get(code_at..code_at + code_size)
                .ok_or_else(bad)?
                .to_vec();
            out.push(JitCode {
                addr,
                index,
                name,
                code,
            });
        }
        at += size;
    }
    Ok((out, at))
}

/// Parse every `JIT_CODE_LOAD` record of a jitdump file. Other record types
/// are skipped; a truncated tail ends the walk (a file still being written).
pub fn decode_jitdump(bytes: &[u8]) -> Result<Vec<JitCode>, String> {
    let first = check_header(bytes)?;
    Ok(decode_records(bytes.get(first..).unwrap_or(&[]))?.0)
}

/// Remove `<workdir>/jit/`, so nothing from an earlier run in the same
/// workdir can be mistaken for this run's code. A missing directory is fine.
pub fn reset_jit_dir(workdir: &Path) -> std::io::Result<()> {
    match std::fs::remove_dir_all(workdir.join(JIT_DUMP_DIR)) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// The tracer's per-process dump, `<workdir>/jit/turbo-jit-<pid>.dump`: one
/// file header, then one `JIT_CODE_LOAD` per appended block. Each record goes
/// out in a single `write`, so a reader tailing the file sees at worst a
/// truncated last record, which [`JitDumpTail`] leaves for its next poll.
pub struct JitDumpWriter {
    file: std::fs::File,
    path: PathBuf,
    pid: u32,
}

impl JitDumpWriter {
    pub fn create(workdir: &Path, pid: u32) -> std::io::Result<Self> {
        use std::io::Write;
        let dir = workdir.join(JIT_DUMP_DIR);
        std::fs::create_dir_all(&dir)?;
        // File name is built from our own pid, not external input.
        // nosemgrep: tmp.global-rules.rules.input-validation-path-traversal-2
        let path = dir.join(turbo_jitdump_file_name(pid));
        let mut file = std::fs::File::create(&path)?;
        file.write_all(&encode_header(pid, now_ns()))?;
        Ok(Self { file, path, pid })
    }

    pub fn append(&mut self, code: &JitCode, tid: u32) -> std::io::Result<()> {
        use std::io::Write;
        self.file
            .write_all(&encode_code_load(code, self.pid, tid, now_ns()))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Incremental reader of a jitdump file that may still be growing: each
/// [`poll`](Self::poll) returns only the records completed since the last.
#[derive(Debug)]
pub struct JitDumpTail {
    path: PathBuf,
    /// Bytes consumed so far (header included); `0` until the header is read.
    offset: u64,
}

impl JitDumpTail {
    pub fn new(path: PathBuf) -> Self {
        Self { path, offset: 0 }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// New complete records. A file that does not exist yet reads as empty.
    pub fn poll(&mut self) -> Result<Vec<JitCode>, String> {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = match std::fs::File::open(&self.path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(format!("jitdump {}: {e}", self.path.display())),
        };
        let mut buf = Vec::new();
        f.seek(SeekFrom::Start(self.offset))
            .and_then(|_| f.read_to_end(&mut buf))
            .map_err(|e| format!("jitdump {}: {e}", self.path.display()))?;
        let mut start = 0;
        if self.offset == 0 {
            if buf.len() < FILE_HEADER_BYTES as usize {
                return Ok(Vec::new());
            }
            start =
                check_header(&buf).map_err(|e| format!("jitdump {}: {e}", self.path.display()))?;
        }
        let (recs, used) = decode_records(buf.get(start..).unwrap_or(&[]))
            .map_err(|e| format!("jitdump {}: {e}", self.path.display()))?;
        self.offset += (start + used) as u64;
        Ok(recs)
    }
}

/// Every code record in the tracer's dumps in `<workdir>/jit/`
/// (`turbo-jit-*.dump`), plus one message per file that could not be read or
/// parsed (skipped). A missing directory is empty.
pub fn read_jitdump_dir(workdir: &Path) -> (Vec<JitCode>, Vec<String>) {
    let mut out = Vec::new();
    let mut errors = Vec::new();
    for path in turbo_jitdump_files(workdir) {
        match JitDumpTail::new(path).poll() {
            Ok(recs) => out.extend(recs),
            Err(err) => errors.push(err),
        }
    }
    (out, errors)
}

/// Paths of the tracer's dumps in `<workdir>/jit/`, sorted.
pub fn turbo_jitdump_files(workdir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(workdir.join(JIT_DUMP_DIR)) else {
        return Vec::new();
    };
    let mut v: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(is_turbo_jitdump_file_name)
        })
        .collect();
    v.sort();
    v
}

/// Whether a `/proc/self/maps` path names memory no readable file holds the
/// code of: anonymous (no path, `[heap]`, `[anon:..]`), or a W^X JIT's view
/// whose backing file is a memfd, `/dev/zero`, shm, or a `(deleted)` file.
pub fn is_jit_backing(path: &str) -> bool {
    !path.starts_with('/')
        || path.starts_with("/memfd:")
        || path.starts_with("/dev/zero")
        || path.starts_with("/dev/shm/")
        || path.starts_with("/SYSV")
        || path.ends_with(" (deleted)")
}

// ---------------------------------------------------------------------------
// Names the guest program publishes for its generated code.
// ---------------------------------------------------------------------------

/// Parse a perf map (`/tmp/perf-<pid>.map`): lines `START SIZE name`, START
/// and SIZE in hex with or without `0x`. Malformed lines are skipped.
pub fn parse_perf_map(text: &str) -> Vec<JitSymbol> {
    let hex = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok();
    text.lines()
        .filter_map(|line| {
            let mut f = line.trim().splitn(3, char::is_whitespace);
            let start = hex(f.next()?)?;
            let size = hex(f.next()?.trim())?;
            let name = f.next()?.trim();
            (!name.is_empty() && size > 0).then(|| JitSymbol {
                start,
                end: start.saturating_add(size),
                name: name.to_owned(),
            })
        })
        .collect()
}

/// A named range of generated code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JitSymbol {
    pub start: u64,
    pub end: u64,
    pub name: String,
}

/// Name of the perf map a process `pid` writes (perf's convention).
pub fn perf_map_path(pid: u32) -> PathBuf {
    PathBuf::from(format!("/tmp/perf-{pid}.map"))
}

/// Whether a mapped file is a JIT's jitdump marker (`.../jit-<pid>.dump`,
/// which perf's protocol requires the JIT to mmap with `PROT_EXEC`).
pub fn is_guest_jitdump_path(path: &str) -> bool {
    Path::new(path)
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.strip_prefix("jit-")?.strip_suffix(".dump"))
        .is_some_and(|pid| !pid.is_empty() && pid.bytes().all(|b| b.is_ascii_digit()))
}

/// Names for generated code, from what the guest JIT itself publishes: its
/// perf map and any jitdump files it writes. Every lookup first reads what
/// the files gained since the last (a `stat` each when nothing changed): the
/// JIT registers code before running it, so the name is there by the time
/// QEMU translates it. Later registrations win, so an address reused for new
/// code takes the newest name.
#[derive(Debug)]
pub struct JitNamer {
    perf_map: PathBuf,
    perf_map_len: u64,
    perf_syms: Vec<JitSymbol>,
    /// Guest jitdumps, with each file's length when last polled.
    dumps: Vec<(JitDumpTail, u64)>,
    dump_syms: Vec<JitSymbol>,
}

impl JitNamer {
    pub fn new(perf_map: PathBuf) -> Self {
        Self {
            perf_map,
            perf_map_len: 0,
            perf_syms: Vec::new(),
            dumps: Vec::new(),
            dump_syms: Vec::new(),
        }
    }

    /// Also read names from the guest jitdump at `path` (idempotent).
    pub fn add_jitdump(&mut self, path: PathBuf) {
        if !self.dumps.iter().any(|(d, _)| d.path() == path) {
            self.dumps.push((JitDumpTail::new(path), u64::MAX));
        }
    }

    pub fn jitdump_paths(&self) -> impl Iterator<Item = &Path> {
        self.dumps.iter().map(|(d, _)| d.path())
    }

    pub fn perf_map_path(&self) -> &Path {
        &self.perf_map
    }

    fn find(&self, pc: u64) -> Option<&str> {
        let hit = |s: &&JitSymbol| s.start <= pc && pc < s.end;
        // jitdump names are the more precise source (they come with the code).
        self.dump_syms
            .iter()
            .rev()
            .find(hit)
            .or_else(|| self.perf_syms.iter().rev().find(hit))
            .map(|s| s.name.as_str())
    }

    fn refresh(&mut self) {
        if let Ok(meta) = std::fs::metadata(&self.perf_map) {
            if meta.len() != self.perf_map_len {
                if let Ok(text) = std::fs::read_to_string(&self.perf_map) {
                    self.perf_map_len = text.len() as u64;
                    self.perf_syms = parse_perf_map(&text);
                }
            }
        }
        for (d, seen_len) in &mut self.dumps {
            let Ok(len) = std::fs::metadata(d.path()).map(|m| m.len()) else {
                continue;
            };
            if len == *seen_len {
                continue;
            }
            *seen_len = len;
            // A guest dump that cannot be parsed just names nothing.
            if let Ok(recs) = d.poll() {
                self.dump_syms.extend(recs.into_iter().map(|r| JitSymbol {
                    start: r.addr,
                    end: r.addr + r.code.len() as u64,
                    name: r.name,
                }));
            }
        }
    }

    /// The guest's name for the code at `pc`, if it published one.
    pub fn lookup(&mut self, pc: u64) -> Option<String> {
        self.refresh();
        self.find(pc).map(str::to_owned)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jitdump_round_trips_and_is_laid_out_per_spec() {
        let c = JitCode {
            addr: 0x7fff_0000,
            index: 42,
            name: "jit_0x7fff0000".into(),
            code: vec![0xb3, 0x82, 0xa2, 0x00, 0x13, 0x05, 0xf5, 0xff],
        };
        let b = encode_jitdump(&c, 7, 8, 99);
        assert_eq!(&b[0..4], b"DTiJ", "magic 'JiTD' in little-endian");
        assert_eq!(u32_at(&b, 8), Some(40));
        let rec_size = u32_at(&b, 44).unwrap() as usize;
        assert_eq!(40 + rec_size, b.len());
        assert_eq!(decode_jitdump(&b).unwrap(), vec![c.clone()]);
        assert_eq!(c.bytes_at(0x7fff_0004, 4), Some(&c.code[4..8]));
        assert_eq!(c.bytes_at(0x7fff_0006, 4), None);
    }

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("jitdump_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn rec(addr: u64, index: u64, name: &str, n: usize) -> JitCode {
        JitCode {
            addr,
            index,
            name: name.into(),
            code: vec![0x13; n],
        }
    }

    #[test]
    fn one_file_per_process_holds_every_record() {
        let dir = tmpdir("dir");
        let mut w = JitDumpWriter::create(&dir, 77).unwrap();
        assert!(w.path().ends_with("jit/turbo-jit-77.dump"));
        let (a, b) = (rec(0x1000, 3, "a", 4), rec(0x1000, 9, "b", 8));
        w.append(&a, 1).unwrap();
        w.append(&b, 1).unwrap();
        assert_eq!(read_jitdump_dir(&dir), (vec![a, b], vec![]));
        reset_jit_dir(&dir).unwrap();
        assert_eq!(read_jitdump_dir(&dir), (vec![], vec![]));
        reset_jit_dir(&dir).unwrap(); // already gone: still fine
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn tail_returns_only_new_complete_records() {
        let dir = tmpdir("tail");
        let path = dir.join("d.dump");
        let a = encode_code_load(&rec(0x10, 1, "a", 4), 1, 1, 0);
        let b = encode_code_load(&rec(0x20, 2, "b", 4), 1, 1, 0);
        let mut t = JitDumpTail::new(path.clone());
        assert_eq!(t.poll().unwrap(), vec![], "missing file reads as empty");
        let mut bytes = encode_header(1, 0);
        bytes.extend(&a);
        bytes.extend(&b[..b.len() - 3]); // b still being written
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(t.poll().unwrap(), vec![rec(0x10, 1, "a", 4)]);
        bytes.extend(&b[b.len() - 3..]);
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(t.poll().unwrap(), vec![rec(0x20, 2, "b", 4)]);
        assert_eq!(t.poll().unwrap(), vec![]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn perf_map_lines_parse_with_and_without_0x() {
        let syms = parse_perf_map(
            "7f00 40 jit:brgemm kernel <f32>\n0x8000 0x10 stub\nbogus\n9000 0 empty\n",
        );
        assert_eq!(
            syms,
            vec![
                JitSymbol {
                    start: 0x7f00,
                    end: 0x7f40,
                    name: "jit:brgemm kernel <f32>".into()
                },
                JitSymbol {
                    start: 0x8000,
                    end: 0x8010,
                    name: "stub".into()
                },
            ]
        );
    }

    #[test]
    fn guest_jitdump_marker_paths_are_recognised() {
        assert!(is_guest_jitdump_path(
            "/root/.debug/jit/x.123/jit-4242.dump"
        ));
        assert!(!is_guest_jitdump_path("/tmp/jit-.dump"));
        assert!(!is_guest_jitdump_path("/w/jit/turbo-jit-4242.dump"));
    }

    /// Names come from the guest's files as they grow; a jitdump name beats a
    /// perf map one, and the newest registration of an address wins.
    #[test]
    fn namer_follows_the_guest_files_as_they_grow() {
        let dir = tmpdir("namer");
        let map = dir.join("perf-1.map");
        let mut n = JitNamer::new(map.clone());
        assert_eq!(n.lookup(0x1000), None);
        std::fs::write(&map, "1000 100 first\n").unwrap();
        assert_eq!(n.lookup(0x1010).as_deref(), Some("first"));
        std::fs::write(&map, "1000 100 first\n1000 100 second\n").unwrap();
        // A hit must not hide a newer registration of the same address.
        assert_eq!(n.lookup(0x1010).as_deref(), Some("second"));
        let dump = dir.join("jit-1.dump");
        let mut bytes = encode_header(1, 0);
        bytes.extend(encode_code_load(&rec(0x1000, 0, "from_dump", 8), 1, 1, 0));
        std::fs::write(&dump, bytes).unwrap();
        n.add_jitdump(dump.clone());
        n.add_jitdump(dump);
        assert_eq!(n.jitdump_paths().count(), 1);
        assert_eq!(n.lookup(0x1004).as_deref(), Some("from_dump"));
        assert_eq!(n.lookup(0x1010).as_deref(), Some("second"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
    #[test]
    fn jit_memory_is_told_from_file_backed_code() {
        for jit in [
            "",
            "[heap]",
            "[anon:jit]",
            "/memfd:jit (deleted)",
            "/dev/zero (deleted)",
            "/dev/shm/x",
            "/SYSV00000000 (deleted)",
            "/tmp/old.so (deleted)",
        ] {
            assert!(is_jit_backing(jit), "{jit:?}");
        }
        for file in ["/usr/lib/libc.so.6", "/tmp/prog"] {
            assert!(!is_jit_backing(file), "{file:?}");
        }
    }
}
