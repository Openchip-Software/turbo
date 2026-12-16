//! Guest code the program image does not hold (JIT buffers, anonymous
//! executable mappings), dumped to disk in the Linux perf **jitdump** format.
//!
//! The vDSO twin: the consumer has no guest-memory access, so the tracer
//! writes what QEMU translated from anonymous memory to
//! `<workdir>/jit/jit_0x<start>_0x<end>_<id>.jitdump`, one file per translated
//! block, and the consumer decodes from it when a block's dictionary entry
//! brought no bytes of its own.
//!
//! Each file is a complete jitdump (see `tools/perf/Documentation/jitdump-specification.txt`
//! in the Linux tree): the 40-byte file header, then one `JIT_CODE_LOAD`
//! record whose `code_index` is the block's BBT dictionary ID -- that is what
//! keeps two versions of code at one address apart -- and whose `vma` and
//! `code_addr` are the guest address. `pid`/`tid` are the QEMU process', which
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

/// File name for block `index` covering `[start, end)`.
pub fn jitdump_file_name(start: u64, end: u64, index: u64) -> String {
    format!("jit_{start:#x}_{end:#x}_{index}.jitdump")
}

/// Serialize `code` as a one-record jitdump file.
pub fn encode_jitdump(code: &JitCode, pid: u32, tid: u32, timestamp: u64) -> Vec<u8> {
    let name_len = code.name.len() as u32 + 1;
    let rec_size = RECORD_HEADER_BYTES + CODE_LOAD_FIXED_BYTES + name_len + code.code.len() as u32;
    let mut out = Vec::with_capacity((FILE_HEADER_BYTES + rec_size) as usize);
    // File header.
    out.extend_from_slice(&JITDUMP_MAGIC.to_le_bytes());
    out.extend_from_slice(&JITDUMP_VERSION.to_le_bytes());
    out.extend_from_slice(&FILE_HEADER_BYTES.to_le_bytes());
    out.extend_from_slice(&EM_RISCV.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // pad1
    out.extend_from_slice(&pid.to_le_bytes());
    out.extend_from_slice(&timestamp.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // flags
                                                // JIT_CODE_LOAD.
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

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}
fn u64_at(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(at..at + 8)?.try_into().ok()?))
}

/// Parse every `JIT_CODE_LOAD` record of a jitdump file. Other record types
/// are skipped; a truncated tail ends the walk (a file still being written).
pub fn decode_jitdump(bytes: &[u8]) -> Result<Vec<JitCode>, String> {
    if u32_at(bytes, 0) != Some(JITDUMP_MAGIC) {
        return Err("not a little-endian jitdump file (bad magic)".into());
    }
    if u32_at(bytes, 12) != Some(EM_RISCV) {
        return Err(format!(
            "jitdump for e_machine {:?}, not RISC-V",
            u32_at(bytes, 12)
        ));
    }
    let mut at = u32_at(bytes, 8).ok_or("truncated jitdump header")? as usize;
    let mut out = Vec::new();
    while let (Some(id), Some(size)) = (u32_at(bytes, at), u32_at(bytes, at + 4)) {
        let size = size as usize;
        let Some(rec) = bytes.get(at..at + size) else {
            break;
        };
        if size < RECORD_HEADER_BYTES as usize {
            return Err(format!("jitdump record at {at} claims {size} bytes"));
        }
        if id == JIT_CODE_LOAD {
            let f = RECORD_HEADER_BYTES as usize;
            let bad = || format!("malformed JIT_CODE_LOAD record at offset {at}");
            let addr = u64_at(rec, f + 16).ok_or_else(bad)?;
            let code_size = u64_at(rec, f + 24).ok_or_else(bad)? as usize;
            let index = u64_at(rec, f + 32).ok_or_else(bad)?;
            let name_at = f + CODE_LOAD_FIXED_BYTES as usize;
            let nul = rec[name_at..]
                .iter()
                .position(|&b| b == 0)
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
    Ok(out)
}

/// Write `code` to `<workdir>/jit/` under its [`jitdump_file_name`]. Written
/// to a temporary name and renamed, so a consumer tailing the run never reads
/// a partial file.
pub fn write_jitdump(
    workdir: &Path,
    code: &JitCode,
    pid: u32,
    tid: u32,
) -> std::io::Result<PathBuf> {
    let dir = workdir.join(JIT_DUMP_DIR);
    std::fs::create_dir_all(&dir)?;
    let end = code.addr + code.code.len() as u64;
    let path = dir.join(jitdump_file_name(code.addr, end, code.index));
    let tmp = path.with_extension("jitdump.tmp");
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    std::fs::write(&tmp, encode_jitdump(code, pid, tid, ts))?;
    std::fs::rename(&tmp, &path)?;
    Ok(path)
}

/// Every code record in `<workdir>/jit/*.jitdump`, plus one message per file
/// that could not be read or parsed (skipped). A missing directory is empty.
pub fn read_jitdump_dir(workdir: &Path) -> (Vec<JitCode>, Vec<String>) {
    let mut out = Vec::new();
    let mut errors = Vec::new();
    let Ok(entries) = std::fs::read_dir(workdir.join(JIT_DUMP_DIR)) else {
        return (out, errors);
    };
    for e in entries.flatten() {
        let path = e.path();
        if path.extension().and_then(|x| x.to_str()) != Some("jitdump") {
            continue;
        }
        match std::fs::read(&path)
            .map_err(|e| e.to_string())
            .and_then(|b| decode_jitdump(&b))
        {
            Ok(recs) => out.extend(recs),
            Err(err) => errors.push(format!("jitdump {}: {err}", path.display())),
        }
    }
    (out, errors)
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

    #[test]
    fn dir_round_trip() {
        let dir = std::env::temp_dir().join(format!("jitdump_test_{}", std::process::id()));
        let c = JitCode {
            addr: 0x1000,
            index: 3,
            name: "x".into(),
            code: vec![0x13, 0, 0, 0],
        };
        let p = write_jitdump(&dir, &c, 1, 1).unwrap();
        assert!(p.ends_with("jit/jit_0x1000_0x1004_3.jitdump"), "{p:?}");
        assert_eq!(read_jitdump_dir(&dir), (vec![c], vec![]));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
