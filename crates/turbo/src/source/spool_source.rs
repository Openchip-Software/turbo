//! The one [`TraceSource`] over a hart spool, parameterised by what produces it.
//!
//! The live QEMU path and the offline `process` path used to be two separate
//! source implementations with two record-log decoders and two notions of
//! "finished". They are the same thing: tail a directory of per-hart record
//! logs until no more bytes can arrive. Only two things actually differ, and
//! both are now traits:
//!
//! * [`Producer`] — can more bytes still be appended? (a running QEMU child vs
//!   a directory that is already complete)
//! * [`MemoryMapProvider`] — where the address layout comes from (the prepared
//!   QEMU run vs the `turbo_metadata.json` side files on disk)
//!
//! Everything else — discovery, framing, bounded pumping, multi-hart
//! interleaving, the memory-map-before-trace-data handshake — is shared.

use std::collections::HashSet;
use std::path::PathBuf;
use std::time::Instant;

use turbo_tracer_shared::RunId;

use crate::source::hart_spool::HartSpool;
use crate::source::qemu::qemu_runner::{log_qemu_exit, PreparedQemuRun, QemuRunner};
use crate::source::qemu::{qemu_failure_message, MemoryMap};
use crate::source::{TraceData, TraceSource};
use crate::RerfError;

/// What decides whether more trace bytes can still arrive.
pub(crate) trait Producer {
    /// `Ok(true)` once nothing further will be written to the spool.
    fn finished(&mut self) -> Result<bool, RerfError>;
    /// Human-readable name for log messages.
    fn describe(&self) -> &'static str;
    /// Called when the consumer stops before the producer finished (decode
    /// error, enrichment failure, early return). Default: nothing to do.
    fn abandon(&mut self) {}
}

/// Where the run's address layout comes from.
pub(crate) trait MemoryMapProvider {
    /// `Ok(Some(map))` once available, `Ok(None)` while it may still show up.
    ///
    /// `producer_finished` distinguishes the two cases: while the producer runs,
    /// a failure just means "not written yet", but once it has finished the map
    /// must be there or the run cannot be processed at all.
    fn try_build(&mut self, producer_finished: bool) -> Result<Option<MemoryMap>, RerfError>;
}

/// A running QEMU child process.
pub(crate) struct QemuChild {
    child: std::process::Child,
    start: Instant,
    workdir: PathBuf,
    exit_logged: bool,
}

impl Producer for QemuChild {
    fn finished(&mut self) -> Result<bool, RerfError> {
        if self.exit_logged {
            return Ok(true);
        }
        match self.child.try_wait() {
            Ok(Some(status)) => {
                self.exit_logged = true;
                log_qemu_exit(self.start.elapsed().as_secs_f32(), &status);
                if !status.success() {
                    return Err(RerfError::trace_decoding_failed(qemu_failure_message(
                        &status,
                        &self.workdir,
                    )));
                }
                Ok(true)
            }
            Ok(None) => Ok(false),
            Err(e) => Err(RerfError::trace_decoding_failed(format!(
                "Failed to poll QEMU child process: {}",
                e
            ))),
        }
    }

    fn describe(&self) -> &'static str {
        "live QEMU"
    }

    /// Kill the child, so no orphaned QEMU keeps writing to a spool nobody reads.
    fn abandon(&mut self) {
        log::warn!("consumer stopped before QEMU exited; killing child process");
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// A spool that is already complete: nothing can be appended.
pub(crate) struct AlreadyFinished;

impl Producer for AlreadyFinished {
    fn finished(&mut self) -> Result<bool, RerfError> {
        Ok(true)
    }
    fn describe(&self) -> &'static str {
        "recorded spool"
    }
}

/// Memory map built from a prepared QEMU run's plugin output.
pub(crate) struct QemuPreparedMap {
    prepared: PreparedQemuRun,
}

impl MemoryMapProvider for QemuPreparedMap {
    fn try_build(&mut self, producer_finished: bool) -> Result<Option<MemoryMap>, RerfError> {
        // `build_memory_map(require_all_needed)`: while QEMU runs, insist every
        // needed side file is present (a partial map would resolve PCs against
        // the wrong bases); once it has exited, take what is there.
        match self.prepared.build_memory_map(!producer_finished) {
            Ok(map) => Ok(Some(map)),
            Err(err) if producer_finished => Err(RerfError::metadata_init_failed(format!(
                "No MemoryMap available after QEMU exit: {}. This likely means QEMU failed to run.",
                err
            ))),
            // Still running: the plugin has not written the map yet.
            Err(_) => Ok(None),
        }
    }
}

/// Memory map recovered from the `turbo_metadata.json` + `vdso_mem.dump` side
/// files a prior `record`/`run` wrote next to the trace logs.
pub(crate) struct RecordedDirMap {
    binary: PathBuf,
    dir: PathBuf,
    loader: PathBuf,
    /// Whether the "could not recover it" warning has been emitted.
    warned: bool,
}

impl RecordedDirMap {
    /// `loader` is the guest sysroot (`loader_path`, QEMU's `-L`) that the
    /// recorded shared-library paths are resolved under.
    pub(crate) fn new(binary: PathBuf, dir: PathBuf, loader: PathBuf) -> Self {
        Self {
            binary,
            dir,
            loader,
            warned: false,
        }
    }
}

impl MemoryMapProvider for RecordedDirMap {
    fn try_build(&mut self, _producer_finished: bool) -> Result<Option<MemoryMap>, RerfError> {
        // No run of its own, so nothing to check the recording against: `None`
        // for run_id (skip the staleness check) and `None` for VLEN.
        // `resolve_trace_format` is what compares this recording's VLEN with the
        // invocation's configured one. `require_all_needed` is false: the guest
        // has already exited, so there is nothing left to wait for.
        match MemoryMap::from_qemu_output(&self.binary, &self.dir, &self.loader, None, None, false)
        {
            Ok(map) => {
                log::info!(
                    "Recovered memory-map info from {} in {:?}: {} object(s)",
                    turbo_tracer_shared::TURBO_METADATA_FILE,
                    self.dir,
                    map.objects.len(),
                );
                Ok(Some(map))
            }
            Err(e) => {
                if !self.warned {
                    self.warned = true;
                    log::warn!(
                        "dynamically-linked/shared library and VDSO info could not be recovered \
                         for {:?} ({e:#}). If 'AddressNotCovered' errors occur, it is likely due \
                         to this.",
                        self.dir
                    );
                }
                // No map, but the trace is still decodable against the main
                // binary alone. Hand back the legacy no-dynamic-info sentinel by
                // reporting "none available"; SpoolSource emits the sentinel.
                Ok(None)
            }
        }
    }
}

/// A hart spool as a pull-based [`TraceSource`].
pub(crate) struct SpoolSource<P: Producer, M: MemoryMapProvider> {
    spool: HartSpool,
    producer: P,
    map: M,
    memory_map_sent: bool,
    /// The run the memory map describes, once one has been built: the reference
    /// every record log's header run id is checked against (see
    /// [`HartSpool::verify_run_ids`]). `None` until a map has been built, for a
    /// run with no map at all, and for a map whose metadata carried no run id
    /// -- all three mean the same thing to the check, which then falls back to
    /// comparing the logs against each other.
    expected_run_id: Option<RunId>,
    /// Emitted instead of a real map when none can be recovered, so the
    /// consumer's startup handshake can still initialise `ElfMetadata`.
    fall_back_to_metadata_sentinel: bool,
    /// The metadata generation of the map the consumer holds: the startup map
    /// plus every update sent since. A batch stamped newer than this is held
    /// back until the map catches up (see [`Self::release`]).
    applied_generation: u64,
    /// Every `(host path, base)` the consumer has been told about, so a
    /// refreshed map only sends what is new.
    sent_objects: HashSet<(PathBuf, u64)>,
    /// Pumped trace batches not yet handed on, in pump order. Normally drained
    /// on the poll that pumped them; it only carries over a poll when a batch
    /// is newer than any map the source could build.
    held: Vec<TraceData>,
    finished: bool,
}

impl<P: Producer, M: MemoryMapProvider> SpoolSource<P, M> {
    fn new(spool: HartSpool, producer: P, map: M, allow_sentinel: bool) -> Self {
        Self {
            spool,
            producer,
            map,
            memory_map_sent: false,
            expected_run_id: None,
            fall_back_to_metadata_sentinel: allow_sentinel,
            applied_generation: 0,
            sent_objects: HashSet::new(),
            held: Vec::new(),
            finished: false,
        }
    }

    /// Emit `MemoryMapReady` (or `NoMemoryMap`) as soon as the layout is known.
    /// Always precedes any Trace message.
    fn ensure_memory_map(
        &mut self,
        out: &mut Vec<TraceData>,
        producer_finished: bool,
    ) -> Result<(), RerfError> {
        if self.memory_map_sent {
            return Ok(());
        }
        match self.map.try_build(producer_finished)? {
            Some(map) => {
                log::info!(
                    "Sending {} MemoryMap: main base 0x{:x}, {} object(s)",
                    if producer_finished { "final" } else { "live" },
                    map.main_binary_base,
                    map.objects.len(),
                );
                // Kept before the map is handed over: it is the reference for
                // every log's run-id check below.
                self.expected_run_id = map.run_id;
                self.applied_generation = map.generation;
                self.sent_objects = map
                    .objects
                    .iter()
                    .map(|o| (o.path.clone(), o.base_address))
                    .collect();
                out.push(TraceData::MemoryMapReady(map));
                self.memory_map_sent = true;
            }
            None if producer_finished && self.fall_back_to_metadata_sentinel => {
                out.push(TraceData::NoMemoryMap);
                // There is no map to refresh: decode everything against the
                // main binary, as before generations existed.
                self.applied_generation = u64::MAX;
                self.memory_map_sent = true;
            }
            // Producer still running: not written yet, try again next poll.
            None => {}
        }
        Ok(())
    }

    /// Hand held batches on, each only once the consumer's map is new enough
    /// for it, refreshing the map (and emitting a [`TraceData::MemoryMapUpdate`]
    /// ahead of the batches) when one is newer than the map last sent.
    ///
    /// Re-reading the metadata *after* the batch was read is what makes this
    /// race-free: the producer publishes a generation only once its metadata
    /// is on disk, and stamps batches afterwards, so the file on disk is at
    /// least as new as any batch already read from the spool.
    fn release(
        &mut self,
        out: &mut Vec<TraceData>,
        producer_finished: bool,
    ) -> Result<(), RerfError> {
        let needed = self.held.iter().map(batch_generation).max().unwrap_or(0);
        if needed > self.applied_generation {
            self.refresh_map(out, producer_finished)?;
        }

        let ready = self
            .held
            .iter()
            .position(|d| batch_generation(d) > self.applied_generation)
            .unwrap_or(self.held.len());
        out.extend(self.held.drain(..ready));

        if let Some(blocked) = self.held.first() {
            let wanted = batch_generation(blocked);
            if producer_finished {
                // The metadata is final and still older than a batch claims to
                // need: the producer broke its own ordering contract, or the
                // file was replaced. Decoding on would attribute that batch's
                // PCs to the wrong objects (or none), so stop here.
                return Err(RerfError::trace_decoding_failed(format!(
                    "a trace batch needs memory-map generation {wanted}, but the final \
                     metadata in {} is only at generation {}; the recording is inconsistent \
                     (was {} replaced or edited?)",
                    self.spool.dir().display(),
                    self.applied_generation,
                    turbo_tracer_shared::TURBO_METADATA_FILE,
                )));
            }
            log::debug!(
                "holding {} batch(es) until metadata reaches generation {wanted} (have {})",
                self.held.len(),
                self.applied_generation
            );
        }
        Ok(())
    }

    /// Rebuild the map from the metadata on disk and send what is new.
    fn refresh_map(
        &mut self,
        out: &mut Vec<TraceData>,
        producer_finished: bool,
    ) -> Result<(), RerfError> {
        let Some(map) = self.map.try_build(producer_finished)? else {
            return Ok(());
        };
        if map.generation <= self.applied_generation {
            return Ok(());
        }
        let added: Vec<_> = map
            .objects
            .into_iter()
            .filter(|o| self.sent_objects.insert((o.path.clone(), o.base_address)))
            .collect();
        log::info!(
            "memory map generation {} -> {}: {} new object(s)",
            self.applied_generation,
            map.generation,
            added.len()
        );
        self.applied_generation = map.generation;
        out.push(TraceData::MemoryMapUpdate {
            generation: map.generation,
            added,
        });
        Ok(())
    }
}

/// The map generation a message needs before it can be decoded: a trace
/// batch's stamp, and nothing for anything else.
fn batch_generation(data: &TraceData) -> u64 {
    match data {
        TraceData::Trace { map_generation, .. } => *map_generation,
        _ => 0,
    }
}

impl<P: Producer, M: MemoryMapProvider> TraceSource for SpoolSource<P, M> {
    fn integrity(&self) -> crate::common::TraceIntegrity {
        self.spool.integrity()
    }

    fn poll(&mut self, out: &mut Vec<TraceData>) -> Result<bool, RerfError> {
        if self.finished {
            return Ok(false);
        }

        // Check the producer BEFORE pumping, so the pump below is guaranteed to
        // observe every record written before it finished. The other order could
        // see "still running", pump, and then have the producer append its last
        // records after the final pass had already happened.
        let producer_finished = match self.producer.finished() {
            Ok(f) => f,
            Err(e) => {
                // A failed producer is terminal; don't keep polling it.
                self.finished = true;
                return Err(e);
            }
        };

        self.ensure_memory_map(out, producer_finished)?;
        let more_available = if self.memory_map_sent {
            // Pumped into `held`, not `out`: a batch may need a newer map
            // than the consumer has, and must not overtake the update.
            let more = self.spool.pump(&mut self.held);
            self.release(out, producer_finished)?;
            more
        } else {
            false
        };

        // Every log that has revealed its header is checked against the run the
        // map describes. Done on each pump rather than once, because harts
        // appear as the guest spawns threads: a log adopted on pump 40 must be
        // checked too. Faults are terminal, so re-checking costs a comparison.
        self.spool.verify_run_ids(self.expected_run_id);

        // A structurally broken log ends the run, and does so as soon as the
        // break is reached rather than after enriching whatever preceded it.
        //
        // These faults all mean LOST TRACE DATA: a bad magic header (the file
        // is not a turbo record log), a record that will not decode (the rest
        // of that log is unreachable, since the framing walk cannot resynchronise
        // past it), or a log that cannot be read at all. Reporting a profile
        // built from the surviving prefix would be a partial answer presented
        // as a whole one -- silently, since the numbers look plausible. A
        // truncated *tail* is a different case and is deliberately NOT here:
        // see `HartSpool::warn_unfinished`.
        if let Some((hart, reason)) = self.spool.fault() {
            let err = RerfError::trace_decoding_failed(format!(
                "hart {hart} record log is unusable: {reason}"
            ));
            self.finished = true;
            return Err(err);
        }

        // Only finish when the producer is done AND every reader has handed over
        // everything it has. Bounded pumping means producer-exit alone is not
        // enough: a large recorded spool takes many passes to drain, and
        // stopping at exit would silently truncate the trace.
        if producer_finished && !more_available && self.held.is_empty() && self.spool.all_spent() {
            self.spool.warn_unfinished();
            let excluded = self.spool.excluded_harts();
            if !excluded.is_empty() {
                log::warn!(
                    "{} hart(s) present in the recording but NOT processed, due to {}: {:?}",
                    excluded.len(),
                    self.spool.exclusion_reason(),
                    excluded
                );
            }
            log::info!(
                "{} drained: {} hart(s), {} messages, {} bytes",
                self.producer.describe(),
                self.spool.hart_count(),
                self.spool.message_count(),
                self.spool.total_bytes()
            );
            self.finished = true;
            return Ok(false);
        }

        // A finished producer whose spool has no logs at all: nothing will ever
        // arrive, so report exhaustion rather than spinning. The consumer turns
        // this into a clear "QEMU produced no trace" error.
        if producer_finished && self.spool.is_empty() {
            log::error!(
                "no turbo_trace_vcpu<N>.bin record logs found in {}",
                self.spool.dir().display()
            );
            self.finished = true;
            return Ok(false);
        }

        Ok(true)
    }
}

impl<P: Producer, M: MemoryMapProvider> Drop for SpoolSource<P, M> {
    /// If the workflow bails out early (decode error, enrichment failure), tell
    /// the producer to stop rather than leaving it writing to an unread spool.
    fn drop(&mut self) {
        if !self.finished {
            self.producer.abandon();
        }
    }
}

/// Spawn QEMU and tail its spool live, so decode/enrich overlaps execution.
pub(crate) fn live_qemu(
    qemu_runner: &QemuRunner,
    binary_path: &str,
    binary_args: &[String],
    hart_filter: Option<Vec<u32>>,
) -> Result<SpoolSource<QemuChild, QemuPreparedMap>, String> {
    let prog_args_refs: Vec<&str> = binary_args.iter().map(|s| s.as_str()).collect();
    let prepared = qemu_runner
        .prepare_run(binary_path, &prog_args_refs, None)
        .map_err(|err| format!("Failed to prepare QEMU run: {}", err))?;

    let workdir = prepared.working_directory.clone();

    log::info!(
        "Starting QEMU with binary {}, tailing record logs in {}",
        binary_path,
        workdir.display()
    );

    let child = qemu_runner
        .spawn_prepared(&prepared)
        .map_err(|err| format!("Failed to spawn QEMU: {}", err))?;

    log::info!("Tailing QEMU spool live while QEMU runs...");

    Ok(SpoolSource::new(
        HartSpool::new(workdir.clone(), hart_filter),
        QemuChild {
            child,
            start: Instant::now(),
            workdir,
            exit_logged: false,
        },
        QemuPreparedMap { prepared },
        // The live path has the prepared run to build a real map from; falling
        // back to "no dynamic info" would silently mis-resolve shared-lib PCs.
        false,
    ))
}

/// Read an already-recorded spool directory: every hart, no waiting.
pub(crate) fn recorded_dir(
    dir: PathBuf,
    binary: PathBuf,
    hart_filter: Option<Vec<u32>>,
    loader: PathBuf,
) -> SpoolSource<AlreadyFinished, RecordedDirMap> {
    SpoolSource::new(
        HartSpool::new(dir.clone(), hart_filter),
        AlreadyFinished,
        RecordedDirMap::new(binary, dir, loader),
        // Offline: a trace moved away from its side files still decodes
        // against the main binary, with a warning.
        true,
    )
}

/// Read one explicitly-named record log. Its siblings are reported but not read.
pub(crate) fn recorded_single_log(
    path: &std::path::Path,
    hart_id: u32,
    binary: PathBuf,
    loader: PathBuf,
) -> SpoolSource<AlreadyFinished, RecordedDirMap> {
    let spool = HartSpool::single_log(path, hart_id);
    let dir = spool.dir().to_path_buf();
    SpoolSource::new(
        spool,
        AlreadyFinished,
        RecordedDirMap::new(binary, dir, loader),
        true,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::qemu::memory_map::ObjectMapping;
    use std::cell::{Cell, RefCell};
    use std::collections::VecDeque;
    use std::path::Path;
    use std::rc::Rc;
    use turbo_tracer_shared::{BatchExtrasRef, RecordLogWriter};

    /// A producer whose "finished" flag the test flips.
    struct FakeProducer(Rc<Cell<bool>>);

    impl Producer for FakeProducer {
        fn finished(&mut self) -> Result<bool, RerfError> {
            Ok(self.0.get())
        }
        fn describe(&self) -> &'static str {
            "fake producer"
        }
    }

    /// One answer of a [`ScriptedMap`]: `(generation, object bases)`.
    type MapStep = (u64, Vec<u64>);

    /// Answers `try_build` from a script: each call takes the next step, and
    /// the last one repeats. Stands in for the metadata file as the producer
    /// keeps rewriting it.
    struct ScriptedMap(Rc<RefCell<VecDeque<MapStep>>>);

    impl MemoryMapProvider for ScriptedMap {
        fn try_build(&mut self, _finished: bool) -> Result<Option<MemoryMap>, RerfError> {
            let mut script = self.0.borrow_mut();
            let (generation, bases) = if script.len() > 1 {
                script.pop_front().unwrap()
            } else {
                script.front().cloned().unwrap()
            };
            Ok(Some(MemoryMap {
                run_id: None,
                main_binary_base: 0,
                objects: bases.into_iter().map(object).collect(),
                generation,
            }))
        }
    }

    fn object(base: u64) -> ObjectMapping {
        ObjectMapping {
            path: PathBuf::from(format!("/lib/lib{base:x}.so")),
            base_address: base,
        }
    }

    fn tmp_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("turbo_spool_source_{name}"));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// One hart's log, one batch per entry of `generations`, stamped with it.
    fn write_log(dir: &Path, generations: &[u64], done: bool) {
        let path = dir.join(turbo_tracer_shared::get_turbo_trace_bin_for_vcpu(0));
        let mut w = RecordLogWriter::create(&path, None).unwrap();
        for (i, &map_generation) in generations.iter().enumerate() {
            let extras = BatchExtrasRef {
                roi_markers: &[],
                map_generation,
            };
            w.append_batch(&[i as u8; 8], extras).unwrap();
        }
        if done {
            w.finish().unwrap();
        } else {
            w.flush().unwrap();
        }
    }

    fn source(
        dir: &Path,
        script: &[MapStep],
        finished: bool,
    ) -> (SpoolSource<FakeProducer, ScriptedMap>, Rc<Cell<bool>>) {
        let flag = Rc::new(Cell::new(finished));
        let map = ScriptedMap(Rc::new(RefCell::new(script.iter().cloned().collect())));
        let src = SpoolSource::new(
            HartSpool::new(dir.to_path_buf(), None),
            FakeProducer(flag.clone()),
            map,
            false,
        );
        (src, flag)
    }

    fn poll_to_end(src: &mut SpoolSource<FakeProducer, ScriptedMap>) -> Vec<TraceData> {
        let mut out = Vec::new();
        for _ in 0..100 {
            if !src.poll(&mut out).unwrap() {
                return out;
            }
        }
        panic!("source never finished");
    }

    /// The invariant the consumer relies on: walking the stream in order and
    /// applying map messages as they come, no batch ever needs a generation
    /// newer than the map already applied. Returns the batch generations seen.
    fn assert_every_batch_resolvable(stream: &[TraceData]) -> Vec<u64> {
        let mut applied = None;
        let mut batches = Vec::new();
        for (i, msg) in stream.iter().enumerate() {
            match msg {
                TraceData::MemoryMapReady(map) => applied = Some(map.generation),
                TraceData::MemoryMapUpdate { generation, .. } => {
                    assert!(applied.is_some(), "update at {i} before the map");
                    applied = Some(*generation);
                }
                TraceData::NoMemoryMap => applied = Some(u64::MAX),
                TraceData::Trace { map_generation, .. } => {
                    let have = applied.expect("batch before the map");
                    assert!(
                        *map_generation <= have,
                        "batch at {i} needs generation {map_generation}, map is at {have}: {stream:?}"
                    );
                    batches.push(*map_generation);
                }
            }
        }
        batches
    }

    fn added_bases(stream: &[TraceData]) -> Vec<Vec<u64>> {
        stream
            .iter()
            .filter_map(|m| match m {
                TraceData::MemoryMapUpdate { added, .. } => {
                    Some(added.iter().map(|o| o.base_address).collect())
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn an_object_mapped_after_startup_arrives_before_the_batch_that_runs_it() {
        let dir = tmp_dir("update_before_batch");
        write_log(&dir, &[1, 1, 3, 3], true);
        // Startup map at generation 1 (one library); by the time the batches
        // are read the producer has published generation 3 (a dlopen()).
        let (mut src, _) = source(&dir, &[(1, vec![0x1000]), (3, vec![0x1000, 0x2000])], true);

        let stream = poll_to_end(&mut src);

        assert_eq!(assert_every_batch_resolvable(&stream), vec![1, 1, 3, 3]);
        assert_eq!(
            added_bases(&stream),
            vec![vec![0x2000]],
            "only the new object is sent"
        );
    }

    #[test]
    fn a_batch_newer_than_the_metadata_waits_for_it() {
        let dir = tmp_dir("held_until_caught_up");
        write_log(&dir, &[1, 2], false);
        // The live producer is still running and the metadata lags the batch
        // by one poll -- which the producer's ordering rules out, but the
        // consumer must not decode the batch early if it ever happens.
        let script = [(1, vec![]), (1, vec![]), (2, vec![0x3000])];
        let (mut src, finished) = source(&dir, &script, false);

        let mut first = Vec::new();
        assert!(src.poll(&mut first).unwrap());
        assert_eq!(
            assert_every_batch_resolvable(&first),
            vec![1],
            "batch 2 is held"
        );

        finished.set(true);
        let mut rest = first.clone();
        rest.extend(poll_to_end(&mut src));
        assert_eq!(assert_every_batch_resolvable(&rest), vec![1, 2]);
        assert_eq!(added_bases(&rest), vec![vec![0x3000]]);
    }

    #[test]
    fn metadata_still_behind_after_the_producer_exits_is_an_error() {
        let dir = tmp_dir("behind_after_exit");
        write_log(&dir, &[1, 5], true);
        let (mut src, _) = source(&dir, &[(1, vec![])], true);

        let mut out = Vec::new();
        let err = (0..10)
            .find_map(|_| src.poll(&mut out).err())
            .expect("an unresolvable batch must not be silently decoded");
        let msg = err.to_string();
        assert!(
            msg.contains("generation 5") && msg.contains("generation 1"),
            "{msg}"
        );
        assert_eq!(assert_every_batch_resolvable(&out), vec![1]);
    }

    #[test]
    fn a_static_run_with_one_generation_sends_no_updates() {
        let dir = tmp_dir("no_updates");
        write_log(&dir, &[1, 1, 1], true);
        let (mut src, _) = source(&dir, &[(1, vec![])], true);

        let stream = poll_to_end(&mut src);

        assert_eq!(assert_every_batch_resolvable(&stream), vec![1, 1, 1]);
        assert!(added_bases(&stream).is_empty());
    }
}
