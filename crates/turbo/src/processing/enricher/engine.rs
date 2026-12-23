//! Main instruction enrichment orchestrator.
//!
//! The [`Enricher`] is the core of per-hart trace processing. It coordinates:
//! - Instruction decoding and ROI marker detection
//! - Vector length state tracking
//! - Region-of-interest stack management
//! - Statistics accumulation (functions, regions, memory operations)
//! - Optional assembly capture to .asm files
//! - Perfetto trace event emission
//!
//! Each hart maintains its own Enricher instance with independent state.
//! Results from all harts are merged at the end of tracing.

use anyhow::Result;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use turbo_tracer_shared::ime::VtypeFields;
use turbo_tracer_shared::RoiRtMarker;

use crate::common::{Lmul, PerformanceData, RoiInfo};

/// One open ROI begin: `(begin_instr, flame_node)`, carried from the begin
/// marker to the end marker that closes it -- the region's start of the
/// instruction window, and its node in the live flamegraph call tree.
///
/// Deliberately just these two: this is pushed and popped once per ROI
/// enter/exit, so on a hot ROI loop every extra field is a per-event cost.
/// The begin marker's ordinal, PC and kind (and the region's parent id and
/// depth) used to ride along here for the offline `RoiExecution` records, which
/// the streaming builder replaced -- carrying the region *name* alone cost a
/// heap allocation and a memcpy per region entry.
type OpenRoiStart = (u64, crate::processing::roi_flamegraph::FlameNodeIdx);

/// Open ROI begins keyed by region_id. Each entry is a stack, so
/// nested/recursive entries of the same region pair with their matching end.
///
/// `FxHashMap` rather than `std`'s: the key is a small integer probed twice per
/// ROI enter/exit, so SipHash-ing it is pure overhead.
type OpenRoiStarts = rustc_hash::FxHashMap<usize, Vec<OpenRoiStart>>;

use crate::processing::enricher::SharedTrace;
use crate::processing::function_lookup::{ElfResolver, MultiResolver};
use crate::processing::instruction_decoder::{InstructionDecoder, MultiDecoder, RoiMarker};
use crate::processing::{BbtBlock, ElfMetadata};

/// The side-channel inputs a decoded batch carries into the enricher, alongside
/// the trace itself (PCs and VLs, or BBT blocks).
///
/// These share a delivery rule that is easy to get wrong when they are separate
/// positional parameters: a single producer flush window may decode into several
/// batches, but its side-channels are per-window aggregates that must be
/// consumed exactly ONCE. So they ride with the window's first batch and every
/// later batch of that window gets [`EMPTY`](Self::EMPTY). Grouping them makes
/// that one decision on one value (see [`take_once`](Self::take_once)) rather
/// than a tuple of slices that has to be assembled identically at each site.
///
/// Adding a side-channel is then a field here, not a new parameter on
/// [`Enricher::transform_optimized`], [`Enricher::transform_blocks`] and
/// `begin_batch` plus every caller.
#[derive(Debug, Clone, Copy, Default)]
pub struct BatchSideChannels<'a> {
    /// ROI runtime markers delivered with this batch. Appended to the
    /// enricher's persistent per-PC FIFO, which is consumed across batches.
    pub roi_markers: &'a [RoiRtMarker],
}

impl<'a> BatchSideChannels<'a> {
    /// No side-channels: a later batch of a window whose first batch already
    /// consumed them, or a caller (bench, test) that has none.
    pub const EMPTY: Self = Self { roi_markers: &[] };

    /// Yield `self` the first time and [`EMPTY`](Self::EMPTY) thereafter,
    /// flipping `first` as it goes. This is the once-per-window delivery rule;
    /// call it once per batch.
    pub fn take_once(self, first: &mut bool) -> Self {
        if std::mem::replace(first, false) {
            self
        } else {
            Self::EMPTY
        }
    }
}

use super::marker_handler::{MarkerCtx, MarkerHandler};
use super::pc_profile::PcProfile;
use super::region_tracker::RegionTracker;
use super::stats_accumulator::StatsAccumulator;
use super::trace_emitter::TraceEmitter;
use super::vl_tracker::VlTracker;

/// The program image every hart's enricher reads: one decoder and one symbol
/// resolver per executable module.
///
/// Both are immutable once built and identical for every hart, so they are
/// built once per run and shared. Building them per hart cost a full decode
/// table (~26x the module's `.text` size) and a full DWARF parse per hart --
/// which, at up to 8 decode workers, dominated startup and resident memory.
///
/// Held as a pair rather than two independent handles because their module
/// ordering must stay aligned: `decoder.dec[i]` and resolver module `i` are
/// the same module, and only building them in one loop guarantees it.
///
/// A live trace can map more objects after decoding started (`dlopen`, or
/// libraries `ld.so` maps after the first metadata write). A `Modules` never
/// changes; [`with_segments`](Self::with_segments) builds a new one with the
/// new objects *appended*, so every module index and global function index
/// already handed out stays valid, and enrichers switch over with
/// [`Enricher::update_modules`].
pub struct Modules {
    pub decoder: MultiDecoder,
    pub resolver: MultiResolver,
}

impl Modules {
    /// Build one decoder+resolver pair per executable segment (main binary,
    /// each shared library, VDSO).
    ///
    /// Pushing to both lists only when the decoder itself parses successfully
    /// is what keeps them in lockstep, so a PC's decoder index also selects
    /// its resolver. Without per-module resolvers, only the main binary's own
    /// symbols were ever resolved and every shared-library address fell
    /// through to the "Global" catch-all bucket.
    pub fn from_metadata(metadata: &ElfMetadata) -> Result<Self> {
        let (dec, resolvers) = Self::build(metadata.iterate_executable_segments());
        Ok(Modules {
            decoder: MultiDecoder { dec },
            resolver: MultiResolver::new(resolvers),
        })
    }

    /// This program image with `segments` appended as further modules. The
    /// existing decoders and resolvers are shared, not rebuilt.
    pub fn with_segments(&self, segments: Vec<(u64, Arc<[u8]>)>) -> Self {
        let (more_dec, more_resolvers) = Self::build(segments);
        let mut decoder = self.decoder.clone();
        decoder.dec.extend(more_dec);
        Modules {
            decoder,
            resolver: self.resolver.extended(more_resolvers),
        }
    }

    /// Number of modules.
    pub fn len(&self) -> usize {
        self.decoder.dec.len()
    }

    /// Whether this holds no module at all (not even the main binary).
    pub fn is_empty(&self) -> bool {
        self.decoder.dec.is_empty()
    }

    fn build(
        segments: Vec<(u64, Arc<[u8]>)>,
    ) -> (
        Vec<crate::processing::instruction_decoder::InstructionDecoder>,
        Vec<ElfResolver>,
    ) {
        let mut dec = Vec::new();
        let mut resolvers = Vec::new();
        for (base_addr, data) in segments {
            match crate::processing::instruction_decoder::InstructionDecoder::new(base_addr, &data)
            {
                Ok(d) => {
                    dec.push(d);
                    resolvers.push(ElfResolver::new_at(&data, base_addr).unwrap_or_else(|e| {
                        log::warn!(
                            "Failed to build symbol resolver for module at base 0x{:x}: {}",
                            base_addr,
                            e
                        );
                        ElfResolver::empty()
                    }));
                }
                Err(e) => log::warn!("Skipping invalid segment at 0x{:x}: {}", base_addr, e),
            }
        }
        (dec, resolvers)
    }
}

/// Pipeline for processing trace data into enriched DataFrames
pub struct Enricher {
    /// Program image, shared with every other hart's enricher.
    modules: Arc<Modules>,
    /// Vector length and SEW state tracker
    vl_tracker: VlTracker,
    /// VL values received but not yet consumed.
    ///
    /// VL values arrive batched per record-log batch, but the trace is decoded
    /// as one continuous stream whose PCs no longer partition on those
    /// boundaries (a vsetvl near a flush boundary may be decoded in the next
    /// batch). So VL values are consumed continuously from this queue across
    /// `transform_optimized` calls rather than being matched to a single
    /// batch; unconsumed values are retained for the next call.
    vl_pending: Vec<u16>,
    /// Inactive-lane counts received but not yet consumed.
    ///
    /// The `MASK`-record twin of [`vl_pending`](Self::vl_pending): one entry per
    /// execution of a slot the producer flagged in the block's dictionary
    /// entry, in execution order, holding the lanes `v0` turned off.
    /// Pop-fronted by `commit_one` at each flagged slot. The decoder has
    /// already checked that every block brings exactly one count per flagged
    /// slot, and a block commits whole within one call, so the queue is empty
    /// between blocks; [`check_mask_stream_exhausted`](Self::check_mask_stream_exhausted)
    /// re-checks that at the end as a guard against a consumer bug.
    mask_pending: std::collections::VecDeque<u64>,
    /// ROI runtime markers received but not yet consumed, keyed by PC.
    ///
    /// Like [`vl_pending`](Self::vl_pending), ROI markers arrive batched per
    /// record-log batch while the trace is decoded as one continuous stream whose
    /// PCs no longer partition on record / 100K-PC-batch boundaries. A single
    /// record-log batch may be decoded into several batches, each calling
    /// `transform_optimized`. Keeping a persistent per-PC FIFO here (rather than
    /// rebuilding it from the full marker list on every call) ensures each marker
    /// is consumed exactly once, in execution order, even when its PC lands in a
    /// later batch than the record boundary that delivered the marker.
    marker_pending: std::collections::HashMap<u64, std::collections::VecDeque<RoiRtMarker>>,
    /// ROI marker processor
    marker_handler: MarkerHandler,
    /// Region stack and event-based region manager
    region_tracker: RegionTracker,
    /// Statistics accumulator (functions, regions, global ROI)
    stats: StatsAccumulator,
    /// Synthetto trace emitter
    trace: TraceEmitter,
    /// Directory the annotation report's `html/` subdirectory is written into
    /// (set via [`with_output_dir`](Self::with_output_dir)).
    output_dir: Option<PathBuf>,
    /// Per-PC execution profile for the source & assembly annotation view
    /// (opt-in; off unless annotation output is requested).
    pc_profile: PcProfile,
    /// Cache model for this hart's vector memory accesses. `None` -- the
    /// default -- makes the whole feature one `is_none` per block, and the
    /// block's captured footprint is never walked.
    ///
    /// One per hart, never shared: a shared level would need a cross-hart access
    /// order, and per-hart trace logs carry none.
    cache_sim: Option<crate::processing::cache_sim::CacheSim>,
    /// The last function [`model_block_cache`](Self::model_block_cache)
    /// resolved: `(address range, name index, name)`.
    ///
    /// `resolve_to_name_index_and_range` is a `BTreeMap` range walk plus a
    /// name-to-index hash lookup, and it already computes the containing range
    /// -- so the next access, which is nearly always in the same function, can
    /// be answered by a pair of comparisons instead. The name is owned because
    /// a borrow of the resolver cannot live in `self`; it is cloned only when
    /// the memo actually misses, i.e. once per function transition.
    cache_func_memo: Option<(std::ops::Range<u64>, usize, String)>,
    /// Counter for generating unique ROI region IDs
    next_region_id: usize,
    /// Open ROI begins keyed by region_id. Each entry is a stack, so
    /// nested/recursive entries of the same region pair with their matching end.
    open_roi_starts: OpenRoiStarts,
    /// Streaming ROI flamegraph builder for this hart, merged across harts at
    /// end of run. Bounded by unique call paths, not by execution count.
    roi_flame_builder: crate::processing::roi_flamegraph::StreamingRoiFlamegraph,
    /// Whether to feed the flamegraph builder at all
    /// (`--no-roi-flamegraph` clears it). See
    /// [`with_roi_flamegraph`](Self::with_roi_flamegraph).
    roi_flamegraph: bool,
    /// Hart index this Enricher instance processes (set via [`with_hart_id`](Self::with_hart_id)).
    hart_id: u32,
    /// Source-file search roots (`--src-dir`) used by the annotation report to
    /// locate sources whose DWARF-encoded build-host path is absent locally.
    source_dirs: Vec<PathBuf>,
    /// Memoized straight-line run aggregates, one cache per entry in
    /// `multi_decoder.dec` (they are keyed by PC alone, and the same PC in two
    /// modules is two different instructions).
    ///
    /// Built lazily on the first `transform_optimized` call rather than in
    /// `new()`: each cache folds in the run-fixed `SYSTEM_VLEN`, which is set
    /// during QEMU-runner construction and so is not reliably known yet when the
    /// `Enricher` is created. Empty means "not built yet".
    run_caches: Vec<super::run_cache::RunCache>,
    /// Memoized per-BBT-block aggregates, indexed by dictionary ID. Unused (and
    /// empty) on the E-Trace path, which has no block identities. Built lazily
    /// alongside `run_caches`, for the same `SYSTEM_VLEN` reason.
    block_cache: super::block_cache::BlockCache,
    /// Fast-path coverage counters, reported once per hart at `debug` level.
    fast_stats: FastPathStats,
    /// BBT blocks whose dictionary entry shipped raw instruction bytes, by
    /// dictionary ID: `Some(decoder)` over those bytes when the program image
    /// does not hold them (JIT or rewritten code), `None` when it does (the
    /// block takes the ordinary image path). Decided once per ID.
    shipped_code: rustc_hash::FxHashMap<u32, Option<InstructionDecoder>>,
    /// Code records from `<workdir>/jit/*.jitdump` (the tracer's dump of code
    /// in anonymous memory), loaded on first need and re-read whenever a block
    /// finds no record: the files appear while a live run is in flight.
    jitdumps: Vec<turbo_tracer_shared::jitdump::JitCode>,
    /// Readers of the tracer's `turbo-jit-*.dump` files, each remembering how
    /// far it has read: a refresh only parses what was appended since.
    jit_tails: Vec<turbo_tracer_shared::jitdump::JitDumpTail>,
    /// Function (name, index) of each shipped-code block, decided once per ID
    /// from its jitdump record's name; `[jit]` when it has none.
    jit_funcs: rustc_hash::FxHashMap<u32, (String, usize)>,
}

/// Function index of the bucket that code decoded from shipped bytes (JIT or
/// rewritten code, which has no symbols) is counted under. `usize::MAX` is
/// already "(unknown)" in the reports; resolver indices never get near either.
pub(crate) const SHIPPED_CODE_FUNC_INDEX: usize = usize::MAX - 1;
/// Name of the [`SHIPPED_CODE_FUNC_INDEX`] bucket.
pub(crate) const SHIPPED_CODE_FUNC_NAME: &str = "[jit]";

/// First function index of named JIT code (see [`jit_func_index`]): far above
/// any resolver index, far below [`SHIPPED_CODE_FUNC_INDEX`].
const JIT_FUNC_BASE: usize = usize::MAX / 2;

/// Names of JIT functions, by `index - JIT_FUNC_BASE`. Process-wide so every
/// hart's enricher gives one name one index, and the reports can map back.
static JIT_FUNC_NAMES: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The function index of JIT code named `name` (from the tracer's jitdump:
/// the guest JIT's own name, or its mapping), allocated on first use.
pub(crate) fn jit_func_index(name: &str) -> usize {
    let mut names = JIT_FUNC_NAMES.lock().unwrap();
    let i = names.iter().position(|n| n == name).unwrap_or_else(|| {
        names.push(name.to_owned());
        names.len() - 1
    });
    JIT_FUNC_BASE + i
}

/// The name of a function index that is not the resolver's: `[jit]` or a
/// named JIT function. `None` for resolver indices.
pub(crate) fn jit_func_name(index: usize) -> Option<String> {
    if index == SHIPPED_CODE_FUNC_INDEX {
        return Some(SHIPPED_CODE_FUNC_NAME.to_owned());
    }
    let i = index.checked_sub(JIT_FUNC_BASE)?;
    JIT_FUNC_NAMES.lock().unwrap().get(i).cloned()
}

/// Where the instructions being committed are decoded from.
#[derive(Clone, Copy, Debug)]
enum CodeSrc {
    /// Module `i` of the program image (`Modules::decoder.dec[i]`).
    Module(usize),
    /// The bytes shipped with BBT block `id`'s dictionary entry: code the
    /// program image does not hold. Has no symbols.
    Shipped(u32),
}

/// Diagnostics for the batched fast path. `mismatches` is the interesting one:
/// it counts runs whose predicted PC sequence did *not* match the trace, which
/// on a clean QEMU trace should be ~0 -- a nonzero count means either a real
/// trap/interrupt mid-run or a bug in the run model.
#[derive(Default)]
struct FastPathStats {
    /// Instructions committed through the batched path.
    fast_instrs: u64,
    /// Instructions committed one at a time.
    slow_instrs: u64,
    /// Run aggregates applied.
    runs_applied: u64,
    /// Validation slice compares that failed.
    mismatches: u64,
    /// Runs declined because they overran the end of the available PC window
    /// (the E-Trace batch, or the BBT block).
    batch_overruns: u64,
    /// Runs declined because their last PC left the start PC's function range.
    func_straddles: u64,
    /// BBT block entries committed. Zero on the E-Trace path.
    blocks_seen: u64,
    /// BBT block entries that had no memo and were committed one instruction at
    /// a time. Nonzero only when assembly capture is on, or when a block's memo
    /// could not be built at all (see `BlockCache::intern`).
    blocks_unmemoized: u64,
    /// BBT block entries decoded from their shipped bytes (JIT or rewritten
    /// code), one instruction at a time.
    blocks_shipped: u64,
    /// VL values handed to this enricher, over every batch. Reported as trace
    /// metadata; counted here because the BBT path receives them one at a time,
    /// attached to the block that produced them.
    vl_values: u64,
}

/// Per-batch loop state, shared by both entry points.
///
/// These were locals of one monolithic loop. They are grouped here so the fast
/// path and the per-instruction path can be methods on `Enricher` — which is what
/// lets the E-Trace batch and the BBT block iterator drive the *same* code
/// instead of two copies of it — while still carrying state (the cached function
/// range, the active-region list, the VL cursor) across every instruction of the
/// batch. Reused buffers rather than fresh allocations, exactly as before.
struct LoopCtx {
    /// VL values delivered but not yet claimed by a `vsetvl*`, and the cursor
    /// into them. Taken from `Enricher::vl_pending` for the batch and handed back
    /// (minus what was consumed) by `end_batch`.
    vl_pending: Vec<u16>,
    vl_index: usize,
    /// Inactive-lane counts delivered but not yet claimed, taken from
    /// `Enricher::mask_pending`. A queue rather than a vec-with-cursor: every
    /// consumer pops the front, and a block's counts always commit inside the
    /// call that received them.
    mask_pending: std::collections::VecDeque<u64>,
    /// The current BBT block's producer-declared `MASK` slots, parallel to its
    /// PCs (see `BbtBlock::mask_slots`); empty when the block has none, and
    /// always empty on the E-Trace path, which carries no lane counts. Read by
    /// `commit_one` with the instruction's index in the block.
    mask_slots: Vec<bool>,
    /// The current block's `VTYPE` records and the slots they belong to, as
    /// `mask_pending`/`mask_slots`. Refilled per block, so nothing carries over.
    vtype_pending: std::collections::VecDeque<VtypeFields>,
    vtype_slots: Vec<bool>,
    /// Union of the two slot lists: the instructions a memo cannot cover.
    record_slots: Vec<bool>,
    /// Per-PC FIFO of ROI runtime markers, taken from `Enricher::marker_pending`.
    markers_by_pc: std::collections::HashMap<u64, std::collections::VecDeque<RoiRtMarker>>,
    /// Run-fixed `SYSTEM_VLEN`, read once per batch.
    vlen_bytes: u16,
    /// Function range containing the last resolved PC, reused while it holds.
    cached_func_range: Option<(std::ops::Range<u64>, String, usize)>,
    /// Currently-active ROI region IDs; rebuilt only when `region_ids_dirty`.
    active_region_ids: Vec<usize>,
    /// Region IDs active immediately before the marker being processed.
    pre_marker_region_ids: Vec<usize>,
    /// Whether `active_region_ids` needs rebuilding.
    region_ids_dirty: bool,
}

impl Enricher {
    /// Create a new Enricher with the given ELF metadata, building its own
    /// private [`Modules`].
    ///
    /// Prefer [`with_modules`](Self::with_modules) when more than one enricher
    /// is created for the same program — building `Modules` is the expensive
    /// part of enricher construction, and every hart's copy would be
    /// identical.
    ///
    /// # Arguments
    /// * `metadata` - ELF metadata containing executable segments and symbols
    ///
    /// # Returns
    /// A new Enricher instance ready to process trace data
    pub fn new(metadata: &ElfMetadata) -> Result<Self> {
        Ok(Self::with_modules(Arc::new(Modules::from_metadata(
            metadata,
        )?)))
    }

    /// Switch to a newer program image: `modules` must be this enricher's
    /// current one with further modules appended (see
    /// [`Modules::with_segments`]).
    ///
    /// Nothing derived from the old image has to be thrown away. Per-module
    /// caches are extended on the next window, and the block and memory-op
    /// memos stay correct because the producer never lets a PC of an object
    /// reach the trace before that object is in the map: no memo can have been
    /// built while a module it needed was missing.
    pub fn update_modules(&mut self, modules: Arc<Modules>) {
        if Arc::ptr_eq(&self.modules, &modules) {
            return;
        }
        debug_assert!(
            modules.len() >= self.modules.len(),
            "program image may only grow: {} -> {} modules",
            self.modules.len(),
            modules.len()
        );
        if let Some(sim) = self.cache_sim.as_mut() {
            sim.update_modules(modules.clone());
        }
        self.modules = modules;
    }

    /// Create an Enricher over an already-built, shared program image.
    pub fn with_modules(modules: Arc<Modules>) -> Self {
        Enricher {
            modules,
            vl_tracker: VlTracker::new(),
            vl_pending: Vec::new(),
            mask_pending: std::collections::VecDeque::new(),
            marker_pending: std::collections::HashMap::new(),
            marker_handler: MarkerHandler::new(),
            region_tracker: RegionTracker::new(),
            stats: StatsAccumulator::new(),
            trace: TraceEmitter::new(),
            output_dir: None,
            pc_profile: PcProfile::new(false), // disabled by default
            cache_sim: None,                   // disabled by default
            cache_func_memo: None,
            next_region_id: 0,
            open_roi_starts: rustc_hash::FxHashMap::default(),
            roi_flame_builder: crate::processing::roi_flamegraph::StreamingRoiFlamegraph::default(),
            roi_flamegraph: true,
            source_dirs: Vec::new(),
            hart_id: 0,
            run_caches: Vec::new(),
            block_cache: super::block_cache::BlockCache::new(0),
            fast_stats: FastPathStats::default(),
            shipped_code: rustc_hash::FxHashMap::default(),
            jitdumps: Vec::new(),
            jit_tails: Vec::new(),
            jit_funcs: Default::default(),
        }
    }

    // ==================== Builder Methods ====================

    /// Set the output directory. The annotation report's `html/` subdirectory is
    /// written beneath it; without one, the report is rendered for the HTTP
    /// server but not persisted to disk.
    pub fn with_output_dir(mut self, dir: PathBuf) -> Self {
        self.output_dir = Some(dir);
        self
    }

    /// Enable or disable the per-PC source & assembly annotation profile.
    ///
    /// When enabled, the enricher accumulates a [`PcProfile`] alongside the
    /// aggregate counters; [`build_annotation_report`](Self::build_annotation_report)
    /// turns it into gzipped `annotate_<func>.html.gz` files.
    pub fn with_annotate(mut self, enabled: bool) -> Self {
        self.pc_profile = PcProfile::new(enabled);
        // `instruction_mix` for function/global scopes is derived from this
        // profile at finalize time -- see `apply_deferred_instruction_mix`.
        self
    }

    /// Model a cache over this hart's vector memory accesses.
    ///
    /// `vlenb` is `VLEN` in bytes, which the footprint replay needs for
    /// whole-register ops (whose size is `vl`-independent). Fails only if the
    /// cache configuration is invalid, which is checked once here so the access
    /// path cannot fail.
    pub fn with_cache_sim(
        mut self,
        vlenb: u64,
        config: crate::processing::cache_model::Config,
    ) -> Result<Self> {
        self.cache_sim = Some(crate::processing::cache_sim::CacheSim::new(
            self.modules.clone(),
            vlenb,
            config,
        )?);
        Ok(self)
    }

    /// Enable or disable ROI flamegraph accumulation (default: enabled).
    ///
    /// Aggregation is streaming and bounded by the number of unique ROI call
    /// paths, so it is cheap enough to leave on: one integer-keyed hash probe
    /// per region entry, two integer adds per region exit. This opt-out exists
    /// for `--no-roi-flamegraph`, i.e. for a workload whose ROI markers fire
    /// often enough that even that is worth declining.
    pub fn with_roi_flamegraph(mut self, enabled: bool) -> Self {
        self.roi_flamegraph = enabled;
        self
    }

    /// Set the source-file search roots (`--src-dir`) used to locate sources
    /// for the annotation report when the DWARF build-host path is absent
    /// locally. See [`super::annotate`] for the suffix-matching resolution.
    pub fn with_source_dirs(mut self, dirs: Vec<PathBuf>) -> Self {
        self.source_dirs = dirs;
        self
    }

    /// Attach a shared trace so all harts write into one combined file
    pub fn with_shared_trace(mut self, shared: Arc<Mutex<SharedTrace>>) -> Self {
        self.trace = self.trace.with_shared_trace(shared);
        self
    }

    /// Configure the trace flush threshold (number of packets before flushing)
    pub fn with_trace_flush_threshold(mut self, threshold: usize) -> Self {
        self.trace = self.trace.with_flush_threshold(threshold);
        self
    }

    /// Configure the counter track emit interval (emit every N instructions)
    pub fn with_trace_counter_emit_interval(mut self, interval: u64) -> Self {
        self.trace = self.trace.with_counter_emit_interval(interval);
        self
    }

    /// Set the trace file path and enable periodic flushing
    pub fn set_trace_file_path(&mut self, path: PathBuf) {
        self.trace.set_file_path(path);
    }

    /// Builder: set the hart ID on the underlying TraceEmitter.
    pub fn with_hart_id(mut self, hart_id: u32) -> Self {
        self.trace = self.trace.with_hart_id(hart_id);
        self.hart_id = hart_id;
        self
    }

    // ==================== Main Processing Loop ====================

    /// Process a batch of program counters and vector length values (E-Trace).
    ///
    /// # Arguments
    /// * `pcs` - Array of program counter values
    /// * `vl_values` - Array of vector length values (from vsetvl* instructions)
    /// * `side` - Per-batch side-channels; see [`BatchSideChannels`]
    #[hotpath::measure]
    pub fn transform_optimized(
        &mut self,
        pcs: &[u64],
        vl_values: &[u16],
        side: BatchSideChannels<'_>,
    ) -> Result<()> {
        log::trace!(
            "transform_optimized: processing {} PCs, {} VL values, current_vl={:?}",
            pcs.len(),
            vl_values.len(),
            self.vl_tracker.current_vl
        );

        if pcs.is_empty() {
            log::warn!("transform_optimized called with empty PC array!");
            return Ok(());
        }

        let mut ctx = self.begin_batch(vl_values, side)?;
        self.commit_window(&mut ctx, pcs)?;
        self.end_batch(ctx)
    }

    /// Process one BBT batch: block entries whose PCs are *borrowed* from the
    /// decoder's dictionary arena, memoized per block.
    ///
    /// Nothing is copied out of the dictionary: expanding block records into PC
    /// arrays was 192 MB of `memcpy` per `flash_full` run, and the enricher threw
    /// nearly all of it away — it only read the PCs back to confirm a static
    /// prediction of the very sequence the producer had just told it.
    ///
    /// So this path does not predict. [`BlockCache`](super::block_cache::BlockCache)
    /// splits each block, once, into memoizable stretches plus the individual
    /// instructions whose dynamic effect an aggregate cannot carry (a `vsetvl*`, a
    /// ROI marker), and every later execution of that block is one dense array
    /// index and one `add_run_delta` per scope. The counting is identical to
    /// [`transform_optimized`](Self::transform_optimized)'s: the same
    /// `RunDelta::build`, the same per-instruction path for everything a memo
    /// cannot cover.
    ///
    /// A block's trailing `vl` (see [`BbtBlock::vl`]) is queued *before* the
    /// block's instructions are committed, so the `vsetvl*` -- or the `vl*ff`
    /// -- that ends the block finds it in the pending queue
    /// exactly as an E-Trace batch's inline CSR values would have been.
    #[hotpath::measure]
    pub fn transform_blocks<'a>(
        &mut self,
        blocks: impl Iterator<Item = std::result::Result<BbtBlock<'a>, crate::RerfError>>,
        side: BatchSideChannels<'_>,
    ) -> Result<()> {
        let mut ctx = self.begin_batch(&[], side)?;
        for block in blocks {
            let block = block?;
            if let Some(vl) = block.vl {
                ctx.vl_pending.push(vl);
                self.fast_stats.vl_values += 1;
            }
            ctx.mask_pending.extend(block.masks);
            ctx.mask_slots.clear();
            if block.mask_slot_count > 0 {
                ctx.mask_slots.extend_from_slice(block.mask_slots);
            }
            ctx.vtype_pending.clear();
            ctx.vtype_slots.clear();
            if block.vtype_slot_count > 0 {
                ctx.vtype_pending.extend(block.vtypes);
                ctx.vtype_slots.extend_from_slice(block.vtype_slots);
            }
            ctx.record_slots.clear();
            if block.mask_slot_count > 0 || block.vtype_slot_count > 0 {
                let slots = block.mask_slots.iter().zip(block.vtype_slots);
                ctx.record_slots.extend(slots.map(|(&m, &v)| m || v));
            }
            self.fast_stats.blocks_seen += 1;
            self.model_block_cache(&block, &ctx)?;
            self.commit_block(&mut ctx, block.id, block.pcs, block.code)?;
        }
        self.end_batch(ctx)
    }

    /// Feed this block's captured memory footprint to the cache model, and
    /// attribute what comes back per PC and per active region.
    ///
    /// Runs *before* [`commit_block`](Self::commit_block), for two reasons that
    /// pull the same way: the region stack must be the one in force on entry to
    /// the block (a marker inside it takes effect for later blocks), and the
    /// model must see blocks in execution order, which is exactly the order this
    /// loop has.
    ///
    /// Cache counts deliberately do not travel through `InsnDelta`/`RunDelta`:
    /// they are a function of the model's state at the moment of the access, not
    /// of the instruction, so they cannot be memoized with the rest of a run.
    /// Keeping them on their own path is what lets the run cache stay correct
    /// with cache modelling enabled.
    fn model_block_cache(&mut self, block: &BbtBlock<'_>, ctx: &LoopCtx) -> Result<()> {
        let Some(sim) = self.cache_sim.as_mut() else {
            return Ok(());
        };
        let (stats, pc_profile, resolver, memo) = (
            &mut self.stats,
            &mut self.pc_profile,
            &self.modules.resolver,
            &mut self.cache_func_memo,
        );
        let active = &ctx.active_region_ids;
        sim.block(block, |pc, counts| {
            let counts = crate::common::CacheCounts::from(counts);
            pc_profile.add_cache_counts(pc, &counts);
            // Resolved here rather than reusing the commit path's cached range:
            // this runs before that resolution happens. It gets its own memo,
            // on the range the resolver already returns -- consecutive vector
            // memory ops are nearly always in the same function.
            if !matches!(memo, Some((range, _, _)) if range.contains(&pc)) {
                *memo = resolver
                    .resolve_to_name_index_and_range(pc)
                    .map(|(name, index, range)| (range, index, name.to_string()));
            }
            match memo {
                Some((_, index, name)) => {
                    stats.count_cache(&counts, Some(*index), Some(name), active)
                }
                None => stats.count_cache(&counts, None, None, active),
            }
        })
    }

    /// Commit one BBT block: every memoized segment applied wholesale, everything
    /// else through the per-instruction path.
    ///
    /// A block with producer-declared `MASK` slots (`ctx.mask_slots`) pops one
    /// count at each of them, in `commit_one`; the decoder has already checked
    /// the block brought exactly that many, so nothing here classifies an
    /// instruction as masked.
    fn commit_block(
        &mut self,
        ctx: &mut LoopCtx,
        id: u32,
        pcs: &[u64],
        code: Option<&[u8]>,
    ) -> Result<()> {
        // Code the program image does not hold: decode from the shipped bytes,
        // keyed by block ID (never by PC, which rewritten code reuses), one
        // instruction at a time. The memo caches key on PC and the image, so
        // they are bypassed rather than taught a second identity.
        let shipped = match code {
            Some(code) => self.uses_shipped_code(id, pcs, code),
            // No bytes in the dictionary: still fine if the image covers the
            // block, else fall back to the tracer's jitdump files.
            None => {
                self.shipped_code.get(&id).is_some_and(Option::is_some)
                    || (self.modules.decoder.find_decoder_for(pcs[0]).is_none()
                        && self.load_jitdump_code(id, pcs))
            }
        };
        {
            if shipped {
                self.fast_stats.blocks_shipped += 1;
                for i in 0..pcs.len() {
                    self.commit_one(ctx, CodeSrc::Shipped(id), pcs, i)?;
                }
                return Ok(());
            }
        }

        // A block whose memo could not be built (undecodable PC, straddled
        // function, ...) routes to the per-instruction path, which is always
        // correct.
        let module_index = self.block_cache.module_index(
            id,
            pcs,
            &ctx.record_slots,
            &self.modules.decoder,
            &self.modules.resolver,
        );
        let Some(module_index) = module_index else {
            self.fast_stats.blocks_unmemoized += 1;
            if ctx.record_slots.is_empty() {
                return self.commit_window(ctx, pcs);
            }
            // Every instruction individually: the run cache's memoized runs
            // pop nothing, so a flagged slot inside one would strand its
            // count. Masked blocks that cannot be memoized are rare enough
            // that skipping the fast path for them costs nothing measurable.
            for i in 0..pcs.len() {
                let module_index = self
                    .modules
                    .decoder
                    .find_decoder_index_for(pcs[i])
                    .ok_or_else(|| {
                        crate::RerfError::address_not_covered(format!(
                            "enricher multi-decoder has no ELF data for PC {:#x}",
                            pcs[i]
                        ))
                    })?;
                self.commit_one(ctx, CodeSrc::Module(module_index), pcs, i)?;
            }
            return Ok(());
        };

        for si in 0..self.block_cache.segment_count(id) {
            let (off, len) = match self.block_cache.segment_kind(id, si) {
                // A `vsetvl*`, a `vl*ff`, or an ROI marker: its dynamic effect
                // is what the per-instruction path exists for.
                super::block_cache::SegmentKind::Single(off) => {
                    self.commit_one(ctx, CodeSrc::Module(module_index), pcs, off as usize)?;
                    continue;
                }
                super::block_cache::SegmentKind::Run { off, len } => (off, len),
            };

            // The three values `InsnDelta::new` consumes, re-read per segment
            // because a `Single` between two segments can have changed them.
            let key = super::run_cache::VtypeKey {
                vl: self.vl_tracker.current_vl,
                sew: self.vl_tracker.current_sew,
                lmul: self.vl_tracker.current_lmul,
            };

            // The aggregate is applied to whatever scopes are active, so the
            // cached ID list has to be current first — same rebuild the
            // per-instruction path does at Step 3, on the same dirty flag (only
            // markers change the set, and a marker is never inside a segment).
            if ctx.region_ids_dirty {
                Self::rebuild_active_region_ids(&self.region_tracker, &mut ctx.active_region_ids);
                ctx.region_ids_dirty = false;
            }

            let Some((delta, n, func_index, func_name)) = self.block_cache.apply(id, si, key)
            else {
                // Memo full (more than MAX_MEMO_ENTRIES distinct vtypes for this
                // segment): commit its instructions individually this time.
                for i in off..off + len {
                    self.commit_one(ctx, CodeSrc::Module(module_index), pcs, i as usize)?;
                }
                continue;
            };

            // One `add_run_delta` per scope instead of N `apply_delta`s. The whole
            // segment's counters land here *before* the next segment runs, so a
            // marker in a following `Single` still reads a global instruction
            // count covering precisely the instructions committed before it —
            // which is what `record_roi_start`/`record_roi_end` and the `entry.4`
            // re-snapshot use to delimit `[begin, end)` windows.
            self.stats
                .count_run(delta, func_index, func_name, &ctx.active_region_ids);

            // Trace emission stays per instruction in *effect*: `tick_n` emits at
            // exactly the instruction counts N `tick()`s would have, so the
            // Perfetto `.pb` is byte-identical, without running the loop.
            self.trace.tick_n(n as u64, self.stats.global_roi());

            // Note what this deliberately does *not* touch: `vl_pending` /
            // `vl_index` (nothing that writes `vl` is inside a segment, so the VL
            // queue cannot be consumed here) and the marker/trace-region state.
            self.fast_stats.fast_instrs += n as u64;
            self.fast_stats.runs_applied += 1;
        }
        Ok(())
    }

    /// Per-batch preamble shared by both entry points: ROI / VL intake,
    /// lazily built run caches, and the reusable loop buffers.
    fn begin_batch(&mut self, vl_values: &[u16], side: BatchSideChannels<'_>) -> Result<LoopCtx> {
        // Append the newly-delivered ROI runtime markers to the persistent
        // per-PC FIFO. Several distinct markers can share the same PC (e.g. a
        // single RAVE user-API helper like rave_name_value / rave_event_and_value
        // called multiple times), each carrying different rs1/rs2 values, so we
        // keep a FIFO queue per PC and pop them in execution order as the PCs
        // recur in the trace stream.
        //
        // The queue is stored on `self` and consumed across calls: a single
        // datagram's markers are delivered once (with the datagram's first
        // batch) but its PCs may span several batches / calls. Rebuilding
        // the map from the full datagram list on every call — as this previously
        // did — re-consumed already-processed markers from the front, handing the
        // wrong rs1/rs2/name to every marker after the first batch and corrupting
        // region names (spurious "end region without matching begin" warnings).
        let mut markers_by_pc = std::mem::take(&mut self.marker_pending);
        for m in side.roi_markers {
            markers_by_pc.entry(m.pc).or_default().push_back(m.clone());
        }

        // Initialize trace generation on first call
        self.trace.init()?;

        // Append this datagram's VL values to the pending queue and consume the
        // queue continuously: the trace decodes as one stream, so a vsetvl
        // whose VL value arrived in an earlier datagram may only now be decoded.
        // Take the queue into a local so it can be borrowed alongside &mut self.
        self.vl_pending.extend_from_slice(vl_values);
        self.fast_stats.vl_values += vl_values.len() as u64;
        let vl_pending = std::mem::take(&mut self.vl_pending);

        // Hoist the run-fixed system VLEN out of the per-instruction path: it
        // is set once (in QemuRunner construction) before any processing and
        // never changes, so reading it once per batch avoids an atomic load +
        // assert on every instruction. Folded into per-PC `InsnClass`
        // descriptors for bytes_moved accounting.
        let vlen_bytes = crate::common::SYSTEM_VLEN.get_bytes();

        // Build the per-module run caches on first use, now that `vlen_bytes` is
        // known to be the value the whole run will use (it is set during
        // QemuRunner construction, potentially after this Enricher was built, so
        // baking it in at `new()` time could fold a wrong VLEN into every
        // memoized aggregate).
        //
        // Modules only ever grow (see `update_modules`), so a later pass only
        // has to add caches for the new ones: the existing caches, and the
        // block cache, stay valid because no module index ever changes.
        if self.run_caches.is_empty() {
            self.block_cache = super::block_cache::BlockCache::new(vlen_bytes);
        }
        let module_count = self.modules.len();
        if self.run_caches.len() < module_count {
            self.run_caches
                .resize_with(module_count, || super::run_cache::RunCache::new(vlen_bytes));
        }

        Ok(LoopCtx {
            vl_pending,
            vl_index: 0,
            mask_pending: std::mem::take(&mut self.mask_pending),
            mask_slots: Vec::new(),
            vtype_pending: std::collections::VecDeque::new(),
            vtype_slots: Vec::new(),
            record_slots: Vec::new(),
            markers_by_pc,
            vlen_bytes,
            cached_func_range: None,
            active_region_ids: Vec::new(),
            pre_marker_region_ids: Vec::new(),
            // `active_region_ids` needs rebuilding: set on entry (the region
            // stack carries over from the previous batch) and by every marker,
            // which is the only thing that can push or pop a region.
            region_ids_dirty: true,
        })
    }

    /// Per-batch postamble: retain what the next batch must still consume.
    fn end_batch(&mut self, ctx: LoopCtx) -> Result<()> {
        // Retain any VL values whose vsetvl has not been decoded yet; they will
        // be consumed by a subsequent call once those instructions are decoded.
        self.vl_pending = ctx.vl_pending[ctx.vl_index..].to_vec();

        // Lane counts are only ever delivered with the block whose instructions
        // commit in the same call, and `mask_capture=off` delivers none, so
        // nothing legitimately survives a batch boundary; keep what the commit
        // pass did not consume (a block routed per-PC pops them all; a memo
        // full mid-segment is refused at intern) rather than dropping it, so a
        // real desync still reaches the end-of-stream gate.
        self.mask_pending = ctx.mask_pending;

        // Retain any ROI markers whose PC has not been decoded yet (e.g. it
        // lands in a later batch of the same datagram); they will be consumed by
        // a subsequent call once those instructions are decoded.
        self.marker_pending = ctx.markers_by_pc;

        self.trace.maybe_flush()?;

        Ok(())
    }

    /// Whether BBT block `id`, whose entry shipped `code`, must be decoded from
    /// those bytes: true unless the program image holds exactly them at `pcs`.
    /// Decided (and the decoder built) once per ID.
    fn uses_shipped_code(&mut self, id: u32, pcs: &[u64], code: &[u8]) -> bool {
        let modules = &self.modules;
        self.shipped_code
            .entry(id)
            .or_insert_with(|| {
                let start = pcs[0];
                let ends = pcs[1..].iter().copied().chain([start + code.len() as u64]);
                let in_image = pcs.iter().zip(ends).all(|(&pc, end)| {
                    let at = (pc - start) as usize..(end - start) as usize;
                    modules
                        .decoder
                        .find_decoder_for(pc)
                        .and_then(|d| d.encoded_bytes_at(pc, (end - pc) as u8))
                        .is_some_and(|img| img == &code[at])
                });
                if in_image {
                    return None;
                }
                log::debug!(
                    "BBT block {id} at {start:#x} ({} insn(s)): not in the program image, \
                     decoding from its shipped bytes",
                    pcs.len()
                );
                Some(InstructionDecoder::from_exec_bytes(start, code))
            })
            .is_some()
    }

    /// Find block `id` in the tracer's jitdump files and, if found, register a
    /// decoder over its bytes under `id` (as for dictionary-shipped code).
    ///
    /// Prefers the record whose `code_index` is `id`; otherwise the most
    /// recent record (highest index not after `id`) covering the whole block,
    /// which is what was in memory when the block was translated.
    fn load_jitdump_code(&mut self, id: u32, pcs: &[u64]) -> bool {
        let Some(dir) = self.output_dir.clone() else {
            return false;
        };
        let start = pcs[0];
        let last = pcs[pcs.len() - 1];
        let pick = |recs: &[turbo_tracer_shared::jitdump::JitCode]| -> Option<Vec<u8>> {
            // The last instruction's size is unknown here: take 2 bytes, then
            // let the decoder read up to 4 if the record has them.
            let fits =
                |r: &&turbo_tracer_shared::jitdump::JitCode| r.covers(start, last + 2 - start);
            let r = recs
                .iter()
                .filter(fits)
                .find(|r| r.index == u64::from(id))
                .or_else(|| {
                    recs.iter()
                        .filter(fits)
                        .filter(|r| r.index <= u64::from(id))
                        .max_by_key(|r| r.index)
                })?;
            let end = (last + 4).min(r.addr + r.code.len() as u64);
            r.bytes_at(start, end - start).map(<[u8]>::to_vec)
        };
        let mut bytes = pick(&self.jitdumps);
        if bytes.is_none() {
            self.refresh_jitdumps();
            bytes = pick(&self.jitdumps);
        }
        let Some(bytes) = bytes else {
            return false;
        };
        log::debug!(
            "BBT block {id} at {start:#x}: no dictionary bytes, decoding from the jitdump in {}",
            dir.join(turbo_tracer_shared::jitdump::JIT_DUMP_DIR)
                .display()
        );
        self.shipped_code
            .insert(id, Some(InstructionDecoder::from_exec_bytes(start, &bytes)));
        true
    }

    /// Read what the tracer appended to its jitdump(s) since the last call,
    /// picking up dump files that appeared meanwhile.
    fn refresh_jitdumps(&mut self) {
        let Some(dir) = self.output_dir.as_deref() else {
            return;
        };
        for path in turbo_tracer_shared::jitdump::turbo_jitdump_files(dir) {
            if !self.jit_tails.iter().any(|t| t.path() == path) {
                self.jit_tails
                    .push(turbo_tracer_shared::jitdump::JitDumpTail::new(path));
            }
        }
        for t in &mut self.jit_tails {
            match t.poll() {
                Ok(recs) => self.jitdumps.extend(recs),
                Err(e) => log::warn!("{e}"),
            }
        }
    }

    /// Function name and index for shipped-code block `id` that no symbol
    /// covers: the name of its jitdump record (the tracer wrote it, before
    /// the block reached the trace, for every block from JIT memory), else
    /// the catch-all `[jit]`. Decided once per ID.
    fn jit_func(&mut self, id: u32) -> (String, usize) {
        if let Some(f) = self.jit_funcs.get(&id) {
            return f.clone();
        }
        let find = |recs: &[turbo_tracer_shared::jitdump::JitCode]| {
            recs.iter()
                .rev()
                .find(|r| r.index == u64::from(id))
                .map(|r| r.name.clone())
        };
        let name = find(&self.jitdumps).or_else(|| {
            self.refresh_jitdumps();
            find(&self.jitdumps)
        });
        let f = match name {
            Some(n) if !n.is_empty() => {
                let i = jit_func_index(&n);
                (n, i)
            }
            _ => (SHIPPED_CODE_FUNC_NAME.to_owned(), SHIPPED_CODE_FUNC_INDEX),
        };
        self.jit_funcs.insert(id, f.clone());
        f
    }

    /// Commit every instruction of one contiguous PC window, in order.
    ///
    /// The window is a whole E-Trace batch on that path and a single BBT block on
    /// the other; the fast path is offered the window's tail, so a run is only
    /// applied when the trace actually available here confirms it.
    fn commit_window(&mut self, ctx: &mut LoopCtx, pcs: &[u64]) -> Result<()> {
        // A `while` rather than a `for` so the batched fast path can advance by a
        // whole run at once.
        let mut i: usize = 0;
        while i < pcs.len() {
            let pc = pcs[i];

            // Get decoder (and its module-matched resolver) for this PC
            let module_index = match self.modules.decoder.find_decoder_index_for(pc) {
                Some(i) => i,
                None => {
                    let msg = format!("enricher multi-decoder has no ELF data for PC 0x{:x?}", pc);
                    log::error!("{}", msg);
                    log::error!("{:?}", self.modules.decoder);
                    return Err(crate::RerfError::address_not_covered(msg).into());
                }
            };

            if let Some(n) = self.try_fast_run(ctx, module_index, &pcs[i..]) {
                i += n;
                continue;
            }

            self.commit_one(ctx, CodeSrc::Module(module_index), pcs, i)?;
            i += 1;
        }
        Ok(())
    }

    /// ========== Fast path: one memoized run aggregate ==========
    ///
    /// A run is a maximal straight-line stretch containing no `vsetvl*` and no
    /// ROI marker (see `run_cache`), so across it the *only* inputs to each
    /// instruction's contribution -- the live vtype and the set of active scopes
    /// -- are constant, and the sum of the per-instruction deltas can be memoized
    /// per entry vtype and added to each scope with a single `add_run_delta`.
    ///
    /// Soundness rests on the slice compare below. `lookup` is a purely *static*
    /// prediction of control flow: it says which PCs would follow if nothing
    /// intervened. A trap, an interrupt or self-modifying code can divert
    /// execution mid-run, so the predicted PC sequence is applied only after it
    /// has been confirmed to be exactly what the trace actually retired. On a
    /// mismatch the caller falls through to the per-instruction path, which is
    /// always correct.
    ///
    /// `window` starts at the instruction to commit. Returns the number of
    /// instructions committed, or `None` for "no memo applied, use the
    /// per-instruction path".
    fn try_fast_run(
        &mut self,
        ctx: &mut LoopCtx,
        module_index: usize,
        window: &[u64],
    ) -> Option<usize> {
        let pc = window[0];
        let decoder = &self.modules.decoder.dec[module_index];

        // Function attribution, by the same rule as the slow path: reuse the
        // cached range while it contains the PC, else resolve within the module
        // the decoder lookup above already identified.
        let in_cache = ctx
            .cached_func_range
            .as_ref()
            .map(|(range, _, _)| range.contains(&pc))
            .unwrap_or(false);
        if !in_cache {
            ctx.cached_func_range = self
                .modules
                .resolver
                .resolve_in_module(module_index, pc)
                .map(|(name, index, range)| (range, name.to_owned(), index));
        }

        // The three values `InsnDelta::new` consumes, i.e. exactly what the slow
        // path would pass for every instruction of the run.
        let key = super::run_cache::VtypeKey {
            vl: self.vl_tracker.current_vl,
            sew: self.vl_tracker.current_sew,
            lmul: self.vl_tracker.current_lmul,
        };

        // The aggregate is applied to whatever regions are active, so the cached
        // ID list has to be current first -- same rebuild the slow path does at
        // Step 3, on the same dirty flag (only markers can change the set, and
        // markers are never inside a run).
        if ctx.region_ids_dirty {
            Self::rebuild_active_region_ids(&self.region_tracker, &mut ctx.active_region_ids);
            ctx.region_ids_dirty = false;
        }

        let hit = self.run_caches[module_index].lookup(decoder, pc, key)?;
        let n = hit.pcs.len();

        // The run is attributed wholesale to the function resolved for its start
        // PC, so refuse it if its last PC lies outside that range: a run cannot
        // leave a function without a control transfer, but overlapping /
        // misreported symbol ranges are a property of the ELF, not something to
        // assume away.
        let func_ok = ctx
            .cached_func_range
            .as_ref()
            .is_some_and(|(range, _, _)| range.contains(&hit.pcs[n - 1]));

        if !func_ok {
            self.fast_stats.func_straddles += 1;
            return None;
        }
        if n > window.len() {
            // The run continues past the window (a batch end on the E-Trace path;
            // a block QEMU cut short at a page crossing or its TB cap on the BBT
            // path), so the tail PCs are not available to validate against.
            self.fast_stats.batch_overruns += 1;
            return None;
        }
        if window[..n] != *hit.pcs {
            self.fast_stats.mismatches += 1;
            return None;
        }

        let (func_index_opt, func_name_opt) = match ctx.cached_func_range.as_ref() {
            Some((_, name, index)) => (Some(*index), Some(name.as_str())),
            None => (None, None),
        };

        // One `add_run_delta` per scope instead of N `apply_delta`s. This also
        // keeps `global_roi().instructions` exact for the marker path: a run
        // contains no marker, and the whole run's counters land here *before* the
        // caller advances, so every marker still reads a global instruction count
        // covering precisely the instructions committed before it -- which is
        // what `record_roi_start`/`record_roi_end` and the `entry.4` re-snapshot
        // use to delimit `[begin, end)` windows.
        self.stats.count_run(
            hit.delta,
            func_index_opt,
            func_name_opt,
            &ctx.active_region_ids,
        );

        // Per-PC profile: just count the execution. The run's contributions are
        // multiplied out over its PCs once at finalization by
        // `flush_run_pc_profiles`, which is the whole point -- `PcProfile::record`
        // was being called for 96% of all instructions to add 1 to a hash-map
        // entry whose *static* content the run cache already knows.
        hit.execs.set(hit.execs.get() + 1);
        hit.func_index.set(func_index_opt);

        // Trace emission stays per instruction in *effect*: `tick_n` emits at
        // exactly the instruction counts N `tick()`s would have, so the Perfetto
        // `.pb` is byte-identical, without running the loop.
        self.trace.tick_n(n as u64, self.stats.global_roi());

        // Note what the fast path deliberately does *not* touch: `vl_pending` /
        // `vl_index` (no `vsetvl*` can be inside a run, so the VL queue cannot be
        // consumed here) and the marker/trace-region state.
        self.fast_stats.fast_instrs += n as u64;
        self.fast_stats.runs_applied += 1;
        Some(n)
    }

    /// Per-instruction path: commit exactly one instruction, the one at
    /// `window[index]`.
    ///
    /// `window` is passed whole (rather than just the PC) for the ROI v1
    /// `EventAndValue` back-scan, which recovers a marker's `rs1`/`rs2` by
    /// re-deriving them from preceding `li`s. See
    /// `InstructionDecoder::extract_event_and_value_from_trace`.
    fn commit_one(
        &mut self,
        ctx: &mut LoopCtx,
        src: CodeSrc,
        window: &[u64],
        index: usize,
    ) -> Result<()> {
        let pc = window[index];
        let vlen_bytes = ctx.vlen_bytes;
        // A shipped block's function range is scoped to that block: another
        // version of the code at the same PCs may belong to another JIT
        // function, so the range cached from the previous block cannot stand.
        if index == 0 && matches!(src, CodeSrc::Shipped(_)) {
            ctx.cached_func_range = None;
        }
        // Shipped code's JIT name, looked up before `decoder` borrows `self`.
        // Only needed when the cached range misses; memoized per block ID.
        let in_cached_range = ctx
            .cached_func_range
            .as_ref()
            .is_some_and(|(range, _, _)| range.contains(&pc));
        let jit_fn = match src {
            CodeSrc::Shipped(id) if !in_cached_range => Some(self.jit_func(id)),
            _ => None,
        };
        let decoder = match src {
            CodeSrc::Module(m) => &self.modules.decoder.dec[m],
            CodeSrc::Shipped(id) => self
                .shipped_code
                .get(&id)
                .and_then(Option::as_ref)
                .expect("a shipped-code block has its decoder built before commit"),
        };
        self.fast_stats.slow_instrs += 1;

        // Decode instruction at this PC (with its cached classification and
        // ROI-marker verdict).
        match decoder.get_instruction_class_and_marker_at(pc) {
            Ok((ins, ins_bytes, ins_class, pc_marker)) => {
                // Check if PC is within cached function range
                let in_cache = ctx
                    .cached_func_range
                    .as_ref()
                    .map(|(range, _, _)| range.contains(&pc))
                    .unwrap_or(false);

                if !in_cache {
                    // `resolve_in_module` (not the module-scanning
                    // `resolve_to_name_index_and_range`) since the decoder
                    // lookup above already found the owning module; the
                    // returned index is global (offset-adjusted), so it
                    // stays unique across every module for
                    // `StatsAccumulator`'s function map.
                    let resolved = match src {
                        CodeSrc::Module(m) => self
                            .modules
                            .resolver
                            .resolve_in_module(m, pc)
                            .map(|(n, i, r)| (n.to_owned(), i, r)),
                        // Rewritten code inside a known function keeps that
                        // function's name (the cached range above would give
                        // it anyway); code no symbol covers -- a JIT buffer --
                        // takes the name its jitdump record carries (`[jit]`
                        // without one), scoped to this block.
                        CodeSrc::Shipped(id) => {
                            let sym = self
                                .modules
                                .resolver
                                .module_for(pc)
                                .and_then(|m| self.modules.resolver.resolve_in_module(m, pc))
                                .map(|(n, i, r)| (n.to_owned(), i, r));
                            sym.or_else(|| {
                                let (n, i) = jit_fn.clone().unwrap_or_else(|| {
                                    unreachable!("block {id}: JIT name looked up on a range miss")
                                });
                                Some((n, i, window[0]..window[window.len() - 1] + 4))
                            })
                        }
                    };
                    match resolved {
                        Some((name, index, range)) => {
                            ctx.cached_func_range = Some((range, name, index));
                        }
                        None => {
                            ctx.cached_func_range = None;
                        }
                    }
                }

                let func_index_opt = ctx.cached_func_range.as_ref().map(|(_, _, index)| *index);
                let func_name_opt = ctx
                    .cached_func_range
                    .as_ref()
                    .map(|(_, name, _)| name.as_str());

                // ========== Step 1: Handle ROI Markers ==========
                if let Some(marker) = pc_marker {
                    // Markers are the only instructions that can change the
                    // active-region set; force a rebuild of the cached ID
                    // list before the next non-marker instruction counts.
                    ctx.region_ids_dirty = true;

                    // Snapshot active region IDs BEFORE processing the marker.
                    // Marker instructions (e.g. begin/end of a nested region)
                    // should still be counted for regions that were already
                    // active before this marker fires.
                    ctx.pre_marker_region_ids.clear();
                    for r in self.region_tracker.all_active_regions().iter() {
                        ctx.pre_marker_region_ids.push(r.region_id);
                    }
                    let pre_marker_event_id = self
                        .region_tracker
                        .current_event_region()
                        .map(|r| r.region_id);

                    let rt_marker = ctx.markers_by_pc.get_mut(&pc).and_then(|q| q.pop_front());
                    let marker_ctx = MarkerCtx {
                        pc,
                        decoder,
                        pcs: window,
                        pc_index: index,
                        rt_marker: rt_marker.as_ref(),
                        ins_bytes,
                    };
                    let events = self.marker_handler.handle_marker(
                        marker,
                        &marker_ctx,
                        &mut self.region_tracker,
                        self.stats.region_roi_map_mut(),
                        &mut self.next_region_id,
                    );

                    // local import for this part of the code only
                    use crate::processing::enricher::region_tracker::RegionKind;
                    use crate::processing::enricher::RegionEvent;

                    // Process region events. Stack and event regions are
                    // recorded identically here: only the trace emitter cares
                    // which kind a region is.
                    for event in &events {
                        match event {
                            RegionEvent::Started {
                                region_id,
                                name,
                                kind,
                            } => {
                                // Resolve this region's call-tree node once,
                                // here, and carry the index to the end marker:
                                // the exit path then costs two integer adds
                                // instead of re-deriving the whole call path
                                // from region names.
                                let flame_node = if self.roi_flamegraph {
                                    let parent = self.region_tracker.parent_flame_node(*kind);
                                    let node =
                                        self.roi_flame_builder.enter(parent, *region_id, name);
                                    // Park it on the tracker's own entry so it
                                    // cannot drift from the region stack that
                                    // defines the call path.
                                    match kind {
                                        RegionKind::Stack => {
                                            self.region_tracker.set_stack_top_flame_node(node)
                                        }
                                        RegionKind::Event => {
                                            self.region_tracker.set_event_flame_node(node)
                                        }
                                    }
                                    node
                                } else {
                                    crate::processing::roi_flamegraph::FLAME_ROOT
                                };
                                Self::record_roi_start(
                                    &mut self.open_roi_starts,
                                    *region_id,
                                    self.stats.global_roi().instructions,
                                    flame_node,
                                );
                                // Region already registered in stats by marker_handler.
                            }
                            RegionEvent::Ended { region_id, .. } => {
                                Self::record_roi_end(
                                    &mut self.open_roi_starts,
                                    &mut self.roi_flame_builder,
                                    *region_id,
                                    self.stats.global_roi().instructions,
                                );
                            }
                        }

                        // Emit trace event for this region event
                        self.trace.handle_region_event(event);
                    }

                    // R-type ROI markers (add/sub/or/and x0, rs1, rs2) are
                    // real CPU instructions that occupy a cycle. They must
                    // be counted for any regions that were already active
                    // *before* this marker was processed (e.g. a nested
                    // begin_region inside an outer region).
                    //
                    // However, the region that is being *started* or *ended*
                    // by this marker must NOT be counted: the begin marker
                    // is not part of the new region.
                    //
                    // The end marker is NOT part of the region being closed.
                    //
                    // In general, think logically: "instructions should be counted if they execute".
                    // - So counting add/or/sub/etc from x0 is no different to other dst registers.
                    // - Think of how hardware counters would operate - and match thier behaviour.
                    let is_rtype_marker = matches!(
                        marker,
                        RoiMarker::BeginRegion
                            | RoiMarker::EndRegion
                            | RoiMarker::EventAndValue
                            | RoiMarker::NameEvent
                            | RoiMarker::EventString
                            | RoiMarker::ValueString
                            | RoiMarker::ParallelBegin
                    );
                    if is_rtype_marker {
                        // Collect region IDs that were started or ended by
                        // this marker so we can exclude them from counting.
                        // A switch emits both an end and a start, so both of
                        // its regions land here.
                        let excluded_ids: Vec<usize> =
                            events.iter().filter_map(RegionEvent::region_id).collect();

                        if let Some(eid) = pre_marker_event_id {
                            ctx.pre_marker_region_ids.push(eid);
                        }
                        ctx.pre_marker_region_ids
                            .retain(|id| !excluded_ids.contains(id));
                        if !ctx.pre_marker_region_ids.is_empty() {
                            let delta = crate::common::InsnDelta::new(
                                &ins_class,
                                &ins,
                                self.vl_tracker.current_vl,
                                self.vl_tracker.current_sew,
                                self.vl_tracker.current_lmul,
                                vlen_bytes,
                            );
                            self.stats.count_instruction(
                                &delta,
                                func_index_opt,
                                func_name_opt,
                                &ctx.pre_marker_region_ids,
                            );
                            // Mirror the same inclusion rule for the per-PC
                            // profile (marker instrs are counted only when a
                            // pre-marker region was active — same as global).
                            self.pc_profile.record(
                                pc,
                                &ins,
                                ins_bytes,
                                func_index_opt,
                                &delta,
                                self.vl_tracker.current_lmul,
                                None, // markers never write vl
                            );
                        }
                    }

                    // A begin marker that opens a *nested* region is itself
                    // attributed (tallied above) to the still-open parent, not
                    // to the region it opens. That tally happens strictly
                    // after `record_roi_start` snapshotted `begin_instr` for
                    // the new region, so the counter bump would otherwise be
                    // (wrongly) included in the new region's own [begin, end)
                    // window. Re-snapshot `begin_instr` now, after any tally
                    // for this marker instruction has been applied, so the
                    // new region's window starts strictly after it.
                    for region_id in events.iter().filter_map(RegionEvent::started_region_id) {
                        if let Some(stack) = self.open_roi_starts.get_mut(&region_id) {
                            if let Some(entry) = stack.last_mut() {
                                entry.0 = self.stats.global_roi().instructions;
                            }
                        }
                    }
                    return Ok(());
                }

                // ========== Step 2: Track VL/SEW ==========
                // A `vsetvl` takes SEW and LMUL from a register, and a matrix
                // instruction needs lambda: the tracer sent what it saw. For
                // the latter SEW and LMUL are already the tracked ones.
                let vtype = if ctx.vtype_slots.get(index).copied().unwrap_or(false) {
                    let Some(fields) = ctx.vtype_pending.pop_front() else {
                        anyhow::bail!(
                            "VTYPE slot at PC {pc:#x} found no record queued; the decoder \
                             checks each block's records against its flagged slots, so \
                             this is a consumer bug"
                        );
                    };
                    // A reserved SEW is an illegal vtype, which sets vl = 0.
                    if fields.sew <= 3 {
                        self.vl_tracker.current_sew = Some(fields.sew);
                        self.vl_tracker.current_lmul = Lmul::from_vlmul(fields.lmul);
                    }
                    Some(fields)
                } else {
                    None
                };
                let vl_value = self.vl_tracker.process_instruction(
                    &ins,
                    pc,
                    &ctx.vl_pending,
                    &mut ctx.vl_index,
                )?;

                // Emit VL counter event if changed
                if let Some(vl) = vl_value {
                    if let Some(sew) = self.vl_tracker.current_sew {
                        // Convert SEW index to actual bit width
                        let sew_bits = match sew {
                            0 => 8,
                            1 => 16,
                            2 => 32,
                            3 => 64,
                            _ => {
                                log::warn!("Invalid SEW value: {}", sew);
                                return Ok(());
                            }
                        };
                        self.trace.emit_vl_counter(sew_bits, vl);
                    }
                }

                // ========== Step 3: Accumulate Statistics ==========
                // Build the list of active region IDs (reusing the
                // pre-allocated buffer) only when the region set can
                // actually have changed. Only marker instructions open or
                // close regions, and every one of them returns early above
                // after setting the dirty flag -- so between two markers
                // this list is invariant, and rebuilding it by walking the
                // tracker on each of the ~306M instructions was pure
                // repetition.
                if ctx.region_ids_dirty {
                    Self::rebuild_active_region_ids(
                        &self.region_tracker,
                        &mut ctx.active_region_ids,
                    );
                    ctx.region_ids_dirty = false;
                }

                // Resolve the per-PC class against the live `vtype` state
                // once per instruction, here: the aggregate counters and
                // the per-PC profile below both consume the exact same
                // contribution, so neither has to re-derive it.
                let mut delta = crate::common::InsnDelta::new(
                    &ins_class,
                    &ins,
                    self.vl_tracker.current_vl,
                    self.vl_tracker.current_sew,
                    self.vl_tracker.current_lmul,
                    vlen_bytes,
                );

                if let Some(fields) = vtype {
                    delta.set_matrix_macs(&ins_class, fields, vlen_bytes);
                }

                // Pair this execution with its traced mask count if the
                // producer flagged this slot of the block (on the BBT path
                // `window` is the block and `index` the slot; the E-Trace path
                // never has flags). The pop happens even when the count is 0:
                // what matters is that the queue stays aligned with the slots.
                if ctx.mask_slots.get(index).copied().unwrap_or(false) {
                    let Some(lanes) = ctx.mask_pending.pop_front() else {
                        anyhow::bail!(
                            "MASK slot at PC {pc:#x} found no lane count queued; the \
                             decoder checks each block's counts against its flagged \
                             slots, so this is a consumer bug"
                        );
                    };
                    // Measured against the VL the producer saw at the op,
                    // capped at what this execution counts: a masked
                    // fault-only-first load reports lanes against the
                    // *requested* vl while the elements here are counted at the
                    // trimmed one, and `elems - inactive` must not go negative.
                    // See the `RoiInfo` accounting caveats.
                    delta.inactive =
                        crate::common::insn_class::inactive_elems(&ins_class, delta.vl, lanes)
                            .min(delta.elems);
                }

                // Update statistics (single method call handles all scopes)
                self.stats.count_instruction(
                    &delta,
                    func_index_opt,
                    func_name_opt,
                    &ctx.active_region_ids,
                );

                // Record the per-PC profile at the same point the global
                // aggregate is bumped, so Σ exec_count == global instructions.
                self.pc_profile.record(
                    pc,
                    &ins,
                    ins_bytes,
                    func_index_opt,
                    &delta,
                    self.vl_tracker.current_lmul,
                    vl_value, // Some(vl) iff this is the vsetvl* that set it
                );

                // ========== Step 4: Emit Trace Counters ==========
                // Interval-throttled: check inline and skip the call in the
                // overwhelmingly common not-yet-due case.
                if self.trace.should_emit_vpu_counters() {
                    self.trace.emit_vpu_counters(self.stats.global_roi());
                }

                // Increment global instruction counter in trace emitter
                self.trace.tick();
            }
            Err(e) => {
                log::warn!("Failed to decode instruction at PC {:#x}: {:?}", pc, e);
            }
        }

        Ok(())
    }
    /// Refill `out` with the currently-active ROI region IDs (stack regions
    /// plus the current event region), as Step 3 of the main loop does.
    ///
    /// An associated function on the one field it reads so the batched path can
    /// call it while other fields of `self` are mutably borrowed.
    fn rebuild_active_region_ids(region_tracker: &RegionTracker, out: &mut Vec<usize>) {
        out.clear();
        for r in region_tracker.all_active_regions().iter() {
            out.push(r.region_id);
        }
        if let Some(event_region) = region_tracker.current_event_region() {
            out.push(event_region.region_id);
        }
    }

    // ==================== ROI execution tracking ====================

    /// Push a region-start onto the open-region stack for `region_id`.
    ///
    /// Taken as an associated function on the individual fields (rather than
    /// `&mut self`) so it can be called from inside the region-event loop,
    /// which holds an immutable borrow of the event list.
    fn record_roi_start(
        open: &mut OpenRoiStarts,
        region_id: usize,
        begin_instr: u64,
        flame_node: crate::processing::roi_flamegraph::FlameNodeIdx,
    ) {
        open.entry(region_id)
            .or_default()
            .push((begin_instr, flame_node));
    }

    /// Pop the most recent open start for `region_id` and fold its instruction
    /// window into the streaming ROI flamegraph.
    ///
    /// A no-op if no matching start is open (e.g. an end marker seen before any
    /// begin), or if `flame_node` is
    /// [`FLAME_ROOT`](crate::processing::roi_flamegraph::FLAME_ROOT) because
    /// flamegraph tracking is off.
    fn record_roi_end(
        open: &mut OpenRoiStarts,
        builder: &mut crate::processing::roi_flamegraph::StreamingRoiFlamegraph,
        region_id: usize,
        end_instr: u64,
    ) {
        if let Some(stack) = open.get_mut(&region_id) {
            if let Some((begin_instr, flame_node)) = stack.pop() {
                builder.accumulate(flame_node, end_instr.saturating_sub(begin_instr));
            }
        }
    }

    /// Take the streaming ROI flamegraph builder recorded so far, leaving a fresh builder.
    pub fn take_roi_flamegraph_builder(
        &mut self,
    ) -> crate::processing::roi_flamegraph::StreamingRoiFlamegraph {
        std::mem::take(&mut self.roi_flame_builder)
    }

    // ==================== Source & assembly annotation ====================

    /// Whether the per-PC annotation profile is being recorded.
    pub fn annotate_enabled(&self) -> bool {
        self.pc_profile.is_enabled()
    }

    /// Populate `instruction_mix` for every function-scoped and the global
    /// `RoiInfo` from this hart's per-PC profile.
    ///
    /// This is the only thing that ever fills `instruction_mix`: the mix is not
    /// accumulated live (the per-instruction hashmap probe that used to do so
    /// measured as a very heavy runtime cost), it is derived once here from the
    /// per-PC execution counts. No-op when annotate wasn't enabled -- there is
    /// no `PcProfile` to derive from, so those scopes report no mix.
    ///
    /// Call this once, after all instructions for this hart have been
    /// processed, and before `take_pc_profile`/`performance_data` (it reads
    /// the still-populated `pc_profile`).
    pub fn apply_deferred_instruction_mix(&mut self) {
        if !self.pc_profile.is_enabled() {
            return;
        }
        self.flush_run_pc_profiles();
        let pc_profile = &self.pc_profile;
        for (func_index, roi) in self.stats.function_map_mut().iter_mut() {
            roi.set_instruction_mix_from_pc_profile(
                pc_profile.instruction_mix_for_function(*func_index),
            );
        }
        self.stats
            .global_roi_mut()
            .set_instruction_mix_from_pc_profile(pc_profile.instruction_mix_all());
    }

    /// Multiply the batched fast path's run-execution counts out into the per-PC
    /// profile.
    ///
    /// The fast path records only "this run executed once more at this vtype";
    /// this turns those counts into the per-PC records the annotation report
    /// needs, by walking the *static* run tables (a few thousand `(run, vtype)`
    /// pairs) rather than the trace.
    ///
    /// Idempotent -- it drains the counters -- so it can be (and is) called from
    /// both `apply_deferred_instruction_mix` and `take_pc_profile`, whichever
    /// reads the profile first.
    fn flush_run_pc_profiles(&mut self) {
        if !self.pc_profile.is_enabled() {
            return;
        }
        for (module_index, cache) in self.run_caches.iter().enumerate() {
            let Some(decoder) = self.modules.decoder.dec.get(module_index) else {
                continue;
            };
            cache.distribute_pc_profile(&mut self.pc_profile, decoder);
        }
        self.block_cache
            .distribute_pc_profile(&mut self.pc_profile, &self.modules.decoder);
    }

    /// Take this hart's per-PC profile, leaving a fresh (identically-gated) one
    /// behind. Used to merge per-hart profiles before report generation.
    pub fn take_pc_profile(&mut self) -> PcProfile {
        let enabled = self.pc_profile.is_enabled();
        self.flush_run_pc_profiles();
        // Cache counts for a PC's *first* execution arrive before its record
        // exists (the footprint walk runs ahead of the commit), so they are held
        // aside until now.
        self.pc_profile.flush_pending_cache();
        std::mem::replace(&mut self.pc_profile, PcProfile::new(enabled))
    }

    /// Build the source & assembly annotation report, joining `profile` with
    /// this enricher's ELF resolvers (function names + DWARF line table)
    /// across every module — main binary, shared libraries, and VDSO — so
    /// hot functions inside e.g. `libggml`/`libc` get their own annotated
    /// page just like main-binary functions. Source-line interleaving only
    /// applies where `--src-dir` covers the module's DWARF paths (typically
    /// the main binary and any co-located libraries); other modules still
    /// get an asm-only page via the same code path.
    ///
    /// Renders every page exactly once, then (a) writes them to the `html/`
    /// subdirectory of the configured output directory as gzipped
    /// `annotate_*.html.gz` artifacts and (b)
    /// returns the pages gzipped as `(logical_filename, gzip_bytes)` for the
    /// in-memory HTTP store, which serves them with `Content-Encoding: gzip`.
    pub fn build_annotation_report(&self, profile: &PcProfile) -> Vec<(String, Vec<u8>)> {
        let t_start = std::time::Instant::now();
        let pages = super::annotate::render_all(
            &self.modules.resolver,
            profile,
            &self.source_dirs,
            &self.modules.decoder,
            self.output_dir.as_deref(),
        );
        let t_render = t_start.elapsed().as_secs_f64();
        // Compress once and use the same bytes for both consumers: the on-disk
        // artifacts and the in-memory HTTP store (which serves them verbatim
        // with `Content-Encoding: gzip`). Deflating each page twice made
        // `miniz_oxide` 3.5% of whole-process samples.
        let gz: Vec<(String, Vec<u8>)> = super::annotate::gzip_pages(pages);
        let t_gzip = t_start.elapsed().as_secs_f64() - t_render;

        match self.output_dir {
            Some(ref dir) => {
                let out_dir = dir.join("html");
                super::annotate::write_pages_gz(&gz, &out_dir);
                let t_write = t_start.elapsed().as_secs_f64() - t_gzip;

                log::info!(
                    "annotated {} pages, rendered in {:.3}s, gziped in {:.3}s, disk write {:.3}s.",
                    gz.len(),
                    t_render,
                    t_gzip,
                    t_write
                );
            }
            None => log::warn!("annotate: no output dir configured; skipping on-disk report"),
        }

        gz
    }

    // ==================== Public API Methods ====================

    /// Get performance data including all ROIs (functions, regions, global)
    pub fn performance_data(&mut self) -> PerformanceData {
        self.stats.performance_data()
    }

    /// Get all ROI statistics (functions + regions) sorted by instruction count
    pub fn get_sorted_rois(&self) -> Vec<RoiInfo> {
        self.stats.get_sorted_rois()
    }

    /// Flush accumulated trace packets to disk
    pub fn flush_trace(&mut self) -> Result<()> {
        self.trace.flush()
    }

    /// Check if trace packets need flushing and flush if threshold exceeded
    pub fn maybe_flush_trace(&mut self) -> Result<()> {
        self.trace.maybe_flush()
    }

    /// Write the synthetto trace to a file (legacy method, calls flush)
    pub fn write_trace(&mut self, path: &std::path::Path) -> Result<()> {
        self.trace.write(path)
    }

    /// The other half of the `vl`-completeness gate: call once the whole trace
    /// has been decoded, to assert the `vl`
    /// stream was fully consumed.
    ///
    /// `process_instruction` catches a `vsetvl*` with no `vl` behind it; this
    /// catches the opposite, a `vl` with no `vsetvl*` in front of it — which
    /// means the tracer emitted a value the decoder never attributed, so every
    /// `vl` after the extra one was off by a step and the underrun check could
    /// not see it (the counts still balanced).
    pub fn check_vl_stream_exhausted(&self) -> Result<()> {
        if !self.vl_pending.is_empty() {
            anyhow::bail!(
                "vl stream not exhausted at end of trace: {} value(s) left over \
                 ({:?}...). Each one is a vl the tracer emitted that no decoded \
                 vsetvl* claimed, so vl was misattributed from the first surplus \
                 value onwards.",
                self.vl_pending.len(),
                &self.vl_pending[..self.vl_pending.len().min(8)],
            );
        }
        Ok(())
    }

    /// The `MASK`-stream twin of [`check_vl_stream_exhausted`](Self::check_vl_stream_exhausted):
    /// every lane count the tracer emitted must have been popped by the masked
    /// op it describes.
    ///
    /// The decoder already checks this per block, so a leftover here means a
    /// consumer bug (a flagged slot committed without popping) rather than a
    /// bad trace.
    pub fn check_mask_stream_exhausted(&self) -> Result<()> {
        if !self.mask_pending.is_empty() {
            let left: Vec<u64> = self.mask_pending.iter().copied().take(8).collect();
            anyhow::bail!(
                "mask stream not exhausted at end of trace: {} lane count(s) left \
                 over ({left:?}...). Each one is a MASK record the tracer emitted \
                 that no decoded masked vector op claimed, so the inactive-lane \
                 figures were misattributed from the first surplus record onwards.",
                self.mask_pending.len(),
            );
        }
        Ok(())
    }

    /// Reset all accumulated statistics and state
    pub fn reset_statistics(&mut self) {
        self.stats.reset();
        self.vl_tracker = VlTracker::new();
        self.vl_pending.clear();
        self.mask_pending.clear();
        self.marker_pending.clear();
        self.marker_handler = MarkerHandler::new();
        self.pc_profile = PcProfile::new(self.pc_profile.is_enabled());
        self.next_region_id = 0;
        self.open_roi_starts.clear();
        self.roi_flame_builder =
            crate::processing::roi_flamegraph::StreamingRoiFlamegraph::default();
        // Note: region_tracker is managed by marker_handler, no need to reset
    }

    /// Get the current vector length state
    pub fn current_vl(&self) -> Option<u32> {
        self.vl_tracker.current_vl
    }

    /// Instructions committed by this enricher so far, over every batch and both
    /// paths. The BBT consumer never builds a PC array, so this — not a batch
    /// length — is the instruction count the run report is built from.
    pub fn instructions_committed(&self) -> u64 {
        self.fast_stats.fast_instrs + self.fast_stats.slow_instrs
    }

    /// VL values handed to this enricher so far, over every batch.
    pub fn vl_values_delivered(&self) -> u64 {
        self.fast_stats.vl_values
    }
}

impl Enricher {
    /// Report batched-enrichment coverage for this hart, at `debug` level.
    ///
    /// Called once during finalization (not from `Drop`: the builder methods move
    /// fields out of `self`, which a `Drop` impl would forbid).
    ///
    /// `mismatch` is the number to watch: it counts runs whose statically
    /// predicted PC sequence did not match what the trace retired, and should be
    /// ~0 on a clean trace.
    pub fn log_fast_path_stats(&self) {
        let s = &self.fast_stats;
        if s.fast_instrs == 0 && s.slow_instrs == 0 {
            return;
        }
        let total = s.fast_instrs + s.slow_instrs;
        let runs_built: u64 = self.run_caches.iter().map(|c| c.runs_built()).sum();
        let deltas_built: u64 = self.run_caches.iter().map(|c| c.deltas_built()).sum();
        log::debug!(
            "hart {}: run-cache fast path: {} of {} instructions batched ({:.1}%) \
             over {} run applications (mean {:.2} insns/run); {} instructions on the \
             per-instruction path; mismatch={} overrun={} func_straddle={}; \
             {} static runs analysed, {} (run, vtype) aggregates built",
            self.hart_id,
            s.fast_instrs,
            total,
            100.0 * s.fast_instrs as f64 / total as f64,
            s.runs_applied,
            s.fast_instrs as f64 / s.runs_applied.max(1) as f64,
            s.slow_instrs,
            s.mismatches,
            s.batch_overruns,
            s.func_straddles,
            runs_built,
            deltas_built,
        );
        if s.blocks_seen > 0 {
            log::debug!(
                "hart {}: BBT block memo: {} block entries committed over {} distinct \
                 static blocks ({} unusable), {} (segment, vtype) aggregates built; \
                 {} entries committed without a memo, {} decoded from shipped bytes",
                self.hart_id,
                s.blocks_seen,
                self.block_cache.blocks_interned(),
                self.block_cache.blocks_unusable(),
                self.block_cache.deltas_built(),
                s.blocks_unmemoized,
                s.blocks_shipped,
            );
        }
    }
}

#[cfg(test)]
mod roi_execution_memory_tests {
    use super::*;
    use crate::processing::roi_flamegraph::{StreamingRoiFlamegraph, FLAME_ROOT};

    /// Drives `n` complete begin/end ROI marker pairs through the same
    /// `record_roi_start`/`record_roi_end` calls `transform_optimized` makes,
    /// resolving the call-tree node once up front exactly as the `Started` arm
    /// does. Returns the final `(open_roi_starts, builder)` state.
    fn run_n_roi_cycles(n: u64) -> (OpenRoiStarts, StreamingRoiFlamegraph) {
        let mut open = OpenRoiStarts::default();
        let mut builder = StreamingRoiFlamegraph::default();
        const REGION_ID: usize = 0;

        for i in 0..n {
            let flame_node = builder.enter(FLAME_ROOT, REGION_ID, "hot_loop_region");
            Enricher::record_roi_start(&mut open, REGION_ID, i * 100, flame_node);
            Enricher::record_roi_end(&mut open, &mut builder, REGION_ID, i * 100 + 50);
        }

        (open, builder)
    }

    /// This is the regression test for a memory balloon: a long run through a
    /// hot ROI region used to push one
    /// `RoiExecution` per enter/exit into a `Vec` that only the flamegraph
    /// report ever read, so a loop entered millions of times held millions of
    /// records for the run's entire duration. Streaming aggregation is keyed by
    /// call path instead, so one hot region is one node no matter how many times
    /// it is entered -- while still counting every execution.
    #[test]
    fn streaming_flamegraph_stays_bounded_in_hot_loops() {
        const ITERATIONS: u64 = 2_000_000;
        let (open, builder) = run_n_roi_cycles(ITERATIONS);

        assert_eq!(
            builder.node_count(),
            1,
            "one call path must stay one node across {ITERATIONS} cycles"
        );
        assert_eq!(
            builder.executions(),
            ITERATIONS,
            "every completed cycle must still be counted"
        );
        // The open-region stack must also fully drain on each matched
        // begin/end pair -- otherwise the growth would just move from the
        // builder into `open_roi_starts`.
        assert!(
            open.get(&0).is_none_or(|stack| stack.is_empty()),
            "open_roi_starts must drain on every matched begin/end pair"
        );
    }

    /// With flamegraph tracking off the enricher carries `FLAME_ROOT` as the
    /// node index, which `accumulate` must ignore rather than fold into the
    /// first real node.
    #[test]
    fn flame_root_node_index_accumulates_nothing() {
        let mut open = OpenRoiStarts::default();
        let mut builder = StreamingRoiFlamegraph::default();

        for i in 0..1_000u64 {
            Enricher::record_roi_start(&mut open, 0, i * 100, FLAME_ROOT);
            Enricher::record_roi_end(&mut open, &mut builder, 0, i * 100 + 50);
        }

        assert!(builder.is_empty());
        assert!(!builder.has_executions());
    }

    /// An end marker with no matching begin must not pop somebody else's frame
    /// or record a bogus execution.
    #[test]
    fn unmatched_end_marker_records_nothing() {
        let mut open = OpenRoiStarts::default();
        let mut builder = StreamingRoiFlamegraph::default();

        Enricher::record_roi_end(&mut open, &mut builder, 7, 500);

        assert!(!builder.has_executions());
    }

    /// A grown program image must be interchangeable with the one it grew
    /// from for everything already computed: same module indices, same global
    /// function indices, the old modules shared rather than rebuilt -- and the
    /// new module's PCs now resolvable.
    #[test]
    fn with_segments_appends_without_disturbing_existing_indices() {
        let read = |rel: &str| -> Arc<[u8]> {
            let path = format!("{}/../../test_bins/{rel}", env!("CARGO_MANIFEST_DIR"));
            Arc::from(std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}")))
        };
        let main = read("flash/flash.riscv");
        let lib = read("linker_flavours/libadd.so");
        let lib_base = 0x7f00_0000_0000u64;

        let (dec, res) = Modules::build(vec![(0, main.clone())]);
        let before = Modules {
            decoder: MultiDecoder { dec },
            resolver: MultiResolver::new(res),
        };
        // A real function of the main binary, by global index.
        let entry = elf::ElfBytes::<elf::endian::LittleEndian>::minimal_parse(&main)
            .unwrap()
            .ehdr
            .e_entry;
        let (name_before, global_index, _) = before
            .resolver
            .resolve_to_name_index_and_range(entry)
            .map(|(n, i, r)| (n.to_string(), i, r))
            .expect("the main binary's entry point resolves to a function");

        // Any PC inside the library's executable range.
        let lib_pc = |m: &Modules| {
            (lib_base..lib_base + 0x10_0000)
                .step_by(2)
                .find(|&pc| m.resolver.module_for(pc).is_some())
        };
        assert_eq!(lib_pc(&before), None, "nothing maps the library yet");

        let after = before.with_segments(vec![(lib_base, lib)]);

        assert_eq!(after.len(), before.len() + 1);
        for (i, (old, new)) in before
            .decoder
            .dec
            .iter()
            .zip(&after.decoder.dec)
            .enumerate()
        {
            assert_eq!(format!("{old:?}"), format!("{new:?}"), "module {i} changed");
        }
        assert_eq!(
            after.resolver.from_index(global_index).unwrap(),
            name_before,
            "a global function index handed out before the update must keep its meaning"
        );
        let pc = lib_pc(&after).expect("the library's code is resolvable after the update");
        assert_eq!(after.resolver.module_for(pc), Some(before.len()));
        assert_eq!(after.decoder.find_decoder_index_for(pc), Some(before.len()));
    }
}

/// Address of `name` in `vmask_carry_merge.riscv`, read from its symbol
/// table: the link address depends on the toolchain that built it.
#[cfg(test)]
fn carry_merge_symbol(name: &str) -> u64 {
    use object::{Object, ObjectSymbol};
    let path =
        crate::workspace_root().join("test_bins/asm_validation/bins/vmask_carry_merge.riscv");
    let data = std::fs::read(&path).expect("read vmask_carry_merge.riscv");
    let file = object::File::parse(&*data).expect("parse vmask_carry_merge.riscv");
    file.symbols()
        .find(|s| s.name() == Ok(name))
        .unwrap_or_else(|| panic!("no symbol {name} in {}", path.display()))
        .address()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::processing::{DataProcessor, TraceBatch, TraceFormat};
    use turbo_tracer_shared::bbt::{
        bbt_block, bbt_mask, bbt_vl, desc_size_byte, encode_block_desc, encode_chunk,
    };

    /// Decode one BBT chunk for `vmask_carry_merge.riscv` and enrich it,
    /// returning `(function, vector_elements, vector_elements_inactive)` for
    /// every function that counted vector elements.
    fn enrich_carry_merge_chunk(dict: &[u8], records: &[u32]) -> Result<Vec<(String, u64, u64)>> {
        crate::common::SYSTEM_VLEN.set_bytes(128);
        let meta = ElfMetadata::new(
            crate::workspace_root().join("test_bins/asm_validation/bins/vmask_carry_merge.riscv"),
        );
        let mut enricher = Enricher::new(&meta)?;
        let recs: Vec<u8> = records.iter().flat_map(|w| w.to_le_bytes()).collect();
        let chunk = encode_chunk(dict, &recs);
        let mut result = Ok(());
        DataProcessor::new(&meta, TraceFormat::Bbt)?
            .process_trace_channel(&chunk, |batch| {
                if let TraceBatch::Blocks(blocks) = batch {
                    result = enricher.transform_blocks(blocks, BatchSideChannels::EMPTY);
                }
            })
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        result?;
        let mut out: Vec<(String, u64, u64)> = enricher
            .performance_data()
            .functions
            .iter()
            .filter(|f| f.vector_elements > 0)
            .map(|f| {
                (
                    f.name.to_string(),
                    f.vector_elements,
                    f.vector_elements_inactive,
                )
            })
            .collect();
        out.sort();
        Ok(out)
    }

    /// The dictionary for `_start`'s first block (`li`, `vsetvli`, ending the
    /// block) and the three instructions at `masked_ops` (`vadd.vv v0.t`,
    /// `vfadd.vv v0.t`, then `vmerge.vvm` from `carry_merge_ops`), with the
    /// given mask-slot flags on the latter.
    fn dict(flags: [bool; 3]) -> Vec<u8> {
        let mut d = Vec::new();
        encode_block_desc(&mut d, 0, carry_merge_symbol("_start"), &[4, 4]);
        encode_block_desc(
            &mut d,
            1,
            carry_merge_symbol("masked_ops"),
            &flags.map(|f| desc_size_byte(4, f, false)),
        );
        d
    }

    /// The decoder pairs counts with the slots the *producer* flagged and
    /// never classifies an instruction itself: flag the `vadd` and -- which no
    /// predicate of its own would call masked -- the `vmerge`, and the counts
    /// land on exactly those two, leaving the masked `vfadd` between them at
    /// full width because the producer did not flag it.
    #[test]
    fn mask_counts_land_on_the_producer_flagged_slots() {
        let got = enrich_carry_merge_chunk(
            &dict([true, false, true]),
            &[
                bbt_block(0),
                bbt_vl(8),
                bbt_block(1),
                bbt_mask(3),
                bbt_mask(5),
            ],
        )
        .expect("a consistent stream enriches");
        assert_eq!(
            got,
            vec![
                ("carry_merge_ops".to_string(), 8, 5),
                ("masked_ops".to_string(), 16, 3),
            ]
        );
    }

    /// No flags (a trace recorded with `mask_capture=off`): nothing is
    /// subtracted anywhere, and nothing is popped or expected.
    #[test]
    fn no_flagged_slots_means_no_inactive_counts() {
        let got =
            enrich_carry_merge_chunk(&dict([false; 3]), &[bbt_block(0), bbt_vl(8), bbt_block(1)])
                .expect("a stream without lane capture enriches");
        assert_eq!(
            got,
            vec![
                ("carry_merge_ops".to_string(), 8, 0),
                ("masked_ops".to_string(), 16, 0),
            ]
        );
    }

    /// A block that brings fewer counts than it flags is refused at that
    /// block, before anything is attributed.
    #[test]
    fn a_short_block_is_refused() {
        let err = enrich_carry_merge_chunk(
            &dict([true, false, true]),
            &[bbt_block(0), bbt_vl(8), bbt_block(1), bbt_mask(3)],
        )
        .expect_err("one count for two flagged slots must fail");
        assert!(
            format!("{err:#}").contains("flags 2 instruction"),
            "{err:#}"
        );
    }
}

/// Code the program image does not hold -- a JIT buffer, or text rewritten at
/// run time -- arrives with its bytes in the BBT dictionary entry and must be
/// decoded from them, by block ID, rather than looked up in the ELF by PC.
#[cfg(test)]
mod shipped_code_tests {
    use super::*;
    use crate::processing::data_processor::{DataProcessor, TraceBatch, TraceFormat};
    use turbo_tracer_shared::bbt::{bbt_block, bbt_vl, encode_block_desc_with_code, encode_chunk};

    /// An anonymous-`mmap` address, far from the test binary's text.
    const JIT_PC: u64 = 0x7fff_0000;
    const ADD_T0_T0_A0: u32 = 0x00a2_82b3;
    const SUB_T0_T0_A0: u32 = 0x40a2_82b3;
    const ADDI_A0_A0_M1: u32 = 0xfff5_0513;
    const LI_T0_8: u32 = 0x0080_0293;
    const ORI_T0_ZERO_8: u32 = 0x0080_6293;
    const VSETVLI: u32 = 0x0582_f057;

    fn words(ws: &[u32]) -> Vec<u8> {
        ws.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// `(name, instructions, instruction_mix)` per function, sorted by name.
    fn enrich(dict: &[u8], records: &[u32]) -> Vec<(String, u64, BTreeMap<String, u64>)> {
        crate::common::SYSTEM_VLEN.set_bytes(128);
        let meta = ElfMetadata::new(
            crate::workspace_root().join("test_bins/asm_validation/bins/vmask_carry_merge.riscv"),
        );
        let mut enricher = Enricher::new(&meta).unwrap().with_annotate(true);
        let chunk = encode_chunk(dict, &words(records));
        let mut result = Ok(());
        DataProcessor::new(&meta, TraceFormat::Bbt)
            .unwrap()
            .process_trace_channel(&chunk, |batch| {
                if let TraceBatch::Blocks(blocks) = batch {
                    result = enricher.transform_blocks(blocks, BatchSideChannels::EMPTY);
                }
            })
            .unwrap();
        result.unwrap();
        enricher.apply_deferred_instruction_mix();
        let mut out: Vec<_> = enricher
            .performance_data()
            .functions
            .iter()
            .map(|f| {
                (
                    f.name.to_string(),
                    f.instructions,
                    f.instruction_mix.clone(),
                )
            })
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    use std::collections::BTreeMap;

    /// A JIT loop body rewritten in place (`add` -> `sub`, as toyjit-style
    /// patching does): two dictionary IDs at one PC, neither in the ELF. Each
    /// execution must be decoded from its own ID's bytes -- keyed by PC, the
    /// second version would be counted as the first.
    #[test]
    fn jit_code_is_decoded_from_shipped_bytes_by_block_id() {
        let mut d = Vec::new();
        let v1 = words(&[ADD_T0_T0_A0, ADDI_A0_A0_M1]);
        let v2 = words(&[SUB_T0_T0_A0, ADDI_A0_A0_M1]);
        encode_block_desc_with_code(&mut d, 0, JIT_PC, &[4, 4], Some(&v1));
        encode_block_desc_with_code(&mut d, 1, JIT_PC, &[4, 4], Some(&v2));
        let got = enrich(
            &d,
            &[
                bbt_block(0),
                bbt_block(0),
                bbt_block(0),
                bbt_block(1),
                bbt_block(1),
            ],
        );
        assert_eq!(got.len(), 1, "everything lands in one bucket: {got:?}");
        let (name, n, mix) = &got[0];
        assert_eq!(name, SHIPPED_CODE_FUNC_NAME);
        assert_eq!(*n, 10);
        assert_eq!(mix.get("add"), Some(&3));
        assert_eq!(mix.get("sub"), Some(&2));
        assert_eq!(mix.get("addi"), Some(&5));
    }

    /// Shipped bytes that match the image take the ordinary path (memo
    /// caches); shipped bytes that differ from the image at the same PC --
    /// self-modifying code -- are decoded from the shipment instead, and still
    /// count under the function whose symbol covers the PC.
    #[test]
    fn shipped_bytes_are_used_only_where_the_image_differs() {
        // `_start` of `vmask_carry_merge.riscv`: `li t0, 8; vsetvli zero, t0, e64, m1, ta, mu`.
        let start_pc = carry_merge_symbol("_start");
        let mut d = Vec::new();
        let same = words(&[LI_T0_8, VSETVLI]);
        let rewritten = words(&[ORI_T0_ZERO_8, VSETVLI]);
        encode_block_desc_with_code(&mut d, 0, start_pc, &[4, 4], Some(&same));
        encode_block_desc_with_code(&mut d, 1, start_pc, &[4, 4], Some(&rewritten));
        let got = enrich(
            &d,
            &[
                bbt_block(0),
                bbt_vl(2),
                bbt_block(1),
                bbt_vl(2),
                bbt_block(1),
                bbt_vl(2),
            ],
        );
        assert_eq!(got.len(), 1, "{got:?}");
        let (name, n, mix) = &got[0];
        assert_eq!((name.as_str(), *n), ("_start", 6));
        // The image's `li` (an `addi`) once, the rewritten `ori` twice: the
        // version at the same PC is a separate instruction, not more `addi`s.
        assert_eq!(mix.get("addi"), Some(&1), "{mix:?}");
        assert_eq!(mix.get("ori"), Some(&2), "{mix:?}");
        assert_eq!(mix.get("vsetvli"), Some(&3), "{mix:?}");
    }

    /// Run BBT `records` over dictionary `dict` with `dir` as the workdir;
    /// per function: (name, instructions, instruction mix).
    fn enrich_in(
        dir: &std::path::Path,
        dict: &[u8],
        records: &[u32],
    ) -> Vec<(String, u64, BTreeMap<String, u64>)> {
        crate::common::SYSTEM_VLEN.set_bytes(128);
        let meta = ElfMetadata::new(
            crate::workspace_root().join("test_bins/asm_validation/bins/vmask_carry_merge.riscv"),
        );
        let mut enricher = Enricher::new(&meta)
            .unwrap()
            .with_annotate(true)
            .with_output_dir(dir.to_path_buf());
        let chunk = encode_chunk(dict, &words(records));
        let mut result = Ok(());
        DataProcessor::new(&meta, TraceFormat::Bbt)
            .unwrap()
            .process_trace_channel(&chunk, |batch| {
                if let TraceBatch::Blocks(blocks) = batch {
                    result = enricher.transform_blocks(blocks, BatchSideChannels::EMPTY);
                }
            })
            .unwrap();
        result.unwrap();
        enricher.apply_deferred_instruction_mix();
        let mut out: Vec<_> = enricher
            .performance_data()
            .functions
            .iter()
            .filter(|f| f.instructions > 0)
            .map(|f| {
                let mix = f.instruction_mix.iter().map(|(k, v)| (k.to_string(), *v));
                (f.name.to_string(), f.instructions, mix.collect())
            })
            .collect();
        out.sort();
        out
    }

    fn jit_workdir(tag: &str) -> std::path::PathBuf {
        // `tag` names the test, not a path: keep it from escaping the temp dir.
        let safe: String = tag
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        // Test-only; `safe` is reduced to [A-Za-z0-9_] above.
        // nosemgrep: tmp.global-rules.rules.input-validation-path-traversal-2
        let dir = std::env::temp_dir().join(format!("turbo_jitdump_{safe}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    /// Write `(index, name, code)` records to the tracer's per-process dump.
    fn write_dump(dir: &std::path::Path, recs: &[(u64, &str, Vec<u8>)]) {
        use turbo_tracer_shared::jitdump::{JitCode, JitDumpWriter};
        let mut w = JitDumpWriter::create(dir, 1).unwrap();
        for (index, name, code) in recs {
            let rec = JitCode {
                addr: JIT_PC,
                index: *index,
                name: (*name).into(),
                code: code.clone(),
            };
            w.append(&rec, 1).unwrap();
        }
    }

    /// A block outside the image with no dictionary bytes is decoded from the
    /// tracer's jitdump in `<workdir>/jit/`, matched by block ID even when
    /// another version of the code sits at the same address -- and is named
    /// by its record.
    #[test]
    fn code_without_dictionary_bytes_is_read_from_the_jitdump() {
        let dir = jit_workdir("bytes");
        write_dump(
            &dir,
            &[
                (0, "v0", words(&[ADD_T0_T0_A0, ADDI_A0_A0_M1])),
                (1, "v1", words(&[SUB_T0_T0_A0, ADDI_A0_A0_M1])),
            ],
        );
        let mut d = Vec::new();
        encode_block_desc_with_code(&mut d, 0, JIT_PC, &[4, 4], None);
        encode_block_desc_with_code(&mut d, 1, JIT_PC, &[4, 4], None);
        let got = enrich_in(&dir, &d, &[bbt_block(0), bbt_block(1), bbt_block(1)]);
        let mix = |pairs: &[(&str, u64)]| -> BTreeMap<String, u64> {
            pairs.iter().map(|(k, v)| (k.to_string(), *v)).collect()
        };
        assert_eq!(
            got,
            vec![
                ("v0".into(), 2, mix(&[("add", 1), ("addi", 1)])),
                ("v1".into(), 4, mix(&[("addi", 2), ("sub", 2)])),
            ]
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Blocks carrying their own bytes still take their names from the
    /// jitdump: blocks of one JIT kernel aggregate under its name, and a block
    /// the dump has no record for stays in the `[jit]` bucket.
    #[test]
    fn jit_blocks_are_named_by_their_jitdump_records() {
        let dir = jit_workdir("names");
        let (v0, v1) = (
            words(&[ADD_T0_T0_A0, ADDI_A0_A0_M1]),
            words(&[SUB_T0_T0_A0, ADDI_A0_A0_M1]),
        );
        write_dump(
            &dir,
            &[
                (0, "jit:brgemm<f32>", v0.clone()),
                (1, "jit:brgemm<f32>", v1.clone()),
            ],
        );
        let mut d = Vec::new();
        encode_block_desc_with_code(&mut d, 0, JIT_PC, &[4, 4], Some(&v0));
        encode_block_desc_with_code(&mut d, 1, JIT_PC, &[4, 4], Some(&v1));
        encode_block_desc_with_code(&mut d, 2, JIT_PC, &[4, 4], Some(&v1));
        let got = enrich_in(&dir, &d, &[bbt_block(0), bbt_block(1), bbt_block(2)]);
        let names: Vec<(&str, u64)> = got.iter().map(|(n, i, _)| (n.as_str(), *i)).collect();
        assert_eq!(names, vec![("[jit]", 2), ("jit:brgemm<f32>", 4)]);
        assert_eq!(got[1].2.get("add"), Some(&1));
        assert_eq!(got[1].2.get("sub"), Some(&1));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Function indices of JIT names are stable per name and map back.
    #[test]
    fn jit_function_indices_round_trip() {
        let a = jit_func_index("jit:test_round_trip_a");
        assert_eq!(jit_func_index("jit:test_round_trip_a"), a);
        assert_ne!(jit_func_index("jit:test_round_trip_b"), a);
        assert_eq!(jit_func_name(a).as_deref(), Some("jit:test_round_trip_a"));
        assert_eq!(
            jit_func_name(SHIPPED_CODE_FUNC_INDEX).as_deref(),
            Some(SHIPPED_CODE_FUNC_NAME)
        );
        assert_eq!(jit_func_name(5), None);
    }

    /// No dictionary bytes and no jitdump either: still an error, since
    /// dropping the block would under-count the run.
    #[test]
    fn code_found_nowhere_is_still_refused() {
        crate::common::SYSTEM_VLEN.set_bytes(128);
        let meta = ElfMetadata::new(
            crate::workspace_root().join("test_bins/asm_validation/bins/vmask_carry_merge.riscv"),
        );
        let mut enricher = Enricher::new(&meta).unwrap();
        let mut d = Vec::new();
        encode_block_desc_with_code(&mut d, 0, JIT_PC, &[4], None);
        let chunk = encode_chunk(&d, &words(&[bbt_block(0)]));
        let mut result = Ok(());
        DataProcessor::new(&meta, TraceFormat::Bbt)
            .unwrap()
            .process_trace_channel(&chunk, |batch| {
                if let TraceBatch::Blocks(blocks) = batch {
                    result = enricher.transform_blocks(blocks, BatchSideChannels::EMPTY);
                }
            })
            .unwrap();
        assert!(result.is_err());
    }
}
