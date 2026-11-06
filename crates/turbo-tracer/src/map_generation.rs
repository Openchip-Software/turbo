//! The memory-map generation: which version of `turbo_metadata.json` the trace
//! written so far can be resolved against.
//!
//! The contract, which the consumer relies on to decode a live trace without
//! ever meeting a PC it cannot place:
//!
//! 1. A generation is [`publish`]ed only *after* the metadata naming it is on
//!    disk (the write is a rename, so it is complete when it is visible).
//! 2. A newly mapped object's metadata is written before any of its code is
//!    translated (see `on_translation_block_translate`), so before any of it
//!    can execute and appear in a trace record.
//! 3. Every batch is stamped with [`current`] when it is cut, which is after
//!    every record in it was produced.
//!
//! So the generation a batch carries is never older than the metadata that
//! lists every object its PCs belong to.

use std::sync::atomic::{AtomicU64, Ordering};

/// `0` until the first metadata write: only the main binary can be running.
static MAP_GENERATION: AtomicU64 = AtomicU64::new(0);

/// The newest generation whose metadata is on disk.
///
/// `SeqCst` rather than `Acquire`: this is read once per flushed batch, so the
/// cost is irrelevant, and it keeps the ordering argument above independent
/// of how QEMU happens to synchronise translation with execution on another
/// vCPU thread.
pub(crate) fn current() -> u64 {
    MAP_GENERATION.load(Ordering::SeqCst)
}

/// The generation the next metadata write should carry.
pub(crate) fn next() -> u64 {
    current() + 1
}

/// Record that metadata of `generation` is now on disk. Callers write first,
/// then publish; publishing a generation whose write failed would let batches
/// claim objects no metadata describes.
pub(crate) fn publish(generation: u64) {
    MAP_GENERATION.fetch_max(generation, Ordering::SeqCst);
}
