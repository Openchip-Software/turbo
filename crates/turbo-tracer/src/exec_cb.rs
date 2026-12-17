//! Execution-callback registration that accepts only `Fn` closures.
//!
//! qemu-rs registers execution callbacks with an `FnMut` bound, but QEMU calls
//! one registered callback from every vCPU thread that runs its block or
//! instruction. In user mode every guest thread is a vCPU, and all of them share
//! the same translated code, so a multi-threaded guest runs the same closure on
//! several threads at once. A closure that mutates a captured value then races
//! with itself and silently loses updates (measured: ~58% of increments lost
//! with 8 guest threads).
//!
//! An `Fn` closure can still capture state, but only read it, so concurrent
//! calls are fine. Per-vCPU state goes through the `vcpu_idx` the callback is
//! given (`VCPUArray`, scoreboards); state shared between vCPUs needs atomics or
//! a lock.
//!
//! Register execution callbacks only through [`RegisterExec`]. `clippy.toml`
//! makes calling qemu-rs's `register_*_callback*` methods directly a lint error
//! everywhere except this module.

// This module is the one place allowed to call the FnMut registration methods.
#![allow(clippy::disallowed_methods)]

use qemu_plugin::{CallbackFlags, Instruction, TranslationBlock, VCPUIndex};

/// Register a callback to run each time this block or instruction executes.
pub(crate) trait RegisterExec {
    /// Like `register_execute_callback`: the callback cannot read registers.
    fn on_exec<F>(&self, cb: F)
    where
        F: Fn(VCPUIndex) + Send + Sync + 'static,
    {
        self.on_exec_flags(cb, CallbackFlags::QEMU_PLUGIN_CB_NO_REGS);
    }

    /// Like `register_execute_callback_flags`.
    fn on_exec_flags<F>(&self, cb: F, flags: CallbackFlags)
    where
        F: Fn(VCPUIndex) + Send + Sync + 'static;
}

impl RegisterExec for TranslationBlock<'_> {
    fn on_exec_flags<F>(&self, cb: F, flags: CallbackFlags)
    where
        F: Fn(VCPUIndex) + Send + Sync + 'static,
    {
        self.register_execute_callback_flags(cb, flags);
    }
}

impl RegisterExec for Instruction<'_> {
    fn on_exec_flags<F>(&self, cb: F, flags: CallbackFlags)
    where
        F: Fn(VCPUIndex) + Send + Sync + 'static,
    {
        self.register_execute_callback_flags(cb, flags);
    }
}
