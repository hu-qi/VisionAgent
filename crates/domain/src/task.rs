//! Task lifecycle and record types.
//! The state machine is re-exported from `dataset.rs`'s task section for
//! historical reasons; this module is the canonical import path.

pub use crate::dataset::{TaskKind, TaskRecord, TaskStatus};
