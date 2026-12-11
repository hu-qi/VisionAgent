//! Domain model for VisionAgent: datasets, annotations, exchange formats,
//! managed-path guard, and the task state machine.

pub mod annotation;
pub mod dataset;
pub mod error;
pub mod exchange;
pub mod guard;
pub mod task;
pub mod time;

pub use annotation::BBox;
pub use dataset::{Dataset, Split};
pub use error::DomainError;
pub use guard::PathGuard;
pub use task::{TaskKind, TaskRecord, TaskStatus};
