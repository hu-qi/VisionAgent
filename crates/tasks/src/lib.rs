//! Local task queue / executor and the detect-pipeline orchestration
//! (train -> evaluate -> export -> deploy -> iterate).

pub mod exec;
pub mod pipeline;

pub use exec::Executor;
pub use pipeline::{decode_base64, load_split, safe_file_name, verify_artifact};
pub use pipeline::{
    deploy_model, evaluate_model, export_model, iterate_dataset, train_dataset, TaskError,
};

use std::path::PathBuf;

#[derive(Clone, Debug)]
pub struct TaskConfig {
    pub datasets_root: PathBuf,
    pub artifacts_root: PathBuf,
    pub max_attempts: u32,
    pub default_epochs: u32,
    pub seed: u64,
    /// Base URL used when recording deployment endpoints.
    pub api_base: String,
}

impl TaskConfig {
    pub fn new(datasets_root: impl Into<PathBuf>, artifacts_root: impl Into<PathBuf>) -> Self {
        Self {
            datasets_root: datasets_root.into(),
            artifacts_root: artifacts_root.into(),
            max_attempts: 3,
            default_epochs: 400,
            seed: 42,
            api_base: "http://127.0.0.1:8080".to_string(),
        }
    }
}
