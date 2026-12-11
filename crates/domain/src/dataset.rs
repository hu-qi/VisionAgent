use crate::DomainError;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Split {
    Train,
    Val,
}

impl Split {
    pub fn as_str(&self) -> &'static str {
        match self {
            Split::Train => "train",
            Split::Val => "val",
        }
    }
    pub fn parse(s: &str) -> Result<Self, DomainError> {
        match s {
            "train" => Ok(Split::Train),
            "val" | "valid" | "validation" => Ok(Split::Val),
            other => Err(DomainError::InvalidDataset(format!(
                "unknown split {other:?}"
            ))),
        }
    }

    /// Relative media path for `file_name` inside this split.
    /// Split-scoped so the same file name in train and val stays two images.
    pub fn image_rel(&self, file_name: &str) -> String {
        format!("images/{}/{}", self.as_str(), file_name)
    }

    /// Relative YOLO label path for the image file `file_name`.
    /// Keyed on the full file name (not the stem) and split-scoped, so
    /// `a.png`/`a.ppm` or train/val twins can never share one label file.
    pub fn label_rel(&self, file_name: &str) -> String {
        format!("labels/{}/{}.txt", self.as_str(), file_name)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Dataset {
    pub id: i64,
    pub name: String,
    pub classes: Vec<String>,
    pub root: String,
    pub created_at_ms: i64,
}

impl Dataset {
    pub fn new(name: &str, classes: Vec<String>, root: String) -> Result<Self, DomainError> {
        let name = name.trim();
        if name.is_empty() || name.len() > 120 {
            return Err(DomainError::InvalidDataset(
                "name must be 1..=120 chars".into(),
            ));
        }
        if classes.is_empty() || classes.len() > 256 {
            return Err(DomainError::InvalidDataset(
                "classes must be 1..=256 entries".into(),
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for c in &classes {
            let trimmed = c.trim();
            if trimmed.is_empty() || trimmed.len() > 64 {
                return Err(DomainError::InvalidDataset(
                    "class names must be 1..=64 chars".into(),
                ));
            }
            if !seen.insert(trimmed.to_string()) {
                return Err(DomainError::InvalidDataset(format!(
                    "duplicate class {trimmed:?}"
                )));
            }
        }
        Ok(Self {
            id: 0,
            name: name.to_string(),
            classes: classes.iter().map(|c| c.trim().to_string()).collect(),
            root,
            created_at_ms: crate::time::now_ms(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dataset_rejects_duplicate_and_empty_classes() {
        assert!(Dataset::new("d", vec![], "/tmp/x".into()).is_err());
        assert!(Dataset::new("d", vec!["a".into(), "a".into()], "/tmp/x".into()).is_err());
        assert!(Dataset::new("  ", vec!["a".into()], "/tmp/x".into()).is_err());
        assert!(Dataset::new("d", vec!["a".into()], "/tmp/x".into()).is_ok());
    }
}

/// Task lifecycle. Transitions are explicit so retries and idempotency are auditable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TaskStatus {
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

impl TaskStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            TaskStatus::Queued => "queued",
            TaskStatus::Running => "running",
            TaskStatus::Succeeded => "succeeded",
            TaskStatus::Failed => "failed",
            TaskStatus::Cancelled => "cancelled",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "queued" => TaskStatus::Queued,
            "running" => TaskStatus::Running,
            "succeeded" => TaskStatus::Succeeded,
            "failed" => TaskStatus::Failed,
            "cancelled" => TaskStatus::Cancelled,
            _ => return None,
        })
    }
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            TaskStatus::Succeeded | TaskStatus::Failed | TaskStatus::Cancelled
        )
    }
    pub fn can_transition(&self, to: TaskStatus) -> bool {
        matches!(
            (self, to),
            (TaskStatus::Queued, TaskStatus::Running)
                | (TaskStatus::Queued, TaskStatus::Cancelled)
                | (TaskStatus::Running, TaskStatus::Succeeded)
                | (TaskStatus::Running, TaskStatus::Failed)
                | (TaskStatus::Running, TaskStatus::Queued)
                | (TaskStatus::Running, TaskStatus::Cancelled)
                | (TaskStatus::Failed, TaskStatus::Queued)
        )
    }
    pub fn transition(&self, to: TaskStatus) -> Result<TaskStatus, DomainError> {
        if self.can_transition(to) {
            Ok(to)
        } else {
            Err(DomainError::InvalidTransition { from: *self, to })
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskKind {
    Train,
    Evaluate,
    Export,
    Deploy,
    Iterate,
}

impl TaskKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            TaskKind::Train => "train",
            TaskKind::Evaluate => "evaluate",
            TaskKind::Export => "export",
            TaskKind::Deploy => "deploy",
            TaskKind::Iterate => "iterate",
        }
    }
    pub fn parse(s: &str) -> Result<Self, DomainError> {
        Ok(match s {
            "train" => TaskKind::Train,
            "evaluate" => TaskKind::Evaluate,
            "export" => TaskKind::Export,
            "deploy" => TaskKind::Deploy,
            "iterate" => TaskKind::Iterate,
            other => {
                return Err(DomainError::InvalidDataset(format!(
                    "unknown task kind {other:?}"
                )))
            }
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TaskRecord {
    pub id: i64,
    pub kind: TaskKind,
    pub status: TaskStatus,
    pub attempts: u32,
    pub idem_key: Option<String>,
    pub payload: serde_json::Value,
    pub result: Option<serde_json::Value>,
    pub error: Option<String>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
}

#[cfg(test)]
mod transition_tests {
    use super::*;

    #[test]
    fn retry_allowed_only_from_running_or_failed() {
        assert!(TaskStatus::Queued.transition(TaskStatus::Running).is_ok());
        assert!(TaskStatus::Running.transition(TaskStatus::Queued).is_ok());
        assert!(TaskStatus::Running
            .transition(TaskStatus::Succeeded)
            .is_ok());
        assert!(TaskStatus::Succeeded
            .transition(TaskStatus::Running)
            .is_err());
        assert!(TaskStatus::Queued
            .transition(TaskStatus::Succeeded)
            .is_err());
        assert!(TaskStatus::Failed.transition(TaskStatus::Queued).is_ok());
    }
}
