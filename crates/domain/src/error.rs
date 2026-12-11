use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum DomainError {
    #[error("invalid annotation: {0}")]
    InvalidAnnotation(String),
    #[error("invalid dataset: {0}")]
    InvalidDataset(String),
    #[error("invalid label file: {0}")]
    InvalidLabel(String),
    #[error("path escapes managed root: {0}")]
    PathEscape(String),
    #[error("invalid task transition: {from:?} -> {to:?}")]
    InvalidTransition {
        from: crate::TaskStatus,
        to: crate::TaskStatus,
    },
    #[error("unsupported exchange format: {0}")]
    UnsupportedFormat(String),
    #[error("io error: {0}")]
    Io(String),
}

impl From<std::io::Error> for DomainError {
    fn from(e: std::io::Error) -> Self {
        DomainError::Io(e.to_string())
    }
}
