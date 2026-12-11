use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq)]
pub enum InferenceError {
    #[error("image payload exceeds the {0} byte limit")]
    TooLarge(usize),
    #[error("unsupported image format (expected PNG or binary PPM P5/P6)")]
    UnsupportedFormat,
    #[error("image decode failed: {0}")]
    Decode(String),
    #[error("image dimensions are invalid: {width}x{height}")]
    InvalidDimensions { width: u32, height: u32 },
    #[error("model artifact missing or unreadable: {0}")]
    ModelUnavailable(String),
    #[error("invalid model payload: {0}")]
    ModelInvalid(String),
    #[error("invalid inference input: {0}")]
    InvalidInput(String),
}

impl From<std::io::Error> for InferenceError {
    fn from(e: std::io::Error) -> Self {
        InferenceError::ModelUnavailable(e.to_string())
    }
}
