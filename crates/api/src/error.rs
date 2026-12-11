use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;
use visionagent_domain::DomainError;
use visionagent_inference::InferenceError;
use visionagent_storage::StorageError;
use visionagent_tasks::TaskError;

#[derive(Debug)]
pub enum ApiError {
    BadRequest(String),
    NotFound(String),
    Conflict(String),
    UnsupportedMedia(String),
    TooLarge(String),
    Internal(String),
}

impl ApiError {
    fn parts(&self) -> (StatusCode, &'static str, &str) {
        match self {
            ApiError::BadRequest(m) => (StatusCode::BAD_REQUEST, "bad_request", m),
            ApiError::NotFound(m) => (StatusCode::NOT_FOUND, "not_found", m),
            ApiError::Conflict(m) => (StatusCode::CONFLICT, "conflict", m),
            ApiError::UnsupportedMedia(m) => {
                (StatusCode::UNSUPPORTED_MEDIA_TYPE, "unsupported_media", m)
            }
            ApiError::TooLarge(m) => (StatusCode::PAYLOAD_TOO_LARGE, "too_large", m),
            ApiError::Internal(m) => (StatusCode::INTERNAL_SERVER_ERROR, "internal", m),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, code, message) = self.parts();
        (
            status,
            Json(json!({"error": {"code": code, "message": message}})),
        )
            .into_response()
    }
}

impl From<std::io::Error> for ApiError {
    fn from(e: std::io::Error) -> Self {
        ApiError::Internal(format!("io: {e}"))
    }
}

impl From<DomainError> for ApiError {
    fn from(e: DomainError) -> Self {
        match e {
            DomainError::PathEscape(m) => ApiError::BadRequest(format!("path rejected: {m}")),
            DomainError::Io(m) => ApiError::Internal(format!("io: {m}")),
            other => ApiError::BadRequest(other.to_string()),
        }
    }
}

impl From<InferenceError> for ApiError {
    fn from(e: InferenceError) -> Self {
        match e {
            InferenceError::UnsupportedFormat => {
                ApiError::UnsupportedMedia("expected a PNG or binary PPM image".into())
            }
            InferenceError::TooLarge(n) => {
                ApiError::TooLarge(format!("image payload exceeds {n} bytes"))
            }
            InferenceError::ModelUnavailable(m) => {
                ApiError::Conflict(format!("model artifact unavailable: {m}"))
            }
            InferenceError::InvalidInput(m) => ApiError::BadRequest(m),
            InferenceError::InvalidDimensions { width, height } => {
                ApiError::BadRequest(format!("invalid image dimensions {width}x{height}"))
            }
            InferenceError::Decode(m) => ApiError::BadRequest(format!("image decode: {m}")),
            InferenceError::ModelInvalid(m) => ApiError::Conflict(format!("model invalid: {m}")),
        }
    }
}

impl From<StorageError> for ApiError {
    fn from(e: StorageError) -> Self {
        match e {
            StorageError::NotFound(m) => ApiError::NotFound(m),
            StorageError::Conflict(m) => ApiError::Conflict(m),
            StorageError::Sqlite(ref inner) => {
                let text = inner.to_string();
                if text.contains("UNIQUE") {
                    ApiError::Conflict("resource already exists".into())
                } else {
                    ApiError::Internal(format!("sqlite: {text}"))
                }
            }
            other => ApiError::Internal(other.to_string()),
        }
    }
}

impl From<TaskError> for ApiError {
    fn from(e: TaskError) -> Self {
        match e {
            TaskError::Payload(m) => ApiError::BadRequest(m),
            TaskError::NotFound(m) => ApiError::NotFound(m),
            TaskError::Domain(d) => d.into(),
            TaskError::Inference(i) => i.into(),
            TaskError::Storage(s) => s.into(),
            TaskError::Io(m) => ApiError::Internal(format!("io: {m}")),
            TaskError::Json(e) => ApiError::Internal(format!("json: {e}")),
        }
    }
}
