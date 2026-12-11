use axum::http::header;
use axum::response::IntoResponse;

/// Single source of truth for the frontend API contract.
pub const PATH: &str = "/openapi.json";
const SPEC: &str = include_str!("../openapi.json");

pub async fn spec() -> impl IntoResponse {
    ([(header::CONTENT_TYPE, "application/json")], SPEC)
}
