//! Inference: image decoding, the tiny anchor-free detector used as the
//! reference detect pipeline, pre/post processing, mAP evaluation and ONNX
//! export.
//!
//! The exported `.onnx` graph mirrors the portable runtime 1:1 (AveragePool ->
//! Transpose -> Reshape -> MatMul -> Add -> Sigmoid, plus a global mean size
//! head), so the portable runtime and ONNX Runtime compute the same function.

pub mod error;
pub mod eval;
pub mod image;
pub mod model;
pub mod onnx;

pub use error::InferenceError;
pub use eval::{evaluate, Metrics};
pub use image::{cell_features, decode_image, letterbox_rgb, RgbImage, MAX_IMAGE_BYTES};
pub use model::{Detection, GtBox, Sample, TinyDetector};
pub use onnx::{export_onnx, ONNX_PRODUCER};

pub const INPUT_SIZE: u32 = 96;
pub const GRID: u32 = 12;
pub const CONF_THRESHOLD: f32 = 0.30;
pub const IOU_THRESHOLD: f32 = 0.50;
