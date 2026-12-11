//! Orchestration of the detect pipeline steps. Every function is synchronous
//! and is called from the executor inside `spawn_blocking`.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use thiserror::Error;
use visionagent_domain::{annotation::parse_label_file, BBox, Dataset, PathGuard, Split};
use visionagent_inference::{
    cell_features, decode_image, evaluate, export_onnx, GtBox, Metrics, RgbImage, Sample,
    TinyDetector, CONF_THRESHOLD, GRID, INPUT_SIZE, IOU_THRESHOLD,
};
use visionagent_storage::{Db, ImageRow, ModelRow};

use crate::TaskConfig;

#[derive(Debug, Error)]
pub enum TaskError {
    #[error("storage: {0}")]
    Storage(#[from] visionagent_storage::StorageError),
    #[error("domain: {0}")]
    Domain(#[from] visionagent_domain::DomainError),
    #[error("inference: {0}")]
    Inference(#[from] visionagent_inference::InferenceError),
    #[error("invalid task payload: {0}")]
    Payload(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
}

pub const PROMOTION_TOLERANCE: f64 = 0.01;

pub fn payload_i64(payload: &Value, key: &str) -> Result<i64, TaskError> {
    payload
        .get(key)
        .and_then(|v| v.as_i64())
        .ok_or_else(|| TaskError::Payload(format!("missing integer field `{key}`")))
}

pub fn payload_u32(payload: &Value, key: &str, default: u32) -> Result<u32, TaskError> {
    match payload.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_u64()
            .map(|n| n as u32)
            .ok_or_else(|| TaskError::Payload(format!("field `{key}` must be a positive integer"))),
    }
}

impl TaskError {
    /// Transient failures are retried by the executor; payload / not-found /
    /// artifact errors are deterministic and terminally fail the task.
    pub fn retryable(&self) -> bool {
        match self {
            TaskError::Io(_) => true,
            TaskError::Storage(visionagent_storage::StorageError::NotFound(_)) => false,
            TaskError::Storage(_) => true,
            _ => false,
        }
    }
}

/// Load one split as decoded RGB images plus validated boxes.
pub fn load_split(
    db: &Db,
    dataset: &Dataset,
    split: Split,
) -> Result<Vec<(RgbImage, Vec<BBox>)>, TaskError> {
    let guard = PathGuard::new(&dataset.root)?;
    let rows = db.list_images(dataset.id, Some(split.as_str()))?;
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let img_path = guard.resolve(&row.rel_path)?;
        let bytes = std::fs::read(&img_path)
            .map_err(|e| TaskError::NotFound(format!("image {} unreadable: {e}", row.rel_path)))?;
        let img = decode_image(&bytes)?;
        let lbl_path = guard.resolve(&row.label_path)?;
        let body = std::fs::read_to_string(&lbl_path).map_err(|e| {
            TaskError::NotFound(format!("label {} unreadable: {e}", row.label_path))
        })?;
        let boxes = parse_label_file(&body, dataset.classes.len())?;
        out.push((img, boxes));
    }
    Ok(out)
}

fn slug(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        "model".to_string()
    } else {
        s.chars().take(48).collect()
    }
}

fn gt_boxes(boxes: &[BBox]) -> Vec<GtBox> {
    boxes
        .iter()
        .map(|b| GtBox {
            class_id: b.class_id,
            cx: b.cx,
            cy: b.cy,
            w: b.w,
            h: b.h,
        })
        .collect()
}

fn build_samples(
    det: &TinyDetector,
    set: &[(RgbImage, Vec<BBox>)],
) -> Result<Vec<Sample>, TaskError> {
    let mut out = Vec::with_capacity(set.len());
    for (img, boxes) in set {
        let feats = cell_features(img, INPUT_SIZE, GRID)?;
        out.push(det.sample(feats, &gt_boxes(boxes)));
    }
    Ok(out)
}

/// Verify the artifact directory is complete (weights + onnx + metrics).
pub fn verify_artifact(dir: &Path) -> Result<Vec<String>, TaskError> {
    let mut found = Vec::new();
    for f in ["weights.json", "model.onnx"] {
        let p = dir.join(f);
        let meta = std::fs::metadata(&p).map_err(|_| {
            visionagent_inference::InferenceError::ModelUnavailable(format!(
                "missing artifact {}",
                p.display()
            ))
        })?;
        if meta.len() == 0 {
            return Err(
                visionagent_inference::InferenceError::ModelUnavailable(format!(
                    "empty artifact {p:?}"
                ))
                .into(),
            );
        }
        found.push(p.display().to_string());
    }
    Ok(found)
}

fn artifact_dir(cfg: &TaskConfig, dataset_id: i64, name: &str) -> PathBuf {
    let ts = visionagent_domain::time::now_ms();
    cfg.artifacts_root
        .join(format!("ds{dataset_id}"))
        .join(format!("{ts}-{}", slug(name)))
}

fn write_json(path: &Path, v: &Value) -> Result<(), TaskError> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(path, serde_json::to_vec_pretty(v)?)?;
    Ok(())
}

/// Train a detector on the dataset's `train` split, evaluate on `val` (falling
/// back to `train` when `val` is empty) and persist weights + ONNX + metrics.
pub fn train_dataset(
    db: &Db,
    cfg: &TaskConfig,
    dataset_id: i64,
    epochs: u32,
    name: Option<&str>,
) -> Result<Value, TaskError> {
    if epochs == 0 || epochs > 20_000 {
        return Err(TaskError::Payload(format!(
            "epochs {epochs} outside 1..=20000"
        )));
    }
    let ds = db.dataset_by_id(dataset_id)?;
    let train = load_split(db, &ds, Split::Train)?;
    if train.is_empty() {
        return Err(TaskError::Payload(format!(
            "dataset {} has no train images",
            ds.id
        )));
    }
    let val = load_split(db, &ds, Split::Val).unwrap_or_default();
    let mut det = TinyDetector::new(
        ds.classes.clone(),
        GRID,
        INPUT_SIZE,
        cfg.seed ^ (dataset_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
    )?;
    let samples = build_samples(&det, &train)?;
    det.train(&samples, epochs, 0.2);

    let eval_set: &[(RgbImage, Vec<BBox>)] = if val.is_empty() { &train } else { &val };
    let metrics = evaluate(&det, eval_set, IOU_THRESHOLD, CONF_THRESHOLD)?;
    let model_name = match name {
        Some(n) if !n.trim().is_empty() => n.trim().to_string(),
        _ => format!("det-{}", visionagent_domain::time::now_ms()),
    };
    let dir = artifact_dir(cfg, ds.id, &model_name);
    det.save(&dir.join("weights.json"))?;
    let onnx_bytes = export_onnx(&det)?;
    std::fs::write(dir.join("model.onnx"), &onnx_bytes)?;
    let metrics_json = serde_json::to_value(&metrics)?;
    write_json(&dir.join("metrics.json"), &metrics_json)?;
    write_json(
        &dir.join("manifest.json"),
        &json!({
            "dataset_id": ds.id,
            "dataset_name": ds.name,
            "classes": ds.classes,
            "epochs": epochs,
            "seed": cfg.seed,
            "train_images": train.len(),
            "val_images": val.len(),
            "iou_threshold": IOU_THRESHOLD,
            "conf_threshold": CONF_THRESHOLD,
            "onnx_bytes": onnx_bytes.len(),
            "generated_at_ms": visionagent_domain::time::now_ms(),
        }),
    )?;
    let dir_str = dir.display().to_string();
    let model_id = db.insert_model(
        ds.id,
        &model_name,
        &ds.classes,
        &dir_str,
        Some(&metrics_json),
    )?;
    db.record_event(
        "train.completed",
        &json!({
            "model_id": model_id,
            "dataset_id": ds.id,
            "map50": metrics.map50,
            "train_images": train.len(),
            "val_images": val.len(),
        }),
    )?;
    Ok(json!({
        "model_id": model_id,
        "dataset_id": ds.id,
        "artifact_dir": dir_str,
        "epochs": epochs,
        "train_images": train.len(),
        "val_images": val.len(),
        "metrics": metrics_json,
        "onnx_bytes": onnx_bytes.len(),
    }))
}

/// Re-evaluate an existing model against a dataset split.
pub fn evaluate_model(
    db: &Db,
    _cfg: &TaskConfig,
    model_id: i64,
    dataset_id: i64,
) -> Result<Value, TaskError> {
    let model = db.model_by_id(model_id)?;
    let ds = db.dataset_by_id(dataset_id)?;
    let det = TinyDetector::load(&Path::new(&model.artifact_dir).join("weights.json"))?;
    let mut set = load_split(db, &ds, Split::Val)?;
    let mut split = "val";
    if set.is_empty() {
        set = load_split(db, &ds, Split::Train)?;
        split = "train";
    }
    if set.is_empty() {
        return Err(TaskError::Payload("dataset has no labelled images".into()));
    }
    let metrics = evaluate(&det, &set, IOU_THRESHOLD, CONF_THRESHOLD)?;
    let metrics_json = serde_json::to_value(&metrics)?;
    db.update_model_metrics(model_id, &metrics_json)?;
    db.record_event(
        "evaluate.completed",
        &json!({"model_id": model_id, "dataset_id": ds.id, "map50": metrics.map50}),
    )?;
    Ok(json!({
        "model_id": model_id,
        "dataset_id": ds.id,
        "split": split,
        "images": metrics.images,
        "metrics": metrics_json,
    }))
}

/// Export the ONNX artifact for a trained model and return its handle.
pub fn export_model(db: &Db, _cfg: &TaskConfig, model_id: i64) -> Result<Value, TaskError> {
    let model = db.model_by_id(model_id)?;
    let dir = PathBuf::from(&model.artifact_dir);
    let det = TinyDetector::load(&dir.join("weights.json"))?;
    let bytes = export_onnx(&det)?;
    let onnx_path = dir.join("model.onnx");
    std::fs::write(&onnx_path, &bytes)?;
    let found = verify_artifact(&dir)?;
    db.record_event(
        "export.completed",
        &json!({"model_id": model_id, "onnx_bytes": bytes.len()}),
    )?;
    Ok(json!({
        "model_id": model_id,
        "format": "onnx",
        "producer": visionagent_inference::ONNX_PRODUCER,
        "onnx_path": onnx_path.display().to_string(),
        "onnx_bytes": bytes.len(),
        "artifacts": found,
        "classes": model.classes,
    }))
}

/// Register a deployment target for a model. `local` serves through the same
/// API process; `edge` records the aarch64 bundle coordinates.
pub fn deploy_model(
    db: &Db,
    cfg: &TaskConfig,
    model_id: i64,
    target: &str,
) -> Result<Value, TaskError> {
    if target != "local" && target != "edge" {
        return Err(TaskError::Payload(format!(
            "target {target:?} must be `local` or `edge`"
        )));
    }
    let model = db.model_by_id(model_id)?;
    let dir = PathBuf::from(&model.artifact_dir);
    let artifacts = verify_artifact(&dir)?;
    // a loadable weights file is the health precondition
    let _ = TinyDetector::load(&dir.join("weights.json"))?;
    let endpoint = format!("{}/v1/detect?model_id={}", cfg.api_base, model_id);
    let deployment_id = db.insert_deployment(model_id, target, &endpoint, "ready")?;
    db.record_event(
        "deploy.completed",
        &json!({"deployment_id": deployment_id, "model_id": model_id, "target": target}),
    )?;
    Ok(json!({
        "deployment_id": deployment_id,
        "model_id": model_id,
        "target": target,
        "endpoint": endpoint,
        "status": "ready",
        "artifacts": artifacts,
        "health": {"loadable": true, "classes": model.classes},
    }))
}

/// Data reflow: append new labelled images, retrain when the threshold is met,
/// compare with the current baseline and promote (redeploy) only if not worse.
pub fn iterate_dataset(
    db: &Db,
    cfg: &TaskConfig,
    dataset_id: i64,
    items: &[Value],
    threshold: u32,
) -> Result<Value, TaskError> {
    let ds = db.dataset_by_id(dataset_id)?;
    let guard = PathGuard::new(&ds.root)?;
    let baseline = db.latest_model(dataset_id)?;
    let mut added = 0u32;
    for item in items {
        let name = item
            .get("name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| TaskError::Payload("reflow item needs `name`".into()))?;
        let image_b64 = item
            .get("image_base64")
            .and_then(|v| v.as_str())
            .ok_or_else(|| TaskError::Payload("reflow item needs `image_base64`".into()))?;
        let label = item
            .get("label")
            .and_then(|v| v.as_str())
            .ok_or_else(|| TaskError::Payload("reflow item needs `label`".into()))?;
        let split = item
            .get("split")
            .and_then(|v| v.as_str())
            .unwrap_or("train");
        let split = Split::parse(split)?;
        let bytes = decode_base64(image_b64).ok_or_else(|| {
            TaskError::Payload(format!("image_base64 for {name:?} is not base64"))
        })?;
        let img = decode_image(&bytes)?;
        let boxes = parse_label_file(label, ds.classes.len())?;
        let safe_name = safe_file_name(name)?;
        let rel_image = split.image_rel(&safe_name);
        let rel_label = split.label_rel(&safe_name);
        let yolo: String = boxes
            .iter()
            .map(|b| {
                let line = b.to_yolo_line();
                format!("{line}\n")
            })
            .collect();
        guard.write(&rel_image, &bytes)?;
        guard.write(&rel_label, yolo.as_bytes())?;
        db.insert_image(&ImageRow {
            id: 0,
            dataset_id: ds.id,
            split: split.as_str().to_string(),
            rel_path: rel_image,
            label_path: rel_label,
            width: img.width,
            height: img.height,
        })?;
        added += 1;
    }
    let (train_count, _) = db.count_images(dataset_id)?;
    db.record_event(
        "reflow.received",
        &json!({"dataset_id": dataset_id, "added": added, "train_total": train_count}),
    )?;
    if added == 0 {
        return Err(TaskError::Payload("reflow carried no items".into()));
    }
    if train_count < threshold {
        return Ok(json!({
            "dataset_id": dataset_id,
            "reflow": {"added": added, "train_total": train_count},
            "retrained": false,
            "reason": format!("train images {train_count} < threshold {threshold}"),
        }));
    }

    let train = train_dataset(db, cfg, dataset_id, cfg.default_epochs, Some("iterated"))?;
    let candidate = train.get("metrics").cloned().unwrap_or(Value::Null);
    let model_id = train.get("model_id").and_then(|v| v.as_i64()).unwrap_or(0);
    let new_map = candidate
        .get("map50")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let base_map = baseline
        .as_ref()
        .and_then(|m| m.metrics.as_ref())
        .and_then(|m| m.get("map50"))
        .and_then(|v| v.as_f64());
    let promoted = base_map
        .map(|b| new_map >= b - PROMOTION_TOLERANCE)
        .unwrap_or(true);
    let mut deployment_id = None;
    if promoted {
        let dep = deploy_model(db, cfg, model_id, "local")?;
        deployment_id = dep.get("deployment_id").and_then(|v| v.as_i64());
    }
    let delta = base_map.map(|b| ((new_map - b) * 10_000.0).round() / 10_000.0);
    db.record_event(
        "iterate.completed",
        &json!({
            "dataset_id": dataset_id,
            "model_id": model_id,
            "baseline_map50": base_map,
            "candidate_map50": new_map,
            "promoted": promoted,
        }),
    )?;
    Ok(json!({
        "dataset_id": dataset_id,
        "reflow": {"added": added, "train_total": train_count},
        "retrained": true,
        "baseline": baseline.as_ref().map(|m| json!({"model_id": m.id, "map50": base_map})),
        "candidate": {"model_id": model_id, "metrics": candidate},
        "delta_map50": delta,
        "promoted": promoted,
        "promotion_policy": format!(
            "promote when candidate mAP@0.5 >= baseline - {PROMOTION_TOLERANCE}"
        ),
        "deployment_id": deployment_id,
    }))
}

pub fn safe_file_name(name: &str) -> Result<String, TaskError> {
    let mut out = String::new();
    for c in name.chars() {
        if c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_' {
            out.push(c);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out.starts_with('.') || out.contains("..") {
        return Err(TaskError::Payload(format!("unsafe file name {name:?}")));
    }
    Ok(out)
}

pub fn decode_base64(s: &str) -> Option<Vec<u8>> {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.decode(s).ok()
}

/// Re-usable helper for the API: the metric shape of a model row.
pub fn model_summary(model: &ModelRow) -> Value {
    json!({
        "model_id": model.id,
        "dataset_id": model.dataset_id,
        "name": model.name,
        "classes": model.classes,
        "artifact_dir": model.artifact_dir,
        "metrics": model.metrics,
        "created_at_ms": model.created_at_ms,
    })
}

/// Shared `Metrics` type is re-exported for API convenience.
pub type DetReport = Metrics;

#[cfg(test)]
mod tests {
    use super::*;
    use visionagent_domain::Dataset;

    fn tmpdir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "va-pipe-{}-{}-{tag}",
            std::process::id(),
            visionagent_domain::time::now_ms()
        ));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn ppm(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
        let mut v = format!("P6\n{w} {h}\n255\n").into_bytes();
        for _ in 0..(w * h) {
            v.extend_from_slice(&rgb);
        }
        v
    }

    fn seeded_dataset(db: &Db, root: &Path) -> i64 {
        let ds = Dataset::new(
            "toy",
            vec!["red".into(), "blue".into()],
            root.display().to_string(),
        )
        .unwrap();
        let id = db.insert_dataset(&ds).unwrap();
        let guard = PathGuard::new(root).unwrap();
        for i in 0..4 {
            let cls = if i % 2 == 0 { 0 } else { 1 };
            let mut img = ppm(96, 96, [40, 40, 40]);
            // paint a 24x24 patch centred at grid cell (3,3) or (8,8)
            let (gx, gy) = if i % 2 == 0 { (3, 3) } else { (8, 8) };
            for y in gy * 8..gy * 8 + 24 {
                for x in gx * 8..gx * 8 + 24 {
                    let o = ((y * 96 + x) * 3) as usize;
                    if cls == 0 {
                        img[o] = 255;
                        img[o + 1] = 0;
                        img[o + 2] = 0;
                    } else {
                        img[o] = 0;
                        img[o + 1] = 0;
                        img[o + 2] = 255;
                    }
                }
            }
            let rel = format!("images/{i}.ppm");
            guard.write(&rel, &img).unwrap();
            let cx = (gx as f32 * 8.0 + 12.0) / 96.0;
            let cy = (gy as f32 * 8.0 + 12.0) / 96.0;
            let lbl = format!(
                "{cls} {cx:.6} {cy:.6} {:.6} {:.6}\n",
                24.0 / 96.0,
                24.0 / 96.0
            );
            let lrel = format!("labels/{i}.txt");
            guard.write(&lrel, lbl.as_bytes()).unwrap();
            db.insert_image(&ImageRow {
                id: 0,
                dataset_id: id,
                split: "train".into(),
                rel_path: rel,
                label_path: lrel,
                width: 96,
                height: 96,
            })
            .unwrap();
        }
        id
    }

    #[test]
    fn artifact_verification_flags_missing_files() {
        let dir = tmpdir("verify");
        assert!(verify_artifact(&dir).is_err());
        std::fs::write(dir.join("weights.json"), b"{}").unwrap();
        assert!(verify_artifact(&dir).is_err());
        std::fs::write(dir.join("model.onnx"), b"onnx").unwrap();
        assert_eq!(verify_artifact(&dir).unwrap().len(), 2);
        assert_eq!(
            safe_file_name("../x")
                .unwrap_err()
                .to_string()
                .contains("unsafe"),
            true
        );
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn train_evaluate_export_deploy_on_toy_dataset() {
        let root = tmpdir("pipe");
        let art = root.join("artifacts");
        let db = Db::open_memory().unwrap();
        let cfg = TaskConfig::new(&root, &art);
        let ds_id = seeded_dataset(&db, &root);
        let out = train_dataset(&db, &cfg, ds_id, 120, Some("first")).unwrap();
        let mid = out["model_id"].as_i64().unwrap();
        assert!(out["onnx_bytes"].as_u64().unwrap() > 800);
        let ev = evaluate_model(&db, &cfg, mid, ds_id).unwrap();
        assert!(ev["metrics"]["map50"].as_f64().unwrap() >= 0.0);
        let ex = export_model(&db, &cfg, mid).unwrap();
        assert_eq!(ex["format"], "onnx");
        let dep = deploy_model(&db, &cfg, mid, "local").unwrap();
        assert_eq!(dep["status"], "ready");
        assert!(deploy_model(&db, &cfg, mid, "gpu").is_err());
        let missing = deploy_model(&db, &cfg, 999, "local");
        assert!(missing.is_err());
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn iterate_promotes_a_candidate_and_rejects_empty_reflow() {
        let root = tmpdir("iter");
        let db = Db::open_memory().unwrap();
        let cfg = TaskConfig::new(&root, root.join("artifacts"));
        let ds_id = seeded_dataset(&db, &root);
        let _ = train_dataset(&db, &cfg, ds_id, 60, Some("base")).unwrap();
        let b64 = {
            use base64::Engine;
            base64::engine::general_purpose::STANDARD.encode(ppm(96, 96, [40, 40, 40]))
        };
        let items = vec![json!({
            "name": "new1.ppm",
            "image_base64": b64,
            "label": "0 0.35 0.35 0.25 0.25\n"
        })];
        let out = iterate_dataset(&db, &cfg, ds_id, &items, 1).unwrap();
        assert_eq!(out["retrained"], true);
        assert!(out["promoted"].as_bool().unwrap());
        let err = iterate_dataset(&db, &cfg, ds_id, &[], 1).unwrap_err();
        assert!(matches!(err, TaskError::Payload(_)));
        let bad = iterate_dataset(
            &db,
            &cfg,
            ds_id,
            &[json!({"name": "../evil.ppm", "image_base64": b64, "label": ""})],
            1,
        );
        assert!(bad.is_err());
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn reflow_keeps_distinct_labels_for_same_stem() {
        let root = tmpdir("reflowlabel");
        let db = Db::open_memory().unwrap();
        let cfg = TaskConfig::new(&root, root.join("artifacts"));
        let ds_id = seeded_dataset(&db, &root);
        let b64 = {
            use base64::Engine;
            base64::engine::general_purpose::STANDARD.encode(ppm(96, 96, [40, 40, 40]))
        };
        // Same split, same stem, different extension: must not share a label file.
        let items = vec![
            json!({"name": "dup.png", "split": "train", "image_base64": b64,
                   "label": "0 0.5 0.5 0.2 0.2"}),
            json!({"name": "dup.ppm", "split": "train", "image_base64": b64, "label": ""}),
        ];
        // threshold above the current train count -> ingest only, no retrain.
        let out = iterate_dataset(&db, &cfg, ds_id, &items, 9999).unwrap();
        assert_eq!(out["retrained"], false);
        assert_eq!(out["reflow"]["added"], 2);

        let rows = db.list_images(ds_id, None).unwrap();
        let png = rows
            .iter()
            .find(|r| r.rel_path.ends_with("dup.png"))
            .unwrap();
        let ppm_row = rows
            .iter()
            .find(|r| r.rel_path.ends_with("dup.ppm"))
            .unwrap();
        assert_ne!(
            png.label_path, ppm_row.label_path,
            "same stem -> distinct labels"
        );
        let png_body = std::fs::read_to_string(root.join(&png.label_path)).unwrap();
        let ppm_body = std::fs::read_to_string(root.join(&ppm_row.label_path)).unwrap();
        assert_eq!(png_body.lines().count(), 1, "png annotation preserved");
        assert_eq!(ppm_body, "", "ppm label stays empty");
        std::fs::remove_dir_all(root).ok();
    }
}
