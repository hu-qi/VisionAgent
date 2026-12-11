//! Handlers. All API operations are thin: validation + persistence + queue
//! submission, with the heavy lifting living in `visionagent-tasks`.

use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::Json;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use visionagent_domain::exchange::{
    coco_to_yolo, yolo_data_yaml, yolo_to_coco, CocoDoc, CocoImage,
};
use visionagent_domain::{annotation::parse_label_file, Dataset, PathGuard, Split};

use crate::error::ApiError;
use crate::openapi;
use crate::AppState;

type ApiResult = Result<Json<Value>, ApiError>;

fn now_ms() -> i64 {
    visionagent_domain::time::now_ms()
}

fn task_json(row: &visionagent_storage::TaskRow) -> Value {
    json!({
        "task_id": row.id,
        "kind": row.kind,
        "status": row.status,
        "attempts": row.attempts,
        "idempotency_key": row.idem_key,
        "payload": row.payload,
        "result": row.result,
        "error": row.error,
        "created_at_ms": row.created_at_ms,
        "updated_at_ms": row.updated_at_ms,
    })
}

pub async fn healthz(State(st): State<AppState>) -> Json<Value> {
    let db_ok = st.db.list_tasks(1).is_ok();
    Json(json!({
        "status": if db_ok { "ok" } else { "degraded" },
        "service": "visionagent-api",
        "version": st.cfg.version,
        "uptime_ms": now_ms() - st.started_at_ms,
        "db": if db_ok { "ok" } else { "error" },
        "cloud": st.cloud.summary(),
        "local_pipeline_unaffected": st.cloud.local_pipeline_unaffected(),
    }))
}

pub async fn runtime(State(st): State<AppState>) -> Json<Value> {
    Json(json!({
        "data_dir": st.cfg.data_dir.display().to_string(),
        "artifacts_dir": st.cfg.artifacts_dir.display().to_string(),
        "api_base": st.task_cfg.api_base,
        "default_epochs": st.task_cfg.default_epochs,
        "max_attempts": st.task_cfg.max_attempts,
        "cloud": st.cloud.summary(),
        "openapi": "/openapi.json",
    }))
}

// ---- datasets ----------------------------------------------------------

pub async fn create_dataset(
    State(st): State<AppState>,
    Json(body): Json<Value>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let name = body
        .get("name")
        .and_then(|v| v.as_str())
        .ok_or_else(|| ApiError::BadRequest("field `name` is required".into()))?;
    let classes: Vec<String> = body
        .get("classes")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    if classes.is_empty() {
        return Err(ApiError::BadRequest(
            "field `classes` must be a non-empty array of names".into(),
        ));
    }
    let safe = visionagent_tasks::safe_file_name(name)?;
    let root = st.task_cfg.datasets_root.join(&safe);
    PathGuard::new(&root)?;
    let ds = Dataset::new(name, classes, root.display().to_string())?;
    let id = st.db.insert_dataset(&ds)?;
    let ds = st.db.dataset_by_id(id)?;
    Ok((
        StatusCode::CREATED,
        Json(json!({
            "dataset_id": ds.id,
            "name": ds.name,
            "classes": ds.classes,
            "root": ds.root,
            "created_at_ms": ds.created_at_ms,
        })),
    ))
}

pub async fn list_datasets(State(st): State<AppState>) -> ApiResult {
    let mut out = Vec::new();
    for ds in st.db.list_datasets()? {
        let (train, val) = st.db.count_images(ds.id)?;
        out.push(json!({
            "dataset_id": ds.id, "name": ds.name, "classes": ds.classes,
            "train_images": train, "val_images": val, "created_at_ms": ds.created_at_ms,
        }));
    }
    Ok(Json(json!({"datasets": out})))
}

pub async fn get_dataset(State(st): State<AppState>, Path(id): Path<i64>) -> ApiResult {
    let ds = st.db.dataset_by_id(id)?;
    let (train, val) = st.db.count_images(id)?;
    Ok(Json(json!({
        "dataset_id": ds.id, "name": ds.name, "classes": ds.classes, "root": ds.root,
        "train_images": train, "val_images": val, "created_at_ms": ds.created_at_ms,
    })))
}

pub async fn add_image(
    State(st): State<AppState>,
    Path(id): Path<i64>,
    Json(body): Json<Value>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let ds = st.db.dataset_by_id(id)?;
    let name = body
        .get("name")
        .and_then(|v| v.as_str())
        .ok_or_else(|| ApiError::BadRequest("field `name` is required".into()))?;
    let split = body
        .get("split")
        .and_then(|v| v.as_str())
        .unwrap_or("train");
    let split = Split::parse(split)?;
    let image_b64 = body
        .get("image_base64")
        .and_then(|v| v.as_str())
        .ok_or_else(|| ApiError::BadRequest("field `image_base64` is required".into()))?;
    let label = body.get("label").and_then(|v| v.as_str()).unwrap_or("");
    let bytes = visionagent_tasks::decode_base64(image_b64)
        .ok_or_else(|| ApiError::BadRequest("`image_base64` is not valid base64".into()))?;
    let img = visionagent_inference::decode_image(&bytes)?;
    let boxes = parse_label_file(label, ds.classes.len())?;
    let guard = PathGuard::new(&ds.root)?;
    let safe_name = visionagent_tasks::safe_file_name(name)?;
    let rel_image = split.image_rel(&safe_name);
    let rel_label = split.label_rel(&safe_name);
    guard.write(&rel_image, &bytes)?;
    let yolo: String = boxes
        .iter()
        .map(|b| format!("{}\n", b.to_yolo_line()))
        .collect();
    guard.write(&rel_label, yolo.as_bytes())?;
    let image_id = st.db.insert_image(&visionagent_storage::ImageRow {
        id: 0,
        dataset_id: ds.id,
        split: split.as_str().to_string(),
        rel_path: rel_image.clone(),
        label_path: rel_label.clone(),
        width: img.width,
        height: img.height,
    })?;
    Ok((
        StatusCode::CREATED,
        Json(json!({
            "image_id": image_id, "dataset_id": ds.id, "split": split.as_str(),
            "rel_path": rel_image, "label_path": rel_label,
            "width": img.width, "height": img.height, "objects": boxes.len(),
        })),
    ))
}

pub async fn export_dataset(
    State(st): State<AppState>,
    Path(id): Path<i64>,
    Query(q): Query<HashMap<String, String>>,
) -> ApiResult {
    let format = q.get("format").map(|s| s.as_str()).unwrap_or("yolo");
    let ds = st.db.dataset_by_id(id)?;
    let guard = PathGuard::new(&ds.root)?;
    let rows = st.db.list_images(id, None)?;
    let mut files = Vec::new();
    let mut coco = CocoDoc {
        categories: CocoDoc::categories_from(&ds.classes),
        ..Default::default()
    };
    let mut next_ann = 1i64;
    for (i, row) in rows.iter().enumerate() {
        let body = std::fs::read_to_string(guard.resolve(&row.label_path)?)?;
        let boxes = parse_label_file(&body, ds.classes.len())?;
        let image_id = i as i64 + 1;
        coco.images.push(CocoImage {
            id: image_id,
            file_name: row.rel_path.clone(),
            width: row.width,
            height: row.height,
        });
        coco.annotations.extend(yolo_to_coco(
            image_id, row.width, row.height, &boxes, next_ann,
        ));
        next_ann += boxes.len() as i64;
        files.push(json!({
            "split": row.split, "image": row.rel_path, "label": row.label_path,
            "width": row.width, "height": row.height, "label_body": body,
        }));
    }
    match format {
        "yolo" => Ok(Json(json!({
            "format": "yolo",
            "dataset": ds.name,
            "classes": ds.classes,
            "data_yaml": yolo_data_yaml(&ds.classes, "images/train", "images/val"),
            "files": files,
        }))),
        "coco" => Ok(Json(
            json!({"format": "coco", "dataset": ds.name, "coco": coco}),
        )),
        other => Err(ApiError::BadRequest(format!(
            "format {other:?} unsupported (yolo|coco)"
        ))),
    }
}

/// Import a COCO document back into the dataset as YOLO label files.
pub async fn import_coco(
    State(st): State<AppState>,
    Path(id): Path<i64>,
    Json(body): Json<Value>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let ds = st.db.dataset_by_id(id)?;
    let doc: CocoDoc = serde_json::from_value(
        body.get("coco")
            .cloned()
            .ok_or_else(|| ApiError::BadRequest("field `coco` is required".into()))?,
    )
    .map_err(|e| ApiError::BadRequest(format!("invalid COCO document: {e}")))?;
    let guard = PathGuard::new(&ds.root)?;
    let mut imported = 0u32;
    // Group per image: writing one line per annotation into a shared path made
    // every annotation overwrite the previous one, and `labels/<stem>.txt`
    // collided across splits (QA review on PR #2, finding #1).
    for img in &doc.images {
        let mut yolo = String::new();
        for ann in doc.annotations.iter().filter(|a| a.image_id == img.id) {
            let bbox = coco_to_yolo(ann, img.width, img.height)?;
            bbox.validate(ds.classes.len())?;
            yolo.push_str(&bbox.to_yolo_line());
            yolo.push('\n');
            imported += 1;
        }
        if yolo.is_empty() {
            continue;
        }
        let (split, safe_name) = import_target(&img.file_name)?;
        guard.write(&split.label_rel(&safe_name), yolo.as_bytes())?;
    }
    Ok((
        StatusCode::CREATED,
        Json(
            json!({"dataset_id": ds.id, "imported_annotations": imported,
                    "images_in_document": doc.images.len(),
                    "images_with_labels": doc
                        .images
                        .iter()
                        .filter(|i| doc.annotations.iter().any(|a| a.image_id == i.id))
                        .count()}),
        ),
    ))
}

/// Resolve a COCO `file_name` (either a bare name or a dataset-relative path
/// such as `images/val/a.ppm`) to its split and safe file name.
fn import_target(file_name: &str) -> Result<(Split, String), ApiError> {
    let path = std::path::Path::new(file_name);
    let name = path.file_name().and_then(|s| s.to_str()).ok_or_else(|| {
        ApiError::BadRequest(format!("image file_name {file_name:?} is not usable"))
    })?;
    let split = path
        .components()
        .filter_map(|c| match c {
            std::path::Component::Normal(s) => s.to_str(),
            _ => None,
        })
        .find_map(|seg| Split::parse(seg).ok())
        .unwrap_or(Split::Train);
    Ok((split, visionagent_tasks::safe_file_name(name)?))
}

// ---- tasks -------------------------------------------------------------

fn idem_header(headers: &HeaderMap, kind: &str) -> Option<String> {
    headers
        .get("x-idempotency-key")
        .and_then(|v| v.to_str().ok())
        .map(|k| format!("{kind}:{}", k.trim()))
}

fn submit(st: &AppState, kind: &str, payload: Value, idem: Option<String>) -> ApiResult {
    let (task_id, created) = st.db.create_task(kind, &payload, idem.as_deref())?;
    if created {
        let _ = st.executor.submit(task_id);
    } else if st
        .db
        .task_by_id(task_id)
        .map(|t| t.status == "queued")
        .unwrap_or(false)
    {
        let _ = st.executor.submit(task_id);
    }
    Ok(Json(json!({
        "task_id": task_id, "kind": kind, "created": created,
        "idempotent_replay": !created,
        "poll": format!("/api/tasks/{task_id}"),
    })))
}

pub async fn train(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> ApiResult {
    let dataset_id = body
        .get("dataset_id")
        .and_then(|v| v.as_i64())
        .ok_or_else(|| ApiError::BadRequest("field `dataset_id` is required".into()))?;
    let _ = st.db.dataset_by_id(dataset_id)?; // 404 before queueing
    let mut payload = json!({"dataset_id": dataset_id});
    if let Some(e) = body.get("epochs") {
        payload["epochs"] = e.clone();
    }
    if let Some(n) = body.get("name") {
        payload["name"] = n.clone();
    }
    submit(&st, "train", payload, idem_header(&headers, "train"))
}

pub async fn evaluate(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> ApiResult {
    let model_id = body
        .get("model_id")
        .and_then(|v| v.as_i64())
        .ok_or_else(|| ApiError::BadRequest("field `model_id` is required".into()))?;
    let dataset_id = body
        .get("dataset_id")
        .and_then(|v| v.as_i64())
        .ok_or_else(|| ApiError::BadRequest("field `dataset_id` is required".into()))?;
    st.db.model_by_id(model_id)?;
    st.db.dataset_by_id(dataset_id)?;
    submit(
        &st,
        "evaluate",
        json!({"model_id": model_id, "dataset_id": dataset_id}),
        idem_header(&headers, "evaluate"),
    )
}

pub async fn export_model(State(st): State<AppState>, Path(id): Path<i64>) -> ApiResult {
    st.db.model_by_id(id)?;
    submit(&st, "export", json!({"model_id": id}), None)
}

pub async fn create_deployment(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> ApiResult {
    let model_id = body
        .get("model_id")
        .and_then(|v| v.as_i64())
        .ok_or_else(|| ApiError::BadRequest("field `model_id` is required".into()))?;
    let target = body
        .get("target")
        .and_then(|v| v.as_str())
        .unwrap_or("local");
    st.db.model_by_id(model_id)?;
    submit(
        &st,
        "deploy",
        json!({"model_id": model_id, "target": target}),
        idem_header(&headers, "deploy"),
    )
}

pub async fn reflow(
    State(st): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<i64>,
    Json(body): Json<Value>,
) -> ApiResult {
    st.db.dataset_by_id(id)?;
    let items = body
        .get("items")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    if items.is_empty() {
        return Err(ApiError::BadRequest(
            "field `items` must be a non-empty array".into(),
        ));
    }
    let threshold = body
        .get("threshold")
        .and_then(|v| v.as_u64())
        .map(|v| v as u32)
        .unwrap_or(2);
    submit(
        &st,
        "iterate",
        json!({"dataset_id": id, "items": items, "threshold": threshold}),
        idem_header(&headers, "iterate"),
    )
}

pub async fn list_tasks(State(st): State<AppState>) -> ApiResult {
    let rows = st.db.list_tasks(100)?;
    Ok(Json(
        json!({"tasks": rows.iter().map(task_json).collect::<Vec<_>>()}),
    ))
}

pub async fn get_task(State(st): State<AppState>, Path(id): Path<i64>) -> ApiResult {
    let row = st.db.task_by_id(id)?;
    Ok(Json(task_json(&row)))
}

// ---- models / deployments ---------------------------------------------

pub async fn list_models(
    State(st): State<AppState>,
    Query(q): Query<HashMap<String, String>>,
) -> ApiResult {
    let dataset_id = q.get("dataset_id").and_then(|v| v.parse::<i64>().ok());
    let rows = st.db.list_models(dataset_id)?;
    Ok(Json(json!({
        "models": rows.iter().map(visionagent_tasks::pipeline::model_summary).collect::<Vec<_>>()
    })))
}

pub async fn get_model(State(st): State<AppState>, Path(id): Path<i64>) -> ApiResult {
    let m = st.db.model_by_id(id)?;
    Ok(Json(visionagent_tasks::pipeline::model_summary(&m)))
}

pub async fn list_deployments(State(st): State<AppState>) -> ApiResult {
    let rows = st.db.list_deployments()?;
    Ok(Json(json!({
        "deployments": rows.iter().map(|d| json!({
            "deployment_id": d.id, "model_id": d.model_id, "target": d.target,
            "endpoint": d.endpoint, "status": d.status, "created_at_ms": d.created_at_ms,
        })).collect::<Vec<_>>()
    })))
}

pub async fn get_deployment(State(st): State<AppState>, Path(id): Path<i64>) -> ApiResult {
    let d = st.db.deployment_by_id(id)?;
    Ok(Json(json!({
        "deployment_id": d.id, "model_id": d.model_id, "target": d.target,
        "endpoint": d.endpoint, "status": d.status, "created_at_ms": d.created_at_ms,
    })))
}

pub async fn deployment_health(State(st): State<AppState>, Path(id): Path<i64>) -> ApiResult {
    let d = st.db.deployment_by_id(id)?;
    let m = st.db.model_by_id(d.model_id)?;
    let dir = PathBuf::from(&m.artifact_dir);
    let loaded = visionagent_inference::TinyDetector::load(&dir.join("weights.json"));
    Ok(Json(json!({
        "deployment_id": d.id,
        "status": d.status,
        "model_id": d.model_id,
        "endpoint": d.endpoint,
        "health": {
            "artifact_complete": visionagent_tasks::verify_artifact(&dir).is_ok(),
            "loadable": loaded.is_ok(),
            "classes": m.classes,
        },
    })))
}

pub async fn list_events(State(st): State<AppState>) -> ApiResult {
    let rows = st.db.list_events(100)?;
    Ok(Json(json!({
        "events": rows.iter().map(|e| json!({
            "event_id": e.id, "kind": e.kind, "payload": e.payload, "created_at_ms": e.created_at_ms
        })).collect::<Vec<_>>()
    })))
}

// ---- inference ---------------------------------------------------------

pub async fn detect(State(st): State<AppState>, Json(body): Json<Value>) -> ApiResult {
    let deployment_id = body.get("deployment_id").and_then(|v| v.as_i64());
    let model_id = match body.get("model_id").and_then(|v| v.as_i64()) {
        Some(id) => Some(id),
        None => match deployment_id {
            Some(d) => Some(st.db.deployment_by_id(d)?.model_id),
            None => None,
        },
    };
    let model_id = model_id.ok_or_else(|| {
        ApiError::BadRequest("either `model_id` or `deployment_id` is required".into())
    })?;
    let model = st.db.model_by_id(model_id)?;
    let image_b64 = body
        .get("image_base64")
        .and_then(|v| v.as_str())
        .ok_or_else(|| ApiError::BadRequest("field `image_base64` is required".into()))?;
    let bytes = visionagent_tasks::decode_base64(image_b64)
        .ok_or_else(|| ApiError::BadRequest("`image_base64` is not valid base64".into()))?;
    let conf = body
        .get("conf_threshold")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(visionagent_inference::CONF_THRESHOLD);
    let img = visionagent_inference::decode_image(&bytes)?;
    let det = visionagent_inference::TinyDetector::load(
        &PathBuf::from(&model.artifact_dir).join("weights.json"),
    )?;
    let detections = det.detect(&img, conf)?;
    let list: Vec<Value> = detections
        .iter()
        .map(|d| {
            json!({
                "class_id": d.class_id, "class_name": d.class_name,
                "confidence": d.confidence, "bbox": d.bbox,
            })
        })
        .collect();
    Ok(Json(json!({
        "model_id": model_id,
        "deployment_id": deployment_id,
        "conf_threshold": conf,
        "image": {"width": img.width, "height": img.height},
        "detections": list,
        "count": detections.len(),
        "runtime": "portable-onnx-graph",
        "openapi": openapi::PATH,
    })))
}
