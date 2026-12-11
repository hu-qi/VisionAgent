//! HTTP contract smoke tests: health, OpenAPI, validation and error mapping.
//! These run against the real axum router with an in-memory database.

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use axum::Router;
use http_body_util::BodyExt;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;
use tower::ServiceExt;
use visionagent_api::{router, AppConfig, AppState};
use visionagent_storage::Db;

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "va-api-{}-{}-{tag}",
        std::process::id(),
        visionagent_domain::time::now_ms()
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn state(tag: &str) -> (AppState, PathBuf) {
    let root = tmpdir(tag);
    let db = Arc::new(Db::open_memory().unwrap());
    let cfg = AppConfig::new(
        root.join("data"),
        root.join("artifacts"),
        "127.0.0.1",
        18099,
    );
    (AppState::new(db, cfg), root)
}

async fn call(app: &Router, method: Method, uri: &str, body: Option<Value>) -> (StatusCode, Value) {
    let mut builder = Request::builder().method(method).uri(uri);
    let request = match body {
        Some(v) => {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
            builder.body(Body::from(v.to_string())).unwrap()
        }
        None => builder.body(Body::empty()).unwrap(),
    };
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let value = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes)
            .unwrap_or_else(|_| json!({"raw": String::from_utf8_lossy(&bytes)}))
    };
    (status, value)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn healthz_and_openapi_are_served() {
    let (st, root) = state("health");
    let app = router(st);
    let (status, body) = call(&app, Method::GET, "/healthz", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["status"], "ok");
    assert_eq!(body["db"], "ok");
    assert_eq!(body["local_pipeline_unaffected"], true);
    assert_eq!(body["cloud"]["config"]["configured"], false);

    let (status, raw) = call(&app, Method::GET, "/openapi.json", None).await;
    assert_eq!(status, StatusCode::OK);
    assert!(raw["paths"]["/v1/detect"].is_object());
    std::fs::remove_dir_all(root).ok();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dataset_create_is_validated_and_unique() {
    let (st, root) = state("datasets");
    let app = router(st);
    let body = json!({"name": "smoke", "classes": ["red", "blue"]});
    let (status, ds) = call(&app, Method::POST, "/api/datasets", Some(body.clone())).await;
    assert_eq!(status, StatusCode::CREATED);
    let ds_id = ds["dataset_id"].as_i64().unwrap();

    // duplicate name -> 409 conflict
    let (status, err) = call(&app, Method::POST, "/api/datasets", Some(body)).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(err["error"]["code"], "conflict");

    // invalid payloads -> 400
    for bad in [
        json!({"name": "x"}),
        json!({"name": "x", "classes": []}),
        json!({"name": "../escape", "classes": ["a"]}),
    ] {
        let (status, _) = call(&app, Method::POST, "/api/datasets", Some(bad)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    // unknown dataset -> 404
    let (status, _) = call(&app, Method::GET, "/api/datasets/9999", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, detail) = call(&app, Method::GET, &format!("/api/datasets/{ds_id}"), None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(detail["train_images"], 0);
    std::fs::remove_dir_all(root).ok();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn image_ingest_rejects_escapes_bad_base64_and_unsupported_formats() {
    let (st, root) = state("images");
    let app = router(st);
    let (_, ds) = call(
        &app,
        Method::POST,
        "/api/datasets",
        Some(json!({"name": "img", "classes": ["a"]})),
    )
    .await;
    let uri = format!(
        "/api/datasets/{}/images",
        ds["dataset_id"].as_i64().unwrap()
    );

    let (status, _) = call(
        &app,
        Method::POST,
        &uri,
        Some(json!({"name": "a.png", "image_base64": "!!!not-base64!!!"})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    let gif = {
        use base64::Engine;
        base64::engine::general_purpose::STANDARD.encode(b"GIF89a............")
    };
    let (status, err) = call(
        &app,
        Method::POST,
        &uri,
        Some(json!({"name": "a.gif", "image_base64": gif})),
    )
    .await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(err["error"]["code"], "unsupported_media");

    let ppm = {
        use base64::Engine;
        let mut buf = b"P6\n8 8\n255\n".to_vec();
        buf.extend(std::iter::repeat([250u8, 0, 0]).take(64).flatten());
        base64::engine::general_purpose::STANDARD.encode(buf)
    };
    let (status, _) = call(
        &app,
        Method::POST,
        &uri,
        Some(json!({"name": "../evil.png", "image_base64": ppm})),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "path traversal must be rejected"
    );

    // an out-of-range class id in the label is a 400
    let (status, _) = call(
        &app,
        Method::POST,
        &uri,
        Some(json!({"name": "ok.ppm", "image_base64": ppm, "label": "7 0.5 0.5 0.2 0.2"})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    let (status, created) = call(
        &app,
        Method::POST,
        &uri,
        Some(json!({"name": "ok.ppm", "split": "train", "image_base64": ppm, "label": "0 0.5 0.5 0.2 0.2"})),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(created["objects"], 1);
    assert_eq!(created["width"], 8);

    let (status, export) = call(
        &app,
        Method::GET,
        &format!(
            "/api/datasets/{}/export?format=yolo",
            ds["dataset_id"].as_i64().unwrap()
        ),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(export["data_yaml"].as_str().unwrap().contains("nc: 1"));
    assert_eq!(export["files"].as_array().unwrap().len(), 1);
    std::fs::remove_dir_all(root).ok();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn task_submission_is_idempotent_and_validated() {
    let (st, root) = state("tasks");
    let app = router(st);
    // unknown dataset -> 404 before queueing
    let (status, _) = call(
        &app,
        Method::POST,
        "/api/train",
        Some(json!({"dataset_id": 4242})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    let (status, _) = call(&app, Method::POST, "/api/train", Some(json!({}))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // detect requires a model/deployment reference
    let (status, _) = call(
        &app,
        Method::POST,
        "/v1/detect",
        Some(json!({"image_base64": "AAAA"})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    let (status, tasks) = call(&app, Method::GET, "/api/tasks", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(tasks["tasks"].as_array().unwrap().len(), 0);
    std::fs::remove_dir_all(root).ok();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn deployments_and_reflow_require_existing_resources() {
    let (st, root) = state("deploy");
    let app = router(st);
    let (status, _) = call(
        &app,
        Method::POST,
        "/api/deployments",
        Some(json!({"model_id": 77})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    let (status, _) = call(
        &app,
        Method::POST,
        "/api/datasets/77/reflow",
        Some(json!({"items": [{"name": "a.png", "image_base64": "x", "label": ""}]})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    let (_, ds) = call(
        &app,
        Method::POST,
        "/api/datasets",
        Some(json!({"name": "rf", "classes": ["a"]})),
    )
    .await;
    let (status, _) = call(
        &app,
        Method::POST,
        &format!(
            "/api/datasets/{}/reflow",
            ds["dataset_id"].as_i64().unwrap()
        ),
        Some(json!({"items": []})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    std::fs::remove_dir_all(root).ok();
}

/// The same file name in two splits must not share a media or label path:
/// `train/frame.ppm` and `val/frame.ppm` are different images and their
/// annotations must stay apart (QA review on PR #2, finding #1).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn same_file_name_in_different_splits_keeps_separate_labels() {
    let (st, root) = state("splitlabels");
    let app = router(st);
    let (_, ds) = call(
        &app,
        Method::POST,
        "/api/datasets",
        Some(json!({"name": "dup", "classes": ["a", "b"]})),
    )
    .await;
    let ds_id = ds["dataset_id"].as_i64().unwrap();
    let uri = format!("/api/datasets/{ds_id}/images");
    let ppm = {
        use base64::Engine;
        let mut buf = b"P6\n8 8\n255\n".to_vec();
        buf.extend(std::iter::repeat([250u8, 0, 0]).take(64).flatten());
        base64::engine::general_purpose::STANDARD.encode(buf)
    };

    let (status, train) = call(
        &app,
        Method::POST,
        &uri,
        Some(
            json!({"name": "frame.ppm", "split": "train", "image_base64": ppm,
                    "label": "0 0.5 0.5 0.2 0.2"}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, val) = call(
        &app,
        Method::POST,
        &uri,
        Some(
            json!({"name": "frame.ppm", "split": "val", "image_base64": ppm,
                    "label": "1 0.25 0.25 0.1 0.1\n1 0.75 0.75 0.1 0.1"}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);

    assert_ne!(
        train["rel_path"], val["rel_path"],
        "media paths must be split-scoped"
    );
    assert_ne!(
        train["label_path"], val["label_path"],
        "label paths must be split-scoped"
    );
    assert_eq!(train["label_path"], "labels/train/frame.ppm.txt");
    assert_eq!(val["label_path"], "labels/val/frame.ppm.txt");

    let ds_root = root.join("data").join("datasets").join("dup");
    let train_body =
        std::fs::read_to_string(ds_root.join(train["label_path"].as_str().unwrap())).unwrap();
    let val_body =
        std::fs::read_to_string(ds_root.join(val["label_path"].as_str().unwrap())).unwrap();
    assert_eq!(
        train_body.lines().count(),
        1,
        "train annotation must survive"
    );
    assert_eq!(val_body.lines().count(), 2, "val annotations must survive");

    let (status, export) = call(
        &app,
        Method::GET,
        &format!("/api/datasets/{ds_id}/export"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let files = export["files"].as_array().unwrap();
    assert_eq!(files.len(), 2, "both splits must be exported");
    let labels: Vec<&str> = files.iter().map(|f| f["label"].as_str().unwrap()).collect();
    assert_ne!(labels[0], labels[1]);
    let bodies: Vec<&str> = files
        .iter()
        .map(|f| f["label_body"].as_str().unwrap())
        .collect();
    assert!(bodies.iter().any(|b| b.lines().count() == 1));
    assert!(bodies.iter().any(|b| b.lines().count() == 2));

    let (_, detail) = call(&app, Method::GET, &format!("/api/datasets/{ds_id}"), None).await;
    assert_eq!(detail["train_images"], 1);
    assert_eq!(detail["val_images"], 1);
    std::fs::remove_dir_all(root).ok();
}

/// Exact repro from the QA review (finding #1): uploading `pic.png` then
/// `pic.ppm` into the *same* split used to share `labels/pic.txt`, so the
/// later upload wiped the earlier annotation. Distinct extensions must map to
/// distinct label files and both annotations must survive.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn same_stem_different_extension_keeps_distinct_labels() {
    let (st, root) = state("stemlabels");
    let app = router(st);
    let (_, ds) = call(
        &app,
        Method::POST,
        "/api/datasets",
        Some(json!({"name": "stem", "classes": ["red"]})),
    )
    .await;
    let ds_id = ds["dataset_id"].as_i64().unwrap();
    let uri = format!("/api/datasets/{ds_id}/images");
    let ppm = {
        use base64::Engine;
        let mut buf = b"P6\n8 8\n255\n".to_vec();
        buf.extend(std::iter::repeat([250u8, 0, 0]).take(64).flatten());
        base64::engine::general_purpose::STANDARD.encode(buf)
    };

    let (status, png) = call(
        &app,
        Method::POST,
        &uri,
        Some(
            json!({"name": "pic.png", "split": "train", "image_base64": ppm,
                    "label": "0 0.5 0.5 0.2 0.2"}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, ppm_row) = call(
        &app,
        Method::POST,
        &uri,
        Some(
            json!({"name": "pic.ppm", "split": "train", "image_base64": ppm,
                    "label": ""}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);

    assert_ne!(
        png["label_path"], ppm_row["label_path"],
        "extensions must not collide on a label file"
    );
    assert_eq!(png["label_path"], "labels/train/pic.png.txt");
    assert_eq!(ppm_row["label_path"], "labels/train/pic.ppm.txt");

    let ds_root = root.join("data").join("datasets").join("stem");
    let png_body =
        std::fs::read_to_string(ds_root.join(png["label_path"].as_str().unwrap())).unwrap();
    let ppm_body =
        std::fs::read_to_string(ds_root.join(ppm_row["label_path"].as_str().unwrap())).unwrap();
    assert_eq!(
        png_body.lines().count(),
        1,
        "the earlier png annotation must survive"
    );
    assert_eq!(
        ppm_body, "",
        "the later empty ppm label must not clobber the png"
    );
    std::fs::remove_dir_all(root).ok();
}
