//! HTTP surface: health, OpenAPI, datasets, task submission, model artifacts,
//! deployments and the ONNX-backed detection endpoint.

pub mod error;
pub mod handlers;
pub mod openapi;

use axum::routing::{get, post};
use axum::Router;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use visionagent_integrations::CloudRegistry;
use visionagent_storage::Db;
use visionagent_tasks::{Executor, TaskConfig};

#[derive(Clone, Debug)]
pub struct AppConfig {
    pub host: String,
    pub port: u16,
    pub version: &'static str,
    pub data_dir: PathBuf,
    pub artifacts_dir: PathBuf,
}

impl AppConfig {
    pub fn new(data_dir: PathBuf, artifacts_dir: PathBuf, host: &str, port: u16) -> Self {
        Self {
            host: host.to_string(),
            port,
            version: env!("CARGO_PKG_VERSION"),
            data_dir,
            artifacts_dir,
        }
    }
}

#[derive(Clone)]
pub struct AppState {
    pub db: Arc<Db>,
    pub cfg: Arc<AppConfig>,
    pub task_cfg: Arc<TaskConfig>,
    pub executor: Arc<Executor>,
    pub cloud: Arc<CloudRegistry>,
    pub started_at_ms: i64,
}

impl AppState {
    pub fn new(db: Arc<Db>, cfg: AppConfig) -> Self {
        let mut task_cfg =
            TaskConfig::new(cfg.data_dir.join("datasets"), cfg.artifacts_dir.clone());
        task_cfg.api_base = format!("http://{}:{}", cfg.host, cfg.port);
        let cfg = Arc::new(cfg);
        let task_cfg = Arc::new(task_cfg);
        let executor = Executor::spawn(db.clone(), task_cfg.clone());
        Self {
            db,
            cfg,
            task_cfg,
            executor,
            cloud: Arc::new(CloudRegistry::from_env()),
            started_at_ms: visionagent_domain::time::now_ms(),
        }
    }

    pub fn addr(&self) -> Result<SocketAddr, std::net::AddrParseError> {
        format!("{}:{}", self.cfg.host, self.cfg.port).parse()
    }
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/healthz", get(handlers::healthz))
        .route("/openapi.json", get(openapi::spec))
        .route("/api/runtime", get(handlers::runtime))
        .route(
            "/api/datasets",
            post(handlers::create_dataset).get(handlers::list_datasets),
        )
        .route("/api/datasets/:id", get(handlers::get_dataset))
        .route("/api/datasets/:id/images", post(handlers::add_image))
        .route("/api/datasets/:id/import", post(handlers::import_coco))
        .route("/api/datasets/:id/export", get(handlers::export_dataset))
        .route("/api/datasets/:id/reflow", post(handlers::reflow))
        .route("/api/train", post(handlers::train))
        .route("/api/evaluate", post(handlers::evaluate))
        .route("/api/models", get(handlers::list_models))
        .route("/api/models/:id", get(handlers::get_model))
        .route("/api/models/:id/export", post(handlers::export_model))
        .route(
            "/api/deployments",
            post(handlers::create_deployment).get(handlers::list_deployments),
        )
        .route("/api/deployments/:id", get(handlers::get_deployment))
        .route(
            "/api/deployments/:id/health",
            get(handlers::deployment_health),
        )
        .route("/api/tasks", get(handlers::list_tasks))
        .route("/api/tasks/:id", get(handlers::get_task))
        .route("/api/events", get(handlers::list_events))
        .route("/v1/detect", post(handlers::detect))
        .with_state(state)
}

/// Serve until SIGINT/SIGTERM. Used by `main` and by the e2e scripts (kill).
pub async fn serve(state: AppState) -> std::io::Result<()> {
    let addr = state
        .addr()
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e.to_string()))?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!(%addr, version = state.cfg.version, "visionagent api listening");
    axum::serve(listener, router(state))
        .with_graceful_shutdown(shutdown_signal())
        .await
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut s) => {
                s.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    tracing::info!("shutdown signal received");
}
