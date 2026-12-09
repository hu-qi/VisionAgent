use std::path::PathBuf;
use std::sync::Arc;
use visionagent_api::{serve, AppConfig, AppState};
use visionagent_storage::Db;

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| default.to_string())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .init();

    let data_dir = PathBuf::from(env_or("VISIONAGENT_DATA_DIR", "./var"));
    let artifacts_dir = PathBuf::from(env_or(
        "VISIONAGENT_ARTIFACTS_DIR",
        &data_dir.join("artifacts").display().to_string(),
    ));
    std::fs::create_dir_all(&data_dir)?;
    std::fs::create_dir_all(&artifacts_dir)?;

    let addr = env_or("VISIONAGENT_ADDR", "0.0.0.0:8080");
    let (host, port) = addr
        .rsplit_once(':')
        .ok_or_else(|| format!("VISIONAGENT_ADDR {addr:?} is not host:port"))?;
    let port: u16 = port.parse()?;
    let bind_host = if host.is_empty() { "0.0.0.0" } else { host };

    let db = Arc::new(Db::open(data_dir.join("visionagent.sqlite"))?);
    let cfg = AppConfig::new(data_dir.clone(), artifacts_dir.clone(), bind_host, port);
    tracing::info!(
        data_dir = %data_dir.display(),
        artifacts_dir = %artifacts_dir.display(),
        addr = %addr,
        "starting visionagent-api"
    );

    // `AppState::new` spawns the queue worker, so it must run inside the runtime.
    tokio_main(db, cfg)
}

#[tokio::main]
async fn tokio_main(
    db: Arc<Db>,
    cfg: AppConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    let state = AppState::new(db, cfg);
    serve(state).await?;
    Ok(())
}