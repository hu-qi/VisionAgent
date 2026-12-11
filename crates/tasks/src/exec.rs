//! A single-worker local queue. Tasks are persisted first (`tasks` table) and
//! only then handed to the worker, so a crash leaves a retryable `queued` row
//! rather than a lost job. Re-submitting a terminal task is a no-op, which
//! makes `submit` idempotent at the queue level.

use serde_json::Value;
use std::sync::Arc;
use std::time::Duration;
use visionagent_storage::Db;

use crate::pipeline::{
    self, deploy_model, evaluate_model, export_model, iterate_dataset, payload_i64, payload_u32,
    train_dataset, TaskError,
};
use crate::TaskConfig;

pub struct Executor {
    tx: tokio::sync::mpsc::UnboundedSender<i64>,
}

impl Executor {
    pub fn spawn(db: Arc<Db>, cfg: Arc<TaskConfig>) -> Arc<Self> {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let retry_tx = tx.clone();
        tokio::spawn(worker(rx, retry_tx, db, cfg));
        Arc::new(Executor { tx })
    }

    pub fn submit(&self, task_id: i64) -> bool {
        self.tx.send(task_id).is_ok()
    }
}

async fn worker(
    mut rx: tokio::sync::mpsc::UnboundedReceiver<i64>,
    tx: tokio::sync::mpsc::UnboundedSender<i64>,
    db: Arc<Db>,
    cfg: Arc<TaskConfig>,
) {
    while let Some(id) = rx.recv().await {
        if run_one(&db, &cfg, id).await {
            // Exponential backoff between attempts (120ms, 240ms, 480ms, ...),
            // capped at 2s, so persistent failures do not hot-loop the worker.
            let attempts = db.task_by_id(id).map(|r| r.attempts).unwrap_or(1);
            tokio::time::sleep(retry_backoff(attempts)).await;
            let _ = tx.send(id);
        }
    }
}

/// Delay before re-running a task that has failed `attempts` times.
fn retry_backoff(attempts: u32) -> Duration {
    let shift = attempts.saturating_sub(1).min(5);
    let millis = 120u64.saturating_mul(1u64 << shift);
    Duration::from_millis(millis.min(2_000))
}

/// Execute one attempt. Returns `true` when the task was re-queued for retry.
async fn run_one(db: &Arc<Db>, cfg: &Arc<TaskConfig>, id: i64) -> bool {
    let row = match db.task_by_id(id) {
        Ok(r) => r,
        Err(e) => {
            tracing::warn!(task_id = id, error = %e, "task row disappeared");
            return false;
        }
    };
    if row.status == "succeeded" || row.status == "cancelled" || row.status == "failed" {
        tracing::debug!(task_id = id, status = %row.status, "task already terminal");
        return false;
    }
    if let Err(e) = db.set_task_status(id, "running") {
        tracing::warn!(task_id = id, error = %e, "cannot mark task running");
        return false;
    }
    let kind = row.kind.clone();
    let payload = row.payload.clone();
    let db2 = db.clone();
    let cfg2 = cfg.clone();
    let outcome = tokio::task::spawn_blocking(move || execute(&db2, &cfg2, &kind, &payload)).await;

    let err = match outcome {
        Ok(Ok(value)) => {
            if let Err(e) = db.finish_task(id, "succeeded", Some(&value), None) {
                tracing::warn!(task_id = id, error = %e, "cannot persist task result");
            }
            return false;
        }
        Ok(Err(e)) => e,
        Err(join) => {
            tracing::error!(task_id = id, error = %join, "task panicked");
            TaskError::Payload(format!("worker panicked: {join}"))
        }
    };

    let attempts = db.bump_attempts(id).unwrap_or(u32::MAX);
    if err.retryable() && attempts < cfg.max_attempts {
        tracing::warn!(task_id = id, attempts, error = %err, "task attempt failed, retrying");
        let _ = db.set_task_status(id, "queued");
        return true;
    }
    tracing::warn!(task_id = id, attempts, error = %err, "task failed terminally");
    let _ = db.finish_task(id, "failed", None, Some(&err.to_string()));
    let _ = db.record_event(
        "task.failed",
        &serde_json::json!({"task_id": id, "attempts": attempts, "error": err.to_string()}),
    );
    false
}

pub fn execute(db: &Db, cfg: &TaskConfig, kind: &str, payload: &Value) -> Result<Value, TaskError> {
    match kind {
        "train" => {
            let dataset_id = payload_i64(payload, "dataset_id")?;
            let epochs = payload_u32(payload, "epochs", cfg.default_epochs)?;
            let name = payload.get("name").and_then(|v| v.as_str());
            train_dataset(db, cfg, dataset_id, epochs, name)
        }
        "evaluate" => evaluate_model(
            db,
            cfg,
            payload_i64(payload, "model_id")?,
            payload_i64(payload, "dataset_id")?,
        ),
        "export" => export_model(db, cfg, payload_i64(payload, "model_id")?),
        "deploy" => {
            let target = payload
                .get("target")
                .and_then(|v| v.as_str())
                .unwrap_or("local");
            deploy_model(db, cfg, payload_i64(payload, "model_id")?, target)
        }
        "iterate" => {
            let items = payload
                .get("items")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            let threshold = payload_u32(payload, "threshold", 2)?;
            iterate_dataset(
                db,
                cfg,
                payload_i64(payload, "dataset_id")?,
                &items,
                threshold,
            )
        }
        other => Err(TaskError::Payload(format!("unknown task kind {other:?}"))),
    }
}

/// Re-export for callers that only need the pipeline entrypoint.
pub use pipeline::{load_split, verify_artifact};

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::PathBuf;
    use visionagent_domain::time::now_ms;

    fn tmpdir(tag: &str) -> PathBuf {
        let p =
            std::env::temp_dir().join(format!("va-exec-{}-{}-{tag}", std::process::id(), now_ms()));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    async fn wait_terminal(db: &Db, id: i64) -> String {
        for _ in 0..60 {
            let s = db.task_by_id(id).unwrap().status;
            if s == "failed" || s == "succeeded" {
                return s;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        db.task_by_id(id).unwrap().status
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn missing_dataset_fails_fast_without_retry() {
        let root = tmpdir("fail");
        let db = Arc::new(Db::open_memory().unwrap());
        let cfg = Arc::new(TaskConfig::new(&root, root.join("art")));
        let ex = Executor::spawn(db.clone(), cfg);
        let (id, created) = db
            .create_task("train", &json!({"dataset_id": 999}), None)
            .unwrap();
        assert!(created);
        assert!(ex.submit(id));
        assert_eq!(wait_terminal(&db, id).await, "failed");
        let row = db.task_by_id(id).unwrap();
        assert_eq!(row.attempts, 1, "deterministic errors are not retried");
        assert!(row.error.unwrap().contains("dataset 999"));
        // terminal task: re-submit is a no-op
        assert!(ex.submit(id));
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(db.task_by_id(id).unwrap().status, "failed");
        std::fs::remove_dir_all(root).ok();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn unknown_kind_is_a_payload_error() {
        let root = tmpdir("kind");
        let db = Db::open_memory().unwrap();
        let cfg = TaskConfig::new(&root, root.join("art"));
        let err = execute(&db, &cfg, "nope", &json!({})).unwrap_err();
        assert!(matches!(err, TaskError::Payload(_)));
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn retry_backoff_grows_then_caps() {
        assert_eq!(retry_backoff(1), Duration::from_millis(120));
        assert_eq!(retry_backoff(2), Duration::from_millis(240));
        assert_eq!(retry_backoff(3), Duration::from_millis(480));
        assert_eq!(retry_backoff(20), Duration::from_millis(2_000), "capped");
    }
}
