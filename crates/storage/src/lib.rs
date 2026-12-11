//! SQLite persistence (SQLite 3, bundled, driven through `rusqlite`).
//!
//! A single serialized connection keeps the queue/executor model simple and
//! makes every write transactionally consistent.

use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StorageError {
    #[error("sqlite: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("conflict: {0}")]
    Conflict(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ImageRow {
    pub id: i64,
    pub dataset_id: i64,
    pub split: String,
    pub rel_path: String,
    pub label_path: String,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelRow {
    pub id: i64,
    pub dataset_id: i64,
    pub name: String,
    pub classes: Vec<String>,
    pub artifact_dir: String,
    pub metrics: Option<serde_json::Value>,
    pub created_at_ms: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeploymentRow {
    pub id: i64,
    pub model_id: i64,
    pub target: String,
    pub endpoint: String,
    pub status: String,
    pub created_at_ms: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EventRow {
    pub id: i64,
    pub kind: String,
    pub payload: serde_json::Value,
    pub created_at_ms: i64,
}

#[derive(Clone)]
pub struct Db {
    conn: Arc<Mutex<Connection>>,
    path: PathBuf,
}

impl Db {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StorageError> {
        let path = path.as_ref().to_path_buf();
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p)?;
        }
        let conn = Connection::open(&path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "foreign_keys", true)?;
        let db = Db {
            conn: Arc::new(Mutex::new(conn)),
            path,
        };
        db.migrate()?;
        Ok(db)
    }

    pub fn open_memory() -> Result<Self, StorageError> {
        let conn = Connection::open_in_memory()?;
        let db = Db {
            conn: Arc::new(Mutex::new(conn)),
            path: PathBuf::from(":memory:"),
        };
        db.migrate()?;
        Ok(db)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn with<T>(
        &self,
        f: impl FnOnce(&Connection) -> Result<T, StorageError>,
    ) -> Result<T, StorageError> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| StorageError::Conflict("connection poisoned".into()))?;
        f(&guard)
    }

    fn migrate(&self) -> Result<(), StorageError> {
        self.with(|c| {
            c.execute_batch(
                r#"
                CREATE TABLE IF NOT EXISTS datasets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    classes TEXT NOT NULL,
                    root TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS images (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
                    split TEXT NOT NULL,
                    rel_path TEXT NOT NULL,
                    label_path TEXT NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    UNIQUE(dataset_id, rel_path)
                );
                CREATE TABLE IF NOT EXISTS models (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_id INTEGER NOT NULL REFERENCES datasets(id),
                    name TEXT NOT NULL,
                    classes TEXT NOT NULL,
                    artifact_dir TEXT NOT NULL,
                    metrics TEXT,
                    created_at_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS deployments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_id INTEGER NOT NULL REFERENCES models(id),
                    target TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    idem_key TEXT,
                    payload TEXT NOT NULL,
                    result TEXT,
                    error TEXT,
                    created_at_ms INTEGER NOT NULL,
                    updated_at_ms INTEGER NOT NULL
                );
                CREATE UNIQUE INDEX IF NOT EXISTS idx_tasks_idem ON tasks(idem_key)
                    WHERE idem_key IS NOT NULL;
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL
                );
                "#,
            )?;
            Ok(())
        })
    }

    // ---- datasets -------------------------------------------------------

    pub fn insert_dataset(&self, d: &visionagent_domain::Dataset) -> Result<i64, StorageError> {
        self.with(|c| {
            c.execute(
                "INSERT INTO datasets(name, classes, root, created_at_ms) VALUES (?1, ?2, ?3, ?4)",
                params![
                    d.name,
                    serde_json::to_string(&d.classes)?,
                    d.root,
                    d.created_at_ms
                ],
            )?;
            Ok(c.last_insert_rowid())
        })
    }

    pub fn dataset_by_id(&self, id: i64) -> Result<visionagent_domain::Dataset, StorageError> {
        self.with(|c| {
            c.query_row(
                "SELECT id, name, classes, root, created_at_ms FROM datasets WHERE id=?1",
                params![id],
                |r| {
                    let classes: String = r.get(2)?;
                    Ok((
                        r.get::<_, i64>(0)?,
                        r.get::<_, String>(1)?,
                        classes,
                        r.get::<_, String>(3)?,
                        r.get::<_, i64>(4)?,
                    ))
                },
            )
            .optional()?
            .and_then(|(id, name, classes, root, ms)| {
                serde_json::from_str(&classes)
                    .ok()
                    .map(|classes| visionagent_domain::Dataset {
                        id,
                        name,
                        classes,
                        root,
                        created_at_ms: ms,
                    })
            })
            .ok_or_else(|| StorageError::NotFound(format!("dataset {id}")))
        })
    }

    pub fn dataset_by_name(
        &self,
        name: &str,
    ) -> Result<Option<visionagent_domain::Dataset>, StorageError> {
        let id: Option<i64> = self.with(|c| {
            Ok(c.query_row(
                "SELECT id FROM datasets WHERE name=?1",
                params![name],
                |r| r.get(0),
            )
            .optional()?)
        })?;
        match id {
            Some(id) => Ok(Some(self.dataset_by_id(id)?)),
            None => Ok(None),
        }
    }

    pub fn list_datasets(&self) -> Result<Vec<visionagent_domain::Dataset>, StorageError> {
        let ids: Vec<i64> = self.with(|c| {
            let mut st = c.prepare("SELECT id FROM datasets ORDER BY id")?;
            let rows = st.query_map([], |r| r.get(0))?;
            Ok(rows.collect::<Result<Vec<i64>, _>>()?)
        })?;
        ids.into_iter().map(|id| self.dataset_by_id(id)).collect()
    }

    // ---- images ---------------------------------------------------------

    pub fn insert_image(&self, img: &ImageRow) -> Result<i64, StorageError> {
        self.with(|c| {
            c.execute(
                "INSERT INTO images(dataset_id, split, rel_path, label_path, width, height)
                 VALUES (?1,?2,?3,?4,?5,?6)",
                params![
                    img.dataset_id,
                    img.split,
                    img.rel_path,
                    img.label_path,
                    img.width,
                    img.height
                ],
            )?;
            Ok(c.last_insert_rowid())
        })
    }

    pub fn list_images(
        &self,
        dataset_id: i64,
        split: Option<&str>,
    ) -> Result<Vec<ImageRow>, StorageError> {
        self.with(|c| {
            let sql = if split.is_some() {
                "SELECT id,dataset_id,split,rel_path,label_path,width,height FROM images
                 WHERE dataset_id=?1 AND split=?2 ORDER BY id"
            } else {
                "SELECT id,dataset_id,split,rel_path,label_path,width,height FROM images
                 WHERE dataset_id=?1 ORDER BY id"
            };
            let mut st = c.prepare(sql)?;
            let map = |r: &rusqlite::Row<'_>| {
                Ok(ImageRow {
                    id: r.get(0)?,
                    dataset_id: r.get(1)?,
                    split: r.get(2)?,
                    rel_path: r.get(3)?,
                    label_path: r.get(4)?,
                    width: r.get::<_, i64>(5)? as u32,
                    height: r.get::<_, i64>(6)? as u32,
                })
            };
            let rows = match split {
                Some(s) => st.query_map(params![dataset_id, s], map)?,
                None => st.query_map(params![dataset_id], map)?,
            };
            Ok(rows.collect::<Result<Vec<_>, _>>()?)
        })
    }

    pub fn count_images(&self, dataset_id: i64) -> Result<(u32, u32), StorageError> {
        self.with(|c| {
            let mut st = c.prepare(
                "SELECT COALESCE(SUM(split='train'),0), COALESCE(SUM(split='val'),0)
                 FROM images WHERE dataset_id=?1",
            )?;
            let (t, v): (i64, i64) =
                st.query_row(params![dataset_id], |r| Ok((r.get(0)?, r.get(1)?)))?;
            Ok((t as u32, v as u32))
        })
    }

    // ---- models ---------------------------------------------------------

    pub fn insert_model(
        &self,
        dataset_id: i64,
        name: &str,
        classes: &[String],
        artifact_dir: &str,
        metrics: Option<&serde_json::Value>,
    ) -> Result<i64, StorageError> {
        self.with(|c| {
            c.execute(
                "INSERT INTO models(dataset_id,name,classes,artifact_dir,metrics,created_at_ms)
                 VALUES (?1,?2,?3,?4,?5,?6)",
                params![
                    dataset_id,
                    name,
                    serde_json::to_string(classes)?,
                    artifact_dir,
                    metrics.map(|m| m.to_string()),
                    visionagent_domain::time::now_ms()
                ],
            )?;
            Ok(c.last_insert_rowid())
        })
    }

    pub fn model_by_id(&self, id: i64) -> Result<ModelRow, StorageError> {
        self.with(|c| {
            c.query_row(
                "SELECT id,dataset_id,name,classes,artifact_dir,metrics,created_at_ms
                 FROM models WHERE id=?1",
                params![id],
                |r| {
                    let classes: String = r.get(3)?;
                    let metrics: Option<String> = r.get(5)?;
                    Ok(ModelRow {
                        id: r.get(0)?,
                        dataset_id: r.get(1)?,
                        name: r.get(2)?,
                        classes: serde_json::from_str(&classes).unwrap_or_default(),
                        artifact_dir: r.get(4)?,
                        metrics: metrics.and_then(|m| serde_json::from_str(&m).ok()),
                        created_at_ms: r.get(6)?,
                    })
                },
            )
            .optional()?
            .ok_or_else(|| StorageError::NotFound(format!("model {id}")))
        })
    }

    pub fn list_models(&self, dataset_id: Option<i64>) -> Result<Vec<ModelRow>, StorageError> {
        let ids: Vec<i64> = self.with(|c| {
            let rows = match dataset_id {
                Some(d) => {
                    let mut st =
                        c.prepare("SELECT id FROM models WHERE dataset_id=?1 ORDER BY id DESC")?;
                    let rows = st.query_map(params![d], |r| r.get(0))?;
                    rows.collect::<Result<Vec<i64>, _>>()?
                }
                None => {
                    let mut st = c.prepare("SELECT id FROM models ORDER BY id DESC")?;
                    let rows = st.query_map([], |r| r.get(0))?;
                    rows.collect::<Result<Vec<i64>, _>>()?
                }
            };
            Ok(rows)
        })?;
        // hydrate outside the lock: `model_by_id` takes the same mutex
        ids.into_iter().map(|id| self.model_by_id(id)).collect()
    }

    pub fn latest_model(&self, dataset_id: i64) -> Result<Option<ModelRow>, StorageError> {
        let id: Option<i64> = self.with(|c| {
            Ok(c.query_row(
                "SELECT id FROM models WHERE dataset_id=?1 ORDER BY id DESC LIMIT 1",
                params![dataset_id],
                |r| r.get(0),
            )
            .optional()?)
        })?;
        match id {
            Some(id) => Ok(Some(self.model_by_id(id)?)),
            None => Ok(None),
        }
    }

    pub fn update_model_metrics(
        &self,
        id: i64,
        metrics: &serde_json::Value,
    ) -> Result<(), StorageError> {
        self.with(|c| {
            c.execute(
                "UPDATE models SET metrics=?2 WHERE id=?1",
                params![id, metrics.to_string()],
            )?;
            Ok(())
        })
    }

    // ---- deployments ----------------------------------------------------

    pub fn insert_deployment(
        &self,
        model_id: i64,
        target: &str,
        endpoint: &str,
        status: &str,
    ) -> Result<i64, StorageError> {
        self.with(|c| {
            c.execute(
                "INSERT INTO deployments(model_id,target,endpoint,status,created_at_ms)
                 VALUES (?1,?2,?3,?4,?5)",
                params![
                    model_id,
                    target,
                    endpoint,
                    status,
                    visionagent_domain::time::now_ms()
                ],
            )?;
            Ok(c.last_insert_rowid())
        })
    }

    pub fn deployment_by_id(&self, id: i64) -> Result<DeploymentRow, StorageError> {
        self.with(|c| {
            c.query_row(
                "SELECT id,model_id,target,endpoint,status,created_at_ms FROM deployments WHERE id=?1",
                params![id],
                |r| {
                    Ok(DeploymentRow {
                        id: r.get(0)?,
                        model_id: r.get(1)?,
                        target: r.get(2)?,
                        endpoint: r.get(3)?,
                        status: r.get(4)?,
                        created_at_ms: r.get(5)?,
                    })
                },
            )
            .optional()?
            .ok_or_else(|| StorageError::NotFound(format!("deployment {id}")))
        })
    }

    pub fn list_deployments(&self) -> Result<Vec<DeploymentRow>, StorageError> {
        self.with(|c| {
            let mut st = c.prepare(
                "SELECT id,model_id,target,endpoint,status,created_at_ms
                 FROM deployments ORDER BY id DESC",
            )?;
            let rows = st.query_map([], |r| {
                Ok(DeploymentRow {
                    id: r.get(0)?,
                    model_id: r.get(1)?,
                    target: r.get(2)?,
                    endpoint: r.get(3)?,
                    status: r.get(4)?,
                    created_at_ms: r.get(5)?,
                })
            })?;
            Ok(rows.collect::<Result<Vec<_>, _>>()?)
        })
    }

    // ---- tasks ----------------------------------------------------------

    /// Insert a task; when `idem_key` already exists, returns the existing id
    /// with `created == false` (idempotent submit).
    pub fn create_task(
        &self,
        kind: &str,
        payload: &serde_json::Value,
        idem_key: Option<&str>,
    ) -> Result<(i64, bool), StorageError> {
        self.with(|c| {
            let now = visionagent_domain::time::now_ms();
            if let Some(key) = idem_key {
                let existing: Option<i64> = c
                    .query_row("SELECT id FROM tasks WHERE idem_key=?1", params![key], |r| {
                        r.get(0)
                    })
                    .optional()?;
                if let Some(id) = existing {
                    return Ok((id, false));
                }
            }
            c.execute(
                "INSERT INTO tasks(kind,status,attempts,idem_key,payload,created_at_ms,updated_at_ms)
                 VALUES (?1,'queued',0,?2,?3,?4,?4)",
                params![kind, idem_key, payload.to_string(), now],
            )?;
            Ok((c.last_insert_rowid(), true))
        })
    }

    pub fn task_by_id(&self, id: i64) -> Result<TaskRow, StorageError> {
        self.with(|c| {
            c.query_row(
                "SELECT id,kind,status,attempts,idem_key,payload,result,error,created_at_ms,updated_at_ms
                 FROM tasks WHERE id=?1",
                params![id],
                |r| {
                    let payload: String = r.get(5)?;
                    let result: Option<String> = r.get(6)?;
                    Ok(TaskRow {
                        id: r.get(0)?,
                        kind: r.get(1)?,
                        status: r.get(2)?,
                        attempts: r.get::<_, i64>(3)? as u32,
                        idem_key: r.get(4)?,
                        payload: serde_json::from_str(&payload).unwrap_or(serde_json::Value::Null),
                        result: result.and_then(|s| serde_json::from_str(&s).ok()),
                        error: r.get(7)?,
                        created_at_ms: r.get(8)?,
                        updated_at_ms: r.get(9)?,
                    })
                },
            )
            .optional()?
            .ok_or_else(|| StorageError::NotFound(format!("task {id}")))
        })
    }

    pub fn list_tasks(&self, limit: u32) -> Result<Vec<TaskRow>, StorageError> {
        let ids: Vec<i64> = self.with(|c| {
            let mut st = c.prepare("SELECT id FROM tasks ORDER BY id DESC LIMIT ?1")?;
            let rows = st.query_map(params![limit], |r| r.get(0))?;
            Ok(rows.collect::<Result<Vec<i64>, _>>()?)
        })?;
        ids.into_iter().map(|id| self.task_by_id(id)).collect()
    }

    pub fn set_task_status(&self, id: i64, status: &str) -> Result<(), StorageError> {
        self.with(|c| {
            c.execute(
                "UPDATE tasks SET status=?2, updated_at_ms=?3 WHERE id=?1",
                params![id, status, visionagent_domain::time::now_ms()],
            )?;
            Ok(())
        })
    }

    pub fn bump_attempts(&self, id: i64) -> Result<u32, StorageError> {
        self.with(|c| {
            c.execute(
                "UPDATE tasks SET attempts=attempts+1, updated_at_ms=?2 WHERE id=?1",
                params![id, visionagent_domain::time::now_ms()],
            )?;
            let n: u32 =
                c.query_row("SELECT attempts FROM tasks WHERE id=?1", params![id], |r| {
                    r.get(0)
                })?;
            Ok(n)
        })
    }

    pub fn finish_task(
        &self,
        id: i64,
        status: &str,
        result: Option<&serde_json::Value>,
        error: Option<&str>,
    ) -> Result<(), StorageError> {
        self.with(|c| {
            c.execute(
                "UPDATE tasks SET status=?2, result=?3, error=?4, updated_at_ms=?5 WHERE id=?1",
                params![
                    id,
                    status,
                    result.map(|r| r.to_string()),
                    error,
                    visionagent_domain::time::now_ms()
                ],
            )?;
            Ok(())
        })
    }

    // ---- events ---------------------------------------------------------

    pub fn record_event(
        &self,
        kind: &str,
        payload: &serde_json::Value,
    ) -> Result<i64, StorageError> {
        self.with(|c| {
            c.execute(
                "INSERT INTO events(kind,payload,created_at_ms) VALUES (?1,?2,?3)",
                params![
                    kind,
                    payload.to_string(),
                    visionagent_domain::time::now_ms()
                ],
            )?;
            Ok(c.last_insert_rowid())
        })
    }

    pub fn list_events(&self, limit: u32) -> Result<Vec<EventRow>, StorageError> {
        self.with(|c| {
            let mut st = c.prepare(
                "SELECT id,kind,payload,created_at_ms FROM events ORDER BY id DESC LIMIT ?1",
            )?;
            let rows = st.query_map(params![limit], |r| {
                let payload: String = r.get(2)?;
                Ok(EventRow {
                    id: r.get(0)?,
                    kind: r.get(1)?,
                    payload: serde_json::from_str(&payload).unwrap_or(serde_json::Value::Null),
                    created_at_ms: r.get(3)?,
                })
            })?;
            Ok(rows.collect::<Result<Vec<_>, _>>()?)
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaskRow {
    pub id: i64,
    pub kind: String,
    pub status: String,
    pub attempts: u32,
    pub idem_key: Option<String>,
    pub payload: serde_json::Value,
    pub result: Option<serde_json::Value>,
    pub error: Option<String>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn db() -> Db {
        Db::open_memory().unwrap()
    }

    fn ds(name: &str) -> visionagent_domain::Dataset {
        visionagent_domain::Dataset::new(name, vec!["a".into(), "b".into()], "/tmp/x".into())
            .unwrap()
    }

    #[test]
    fn dataset_roundtrip_and_stats() {
        let db = db();
        let id = db.insert_dataset(&ds("one")).unwrap();
        let got = db.dataset_by_id(id).unwrap();
        assert_eq!(got.name, "one");
        assert_eq!(got.classes, vec!["a".to_string(), "b".to_string()]);
        assert!(db.dataset_by_id(999).is_err());
        assert_eq!(db.list_datasets().unwrap().len(), 1);
        assert!(
            db.insert_dataset(&ds("one")).is_err(),
            "unique name enforced"
        );
        for (i, split) in [("train", "train"), ("train", "train"), ("val", "val")]
            .iter()
            .enumerate()
        {
            db.insert_image(&ImageRow {
                id: 0,
                dataset_id: id,
                split: split.1.to_string(),
                rel_path: format!("img/{i}.png"),
                label_path: format!("labels/{i}.txt"),
                width: 8,
                height: 8,
            })
            .unwrap();
        }
        assert_eq!(db.count_images(id).unwrap(), (2, 1));
        let vals = db.list_images(id, Some("val")).unwrap();
        assert_eq!(vals.len(), 1);
    }

    #[test]
    fn duplicate_image_path_is_rejected() {
        let db = db();
        let id = db.insert_dataset(&ds("d")).unwrap();
        let row = ImageRow {
            id: 0,
            dataset_id: id,
            split: "train".into(),
            rel_path: "a.png".into(),
            label_path: "a.txt".into(),
            width: 8,
            height: 8,
        };
        db.insert_image(&row).unwrap();
        assert!(db.insert_image(&row).is_err());
    }

    #[test]
    fn task_idempotency_and_transitions() {
        let db = db();
        let payload = serde_json::json!({"x": 1});
        let (id, created) = db.create_task("train", &payload, Some("k1")).unwrap();
        assert!(created);
        let (id2, created2) = db.create_task("train", &payload, Some("k1")).unwrap();
        assert!(!created2);
        assert_eq!(id, id2);
        assert_eq!(db.bump_attempts(id).unwrap(), 1);
        db.set_task_status(id, "running").unwrap();
        db.finish_task(
            id,
            "succeeded",
            Some(&serde_json::json!({"ok": true})),
            None,
        )
        .unwrap();
        let t = db.task_by_id(id).unwrap();
        assert_eq!(t.status, "succeeded");
        assert_eq!(t.attempts, 1);
        assert!(t.result.is_some());
        assert!(db.task_by_id(404).is_err());
    }

    #[test]
    fn models_deployments_and_events_persist() {
        let db = db();
        let ds_id = db.insert_dataset(&ds("m")).unwrap();
        let mid = db
            .insert_model(
                ds_id,
                "v1",
                &["a".into()],
                "/tmp/art",
                Some(&serde_json::json!({"map50":0.9})),
            )
            .unwrap();
        let m = db.model_by_id(mid).unwrap();
        assert_eq!(m.artifact_dir, "/tmp/art");
        assert_eq!(m.metrics.unwrap()["map50"], 0.9);
        assert_eq!(db.latest_model(ds_id).unwrap().unwrap().id, mid);
        // regression: hydration must not re-enter the connection lock
        assert_eq!(db.list_models(None).unwrap().len(), 1);
        assert_eq!(db.list_models(Some(ds_id)).unwrap().len(), 1);
        let dep = db
            .insert_deployment(mid, "local", "http://127.0.0.1:8080/v1/detect", "ready")
            .unwrap();
        assert_eq!(db.deployment_by_id(dep).unwrap().target, "local");
        assert_eq!(db.list_deployments().unwrap().len(), 1);
        db.record_event("iterate", &serde_json::json!({"n": 3}))
            .unwrap();
        assert_eq!(db.list_events(10).unwrap().len(), 1);
    }
}
