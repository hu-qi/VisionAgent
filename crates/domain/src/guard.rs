//! Managed-file boundary: every user-supplied relative path must resolve
//! inside the dataset root, even in the presence of `..`, absolute paths or
//! symlinked ancestors.

use crate::DomainError;
use std::path::{Component, Path, PathBuf};

#[derive(Clone, Debug)]
pub struct PathGuard {
    root: PathBuf,
}

impl PathGuard {
    pub fn new(root: impl Into<PathBuf>) -> Result<Self, DomainError> {
        let root: PathBuf = root.into();
        std::fs::create_dir_all(&root)?;
        let root = root
            .canonicalize()
            .map_err(|e| DomainError::PathEscape(format!("root cannot be canonicalized: {e}")))?;
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Resolve `rel` under the root, rejecting anything that would escape.
    /// The returned path is *not* required to exist, but every existing
    /// ancestor is canonicalized and checked to stay under the root.
    pub fn resolve(&self, rel: &str) -> Result<PathBuf, DomainError> {
        if rel.trim().is_empty() {
            return Err(DomainError::PathEscape("empty path".into()));
        }
        let candidate = Path::new(rel);
        if candidate.is_absolute() {
            return Err(DomainError::PathEscape(rel.into()));
        }
        for comp in candidate.components() {
            match comp {
                Component::Normal(_) => {}
                Component::CurDir => {}
                _ => return Err(DomainError::PathEscape(rel.into())),
            }
        }
        let joined = self.root.join(candidate);
        // Canonicalize the deepest existing ancestor and re-check containment,
        // which also catches symlinked directories escaping the root.
        let mut probe = joined.as_path();
        let mut tail: Vec<std::ffi::OsString> = Vec::new();
        let existing = loop {
            if probe.exists() {
                break Some(probe.to_path_buf());
            }
            match probe.file_name() {
                Some(name) => {
                    tail.push(name.to_os_string());
                    match probe.parent() {
                        Some(parent) => probe = parent,
                        None => break None,
                    }
                }
                None => break None,
            }
        };
        let base = match existing {
            Some(p) => p.canonicalize().map_err(|e| {
                DomainError::PathEscape(format!("ancestor cannot be canonicalized: {e}"))
            })?,
            None => return Err(DomainError::PathEscape(rel.into())),
        };
        if !base.starts_with(&self.root) {
            return Err(DomainError::PathEscape(rel.into()));
        }
        let mut out = base;
        for name in tail.iter().rev() {
            out.push(name);
        }
        Ok(out)
    }

    /// Create parent directories and write a managed file.
    pub fn write(&self, rel: &str, bytes: &[u8]) -> Result<PathBuf, DomainError> {
        let path = self.resolve(rel)?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, bytes)?;
        Ok(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_guard() -> (PathGuard, PathBuf) {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "va-guard-{}-{}-{n}",
            std::process::id(),
            crate::time::now_ms()
        ));
        let guard = PathGuard::new(&root).unwrap();
        (guard, root)
    }

    #[test]
    fn accepts_nested_relative_paths() {
        let (g, root) = tmp_guard();
        let p = g.resolve("images/train/a.ppm").unwrap();
        // 与 guard 自己的（已 canonicalize 的）root 比较：macOS 上 `temp_dir()` 是
        // `/var/folders/...`，canonical 形式是 `/private/var/folders/...`，
        // 拿未规范化的路径比较会在 macOS 上误报失败（Linux 的 /tmp 通常不是符号链接）。
        assert!(
            p.starts_with(g.root()),
            "resolved {p:?} escaped {}",
            g.root().display()
        );
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn rejects_traversal_absolute_and_empty() {
        let (g, root) = tmp_guard();
        for bad in ["../etc/passwd", "/etc/passwd", "a/../../b", "", "a/./../b"] {
            assert!(g.resolve(bad).is_err(), "should reject {bad:?}");
        }
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn rejects_symlink_escape() {
        let (g, root) = tmp_guard();
        let outside = std::env::temp_dir().join(format!("va-outside-{}", std::process::id()));
        std::fs::create_dir_all(&outside).unwrap();
        std::os::unix::fs::symlink(&outside, root.join("link")).unwrap();
        assert!(g.resolve("link/x.png").is_err());
        std::fs::remove_file(root.join("link")).ok();
        std::fs::remove_dir_all(&outside).ok();
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn write_creates_parents() {
        let (g, root) = tmp_guard();
        let p = g.write("a/b/c.txt", b"hi").unwrap();
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "hi");
        std::fs::remove_dir_all(root).ok();
    }
}
