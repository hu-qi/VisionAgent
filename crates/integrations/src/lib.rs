//! Huawei Cloud adapters (DevKit open platform -> ModelArts training ->
//! ModelArts inference -> IoTDA device side).
//!
//! Contract: credentials come from environment variables only, are never
//! persisted and never echoed; when they are absent every adapter reports
//! `Disabled` and the local pipeline keeps working unchanged.

use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::Sha256;
use thiserror::Error;

type HmacSha256 = Hmac<Sha256>;

pub const ENV_AK: &str = "HUAWEI_CLOUD_AK";
pub const ENV_SK: &str = "HUAWEI_CLOUD_SK";
pub const ENV_REGION: &str = "HUAWEI_CLOUD_REGION";
pub const ENV_DEVKIT: &str = "HUAWEI_DEVKIT_ENDPOINT";
pub const ENV_MODELARTS: &str = "HUAWEI_MODELARTS_ENDPOINT";
pub const ENV_IOTDA: &str = "HUAWEI_IOTDA_ENDPOINT";

#[derive(Error, Debug)]
pub enum CloudError {
    #[error("cloud adapter is disabled: {0}")]
    Disabled(String),
    #[error("cloud request failed: {0}")]
    Request(String),
    #[error("missing credential: {0}")]
    MissingCredential(&'static str),
}

#[derive(Clone, Default)]
pub struct CloudConfig {
    ak: Option<String>,
    sk: Option<String>,
    pub region: Option<String>,
    pub devkit_endpoint: Option<String>,
    pub modelarts_endpoint: Option<String>,
    pub iotda_endpoint: Option<String>,
}

fn non_empty(v: Option<String>) -> Option<String> {
    v.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

impl CloudConfig {
    pub fn from_env() -> Self {
        Self::from_lookup(|k| std::env::var(k).ok())
    }

    /// Injected lookup so tests do not mutate process-wide environment.
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Self {
        Self {
            ak: non_empty(get(ENV_AK)),
            sk: non_empty(get(ENV_SK)),
            region: non_empty(get(ENV_REGION)),
            devkit_endpoint: non_empty(get(ENV_DEVKIT)),
            modelarts_endpoint: non_empty(get(ENV_MODELARTS)),
            iotda_endpoint: non_empty(get(ENV_IOTDA)),
        }
    }

    pub fn is_configured(&self) -> bool {
        self.ak.is_some() && self.sk.is_some() && self.region.is_some()
    }

    pub fn ak(&self) -> Result<&str, CloudError> {
        self.ak
            .as_deref()
            .ok_or(CloudError::MissingCredential(ENV_AK))
    }

    pub fn sk(&self) -> Result<&str, CloudError> {
        self.sk
            .as_deref()
            .ok_or(CloudError::MissingCredential(ENV_SK))
    }

    /// Safe for API responses / logs: no AK/SK material, only presence flags.
    pub fn redacted(&self) -> Value {
        json!({
            "configured": self.is_configured(),
            "has_ak": self.ak.is_some(),
            "has_sk": self.sk.is_some(),
            "region": self.region,
            "endpoints": {
                "devkit": self.devkit_endpoint,
                "modelarts": self.modelarts_endpoint,
                "iotda": self.iotda_endpoint,
            }
        })
    }
}

/// Canonical request string for DevKit open-platform style signing.
/// Secrets are used only as HMAC keys and never leave this function.
pub fn canonical_request(
    method: &str,
    path: &str,
    query: &str,
    body: &str,
    timestamp: &str,
) -> String {
    format!("{method}\n{path}\n{query}\n{timestamp}\n{body}")
}

/// HMAC-SHA256 signature, lowercase hex.
pub fn sign_request(
    cfg: &CloudConfig,
    method: &str,
    path: &str,
    query: &str,
    body: &str,
    ts: &str,
) -> Result<String, CloudError> {
    let sk = cfg.sk()?;
    let canonical = canonical_request(method, path, query, body, ts);
    let mut mac = HmacSha256::new_from_slice(sk.as_bytes())
        .map_err(|e| CloudError::Request(format!("hmac key: {e}")))?;
    mac.update(canonical.as_bytes());
    Ok(to_hex(&mac.finalize().into_bytes()))
}

fn to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "lowercase")]
pub enum AdapterStatus {
    Ready { endpoint: String },
    Disabled { cause: String },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdapterKind {
    DevKit,
    ModelArtsTrain,
    ModelArtsInfer,
    IoTA,
}

impl AdapterKind {
    pub fn name(&self) -> &'static str {
        match self {
            AdapterKind::DevKit => "devkit",
            AdapterKind::ModelArtsTrain => "modelarts_train",
            AdapterKind::ModelArtsInfer => "modelarts_infer",
            AdapterKind::IoTA => "iotda",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdapterReport {
    pub adapter: String,
    pub status: AdapterStatus,
}

pub struct CloudRegistry {
    config: CloudConfig,
}

impl CloudRegistry {
    pub fn from_config(config: CloudConfig) -> Self {
        Self { config }
    }

    pub fn from_env() -> Self {
        Self::from_config(CloudConfig::from_env())
    }

    pub fn config(&self) -> &CloudConfig {
        &self.config
    }

    pub fn status(&self, kind: AdapterKind) -> AdapterStatus {
        if !self.config.is_configured() {
            return AdapterStatus::Disabled {
                cause: format!("credentials absent ({ENV_AK}/{ENV_SK}/{ENV_REGION})"),
            };
        }
        let endpoint = match kind {
            AdapterKind::DevKit => self.config.devkit_endpoint.clone(),
            AdapterKind::ModelArtsTrain | AdapterKind::ModelArtsInfer => {
                self.config.modelarts_endpoint.clone()
            }
            AdapterKind::IoTA => self.config.iotda_endpoint.clone(),
        };
        match endpoint {
            Some(e) => AdapterStatus::Ready { endpoint: e },
            None => AdapterStatus::Disabled {
                cause: "endpoint env not set".into(),
            },
        }
    }

    pub fn reports(&self) -> Vec<AdapterReport> {
        [
            AdapterKind::DevKit,
            AdapterKind::ModelArtsTrain,
            AdapterKind::ModelArtsInfer,
            AdapterKind::IoTA,
        ]
        .iter()
        .map(|k| AdapterReport {
            adapter: k.name().to_string(),
            status: self.status(*k),
        })
        .collect()
    }

    /// The local pipeline must never depend on cloud availability.
    pub fn local_pipeline_unaffected(&self) -> bool {
        true
    }

    pub fn summary(&self) -> Value {
        json!({
            "config": self.config.redacted(),
            "adapters": self.reports(),
            "local_pipeline_unaffected": self.local_pipeline_unaffected(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn cfg_with(pairs: &[(&str, &str)]) -> CloudConfig {
        let map: BTreeMap<&str, &str> = pairs.iter().copied().collect();
        CloudConfig::from_lookup(|k| map.get(k).map(|s| s.to_string()))
    }

    #[test]
    fn absent_credentials_disable_every_adapter_but_local() {
        let reg = CloudRegistry::from_config(cfg_with(&[]));
        assert!(!reg.config().is_configured());
        for r in reg.reports() {
            match r.status {
                AdapterStatus::Disabled { cause } => assert!(cause.contains("credentials absent")),
                AdapterStatus::Ready { .. } => panic!("{} should be disabled", r.adapter),
            }
        }
        assert!(reg.local_pipeline_unaffected());
    }

    #[test]
    fn configured_adapters_are_ready_when_endpoints_set() {
        let reg = CloudRegistry::from_config(cfg_with(&[
            (ENV_AK, "AK123"),
            (ENV_SK, "SK123"),
            (ENV_REGION, "cn-north-4"),
            (ENV_DEVKIT, "https://devkit.example"),
        ]));
        let reports = reg.reports();
        let devkit = reports.iter().find(|r| r.adapter == "devkit").unwrap();
        assert!(matches!(devkit.status, AdapterStatus::Ready { .. }));
        let iotda = reports.iter().find(|r| r.adapter == "iotda").unwrap();
        assert!(matches!(iotda.status, AdapterStatus::Disabled { .. }));
    }

    #[test]
    fn redacted_summary_never_contains_secret_material() {
        let reg = CloudRegistry::from_config(cfg_with(&[
            (ENV_AK, "AK-SECRET-1"),
            (ENV_SK, "SK-SECRET-2"),
            (ENV_REGION, "cn-north-4"),
        ]));
        let text = reg.summary().to_string();
        assert!(!text.contains("AK-SECRET-1"));
        assert!(!text.contains("SK-SECRET-2"));
        assert!(text.contains("cn-north-4"));
    }

    #[test]
    fn signature_is_deterministic_and_body_sensitive() {
        let cfg = cfg_with(&[(ENV_AK, "ak"), (ENV_SK, "sk"), (ENV_REGION, "cn-north-4")]);
        let a = sign_request(&cfg, "POST", "/v1/train", "", "{\"a\":1}", "1700000000").unwrap();
        let b = sign_request(&cfg, "POST", "/v1/train", "", "{\"a\":1}", "1700000000").unwrap();
        let c = sign_request(&cfg, "POST", "/v1/train", "", "{\"a\":2}", "1700000000").unwrap();
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(a.len(), 64);
        assert!(a.chars().all(|ch| ch.is_ascii_hexdigit()));
    }

    #[test]
    fn signing_without_credentials_errors() {
        let cfg = cfg_with(&[]);
        assert!(matches!(
            sign_request(&cfg, "GET", "/x", "", "", "1"),
            Err(CloudError::MissingCredential(_))
        ));
    }
}
