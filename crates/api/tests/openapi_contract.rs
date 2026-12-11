//! OpenAPI contract self-check (QA review on PR #2, finding #2): a documented
//! endpoint without a response schema is not a contract, so the review asked
//! for complete response contracts. These assertions keep the document honest:
//! every route is documented, every operation declares a success response with
//! a JSON schema, and every `$ref` resolves.

use serde_json::Value;

fn doc() -> Value {
    let raw = include_str!("../openapi.json");
    serde_json::from_str(raw).expect("openapi.json must be valid JSON")
}

/// Every route the router actually serves. Documented paths must match it.
const ROUTES: &[(&str, &[&str])] = &[
    ("/healthz", &["get"]),
    ("/api/runtime", &["get"]),
    ("/api/datasets", &["get", "post"]),
    ("/api/datasets/{id}", &["get"]),
    ("/api/datasets/{id}/images", &["post"]),
    ("/api/datasets/{id}/export", &["get"]),
    ("/api/datasets/{id}/import", &["post"]),
    ("/api/datasets/{id}/reflow", &["post"]),
    ("/api/train", &["post"]),
    ("/api/evaluate", &["post"]),
    ("/api/models", &["get"]),
    ("/api/models/{id}", &["get"]),
    ("/api/models/{id}/export", &["post"]),
    ("/api/deployments", &["get", "post"]),
    ("/api/deployments/{id}", &["get"]),
    ("/api/deployments/{id}/health", &["get"]),
    ("/api/tasks", &["get"]),
    ("/api/tasks/{id}", &["get"]),
    ("/api/events", &["get"]),
    ("/v1/detect", &["post"]),
];

fn refs(node: &Value, out: &mut Vec<String>) {
    match node {
        Value::Object(map) => {
            for (k, v) in map {
                if k == "$ref" {
                    if let Some(s) = v.as_str() {
                        out.push(s.to_string());
                    }
                } else {
                    refs(v, out);
                }
            }
        }
        Value::Array(items) => items.iter().for_each(|i| refs(i, out)),
        _ => {}
    }
}

fn has_json_schema(response: &Value) -> bool {
    response
        .get("content")
        .and_then(|c| c.get("application/json"))
        .and_then(|j| j.get("schema"))
        .is_some()
        || response.get("$ref").is_some()
}

#[test]
fn every_operation_declares_a_json_success_contract() {
    let doc = doc();
    assert!(doc["openapi"]
        .as_str()
        .unwrap_or_default()
        .starts_with("3."));
    let paths = doc["paths"].as_object().expect("paths object");

    for (path, methods) in ROUTES {
        let ops = paths
            .get(*path)
            .unwrap_or_else(|| panic!("route {path} is served but not documented"));
        for method in *methods {
            let op = ops
                .get(*method)
                .unwrap_or_else(|| panic!("{method} {path} is served but not documented"));
            assert!(
                op.get("summary").is_some(),
                "{method} {path} needs a summary"
            );
            let responses = op["responses"].as_object().expect("responses");
            let success: Vec<&Value> = responses
                .iter()
                .filter(|(code, _)| code.starts_with('2'))
                .map(|(_, r)| r)
                .collect();
            assert!(!success.is_empty(), "{method} {path} has no 2xx response");
            assert!(
                success.iter().any(|r| has_json_schema(r)),
                "{method} {path} 2xx response has no application/json schema"
            );
            for (code, resp) in responses {
                assert!(
                    resp.get("description").is_some() || resp.get("$ref").is_some(),
                    "{method} {path} {code} needs a description"
                );
            }
        }
    }
}

#[test]
fn undocumented_paths_are_rejected() {
    let doc = doc();
    let documented: Vec<&String> = doc["paths"].as_object().unwrap().keys().collect();
    assert_eq!(
        documented.len(),
        ROUTES.len(),
        "documented paths: {documented:?}"
    );
    for path in documented {
        assert!(
            ROUTES.iter().any(|(p, _)| p == path),
            "{path} is documented but not in the served route table"
        );
    }
}

#[test]
fn all_references_resolve() {
    let doc = doc();
    let mut found = Vec::new();
    refs(&doc, &mut found);
    assert!(!found.is_empty(), "document should use $ref components");

    for r in &found {
        assert!(r.starts_with("#/"), "only local refs are allowed: {r}");
        let mut node = &doc;
        for part in r.trim_start_matches("#/").split('/') {
            node = node
                .get(part)
                .unwrap_or_else(|| panic!("unresolved $ref {r}"));
        }
    }

    // Every declared component must be reachable from the document.
    let used: std::collections::HashSet<&str> = found
        .iter()
        .filter_map(|r| r.strip_prefix("#/components/schemas/"))
        .collect();
    for name in doc["components"]["schemas"].as_object().unwrap().keys() {
        assert!(
            used.contains(name.as_str()),
            "schema {name} is declared but never referenced"
        );
    }
}

#[test]
fn error_contract_matches_the_error_envelope() {
    let doc = doc();
    let err = &doc["components"]["schemas"]["Error"];
    let props = err["properties"]["error"]["properties"]
        .as_object()
        .unwrap();
    assert!(props.contains_key("code") && props.contains_key("message"));
    assert_eq!(
        err["properties"]["error"]["required"],
        serde_json::json!(["code", "message"])
    );
}
