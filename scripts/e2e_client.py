#!/usr/bin/env python3
"""End-to-end drivers for the detect loop.

Two stages:
  detect  : dataset -> train -> evaluate -> export ONNX -> deploy -> detect
  iterate : baseline train/eval -> data reflow -> auto retrain -> compare -> redeploy

Standard library only; talks to a running `visionagent-api`.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8080"
LOGS: list[str] = []


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    LOGS.append(line)
    print(line, flush=True)


class CheckFailed(Exception):
    pass


def call(method: str, path: str, body: dict | None = None, timeout: float = 30.0):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        BASE + path,
        data=data,
        method=method,
        headers={"content-type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            raw = res.read()
            return res.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        raw = e.read()
        payload = {}
        try:
            payload = json.loads(raw)
        except Exception:
            payload = {"raw": raw.decode("utf-8", "replace")}
        return e.code, payload


def ok(status: int, payload: dict, what: str) -> dict:
    if status >= 400:
        raise CheckFailed(f"{what}: HTTP {status} {json.dumps(payload, ensure_ascii=False)[:400]}")
    return payload


def wait_health(timeout: float = 45.0) -> dict:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            status, payload = call("GET", "/healthz", timeout=3)
            if status == 200 and payload.get("status") == "ok":
                log(f"healthz ok version={payload.get('version')} db={payload.get('db')}")
                return payload
            last = (status, payload)
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            last = str(e)
        time.sleep(0.4)
    raise CheckFailed(f"healthz not ready: {last}")


def poll_task(task_id: int, timeout: float = 300.0) -> dict:
    deadline = time.time() + timeout
    last_status = None
    while time.time() < deadline:
        status, payload = call("GET", f"/api/tasks/{task_id}")
        task = ok(status, payload, f"task {task_id}")
        if task["status"] != last_status:
            log(f"task#{task_id} ({task['kind']}) -> {task['status']} attempts={task['attempts']}")
            last_status = task["status"]
        if task["status"] in ("succeeded", "failed", "cancelled"):
            return task
        time.sleep(0.3)
    raise CheckFailed(f"task {task_id} timed out (last={last_status})")


def run_task(path: str, body: dict, what: str) -> dict:
    status, payload = call("POST", path, body)
    accepted = ok(status, payload, what)
    task = poll_task(accepted["task_id"])
    if task["status"] != "succeeded":
        raise CheckFailed(f"{what} failed: {task.get('error')}")
    return {"accepted": accepted, "task": task, "result": task.get("result") or {}}


def b64_file(path: str) -> str:
    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode()


def load_manifest(dataset_dir: str) -> dict:
    with open(os.path.join(dataset_dir, "manifest.json"), encoding="utf-8") as fh:
        return json.load(fh)


def ingest(base_dataset: dict, manifest: dict, dataset_dir: str, only: str | None = None) -> int:
    ds_id = base_dataset["dataset_id"]
    uploaded = 0
    for item in manifest["images"]:
        if only and item["split"] != only:
            continue
        img = os.path.join(dataset_dir, item["image"])
        body = {
            "name": item["name"],
            "split": item["split"],
            "image_base64": b64_file(img),
            "label": item["label"] + "\n",
        }
        status, payload = call("POST", f"/api/datasets/{ds_id}/images", body)
        ok(status, payload, f"upload {item['name']}")
        uploaded += 1
    log(f"ingested {uploaded} images into dataset#{ds_id}")
    return uploaded


def detect_many(model_ref: dict, dataset_dir: str, manifest: dict, limit: int = 4) -> list[dict]:
    out = []
    val = [i for i in manifest["images"] if i["split"] == "val"][:limit]
    for item in val:
        img = os.path.join(dataset_dir, item["image"])
        body = {"image_base64": b64_file(img), "conf_threshold": 0.25, **model_ref}
        status, payload = call("POST", "/v1/detect", body)
        det = ok(status, payload, f"detect {item['name']}")
        out.append(
            {
                "image": item["name"],
                "expected_class": item["class_id"],
                "count": det["count"],
                "detections": det["detections"],
            }
        )
    return out


def detect_stage(args: argparse.Namespace) -> dict:
    started = time.time()
    checks: dict[str, object] = {}
    health = wait_health()
    checks["healthz"] = {"status": health["status"], "version": health["version"]}

    manifest = load_manifest(args.dataset_dir)
    status, payload = call(
        "POST",
        "/api/datasets",
        {"name": f"e2e-detect-{int(started)}", "classes": manifest["classes"]},
    )
    ds = ok(status, payload, "create dataset")
    checks["dataset"] = {"dataset_id": ds["dataset_id"], "classes": ds["classes"]}
    ingest(ds, manifest, args.dataset_dir)

    status, payload = call("GET", f"/api/datasets/{ds['dataset_id']}")
    detail = ok(status, payload, "dataset detail")
    checks["dataset_counts"] = {
        "train": detail["train_images"],
        "val": detail["val_images"],
    }
    if detail["train_images"] == 0 or detail["val_images"] == 0:
        raise CheckFailed("dataset splits not populated")

    train = run_task(
        "/api/train",
        {"dataset_id": ds["dataset_id"], "epochs": args.epochs, "name": "e2e-detect"},
        "train",
    )
    model_id = train["result"]["model_id"]
    checks["train"] = {
        "model_id": model_id,
        "train_images": train["result"]["train_images"],
        "val_images": train["result"]["val_images"],
        "metrics": train["result"]["metrics"],
    }
    map50 = train["result"]["metrics"]["map50"]
    if map50 < args.min_map:
        raise CheckFailed(f"mAP@0.5 {map50} below required {args.min_map}")

    ev = run_task(
        "/api/evaluate",
        {"model_id": model_id, "dataset_id": ds["dataset_id"]},
        "evaluate",
    )
    checks["evaluate"] = {"split": ev["result"]["split"], "metrics": ev["result"]["metrics"]}

    ex = run_task(f"/api/models/{model_id}/export", {}, "export")
    onnx_path = ex["result"]["onnx_path"]
    verify = subprocess.run(
        [sys.executable, args.verify_script, onnx_path, "--json"],
        capture_output=True,
        text=True,
    )
    if verify.returncode != 0:
        raise CheckFailed(f"onnx verification failed: {verify.stderr or verify.stdout}")
    onnx_report = json.loads(verify.stdout)
    checks["export_onnx"] = {
        "path": onnx_path,
        "bytes": ex["result"]["onnx_bytes"],
        "producer": ex["result"]["producer"],
        "graph": onnx_report["graph"],
        "nodes": onnx_report["node_count"],
        "ops": onnx_report["ops"],
        "opset": onnx_report["opset"],
    }

    dep = run_task("/api/deployments", {"model_id": model_id, "target": "local"}, "deploy")
    deployment_id = dep["result"]["deployment_id"]
    checks["deploy"] = {
        "deployment_id": deployment_id,
        "endpoint": dep["result"]["endpoint"],
        "status": dep["result"]["status"],
    }
    status, payload = call("GET", f"/api/deployments/{deployment_id}/health")
    dhealth = ok(status, payload, "deployment health")
    checks["deployment_health"] = dhealth["health"]
    if not dhealth["health"]["loadable"] or not dhealth["health"]["artifact_complete"]:
        raise CheckFailed("deployment health is not green")

    dets = detect_many({"deployment_id": deployment_id}, args.dataset_dir, manifest)
    checks["detect"] = {
        "images": len(dets),
        "with_detections": sum(1 for d in dets if d["count"] > 0),
        "class_hits": sum(
            1
            for d in dets
            if any(x["class_id"] == d["expected_class"] for x in d["detections"])
        ),
        "samples": dets,
    }
    if checks["detect"]["with_detections"] < len(dets):
        raise CheckFailed("detect returned no boxes for at least one image")

    conn = run_task(
        "/api/datasets/%d/reflow" % ds["dataset_id"],
        {
            "threshold": 1,
            "items": [
                {
                    "name": "conn-1.png",
                    "image_base64": b64_file(
                        os.path.join(args.dataset_dir, manifest["images"][0]["image"])
                    ),
                    "label": manifest["images"][0]["label"] + "\n",
                }
            ],
        },
        "reflow-connectivity",
    )
    checks["reflow_connectivity"] = {
        "retrained": conn["result"].get("retrained"),
        "candidate_model_id": (conn["result"].get("candidate") or {}).get("model_id"),
        "promoted": conn["result"].get("promoted"),
    }

    return {
        "stage": "e2e_detect",
        "status": "passed",
        "started_at": started,
        "duration_s": round(time.time() - started, 2),
        "base_url": BASE,
        "dataset_id": ds["dataset_id"],
        "model_id": model_id,
        "deployment_id": deployment_id,
        "checks": checks,
        "logs": LOGS,
    }


def iterate_stage(args: argparse.Namespace) -> dict:
    started = time.time()
    checks: dict[str, object] = {}
    wait_health()

    manifest = load_manifest(args.dataset_dir)
    status, payload = call(
        "POST",
        "/api/datasets",
        {"name": f"e2e-iterate-{int(started)}", "classes": manifest["classes"]},
    )
    ds = ok(status, payload, "create dataset")
    ds_id = ds["dataset_id"]
    # Both splits are ingested up front so the baseline and the candidate are
    # evaluated on the same held-out `val` split.
    ingest(ds, manifest, args.dataset_dir)

    base = run_task(
        "/api/train",
        {"dataset_id": ds_id, "epochs": args.baseline_epochs, "name": "baseline"},
        "baseline train",
    )
    baseline_model = base["result"]["model_id"]
    baseline_metrics = base["result"]["metrics"]
    checks["baseline"] = {"model_id": baseline_model, "metrics": baseline_metrics}
    run_task("/api/deployments", {"model_id": baseline_model, "target": "local"}, "baseline deploy")

    # data reflow: previously unseen pixels arrive as new training data. Names
    # must be new (dataset images are unique by path), so the reflow copies are
    # prefixed and labelled `train`.
    reflow_items = [
        {
            "name": f"reflow-{item['name']}",
            "split": "train",
            "image_base64": b64_file(os.path.join(args.dataset_dir, item["image"])),
            "label": item["label"] + "\n",
        }
        for item in [i for i in manifest["images"] if i["split"] == "val"][:4]
    ]
    status, payload = call(
        "POST",
        f"/api/datasets/{ds_id}/reflow",
        {"threshold": 1, "items": reflow_items},
    )
    accepted = ok(status, payload, "reflow")
    task = poll_task(accepted["task_id"], timeout=420)
    if task["status"] != "succeeded":
        raise CheckFailed(f"iterate task failed: {task.get('error')}")
    result = task["result"]
    checks["reflow"] = {
        "added": result["reflow"]["added"],
        "train_total": result["reflow"]["train_total"],
        "retrained": result["retrained"],
    }
    if not result["retrained"]:
        raise CheckFailed("reflow did not trigger a retrain")
    candidate_metrics = result["candidate"]["metrics"]
    candidate_model = result["candidate"]["model_id"]
    checks["comparison"] = {
        "baseline_model_id": baseline_model,
        "baseline_map50": result["baseline"]["map50"],
        "candidate_model_id": candidate_model,
        "candidate_map50": candidate_metrics["map50"],
        "delta_map50": result["delta_map50"],
        "promoted": result["promoted"],
    }
    if not result["promoted"]:
        raise CheckFailed("candidate was not promoted")
    deployment_id = result["deployment_id"]
    if not deployment_id:
        raise CheckFailed("promoted candidate lacks a redeployment")

    status, payload = call("GET", f"/api/deployments/{deployment_id}/health")
    dhealth = ok(status, payload, "redeploy health")
    checks["redeploy"] = {"deployment_id": deployment_id, "health": dhealth["health"]}
    if not dhealth["health"]["loadable"]:
        raise CheckFailed("redeployed model is not loadable")

    dets = detect_many({"deployment_id": deployment_id}, args.dataset_dir, manifest)
    checks["detect_after_redeploy"] = {
        "images": len(dets),
        "with_detections": sum(1 for d in dets if d["count"] > 0),
        "samples": dets,
    }
    if checks["detect_after_redeploy"]["with_detections"] == 0:
        raise CheckFailed("redeployed model detects nothing")

    status, payload = call("GET", "/api/models")
    models = ok(status, payload, "list models")["models"]
    checks["model_count"] = len(models)

    return {
        "stage": "e2e_iterate",
        "status": "passed",
        "started_at": started,
        "duration_s": round(time.time() - started, 2),
        "base_url": BASE,
        "dataset_id": ds_id,
        "checks": checks,
        "comparison_report": {
            "baseline": baseline_metrics,
            "candidate": candidate_metrics,
            "delta_map50": result["delta_map50"],
            "promoted": result["promoted"],
        },
        "logs": LOGS,
    }


def main() -> int:
    global BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("VISIONAGENT_BASE", BASE))
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--stage", choices=["detect", "iterate"], default="detect")
    ap.add_argument("--epochs", type=int, default=int(os.environ.get("E2E_EPOCHS", "400")))
    ap.add_argument("--baseline-epochs", type=int, default=200)
    ap.add_argument("--min-map", type=float, default=0.5)
    ap.add_argument(
        "--verify-script",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify_onnx.py"),
    )
    args = ap.parse_args()
    BASE = args.base.rstrip("/")

    try:
        report = detect_stage(args) if args.stage == "detect" else iterate_stage(args)
    except CheckFailed as e:
        report = {
            "stage": f"e2e_{args.stage}",
            "status": "failed",
            "error": str(e),
            "duration_s": None,
            "logs": LOGS,
        }
        print(f"FAILED: {e}", file=sys.stderr)
    with open(args.report, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f"report -> {args.report} status={report['status']}")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())