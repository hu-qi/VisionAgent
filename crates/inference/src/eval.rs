//! Evaluation metrics: single-IoU mean average precision (mAP@0.5).

use crate::{Detection, InferenceError, RgbImage, TinyDetector};
use serde::{Deserialize, Serialize};
use visionagent_domain::BBox;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ClassAp {
    pub class_id: u32,
    pub class_name: String,
    pub ap: f32,
    pub ground_truths: u32,
    pub predictions: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Metrics {
    pub map50: f32,
    pub per_class: Vec<ClassAp>,
    pub images: u32,
    pub predictions: u32,
    pub ground_truths: u32,
    pub iou_threshold: f32,
    pub conf_threshold: f32,
}

fn iou_xyxy_gt(pred: &[f32; 4], gt: &BBox) -> f32 {
    let g = [
        gt.cx - gt.w / 2.0,
        gt.cy - gt.h / 2.0,
        gt.cx + gt.w / 2.0,
        gt.cy + gt.h / 2.0,
    ];
    let iw = (pred[2].min(g[2]) - pred[0].max(g[0])).max(0.0);
    let ih = (pred[3].min(g[3]) - pred[1].max(g[1])).max(0.0);
    let inter = iw * ih;
    let union = (pred[2] - pred[0]) * (pred[3] - pred[1]) + gt.w * gt.h - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// All-point interpolated average precision. `points` are `(confidence, tp)`
/// in any order; ties resolved deterministically by confidence descending.
pub fn average_precision(points: &[(f32, bool)], gt_count: u32) -> f32 {
    if gt_count == 0 || points.is_empty() {
        return 0.0;
    }
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut tp = 0u32;
    let mut fp = 0u32;
    let mut rec: Vec<f32> = Vec::with_capacity(pts.len());
    let mut prec: Vec<f32> = Vec::with_capacity(pts.len());
    for (_, is_tp) in pts {
        if is_tp {
            tp += 1;
        } else {
            fp += 1;
        }
        rec.push(tp as f32 / gt_count as f32);
        prec.push(tp as f32 / (tp + fp) as f32);
    }
    let mut envelope = prec.clone();
    for i in (0..envelope.len().saturating_sub(1)).rev() {
        envelope[i] = envelope[i].max(envelope[i + 1]);
    }
    let mut ap = 0.0;
    let mut prev_rec = 0.0;
    for i in 0..rec.len() {
        let delta = rec[i] - prev_rec;
        if delta > 0.0 {
            ap += delta * envelope[i];
            prev_rec = rec[i];
        }
    }
    ap
}

pub fn evaluate(
    detector: &TinyDetector,
    set: &[(RgbImage, Vec<BBox>)],
    iou_thr: f32,
    conf_thr: f32,
) -> Result<Metrics, InferenceError> {
    if set.is_empty() {
        return Err(InferenceError::InvalidInput("empty evaluation set".into()));
    }
    if !(0.05..=0.95).contains(&iou_thr) {
        return Err(InferenceError::InvalidInput(format!(
            "iou_threshold {iou_thr} outside [0.05,0.95]"
        )));
    }
    let n_cls = detector.class_count();
    let mut points: Vec<Vec<(f32, bool)>> = vec![Vec::new(); n_cls];
    let mut gt_counts = vec![0u32; n_cls];
    let mut pred_total = 0u32;

    for (img, gts) in set {
        let mut dets = detector.detect(img, conf_thr)?;
        pred_total += dets.len() as u32;
        dets.sort_by(|a, b| {
            b.confidence
                .partial_cmp(&a.confidence)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut matched = vec![false; gts.len()];
        for d in &dets {
            let mut best_iou = 0f32;
            let mut best_idx: Option<usize> = None;
            for (i, g) in gts.iter().enumerate() {
                if g.class_id != d.class_id || matched[i] {
                    continue;
                }
                let v = iou_xyxy_gt(&d.bbox, g);
                if v > best_iou {
                    best_iou = v;
                    best_idx = Some(i);
                }
            }
            let is_tp = best_iou >= iou_thr && best_idx.is_some();
            if let (true, Some(i)) = (is_tp, best_idx) {
                matched[i] = true;
            }
            if let Some(slot) = points.get_mut(d.class_id as usize) {
                slot.push((d.confidence, is_tp));
            }
        }
        for g in gts {
            if let Some(c) = gt_counts.get_mut(g.class_id as usize) {
                *c += 1;
            }
        }
    }

    let mut per_class = Vec::with_capacity(n_cls);
    let mut sum = 0f32;
    let mut counted = 0u32;
    for k in 0..n_cls {
        let ap = average_precision(&points[k], gt_counts[k]);
        if gt_counts[k] > 0 {
            sum += ap;
            counted += 1;
        }
        per_class.push(ClassAp {
            class_id: k as u32,
            class_name: detector.classes[k].clone(),
            ap: (ap * 10_000.0).round() / 10_000.0,
            ground_truths: gt_counts[k],
            predictions: points[k].len() as u32,
        });
    }
    let map50 = if counted == 0 {
        0.0
    } else {
        sum / counted as f32
    };
    Ok(Metrics {
        map50: (map50 * 10_000.0).round() / 10_000.0,
        per_class,
        images: set.len() as u32,
        predictions: pred_total,
        ground_truths: gt_counts.iter().sum(),
        iou_threshold: iou_thr,
        conf_threshold: conf_thr,
    })
}

/// Helper for API responses: which detections are above a threshold.
pub fn confident(dets: &[Detection], thr: f32) -> Vec<Detection> {
    dets.iter()
        .filter(|d| d.confidence >= thr)
        .cloned()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GtBox, INPUT_SIZE};

    #[test]
    fn ap_of_perfect_and_mixed_rankings() {
        assert!((average_precision(&[(0.9, true), (0.8, true)], 2) - 1.0).abs() < 1e-6);
        let ap = average_precision(&[(0.9, true), (0.8, false), (0.7, true)], 2);
        assert!((ap - 0.8333).abs() < 1e-3, "ap={ap}");
        assert_eq!(average_precision(&[], 3), 0.0);
        assert_eq!(average_precision(&[(0.5, true)], 0), 0.0);
    }

    #[test]
    fn evaluate_rejects_empty_set_and_bad_iou() {
        let d = TinyDetector::new(vec!["a".into()], 12, INPUT_SIZE, 3).unwrap();
        assert!(evaluate(&d, &[], 0.5, 0.3).is_err());
        let img = RgbImage::new(4, 4, vec![0; 48]).unwrap();
        assert!(evaluate(&d, &[(img, vec![])], 0.99, 0.3).is_err());
    }

    #[test]
    fn evaluate_trained_detector_reports_finite_metrics() {
        let mut d = TinyDetector::new(vec!["obj".into()], 12, INPUT_SIZE, 21).unwrap();
        let mut feats = vec![0.05f32; 12 * 12 * 3];
        let cell = (5 * 12 + 6) as usize;
        feats[cell * 3] = 1.0;
        feats[cell * 3 + 1] = 0.1;
        feats[cell * 3 + 2] = 0.1;
        let samples = vec![d.sample(
            feats.clone(),
            &[GtBox {
                class_id: 0,
                cx: 6.5 / 12.0,
                cy: 5.5 / 12.0,
                w: 0.2,
                h: 0.2,
            }],
        )];
        d.train(&samples, 400, 0.2);
        // feed the same feature vector through the decode path per image
        let mut imgs = Vec::new();
        for _ in 0..2 {
            let mut img = RgbImage::new(96, 96, vec![13; 96 * 96 * 3]).unwrap();
            // paint the target 8x8 block so cell_features reproduces `feats`
            for y in 5 * 8..6 * 8 {
                for x in 6 * 8..7 * 8 {
                    let o = ((y * 96 + x) * 3) as usize;
                    img.data[o] = 255;
                    img.data[o + 1] = 26;
                    img.data[o + 2] = 26;
                }
            }
            imgs.push((img, vec![BBox::new(0, 6.5 / 12.0, 5.5 / 12.0, 0.2, 0.2)]));
        }
        let m = evaluate(&d, &imgs, 0.3, 0.25).unwrap();
        assert!(m.map50.is_finite());
        assert!(m.map50 >= 0.0 && m.map50 <= 1.0);
        assert_eq!(m.images, 2);
        assert_eq!(m.ground_truths, 2);
    }
}
