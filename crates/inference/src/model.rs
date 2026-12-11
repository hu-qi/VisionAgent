//! The reference detect model: an anchor-free, single-head detector over a
//! `grid x grid` heatmap of per-cell mean-RGB features plus a global size head.
//!
//! It is deliberately small (a few hundred parameters) so the full
//! dataset -> train -> evaluate -> export -> deploy -> iterate loop is
//! reproducible on CPU in seconds. The exported ONNX graph computes exactly the
//! same function (see `onnx.rs`).

use crate::{cell_features, InferenceError, RgbImage};
use serde::{Deserialize, Serialize};

pub const MODEL_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Detection {
    pub class_id: u32,
    pub class_name: String,
    pub confidence: f32,
    /// normalized `[x1, y1, x2, y2]`
    pub bbox: [f32; 4],
}

impl Detection {
    pub fn iou(&self, other: &Detection) -> f32 {
        let (ax1, ay1, ax2, ay2) = (self.bbox[0], self.bbox[1], self.bbox[2], self.bbox[3]);
        let (bx1, by1, bx2, by2) = (other.bbox[0], other.bbox[1], other.bbox[2], other.bbox[3]);
        let iw = (ax2.min(bx2) - ax1.max(bx1)).max(0.0);
        let ih = (ay2.min(by2) - ay1.max(by1)).max(0.0);
        let inter = iw * ih;
        let union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter;
        if union <= 0.0 {
            0.0
        } else {
            inter / union
        }
    }
}

/// One training observation: cell features, Gaussian target heatmap and the
/// target box size.
#[derive(Clone, Debug)]
pub struct Sample {
    pub features: Vec<f32>,
    /// `grid * grid * classes`, values in `[0, 1]`
    pub heat: Vec<f32>,
    pub size: [f32; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TinyDetector {
    pub version: u32,
    pub grid: u32,
    pub input_size: u32,
    pub classes: Vec<String>,
    /// `classes * 3` weights (per class, per input channel)
    pub w_cls: Vec<f32>,
    pub b_cls: Vec<f32>,
    /// `3 * 2` weights for the (w, h) size head
    pub w_size: Vec<f32>,
    pub b_size: Vec<f32>,
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Deterministic LCG so training runs are reproducible without an RNG crate.
struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self {
        Lcg(seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407))
    }
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let x = ((self.0 >> 40) as u32) as f32 / (1u32 << 24) as f32;
        x * 2.0 - 1.0
    }
}

impl TinyDetector {
    // `u32::is_multiple_of` (clippy::manual_is_multiple_of 建议) 需 1.87，高于本仓 MSRV 1.85，见 issue #5。
    // MSRV 抬到 1.87/1.88 后可移除本条 allow。
    #[allow(clippy::manual_is_multiple_of)]
    pub fn new(
        classes: Vec<String>,
        grid: u32,
        input_size: u32,
        seed: u64,
    ) -> Result<Self, InferenceError> {
        if classes.is_empty() {
            return Err(InferenceError::ModelInvalid(
                "model needs at least one class".into(),
            ));
        }
        if grid == 0 || input_size == 0 || input_size % grid != 0 {
            return Err(InferenceError::ModelInvalid(format!(
                "input_size={input_size} must be a positive multiple of grid={grid}"
            )));
        }
        let mut rng = Lcg::new(seed);
        let n_cls = classes.len();
        let w_cls = (0..n_cls * 3).map(|_| rng.next_f32() * 0.1).collect();
        let b_cls = vec![0.0f32; n_cls];
        let w_size = vec![0.0f32; 6];
        // start from a small, plausible box size (~0.3 of the frame)
        let b_size = vec![-1.2f32, -1.2f32];
        Ok(Self {
            version: MODEL_VERSION,
            grid,
            input_size,
            classes,
            w_cls,
            b_cls,
            w_size,
            b_size,
        })
    }

    pub fn class_count(&self) -> usize {
        self.classes.len()
    }

    // `u32::is_multiple_of` (clippy::manual_is_multiple_of 建议) 需 1.87，高于本仓 MSRV 1.85，见 issue #5。
    // MSRV 抬到 1.87/1.88 后可移除本条 allow。
    #[allow(clippy::manual_is_multiple_of)]
    fn check_shape(&self) -> Result<(), InferenceError> {
        let cells = (self.grid * self.grid) as usize;
        if self.classes.is_empty() || self.w_cls.len() != self.classes.len() * 3 {
            return Err(InferenceError::ModelInvalid("w_cls shape mismatch".into()));
        }
        if self.b_cls.len() != self.classes.len()
            || self.w_size.len() != 6
            || self.b_size.len() != 2
            || cells == 0
            || self.input_size % self.grid != 0
        {
            return Err(InferenceError::ModelInvalid("head shape mismatch".into()));
        }
        if !self
            .w_cls
            .iter()
            .chain(self.b_cls.iter())
            .chain(self.w_size.iter())
            .all(|v| v.is_finite())
        {
            return Err(InferenceError::ModelInvalid("non-finite weights".into()));
        }
        Ok(())
    }

    /// Raw class logits for every cell: `grid*grid*classes`.
    pub fn logits(&self, features: &[f32]) -> Result<Vec<f32>, InferenceError> {
        self.check_shape()?;
        let cells = (self.grid * self.grid) as usize;
        if features.len() != cells * 3 {
            return Err(InferenceError::InvalidInput(format!(
                "features length {} != {}",
                features.len(),
                cells * 3
            )));
        }
        let n_cls = self.classes.len();
        let mut out = vec![0f32; cells * n_cls];
        for cell in 0..cells {
            for k in 0..n_cls {
                let mut z = self.b_cls[k];
                for ch in 0..3 {
                    z += self.w_cls[k * 3 + ch] * features[cell * 3 + ch];
                }
                out[cell * n_cls + k] = z;
            }
        }
        Ok(out)
    }

    pub fn heatmap(&self, features: &[f32]) -> Result<Vec<f32>, InferenceError> {
        Ok(self.logits(features)?.into_iter().map(sigmoid).collect())
    }

    /// Global mean-pooled size prediction `(w, h)` in normalized units.
    pub fn size_pred(&self, features: &[f32]) -> Result<[f32; 2], InferenceError> {
        self.check_shape()?;
        let cells = (self.grid * self.grid) as usize;
        if features.len() != cells * 3 {
            return Err(InferenceError::InvalidInput(
                "feature length mismatch".into(),
            ));
        }
        let mut g = [0f32; 3];
        for cell in 0..cells {
            for ch in 0..3 {
                g[ch] += features[cell * 3 + ch];
            }
        }
        for v in g.iter_mut() {
            *v /= cells as f32;
        }
        let mut out = [0f32; 2];
        for (j, o) in out.iter_mut().enumerate() {
            let mut z = self.b_size[j];
            for (ch, &g_ch) in g.iter().enumerate() {
                z += self.w_size[ch * 2 + j] * g_ch;
            }
            *o = sigmoid(z);
        }
        Ok(out)
    }

    /// Build a supervised sample from normalized YOLO boxes.
    pub fn sample(&self, features: Vec<f32>, boxes: &[crate::model::GtBox]) -> Sample {
        let grid = self.grid;
        let n_cls = self.classes.len();
        let mut heat = vec![0f32; (grid * grid) as usize * n_cls];
        for b in boxes {
            let gx = ((b.cx * grid as f32) - 0.5)
                .round()
                .clamp(0.0, (grid - 1) as f32);
            let gy = ((b.cy * grid as f32) - 0.5)
                .round()
                .clamp(0.0, (grid - 1) as f32);
            let k = (b.class_id as usize).min(n_cls - 1);
            for oy in -1..=1 {
                for ox in -1..=1 {
                    let x = gx as i32 + ox;
                    let y = gy as i32 + oy;
                    if x < 0 || y < 0 || x >= grid as i32 || y >= grid as i32 {
                        continue;
                    }
                    let d2 = (ox * ox + oy * oy) as f32;
                    let v = (-d2 / (2.0 * 0.7 * 0.7)).exp();
                    let idx = (y as usize * grid as usize + x as usize) * n_cls + k;
                    if v > heat[idx] {
                        heat[idx] = v;
                    }
                }
            }
        }
        let size = if boxes.is_empty() {
            [0.3, 0.3]
        } else {
            let n = boxes.len() as f32;
            [
                (boxes.iter().map(|b| b.w).sum::<f32>() / n).clamp(0.02, 1.0),
                (boxes.iter().map(|b| b.h).sum::<f32>() / n).clamp(0.02, 1.0),
            ]
        };
        Sample {
            features,
            heat,
            size,
        }
    }

    /// Full-batch gradient descent with momentum. Deterministic.
    pub fn train(&mut self, samples: &[Sample], epochs: u32, lr: f32) {
        if samples.is_empty() {
            return;
        }
        let cells = (self.grid * self.grid) as usize;
        let n_cls = self.classes.len();
        let mut v_wcls = vec![0f32; self.w_cls.len()];
        let mut v_bcls = vec![0f32; self.b_cls.len()];
        let mut v_wsize = vec![0f32; self.w_size.len()];
        let mut v_bsize = vec![0f32; self.b_size.len()];
        let momentum = 0.9f32;
        let inv_n = 1.0 / samples.len() as f32;
        for _ in 0..epochs {
            let mut g_wcls = vec![0f32; self.w_cls.len()];
            let mut g_bcls = vec![0f32; self.b_cls.len()];
            let mut g_wsize = vec![0f32; self.w_size.len()];
            let mut g_bsize = vec![0f32; self.b_size.len()];
            for s in samples {
                let logits = match self.logits(&s.features) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                // heatmap BCE gradient: sigmoid(z) - t
                for cell in 0..cells {
                    for k in 0..n_cls {
                        let idx = cell * n_cls + k;
                        let g = (sigmoid(logits[idx]) - s.heat[idx]) * inv_n;
                        if g == 0.0 {
                            continue;
                        }
                        for ch in 0..3 {
                            g_wcls[k * 3 + ch] += g * s.features[cell * 3 + ch];
                        }
                        g_bcls[k] += g;
                    }
                }
                // size head MSE gradient through sigmoid
                let mut mean = [0f32; 3];
                for cell in 0..cells {
                    for (ch, m) in mean.iter_mut().enumerate() {
                        *m += s.features[cell * 3 + ch];
                    }
                }
                for v in mean.iter_mut() {
                    *v /= cells as f32;
                }
                for j in 0..2 {
                    let mut z = self.b_size[j];
                    for (ch, &m_ch) in mean.iter().enumerate() {
                        z += self.w_size[ch * 2 + j] * m_ch;
                    }
                    let p = sigmoid(z);
                    let d = (p - s.size[j]) * p * (1.0 - p) * inv_n;
                    if d == 0.0 {
                        continue;
                    }
                    for (ch, &m_ch) in mean.iter().enumerate() {
                        g_wsize[ch * 2 + j] += d * m_ch;
                    }
                    g_bsize[j] += d;
                }
            }
            for i in 0..self.w_cls.len() {
                v_wcls[i] = momentum * v_wcls[i] - lr * g_wcls[i];
                self.w_cls[i] += v_wcls[i];
            }
            for i in 0..self.b_cls.len() {
                v_bcls[i] = momentum * v_bcls[i] - lr * g_bcls[i];
                self.b_cls[i] += v_bcls[i];
            }
            for i in 0..self.w_size.len() {
                v_wsize[i] = momentum * v_wsize[i] - lr * g_wsize[i];
                self.w_size[i] += v_wsize[i];
            }
            for i in 0..self.b_size.len() {
                v_bsize[i] = momentum * v_bsize[i] - lr * g_bsize[i];
                self.b_size[i] += v_bsize[i];
            }
        }
    }

    pub fn to_json(&self) -> Result<Vec<u8>, InferenceError> {
        serde_json::to_vec_pretty(self)
            .map_err(|e| InferenceError::ModelInvalid(format!("serialize: {e}")))
    }

    pub fn from_json(bytes: &[u8]) -> Result<Self, InferenceError> {
        let det: TinyDetector = serde_json::from_slice(bytes)
            .map_err(|e| InferenceError::ModelInvalid(format!("deserialize: {e}")))?;
        if det.version != MODEL_VERSION {
            return Err(InferenceError::ModelInvalid(format!(
                "unsupported model version {}",
                det.version
            )));
        }
        det.check_shape()?;
        Ok(det)
    }

    pub fn save(&self, path: &std::path::Path) -> Result<(), InferenceError> {
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(path, self.to_json()?)?;
        Ok(())
    }

    pub fn load(path: &std::path::Path) -> Result<Self, InferenceError> {
        if !path.exists() {
            return Err(InferenceError::ModelUnavailable(format!(
                "{} does not exist",
                path.display()
            )));
        }
        let bytes = std::fs::read(path)?;
        Self::from_json(&bytes)
    }

    /// Decode the heatmap and size head into detections with per-class NMS.
    pub fn detect(&self, img: &RgbImage, conf_thr: f32) -> Result<Vec<Detection>, InferenceError> {
        let feats = cell_features(img, self.input_size, self.grid)?;
        self.decode(&feats, conf_thr)
    }

    pub fn detect_bytes(
        &self,
        bytes: &[u8],
        conf_thr: f32,
    ) -> Result<Vec<Detection>, InferenceError> {
        let img = crate::decode_image(bytes)?;
        self.detect(&img, conf_thr)
    }

    pub fn decode(&self, feats: &[f32], conf_thr: f32) -> Result<Vec<Detection>, InferenceError> {
        if !(0.0..1.0).contains(&conf_thr) {
            return Err(InferenceError::InvalidInput(format!(
                "conf_threshold {conf_thr} not in [0,1)"
            )));
        }
        let heat = self.heatmap(feats)?;
        let size = self.size_pred(feats)?;
        let grid = self.grid;
        let n_cls = self.classes.len();
        let mut out = Vec::new();
        for k in 0..n_cls {
            for gy in 0..grid {
                for gx in 0..grid {
                    let idx = (gy * grid + gx) as usize * n_cls + k;
                    let score = heat[idx];
                    if score < conf_thr {
                        continue;
                    }
                    // 3x3 local maximum
                    let mut is_peak = true;
                    'win: for oy in -1..=1i32 {
                        for ox in -1..=1i32 {
                            let x = gx as i32 + ox;
                            let y = gy as i32 + oy;
                            if x < 0 || y < 0 || x >= grid as i32 || y >= grid as i32 {
                                continue;
                            }
                            if (ox != 0 || oy != 0)
                                && heat[(y as usize * grid as usize + x as usize) * n_cls + k]
                                    > score
                            {
                                is_peak = false;
                                break 'win;
                            }
                        }
                    }
                    if !is_peak {
                        continue;
                    }
                    // sub-cell refinement by score-weighted centroid
                    let mut wsum = 0f32;
                    let mut cx = 0f32;
                    let mut cy = 0f32;
                    for oy in -1..=1i32 {
                        for ox in -1..=1i32 {
                            let x = gx as i32 + ox;
                            let y = gy as i32 + oy;
                            if x < 0 || y < 0 || x >= grid as i32 || y >= grid as i32 {
                                continue;
                            }
                            let w = heat[(y as usize * grid as usize + x as usize) * n_cls + k]
                                .max(0.0);
                            wsum += w;
                            cx += w * (x as f32 + 0.5);
                            cy += w * (y as f32 + 0.5);
                        }
                    }
                    let (cx, cy) = if wsum > 0.0 {
                        (cx / wsum / grid as f32, cy / wsum / grid as f32)
                    } else {
                        (
                            (gx as f32 + 0.5) / grid as f32,
                            (gy as f32 + 0.5) / grid as f32,
                        )
                    };
                    let (bw, bh) = (size[0].max(0.02), size[1].max(0.02));
                    let x1 = (cx - bw / 2.0).clamp(0.0, 1.0);
                    let y1 = (cy - bh / 2.0).clamp(0.0, 1.0);
                    let x2 = (cx + bw / 2.0).clamp(0.0, 1.0);
                    let y2 = (cy + bh / 2.0).clamp(0.0, 1.0);
                    out.push(Detection {
                        class_id: k as u32,
                        class_name: self.classes[k].clone(),
                        confidence: (score * 1_000_000.0).round() / 1_000_000.0,
                        bbox: [x1, y1, x2, y2],
                    });
                }
            }
        }
        Ok(nms(out, crate::IOU_THRESHOLD))
    }
}

/// A ground-truth box used for sample construction.
#[derive(Clone, Copy, Debug)]
pub struct GtBox {
    pub class_id: u32,
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
}

pub fn nms(mut dets: Vec<Detection>, iou_thr: f32) -> Vec<Detection> {
    dets.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut kept: Vec<Detection> = Vec::new();
    for d in dets {
        if kept
            .iter()
            .all(|k| k.class_id != d.class_id || k.iou(&d) <= iou_thr)
        {
            kept.push(d);
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(class_id: u32, conf: f32, bbox: [f32; 4]) -> Detection {
        Detection {
            class_id,
            class_name: "c".into(),
            confidence: conf,
            bbox,
        }
    }

    #[test]
    fn nms_keeps_highest_and_suppresses_same_class_overlap() {
        let kept = nms(
            vec![
                det(0, 0.9, [0.0, 0.0, 0.4, 0.4]),
                det(0, 0.8, [0.02, 0.02, 0.42, 0.42]),
                det(1, 0.7, [0.0, 0.0, 0.4, 0.4]),
            ],
            0.5,
        );
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].class_id, 0);
    }

    #[test]
    fn save_load_roundtrip_and_bad_payload_rejected() {
        let d = TinyDetector::new(vec!["red".into(), "blue".into()], 12, 96, 7).unwrap();
        let path = std::env::temp_dir().join(format!("va-model-{}.json", std::process::id()));
        d.save(&path).unwrap();
        let d2 = TinyDetector::load(&path).unwrap();
        assert_eq!(d2.classes, d.classes);
        std::fs::remove_file(&path).ok();
        assert!(TinyDetector::from_json(b"{\"junk\":1}").is_err());
        assert!(TinyDetector::from_json(b"not json").is_err());
        assert!(TinyDetector::load(std::path::Path::new("/nope/model.json")).is_err());
    }

    #[test]
    fn training_raises_the_heatmap_at_the_target_cell() {
        let mut d = TinyDetector::new(vec!["obj".into()], 12, 96, 11).unwrap();
        // object is a red patch in cell (2,3)
        let mut feats = vec![0.05f32; 12 * 12 * 3];
        let cell = (3 * 12 + 2) as usize;
        feats[cell * 3] = 1.0;
        feats[cell * 3 + 1] = 0.0;
        feats[cell * 3 + 2] = 0.0;
        let samples = vec![d.sample(
            feats.clone(),
            &[GtBox {
                class_id: 0,
                cx: 2.5 / 12.0,
                cy: 3.5 / 12.0,
                w: 0.2,
                h: 0.2,
            }],
        )];
        let before = d.heatmap(&feats).unwrap();
        d.train(&samples, 300, 0.2);
        let after = d.heatmap(&feats).unwrap();
        assert!(after[cell] > before[cell]);
        assert!(after[cell] > 0.5, "heat={}", after[cell]);
        let dets = d.decode(&feats, 0.3).unwrap();
        assert_eq!(dets.len(), 1);
        assert_eq!(dets[0].class_id, 0);
    }

    #[test]
    fn detect_rejects_bad_threshold_and_bad_feature_len() {
        let d = TinyDetector::new(vec!["a".into()], 12, 96, 1).unwrap();
        assert!(d.decode(&vec![0.0; 12 * 12 * 3], 1.5).is_err());
        assert!(d.decode(&[0.0; 7], 0.3).is_err());
    }
}
