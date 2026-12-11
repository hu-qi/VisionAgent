use crate::DomainError;
use serde::{Deserialize, Serialize};

/// Axis-aligned bounding box in normalized centre form (YOLO convention).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BBox {
    pub class_id: u32,
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
}

const EPS: f32 = 1e-4;

impl BBox {
    pub fn new(class_id: u32, cx: f32, cy: f32, w: f32, h: f32) -> Self {
        Self {
            class_id,
            cx,
            cy,
            w,
            h,
        }
    }

    /// Validate ranges and reject degenerate boxes.
    pub fn validate(&self, class_count: usize) -> Result<(), DomainError> {
        if class_count == 0 {
            return Err(DomainError::InvalidAnnotation(
                "dataset has no classes".into(),
            ));
        }
        if self.class_id as usize >= class_count {
            return Err(DomainError::InvalidAnnotation(format!(
                "class_id {} out of range (classes={})",
                self.class_id, class_count
            )));
        }
        for (name, v) in [("cx", self.cx), ("cy", self.cy)] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(DomainError::InvalidAnnotation(format!(
                    "{name}={v} not in [0,1]"
                )));
            }
        }
        for (name, v) in [("w", self.w), ("h", self.h)] {
            if !v.is_finite() || v <= 0.0 || v > 1.0 {
                return Err(DomainError::InvalidAnnotation(format!(
                    "{name}={v} not in (0,1]"
                )));
            }
        }
        if self.cx - self.w / 2.0 < -EPS
            || self.cy - self.h / 2.0 < -EPS
            || self.cx + self.w / 2.0 > 1.0 + EPS
            || self.cy + self.h / 2.0 > 1.0 + EPS
        {
            return Err(DomainError::InvalidAnnotation(
                "box extends outside the image".into(),
            ));
        }
        Ok(())
    }

    /// Parse one YOLO label line: `class cx cy w h`.
    pub fn from_yolo_line(line: &str) -> Result<Self, DomainError> {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() != 5 {
            return Err(DomainError::InvalidLabel(format!(
                "expected 5 fields, got {}",
                parts.len()
            )));
        }
        let class_id: u32 = parts[0]
            .parse()
            .map_err(|_| DomainError::InvalidLabel(format!("bad class id {:?}", parts[0])))?;
        let mut vals = [0f32; 4];
        for (i, p) in parts[1..].iter().enumerate() {
            vals[i] = p
                .parse::<f32>()
                .map_err(|_| DomainError::InvalidLabel(format!("bad float {p:?}")))?;
        }
        Ok(BBox::new(class_id, vals[0], vals[1], vals[2], vals[3]))
    }

    pub fn to_yolo_line(&self) -> String {
        format!(
            "{} {:.6} {:.6} {:.6} {:.6}",
            self.class_id, self.cx, self.cy, self.w, self.h
        )
    }

    /// Absolute pixel box as (x1, y1, x2, y2).
    pub fn to_xyxy(&self, img_w: u32, img_h: u32) -> [f32; 4] {
        let w = self.w * img_w as f32;
        let h = self.h * img_h as f32;
        [
            self.cx * img_w as f32 - w / 2.0,
            self.cy * img_h as f32 - h / 2.0,
            self.cx * img_w as f32 + w / 2.0,
            self.cy * img_h as f32 + h / 2.0,
        ]
    }

    /// Intersection-over-union against another box in the same normalized space.
    pub fn iou(&self, other: &BBox) -> f32 {
        let (ax1, ay1) = (self.cx - self.w / 2.0, self.cy - self.h / 2.0);
        let (ax2, ay2) = (self.cx + self.w / 2.0, self.cy + self.h / 2.0);
        let (bx1, by1) = (other.cx - other.w / 2.0, other.cy - other.h / 2.0);
        let (bx2, by2) = (other.cx + other.w / 2.0, other.cy + other.h / 2.0);
        let iw = (ax2.min(bx2) - ax1.max(bx1)).max(0.0);
        let ih = (ay2.min(by2) - ay1.max(by1)).max(0.0);
        let inter = iw * ih;
        let union = self.w * self.h + other.w * other.h - inter;
        if union <= 0.0 {
            0.0
        } else {
            inter / union
        }
    }
}

/// Parse a whole YOLO label file body. Empty body = no objects (valid).
pub fn parse_label_file(body: &str, class_count: usize) -> Result<Vec<BBox>, DomainError> {
    let mut out = Vec::new();
    for (n, line) in body.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let b = BBox::from_yolo_line(line)
            .map_err(|e| DomainError::InvalidLabel(format!("line {}: {e}", n + 1)))?;
        b.validate(class_count)?;
        out.push(b);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_roundtrips_yolo_line() {
        let b = BBox::from_yolo_line("2 0.5 0.25 0.2 0.1").unwrap();
        assert_eq!(b.class_id, 2);
        let line = b.to_yolo_line();
        let b2 = BBox::from_yolo_line(&line).unwrap();
        assert!((b2.cx - 0.5).abs() < 1e-4);
    }

    #[test]
    fn rejects_out_of_range_and_degenerate_boxes() {
        assert!(BBox::new(0, 1.2, 0.5, 0.1, 0.1).validate(3).is_err());
        assert!(BBox::new(0, 0.5, 0.5, 0.0, 0.1).validate(3).is_err());
        assert!(BBox::new(5, 0.5, 0.5, 0.1, 0.1).validate(3).is_err());
        assert!(BBox::new(0, 0.05, 0.5, 0.2, 0.1).validate(3).is_err());
    }

    #[test]
    fn rejects_wrong_field_count_and_bad_number() {
        assert!(BBox::from_yolo_line("0 0.5 0.5 0.2").is_err());
        assert!(BBox::from_yolo_line("0 x 0.5 0.2 0.2").is_err());
    }

    #[test]
    fn iou_of_identical_boxes_is_one() {
        let a = BBox::new(0, 0.5, 0.5, 0.2, 0.2);
        assert!((a.iou(&a) - 1.0).abs() < 1e-5);
        let b = BBox::new(0, 0.9, 0.9, 0.1, 0.1);
        assert!(a.iou(&b) < 0.01);
    }
}
