use crate::InferenceError;

pub const MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_SIDE: u32 = 8192;

#[derive(Clone, Debug, PartialEq)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    /// RGB8, row-major, `width * height * 3` bytes.
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Result<Self, InferenceError> {
        if width == 0 || height == 0 || width > MAX_SIDE || height > MAX_SIDE {
            return Err(InferenceError::InvalidDimensions { width, height });
        }
        let expect = width as usize * height as usize * 3;
        if data.len() != expect {
            return Err(InferenceError::Decode(format!(
                "expected {expect} RGB bytes for {width}x{height}, got {}",
                data.len()
            )));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    pub fn pixel(&self, x: u32, y: u32) -> [u8; 3] {
        let i = ((y as usize * self.width as usize) + x as usize) * 3;
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }
}

/// Decode PNG or binary PPM (P5/P6). Any other container is rejected with
/// `UnsupportedFormat` so callers can map it to HTTP 415.
pub fn decode_image(bytes: &[u8]) -> Result<RgbImage, InferenceError> {
    if bytes.is_empty() {
        return Err(InferenceError::Decode("empty payload".into()));
    }
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err(InferenceError::TooLarge(MAX_IMAGE_BYTES));
    }
    if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
        decode_png(bytes)
    } else if bytes.starts_with(b"P6") || bytes.starts_with(b"P5") {
        decode_ppm(bytes)
    } else {
        Err(InferenceError::UnsupportedFormat)
    }
}

// `slice::as_chunks` (clippy::chunks_exact_to_as_chunks 建议) 需 1.88，高于本仓 MSRV 1.85，见 issue #5。
// MSRV 抬到 1.87/1.88 后可移除本条 allow。
#[allow(clippy::chunks_exact_to_as_chunks)]
fn decode_png(bytes: &[u8]) -> Result<RgbImage, InferenceError> {
    let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    let mut reader = decoder
        .read_info()
        .map_err(|e| InferenceError::Decode(format!("png header: {e}")))?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| InferenceError::Decode(format!("png frame: {e}")))?;
    let data = match info.color_type {
        png::ColorType::Rgb => buf[..info.buffer_size()].to_vec(),
        png::ColorType::Rgba => buf[..info.buffer_size()]
            .chunks_exact(4)
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect(),
        png::ColorType::Grayscale => buf[..info.buffer_size()]
            .iter()
            .flat_map(|g| [*g, *g, *g])
            .collect(),
        other => {
            return Err(InferenceError::Decode(format!(
                "unsupported png colour type {other:?}"
            )))
        }
    };
    RgbImage::new(info.width, info.height, data)
}

fn decode_ppm(bytes: &[u8]) -> Result<RgbImage, InferenceError> {
    let mut tokens = Vec::new();
    let mut i = 0usize;
    while tokens.len() < 4 && i < bytes.len() {
        // skip whitespace and comments
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'#' {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            } else if b.is_ascii_whitespace() {
                i += 1;
            } else {
                break;
            }
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if start == i {
            break;
        }
        tokens.push(&bytes[start..i]);
    }
    if tokens.len() < 4 {
        return Err(InferenceError::Decode("truncated PPM header".into()));
    }
    let magic = tokens[0];
    let parse_u32 = |t: &[u8]| -> Result<u32, InferenceError> {
        std::str::from_utf8(t)
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .ok_or_else(|| InferenceError::Decode("bad PPM header number".into()))
    };
    let width = parse_u32(tokens[1])?;
    let height = parse_u32(tokens[2])?;
    let maxval = parse_u32(tokens[3])?;
    if maxval != 255 {
        return Err(InferenceError::Decode(format!(
            "only 8-bit PPM is supported (maxval={maxval})"
        )));
    }
    if width == 0 || height == 0 || width > MAX_SIDE || height > MAX_SIDE {
        return Err(InferenceError::InvalidDimensions { width, height });
    }
    // exactly one whitespace byte separates the header from the raster
    if i >= bytes.len() || !bytes[i].is_ascii_whitespace() {
        return Err(InferenceError::Decode("missing raster separator".into()));
    }
    i += 1;
    let n = width as usize * height as usize;
    let channels = if magic == b"P6" { 3 } else { 1 };
    let need = n * channels;
    let raster = &bytes[i..];
    if raster.len() < need {
        return Err(InferenceError::Decode(format!(
            "raster truncated: need {need} bytes, got {}",
            raster.len()
        )));
    }
    let data = if channels == 3 {
        raster[..need].to_vec()
    } else {
        raster[..need].iter().flat_map(|g| [*g, *g, *g]).collect()
    };
    RgbImage::new(width, height, data)
}

/// Bilinear resize to a square `size x size` RGB buffer (no padding distortion
/// because the aspect ratio is preserved by the caller's `preprocess` contract
/// for square grids; non-square sources are stretched, which is documented).
pub fn letterbox_rgb(img: &RgbImage, size: u32) -> Vec<u8> {
    let mut out = vec![0u8; (size * size * 3) as usize];
    if img.width == 0 || img.height == 0 || size == 0 {
        return out;
    }
    let sx = img.width as f32 / size as f32;
    let sy = img.height as f32 / size as f32;
    for oy in 0..size {
        let fy = (oy as f32 + 0.5) * sy - 0.5;
        let y0 = fy.floor().max(0.0) as u32;
        let y1 = (y0 + 1).min(img.height - 1);
        let wy = (fy - y0 as f32).clamp(0.0, 1.0);
        for ox in 0..size {
            let fx = (ox as f32 + 0.5) * sx - 0.5;
            let x0 = fx.floor().max(0.0) as u32;
            let x1 = (x0 + 1).min(img.width - 1);
            let wx = (fx - x0 as f32).clamp(0.0, 1.0);
            let p00 = img.pixel(x0, y0);
            let p10 = img.pixel(x1, y0);
            let p01 = img.pixel(x0, y1);
            let p11 = img.pixel(x1, y1);
            let o = ((oy * size + ox) * 3) as usize;
            for c in 0..3 {
                let top = p00[c] as f32 * (1.0 - wx) + p10[c] as f32 * wx;
                let bot = p01[c] as f32 * (1.0 - wx) + p11[c] as f32 * wx;
                out[o + c] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Per-cell mean RGB over `grid x grid` cells, exactly matching
/// AveragePool(kernel=size/grid, stride=size/grid) on the resized input.
// `u32::is_multiple_of` (clippy::manual_is_multiple_of 建议) 需 1.87，高于本仓 MSRV 1.85，见 issue #5。
// MSRV 抬到 1.87/1.88 后可移除本条 allow。
#[allow(clippy::manual_is_multiple_of)]
pub fn cell_features(
    img: &RgbImage,
    input_size: u32,
    grid: u32,
) -> Result<Vec<f32>, InferenceError> {
    if grid == 0 || input_size == 0 || input_size % grid != 0 {
        return Err(InferenceError::InvalidInput(format!(
            "input_size={input_size} must be a positive multiple of grid={grid}"
        )));
    }
    let resized = letterbox_rgb(img, input_size);
    let block = input_size / grid;
    let mut feats = vec![0f32; (grid * grid * 3) as usize];
    for gy in 0..grid {
        for gx in 0..grid {
            let mut acc = [0f32; 3];
            for by in 0..block {
                for bx in 0..block {
                    let x = gx * block + bx;
                    let y = gy * block + by;
                    let o = ((y * input_size + x) * 3) as usize;
                    for c in 0..3 {
                        acc[c] += resized[o + c] as f32;
                    }
                }
            }
            let cell = (gy * grid + gx) as usize;
            let norm = (block * block) as f32 * 255.0;
            for c in 0..3 {
                feats[cell * 3 + c] = acc[c] / norm;
            }
        }
    }
    Ok(feats)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ppm6(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
        let mut v = format!("P6\n{w} {h}\n255\n").into_bytes();
        for _ in 0..(w * h) {
            v.extend_from_slice(&rgb);
        }
        v
    }

    #[test]
    fn decodes_binary_ppm_and_normalizes_features() {
        let img = decode_image(&ppm6(8, 8, [255, 0, 0])).unwrap();
        assert_eq!((img.width, img.height), (8, 8));
        let f = cell_features(&img, 96, 12).unwrap();
        assert_eq!(f.len(), 12 * 12 * 3);
        assert!((f[0] - 1.0).abs() < 1e-4);
        assert!(f[1].abs() < 1e-4);
    }

    #[test]
    fn decodes_png_roundtrip_of_solid_colour() {
        let mut buf: Vec<u8> = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut buf, 4, 4);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            let mut w = enc.write_header().unwrap();
            w.write_image_data(&[0u8, 0, 255].repeat(16)).unwrap();
        }
        let img = decode_image(&buf).unwrap();
        assert_eq!(img.pixel(0, 0), [0, 0, 255]);
    }

    #[test]
    fn rejects_unsupported_format_truncated_raster_and_oversize() {
        assert_eq!(
            decode_image(b"GIF89a...."),
            Err(InferenceError::UnsupportedFormat)
        );
        assert!(decode_image(b"P6\n4 4\n255\n\x01\x02").is_err());
        let big = vec![0u8; MAX_IMAGE_BYTES + 1];
        assert!(matches!(
            decode_image(&big),
            Err(InferenceError::TooLarge(_))
        ));
    }

    #[test]
    fn rejects_zero_dimensions() {
        assert!(decode_image(b"P6\n0 4\n255\n").is_err());
        assert!(cell_features(&RgbImage::new(1, 1, vec![0, 0, 0]).unwrap(), 96, 10).is_err());
    }
}
