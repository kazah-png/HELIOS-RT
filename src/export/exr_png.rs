//! Image conversion and PNG export: ACES-inspired tone map and spectral sample
//! integration to sRGB, written as a PNG.

use image::{ImageBuffer, RgbImage};

/// ACES filmic-ish curve kept simple and monotonic.
fn aces(x: f32) -> f32 {
    // fitted filmic tone curve
    let x = x.max(0.0);
    (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14) * x.min(1.0)
}

/// Convert an accumulated linear-per-sample image to an 8-bit sRGB PNG.
///
/// `accum` is `width*height*4` floats, one RGBA per texel (sample-averaged by the
/// caller). White balance toward D65 via a flat-spectrum adaptation factor.
pub fn accumulate_to_png(
    accum: &[f32],
    width: u32,
    height: u32,
    samples: u32,
    path: &str,
) -> Result<(), String> {
    let samples = samples.max(1) as f32;
    let mut img: RgbImage = ImageBuffer::new(width, height);
    let white_x = helios_rt::math::D65_X;

    for y in 0..height {
        for x in 0..width {
            let i = ((y * width + x) * 4) as usize;
            let r = accum[i] / samples;
            let g = accum[i + 1] / samples;
            let b = accum[i + 2] / samples;
            // neutral-channel adaptation (simple): scale toward D65-ish white
            let scale = 1.0 + 0.06 * (1.0 - white_x / 0.3127).abs();
            let (tr, tg, tb) = (aces(r * scale), aces(g * scale), aces(b * scale));
            let pr = ((1.0 - (-tr * 4.0).exp()) * 255.0).clamp(0.0, 255.0) as u8;
            let pg = ((1.0 - (-tg * 4.0).exp()) * 255.0).clamp(0.0, 255.0) as u8;
            let pb = ((1.0 - (-tb * 4.0).exp()) * 255.0).clamp(0.0, 255.0) as u8;
            img.put_pixel(x, y, image::Rgb([pr, pg, pb]));
        }
    }
    img.save(path)
        .map_err(|e| format!("png write {path}: {e}"))?;
    Ok(())
}
