//! Image conversion and PNG export: ACES-inspired tone map and spectral sample
//! integration to sRGB, written as a PNG.

use image::{ImageBuffer, ImageFormat, RgbImage};

/// ACES filmic-ish curve kept simple and monotonic.
fn aces(x: f32) -> f32 {
    // fitted filmic tone curve
    let x = x.max(0.0);
    // Beyond this range the curve has reached its f32 asymptote. Avoid
    // overflowing either quadratic term for otherwise finite HDR inputs.
    if x >= 1e15 {
        return 2.51 / 2.43;
    }
    (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14) * x.min(1.0)
}

/// Convert an accumulated linear-per-sample image to an 8-bit sRGB PNG.
///
/// `accum` is exactly `width*height*4` floats, one RGBA sum per texel.
/// This function averages RGB by the sample count (zero is treated as one).
/// Alpha is ignored. Zero dimensions, impossible lengths and nonfinite RGB
/// sums are rejected before creating or replacing the output file.
/// The format is always PNG, regardless of the path suffix.
/// White balance toward D65 via a flat-spectrum adaptation factor.
pub fn accumulate_to_png(
    accum: &[f32],
    width: u32,
    height: u32,
    samples: u32,
    path: &str,
) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err("PNG dimensions must be nonzero".into());
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or("PNG dimensions overflow the RGBA buffer length")?;
    if accum.len() != expected {
        return Err(format!(
            "PNG RGBA buffer: expected {expected} floats, got {}",
            accum.len()
        ));
    }
    let (texels, _) = accum.as_chunks::<4>();
    if let Some((i, _)) = texels
        .iter()
        .enumerate()
        .find(|(_, rgba)| !rgba[..3].iter().all(|value| value.is_finite()))
    {
        return Err(format!("PNG nonfinite RGB sum at pixel {i}"));
    }

    let samples = samples.max(1) as f32;
    let white_x = helios_rt::math::D65_X;
    let scale = 1.0 + 0.06 * (1.0 - white_x / 0.3127).abs();
    let mut rgb = Vec::new();
    rgb.try_reserve_exact(expected / 4 * 3)
        .map_err(|e| format!("PNG RGB allocation: {e}"))?;
    for rgba in texels {
        for &sum in &rgba[..3] {
            let t = aces(sum / samples * scale);
            rgb.push(((1.0 - (-t * 4.0).exp()) * 255.0).clamp(0.0, 255.0) as u8);
        }
    }
    let img: RgbImage =
        ImageBuffer::from_raw(width, height, rgb).ok_or("PNG RGB buffer shape mismatch")?;
    img.save_with_format(path, ImageFormat::Png)
        .map_err(|e| format!("png write {path}: {e}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Output(PathBuf);

    impl Output {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "helios-png-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&dir).unwrap();
            Self(dir)
        }

        fn path(&self) -> PathBuf {
            self.0.join("render.png")
        }

        fn save(&self, accum: &[f32], w: u32, h: u32, samples: u32) -> Result<(), String> {
            accumulate_to_png(accum, w, h, samples, self.path().to_str().unwrap())
        }

        fn pixels(&self) -> RgbImage {
            image::open(self.path()).unwrap().to_rgb8()
        }
    }

    impl Drop for Output {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn exact_shape_and_row_order_survive_png_encoding() {
        let out = Output::new();
        // RGB sums for two samples, then ignored alpha.
        let accum = [
            0.0,
            0.5,
            2.0,
            17.0,
            2.0,
            0.0,
            0.5,
            42.0,
            0.5,
            2.0,
            0.0,
            0.0,
            0.0,
            -2.0,
            0.0,
            f32::NAN,
        ];
        out.save(&accum, 2, 2, 2).unwrap();
        let image = out.pixels();
        assert_eq!(image.dimensions(), (2, 2));
        // Measured independently from the documented existing transfer
        // equation for linear inputs 0, 0.25 and 1.
        assert_eq!(
            image.into_raw(),
            [0, 79, 244, 244, 0, 79, 79, 244, 0, 0, 0, 0]
        );
    }

    #[test]
    fn png_encoding_is_independent_of_the_output_path_suffix() {
        let out = Output::new();
        let accum = [0.25, 1.0, 0.0, 1.0];
        let mut reference = None;
        for filename in ["render.png", "capture", "capture.partial", "capture.PNG"] {
            let path = out.0.join(filename);
            accumulate_to_png(&accum, 1, 1, 1, path.to_str().unwrap()).unwrap();
            let bytes = std::fs::read(path).unwrap();
            assert_eq!(
                image::guess_format(&bytes).unwrap(),
                image::ImageFormat::Png
            );
            let pixels = image::load_from_memory(&bytes).unwrap().to_rgb8();
            assert_eq!(pixels.dimensions(), (1, 1));
            assert_eq!(pixels.into_raw(), [79, 244, 0]);
            if let Some(expected) = &reference {
                assert_eq!(&bytes, expected);
            } else {
                reference = Some(bytes);
            }
        }
    }

    #[test]
    fn malformed_shape_never_creates_or_overwrites_a_capture() {
        let out = Output::new();
        for (w, h, n) in [
            (0, 1, 0),
            (1, 0, 0),
            (2, 1, 7),
            (2, 1, 9),
            (u32::MAX, u32::MAX, 0),
            (65536, 65536, 4),
        ] {
            let result = out.save(&vec![0.0; n], w, h, 1);
            assert!(result.is_err(), "accepted {w}x{h} with {n} floats");
            assert!(!out.path().exists());
        }
        std::fs::write(out.path(), b"keep existing capture").unwrap();
        assert!(out.save(&[0.0; 5], 1, 1, 1).is_err());
        assert_eq!(std::fs::read(out.path()).unwrap(), b"keep existing capture");
    }

    #[test]
    fn nonfinite_rgb_is_rejected_even_in_the_last_pixel() {
        let out = Output::new();
        std::fs::write(out.path(), b"previous capture").unwrap();
        for channel in 0..3 {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut accum = [1.0; 8];
                accum[4 + channel] = bad;
                assert!(out.save(&accum, 2, 1, 1).is_err());
                assert_eq!(std::fs::read(out.path()).unwrap(), b"previous capture");
            }
        }
    }

    #[test]
    fn finite_hdr_values_do_not_wrap_to_black() {
        let out = Output::new();
        out.save(&[f32::MAX, 1e30, 1e19, 0.0], 1, 1, 1).unwrap();
        assert_eq!(out.pixels().into_raw(), [250, 250, 250]);
    }

    #[test]
    fn zero_sample_count_keeps_the_existing_one_sample_convention() {
        let out = Output::new();
        let accum = [0.25, 1.0, -1.0, 0.0];
        out.save(&accum, 1, 1, 0).unwrap();
        let zero = out.pixels();
        out.save(&accum, 1, 1, 1).unwrap();
        assert_eq!(zero, out.pixels());
    }
}
