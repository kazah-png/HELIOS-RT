//! Image conversion and PNG export: ACES-inspired tone map and spectral sample
//! integration to sRGB, written as a PNG.

use image::{ImageBuffer, RgbImage};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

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
/// The format is always PNG, regardless of the path suffix. I/O failures
/// (including the closing chunk and final flush) are returned before
/// publishing a staged file. The destination must be absent or a writable
/// regular file; a successful rename replaces its directory entry.
/// On Unix, replacing an existing capture uses private staging and retains
/// its last observed ordinary mode bits, not ownership, special bits or ACLs.
/// A new file keeps the normal creation mode. If the destination appears,
/// disappears or its observed identity/content metadata changes during
/// encoding, publication is rejected. A changed staging entry is also
/// rejected when detectable, and cleanup checks ownership of its name.
/// Stage creation uses the initially resolved parent directory. A changed
/// parent resolution or identity aborts publication; a stable directory
/// alias is allowed. These are best-effort comparisons,
/// not an atomic path lease or a promise of persistence after power loss.
/// White balance toward D65 via a flat-spectrum adaptation factor.
pub fn accumulate_to_png(
    accum: &[f32],
    width: u32,
    height: u32,
    samples: u32,
    path: &str,
) -> Result<(), String> {
    let img = accumulated_image(accum, width, height, samples)?;
    publish_capture(Path::new(path), |sink| {
        write_png(sink, &img).map_err(io::Error::other)
    })
    .map_err(|e| format!("png write {path}: {e}"))
}

/// Encode an accumulated linear-per-sample image directly to a caller's writer.
///
/// The same exact RGBA shape, finite-RGB validation, tone mapping and PNG
/// encoder settings as [accumulate_to_png] apply. Validation and RGB
/// allocation finish before the first write. This endpoint never opens,
/// creates or replaces a file itself. Closing-chunk and flush failures are
/// reported to the caller; an I/O failure may leave a partial stream.
/// For staged replacement of a capture file, use [accumulate_to_png].
pub fn accumulate_to_png_writer<W: Write>(
    accum: &[f32],
    width: u32,
    height: u32,
    samples: u32,
    sink: W,
) -> Result<(), String> {
    let img = accumulated_image(accum, width, height, samples)?;
    write_png(sink, &img).map_err(|e| format!("PNG encode: {e}"))
}

fn accumulated_image(
    accum: &[f32],
    width: u32,
    height: u32,
    samples: u32,
) -> Result<RgbImage, String> {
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
    let white_x = crate::math::D65_X;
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
    ImageBuffer::from_raw(width, height, rgb).ok_or_else(|| "PNG RGB buffer shape mismatch".into())
}

struct StagedCapture {
    path: Option<PathBuf>,
    created: fs::Metadata,
}

// Compare filesystem identities of two observed entries. Unix supplies
// device/inode; elsewhere the creation timestamp is only a best-effort
// discriminator, not a unique identifier.
fn same_identity(original: &fs::Metadata, observed: &fs::Metadata) -> bool {
    #[cfg(unix)]
    {
        original.dev() == observed.dev() && original.ino() == observed.ino()
    }
    #[cfg(not(unix))]
    {
        match (original.created(), observed.created()) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        }
    }
}

fn same_stage_entry(original: &fs::Metadata, observed: &fs::Metadata) -> bool {
    observed.is_file() && same_identity(original, observed)
}

// Resolve only the parent, never the final filename. Use this stable
// spelling for staging and cleanup even if a caller-supplied parent
// alias stops referring to it during encoding.
struct CaptureParent {
    supplied: PathBuf,
    resolved: PathBuf,
    original: fs::Metadata,
}

impl CaptureParent {
    fn observe(path: &Path) -> io::Result<Self> {
        let supplied = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let resolved = fs::canonicalize(&supplied)?;
        let original = fs::symlink_metadata(&resolved)?;
        if !original.is_dir() {
            return Err(io::Error::other("capture parent must be a directory"));
        }
        Ok(Self {
            supplied,
            resolved,
            original,
        })
    }

    fn check(&self) -> io::Result<()> {
        let unchanged = fs::canonicalize(&self.supplied)
            .is_ok_and(|resolved| resolved == self.resolved)
            && fs::symlink_metadata(&self.resolved)
                .is_ok_and(|entry| entry.is_dir() && same_identity(&self.original, &entry));
        if !unchanged {
            return Err(io::Error::other("capture parent changed during encoding"));
        }
        Ok(())
    }
}

impl StagedCapture {
    fn check(&self, file: &File) -> io::Result<()> {
        let path = self.path.as_ref().expect("stage exists");
        let entry = fs::symlink_metadata(path).map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("capture staging entry unavailable: {error}"),
            )
        })?;
        let open = file.metadata()?;
        if !same_stage_entry(&self.created, &entry)
            || !destination_unchanged(Some(&open), Some(&entry))
        {
            return Err(io::Error::other(
                "capture staging entry changed during encoding",
            ));
        }
        Ok(())
    }
}

impl Drop for StagedCapture {
    fn drop(&mut self) {
        // Cleanup is best-effort. In particular, do not unlink a replacement
        // directory entry merely because its name matches our old stage.
        if let Some(path) = self.path.as_ref().filter(|path| {
            fs::symlink_metadata(path).is_ok_and(|entry| same_stage_entry(&self.created, &entry))
        }) {
            let _ = fs::remove_file(path);
        }
    }
}

fn create_stage(path: &Path, parent: &Path, _replacing: bool) -> io::Result<(StagedCapture, File)> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let name = path
        .file_name()
        .ok_or_else(|| io::Error::other("missing capture filename"))?;
    for _ in 0..128 {
        let candidate = format!(
            ".helios-png-{}-{}.tmp",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        // A caller may choose any suffix or even a temporary-looking
        // filename. Do not create their destination as the stage.
        if name.to_string_lossy().eq_ignore_ascii_case(&candidate) {
            continue;
        }
        let stage = parent.join(candidate);
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        // A prior capture may be private even when the process umask
        // normally allows group/other reads. Do not expose a partial
        // replacement under the staging name.
        #[cfg(unix)]
        if _replacing {
            options.mode(0o600);
        }
        match options.open(&stage) {
            Ok(file) => {
                let created = file.metadata()?;
                return Ok((
                    StagedCapture {
                        path: Some(stage),
                        created,
                    },
                    file,
                ));
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::other(
        "cannot allocate a unique PNG staging file",
    ))
}

fn validate_destination(path: &Path) -> io::Result<Option<fs::Metadata>> {
    match fs::symlink_metadata(path) {
        Ok(meta) if !meta.is_file() || meta.permissions().readonly() => Err(io::Error::other(
            "capture destination must be a writable regular file",
        )),
        Ok(meta) => Ok(Some(meta)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

// Do not publish over a different file or recreate a removed destination
// just because the path still passes the regular-file check. This comparison
// deliberately excludes permissions: an ordinary mode change is handled
// by the final validation and permission-preserving replacement.
fn destination_unchanged(before: Option<&fs::Metadata>, after: Option<&fs::Metadata>) -> bool {
    match (before, after) {
        (None, None) => true,
        (Some(before), Some(after)) => {
            #[cfg(unix)]
            if before.dev() != after.dev() || before.ino() != after.ino() {
                return false;
            }
            if before.len() != after.len() {
                return false;
            }
            // Some filesystems cannot supply a modification timestamp.
            // Compare it when both observations are available.
            match (before.modified(), after.modified()) {
                (Ok(a), Ok(b)) => a == b,
                _ => true,
            }
        }
        _ => false,
    }
}

fn publish_capture(
    path: &Path,
    encode: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>,
) -> io::Result<()> {
    let parent = CaptureParent::observe(path)?;
    let existing = validate_destination(path)?;
    parent.check()?;
    // The staging name shares the initially resolved destination
    // directory/filesystem; it does not follow a retargeted parent alias.
    // Close the handle before renaming (also required on some Windows
    // filesystems), and never unlink the previous capture first.
    let (mut stage, file) = create_stage(path, &parent.resolved, existing.is_some())?;
    let mut sink = BufWriter::new(file);
    encode(&mut sink)?;
    sink.flush()?;
    parent.check()?;
    let final_destination = validate_destination(path)?;
    if !destination_unchanged(existing.as_ref(), final_destination.as_ref()) {
        return Err(io::Error::other(
            "capture destination changed during encoding",
        ));
    }
    // Apply permissions to the open stage, not to the existing capture or
    // an independently resolved pathname. A chmod failure still aborts
    // publication. Never propagate setuid/setgid/sticky bits.
    #[cfg(unix)]
    if let Some(metadata) = final_destination {
        sink.get_ref().set_permissions(fs::Permissions::from_mode(
            metadata.permissions().mode() & 0o777,
        ))?;
    }
    // Check the open descriptor against the final named staging entry
    // after encoding and any mode update. Do not publish a substituted
    // regular file or a symlink, even if the destination itself is unchanged.
    stage.check(sink.get_ref())?;
    drop(sink);
    parent.check()?;
    // Keep the original destination spelling for rename, including its
    // platform path syntax. These checks are not a directory lease.
    fs::rename(stage.path.as_ref().expect("stage exists"), path)?;
    // The stage no longer exists. Disarm cleanup rather than attempting
    // to remove a name that another process might now reuse.
    stage.path = None;
    Ok(())
}

// The image crate's save_with_format uses png's writer but lets its Drop
// implementation emit IEND. Drop cannot propagate a closing-chunk or
// buffered-write error. Finish explicitly, with the same encoder settings.
fn write_png<W: Write>(sink: W, img: &RgbImage) -> Result<(), png::EncodingError> {
    let mut encoder = png::Encoder::new(sink, img.width(), img.height());
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Fast);
    encoder.set_filter(png::Filter::Adaptive);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(img.as_raw())?;
    writer.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[derive(Default)]
    struct FaultingSink {
        bytes: Vec<u8>,
        limit: Option<usize>,
        fail_flush: bool,
    }

    impl Write for FaultingSink {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            let count = self.limit.map_or(data.len(), |limit| {
                data.len().min(limit.saturating_sub(self.bytes.len()))
            });
            if count == 0 && !data.is_empty() {
                return Err(std::io::Error::other("injected write failure"));
            }
            self.bytes.extend_from_slice(&data[..count]);
            Ok(count)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            if self.fail_flush {
                Err(std::io::Error::other("injected flush failure"))
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn writer_matches_staged_capture_bytes_for_varied_images() {
        let out = Output::new();
        let mut seed = 0xb7dc_67a9u32;
        for (width, height, samples) in [(1, 1, 0), (2, 7, 1), (7, 2, 3), (64, 3, 32)] {
            let rgba = (0..width * height)
                .flat_map(|i| {
                    let mut rgb = [0.0; 3];
                    for value in &mut rgb {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        *value = ((seed >> 8) as i32 - (1 << 23)) as f32 / 65536.0;
                    }
                    if i == 0 {
                        rgb = [f32::MAX, -f32::MAX, 0.0];
                    }
                    [rgb[0], rgb[1], rgb[2], f32::NAN]
                })
                .collect::<Vec<_>>();
            out.save(&rgba, width, height, samples).unwrap();
            let from_file = fs::read(out.path()).unwrap();
            let mut from_writer = Vec::new();
            accumulate_to_png_writer(&rgba, width, height, samples, &mut from_writer).unwrap();
            assert_eq!(from_writer, from_file);
            let image = image::load_from_memory(&from_writer).unwrap().to_rgb8();
            assert_eq!(image.dimensions(), (width, height));
            assert_eq!(image, out.pixels());
        }
    }

    #[test]
    fn writer_rejects_bad_shape_or_nonfinite_rgb_before_touching_sink() {
        struct Untouched;
        impl Write for Untouched {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                panic!("validation must precede all writes")
            }
            fn flush(&mut self) -> io::Result<()> {
                panic!("validation must precede all flushes")
            }
        }
        let cases: &[(&[f32], u32, u32)] = &[
            (&[], 0, 1),
            (&[], 1, 0),
            (&[0.0; 3], 1, 1),
            (&[0.0; 5], 1, 1),
            (&[], u32::MAX, u32::MAX),
            (&[0.0, f32::NAN, 1.0, 0.0], 1, 1),
            (&[0.0, 1.0, f32::INFINITY, 0.0], 1, 1),
            (&[f32::NEG_INFINITY, 0.0, 1.0, 0.0], 1, 1),
        ];
        for (rgba, width, height) in cases {
            assert!(accumulate_to_png_writer(rgba, *width, *height, 1, Untouched).is_err());
        }
    }

    #[test]
    fn writer_propagates_failures_during_encoding_and_final_flush() {
        let rgba = [0.25, 1.0, 0.0, f32::NAN, 1.0, 0.0, 0.25, 12.0];
        let mut complete = Vec::new();
        accumulate_to_png_writer(&rgba, 2, 1, 1, &mut complete).unwrap();
        for limit in [0, 7, complete.len() - 12, complete.len() - 1] {
            let mut sink = FaultingSink {
                limit: Some(limit),
                ..FaultingSink::default()
            };
            let error = accumulate_to_png_writer(&rgba, 2, 1, 1, &mut sink).unwrap_err();
            assert!(error.contains("injected write failure"), "{error}");
            assert_eq!(sink.bytes, complete[..limit]);
        }
        let mut sink = FaultingSink {
            fail_flush: true,
            ..FaultingSink::default()
        };
        let error = accumulate_to_png_writer(&rgba, 2, 1, 1, &mut sink).unwrap_err();
        assert!(error.contains("injected flush failure"), "{error}");
        assert_eq!(sink.bytes, complete);
    }

    #[test]
    fn closing_chunk_and_final_flush_errors_are_reported() {
        let img = RgbImage::from_raw(2, 1, vec![1, 2, 3, 4, 5, 6]).unwrap();
        let mut complete = Vec::new();
        write_png(&mut complete, &img).unwrap();
        // IEND consists of a 4-byte length, chunk type and CRC.
        assert_eq!(
            &complete[complete.len() - 12..complete.len() - 4],
            b"\0\0\0\0IEND"
        );
        for cut in [0, 7, complete.len() - 12, complete.len() - 1] {
            let mut sink = FaultingSink {
                limit: Some(cut),
                ..FaultingSink::default()
            };
            let err = write_png(&mut sink, &img).unwrap_err();
            assert!(err.to_string().contains("injected write failure"), "{err}");
            assert_eq!(sink.bytes, complete[..cut]);
        }
        let mut sink = FaultingSink {
            limit: Some(0),
            ..FaultingSink::default()
        };
        // All encoder writes fit in the buffer, so the first underlying
        // write occurs only when finish flushes it.
        assert!(write_png(BufWriter::with_capacity(4096, &mut sink), &img).is_err());
        assert!(sink.bytes.is_empty());
        let mut sink = FaultingSink {
            fail_flush: true,
            ..FaultingSink::default()
        };
        let err = write_png(BufWriter::new(&mut sink), &img).unwrap_err();
        assert!(err.to_string().contains("injected flush failure"), "{err}");
        assert_eq!(sink.bytes, complete);
    }

    #[test]
    fn explicit_finish_keeps_the_previous_encoder_bytes() {
        let mut seed = 0x5f23_714du32;
        for (width, height) in [(1, 1), (2, 7), (7, 2), (64, 3), (129, 32)] {
            let rgb = (0..width * height * 3)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as u8
                })
                .collect::<Vec<_>>();
            let img = RgbImage::from_raw(width, height, rgb).unwrap();
            let mut legacy = std::io::Cursor::new(Vec::new());
            img.write_to(&mut legacy, image::ImageFormat::Png).unwrap();
            let mut explicit = Vec::new();
            write_png(&mut explicit, &img).unwrap();
            assert_eq!(explicit, legacy.into_inner());
            assert_eq!(image::load_from_memory(&explicit).unwrap().to_rgb8(), img);
        }
    }

    #[test]
    fn staging_preserves_old_or_absent_capture_until_complete() {
        let out = Output::new();
        let path = out.path();
        let img = RgbImage::from_raw(2, 1, vec![1, 2, 3, 4, 5, 6]).unwrap();
        let mut complete = Vec::new();
        write_png(&mut complete, &img).unwrap();
        for previous in [None, Some(b"previous capture".as_slice())] {
            if let Some(bytes) = previous {
                fs::write(&path, bytes).unwrap();
            }
            // Fail after bytes really reached the staging file.
            let error = publish_capture(&path, |sink| {
                sink.write_all(&complete[..complete.len() - 12])?;
                sink.flush()?;
                assert_eq!(fs::read(&path).ok().as_deref(), previous);
                Err(io::Error::other("injected late encoding failure"))
            })
            .unwrap_err();
            assert!(error.to_string().contains("injected late encoding failure"));
            assert_eq!(fs::read(&path).ok().as_deref(), previous);
            assert_eq!(
                fs::read_dir(&out.0).unwrap().count(),
                usize::from(previous.is_some())
            );

            publish_capture(&path, |sink| {
                write_png(sink, &img).map_err(io::Error::other)?;
                assert_eq!(fs::read(&path).ok().as_deref(), previous);
                Ok(())
            })
            .unwrap();
            assert_eq!(fs::read(&path).unwrap(), complete);
            assert_eq!(out.pixels(), img);
            assert_eq!(fs::read_dir(&out.0).unwrap().count(), 1);
            fs::remove_file(&path).unwrap();
        }
    }

    #[test]
    fn failed_publication_and_nonregular_destination_leave_no_stage() {
        let out = Output::new();
        let path = out.path();
        // Destination appears as a directory during encoding. Publication
        // must fail without deleting it or any existing contents.
        let error = publish_capture(&path, |sink| {
            sink.write_all(b"staged bytes")?;
            fs::create_dir(&path)?;
            fs::write(path.join("keep"), b"keep")?;
            Ok(())
        })
        .unwrap_err();
        assert!(error.to_string().contains("regular file"));
        assert_eq!(fs::read(path.join("keep")).unwrap(), b"keep");
        assert_eq!(fs::read_dir(&out.0).unwrap().count(), 1);
        assert!(publish_capture(&path, |_| panic!("directory accepted")).is_err());
        let missing_parent = out.0.join("missing").join("output.png");
        assert!(publish_capture(&missing_parent, |_| panic!("missing parent accepted")).is_err());
        assert_eq!(fs::read_dir(&out.0).unwrap().count(), 1);
    }

    #[test]
    fn refuses_new_or_removed_regular_destination_during_encoding() {
        let out = Output::new();
        let path = out.path();
        let saved = out.0.join("saved");
        let err = publish_capture(&path, |sink| {
            sink.write_all(b"staged capture")?;
            fs::write(&path, b"new capture")?;
            Ok(())
        })
        .unwrap_err();
        assert!(err.to_string().contains("changed during encoding"));
        assert_eq!(fs::read(&path).unwrap(), b"new capture");
        assert_eq!(fs::read_dir(&out.0).unwrap().count(), 1);

        let err = publish_capture(&path, |sink| {
            sink.write_all(b"new render")?;
            fs::rename(&path, &saved)?;
            Ok(())
        })
        .unwrap_err();
        assert!(err.to_string().contains("changed during encoding"));
        assert!(!path.exists());
        assert_eq!(fs::read(&saved).unwrap(), b"new capture");
        assert_eq!(fs::read_dir(&out.0).unwrap().count(), 1);
    }

    #[test]
    fn refuses_changed_length_or_modification_time() {
        use std::time::{Duration, UNIX_EPOCH};

        let out = Output::new();
        let path = out.path();
        fs::write(&path, b"first").unwrap();
        let err = publish_capture(&path, |sink| {
            sink.write_all(b"staged")?;
            fs::write(&path, b"longer capture")?;
            Ok(())
        })
        .unwrap_err();
        assert!(err.to_string().contains("changed during encoding"));
        assert_eq!(fs::read(&path).unwrap(), b"longer capture");

        let initial = UNIX_EPOCH + Duration::from_secs(1700000000);
        let file = OpenOptions::new().write(true).open(&path).unwrap();
        file.set_modified(initial).unwrap();
        drop(file);
        let err = publish_capture(&path, |sink| {
            sink.write_all(b"staged")?;
            fs::write(&path, b"edited capture")?; // same byte length
            let file = OpenOptions::new().write(true).open(&path)?;
            file.set_modified(initial + Duration::from_secs(60))?;
            Ok(())
        })
        .unwrap_err();
        assert!(err.to_string().contains("changed during encoding"));
        assert_eq!(fs::read(&path).unwrap(), b"edited capture");
        assert_eq!(fs::read_dir(&out.0).unwrap().count(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn refuses_different_inode_even_with_matching_length_and_time() {
        use std::time::{Duration, UNIX_EPOCH};

        let out = Output::new();
        let path = out.path();
        let saved = out.0.join("saved");
        let replacement = out.0.join("replacement");
        let timestamp = UNIX_EPOCH + Duration::from_secs(1700000000);
        for (target, bytes) in [
            (&path, b"old".as_slice()),
            (&replacement, b"new".as_slice()),
        ] {
            fs::write(target, bytes).unwrap();
            let file = OpenOptions::new().write(true).open(target).unwrap();
            file.set_modified(timestamp).unwrap();
        }
        let old = fs::metadata(&path).unwrap();
        let other = fs::metadata(&replacement).unwrap();
        assert_eq!(old.len(), other.len());
        assert_eq!(old.modified().unwrap(), other.modified().unwrap());
        assert_ne!((old.dev(), old.ino()), (other.dev(), other.ino()));
        let err = publish_capture(&path, |sink| {
            sink.write_all(b"staged")?;
            fs::rename(&path, &saved)?;
            fs::rename(&replacement, &path)?;
            Ok(())
        })
        .unwrap_err();
        assert!(err.to_string().contains("changed during encoding"));
        assert_eq!(fs::read(&path).unwrap(), b"new");
        assert_eq!(fs::read(&saved).unwrap(), b"old");
        assert_eq!(fs::read_dir(&out.0).unwrap().count(), 2);
    }

    #[cfg(unix)]
    fn stage_path(directory: &Path) -> PathBuf {
        let paths = fs::read_dir(directory)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| {
                path.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with(".helios-png-")
            })
            .collect::<Vec<_>>();
        assert_eq!(paths.len(), 1);
        paths[0].clone()
    }

    #[cfg(unix)]
    #[test]
    fn stable_parent_alias_preserves_normal_publication() {
        use std::os::unix::fs::symlink;

        let out = Output::new();
        let directory = out.0.join("real");
        let alias = out.0.join("alias");
        fs::create_dir(&directory).unwrap();
        symlink(&directory, &alias).unwrap();
        let path = alias.join("render.png");
        let img = RgbImage::from_raw(1, 1, vec![7, 8, 9]).unwrap();
        for previous in [None, Some(b"prior capture".as_slice())] {
            if let Some(bytes) = previous {
                fs::write(&path, bytes).unwrap();
            }
            publish_capture(&path, |sink| {
                assert_eq!(stage_path(&directory).parent(), Some(directory.as_path()));
                assert_eq!(fs::read(&path).ok().as_deref(), previous);
                write_png(sink, &img).map_err(io::Error::other)
            })
            .unwrap();
            assert_eq!(image::open(&path).unwrap().to_rgb8(), img);
            assert_eq!(fs::read_dir(&directory).unwrap().count(), 1);
            fs::remove_file(&path).unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    fn parent_alias_retarget_or_removal_cleans_original_stage() {
        use std::os::unix::fs::symlink;

        // Both absence and existence of a prior capture, with success
        // and failure from the encoder itself; never touch the alternate
        // directory's capture.
        for previous in [false, true] {
            for retarget in [false, true] {
                for fail in [false, true] {
                    let out = Output::new();
                    let from = out.0.join("from");
                    let to = out.0.join("to");
                    let alias = out.0.join("alias");
                    fs::create_dir(&from).unwrap();
                    fs::create_dir(&to).unwrap();
                    symlink(&from, &alias).unwrap();
                    let name = "render.png";
                    if previous {
                        fs::write(from.join(name), b"previous").unwrap();
                    }
                    fs::write(to.join(name), b"unrelated").unwrap();
                    let error = publish_capture(&alias.join(name), |sink| {
                        sink.write_all(b"staged bytes")?;
                        sink.flush()?;
                        assert!(stage_path(&from).is_file());
                        fs::remove_file(&alias)?;
                        if retarget {
                            symlink(&to, &alias)?;
                        }
                        if fail {
                            Err(io::Error::other("encoder failure"))
                        } else {
                            Ok(())
                        }
                    })
                    .unwrap_err();
                    assert!(error.to_string().contains(if fail {
                        "encoder failure"
                    } else {
                        "capture parent changed"
                    }));
                    assert_eq!(
                        fs::read(from.join(name)).ok().as_deref(),
                        previous.then_some(b"previous".as_slice())
                    );
                    assert_eq!(fs::read(to.join(name)).unwrap(), b"unrelated");
                    assert_eq!(fs::read_dir(&from).unwrap().count(), usize::from(previous));
                    assert_eq!(fs::read_dir(&to).unwrap().count(), 1);
                }
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn parent_replacement_at_same_resolved_path_is_not_accepted() {
        let out = Output::new();
        let parent = out.0.join("real");
        let moved = out.0.join("moved");
        fs::create_dir(&parent).unwrap();
        let path = parent.join("render.png");
        fs::write(&path, b"old capture").unwrap();
        let error = publish_capture(&path, |sink| {
            sink.write_all(b"staged")?;
            sink.flush()?;
            let stage_name = stage_path(&parent).file_name().unwrap().to_owned();
            fs::rename(&parent, &moved)?;
            fs::create_dir(&parent)?;
            fs::write(parent.join(stage_name), b"unrelated stage")?;
            fs::write(&path, b"new capture")?;
            Ok(())
        })
        .unwrap_err();
        assert!(error.to_string().contains("capture parent changed"));
        assert_eq!(fs::read(&path).unwrap(), b"new capture");
        assert_eq!(fs::read(moved.join("render.png")).unwrap(), b"old capture");
        // The moved directory cannot be found through the captured
        // name: best effort cleanup leaves that stage, and never
        // removes the unrelated one in the replacement directory.
        assert_eq!(fs::read(stage_path(&parent)).unwrap(), b"unrelated stage");
        assert_eq!(fs::read(stage_path(&moved)).unwrap(), b"staged");
    }

    #[cfg(unix)]
    #[test]
    fn refuses_replaced_stage_and_does_not_remove_foreign_entry() {
        // Both normal completion and an encoder error leave an unrelated
        // file alone, even when it has the same length and timestamps.
        for fail in [false, true] {
            let out = Output::new();
            let path = out.path();
            let saved = out.0.join("saved-stage");
            fs::write(&path, b"previous").unwrap();
            let error = publish_capture(&path, |sink| {
                sink.write_all(b"staged")?;
                sink.flush()?;
                let temporary = stage_path(&out.0);
                let timestamp = sink.get_ref().metadata()?.modified()?;
                fs::rename(&temporary, &saved)?;
                fs::write(&temporary, b"update")?;
                File::options()
                    .write(true)
                    .open(&temporary)?
                    .set_modified(timestamp)?;
                if fail {
                    Err(io::Error::other("injected late error"))
                } else {
                    Ok(())
                }
            })
            .unwrap_err();
            assert!(error.to_string().contains(if fail {
                "late error"
            } else {
                "staging entry changed"
            }));
            assert_eq!(fs::read(&path).unwrap(), b"previous");
            assert_eq!(fs::read(&saved).unwrap(), b"staged");
            assert_eq!(fs::read(stage_path(&out.0)).unwrap(), b"update");
        }
    }

    #[cfg(unix)]
    #[test]
    fn refuses_a_replaced_stage_symlink_without_removing_it() {
        let out = Output::new();
        let path = out.path();
        let target = out.0.join("target");
        fs::write(&target, b"keep target").unwrap();
        let error = publish_capture(&path, |sink| {
            sink.write_all(b"staged")?;
            sink.flush()?;
            let temporary = stage_path(&out.0);
            fs::remove_file(&temporary)?;
            std::os::unix::fs::symlink(&target, &temporary)?;
            Ok(())
        })
        .unwrap_err();
        assert!(error.to_string().contains("staging entry changed"));
        assert!(!path.exists());
        assert_eq!(fs::read(&target).unwrap(), b"keep target");
        assert!(fs::symlink_metadata(stage_path(&out.0))
            .unwrap()
            .is_symlink());
    }

    #[cfg(unix)]
    #[test]
    fn refuses_missing_stage_without_recreating_it() {
        let out = Output::new();
        let path = out.path();
        fs::write(&path, b"previous").unwrap();
        let error = publish_capture(&path, |sink| {
            sink.write_all(b"staged")?;
            sink.flush()?;
            fs::remove_file(stage_path(&out.0))?;
            Ok(())
        })
        .unwrap_err();
        assert!(error.to_string().contains("staging entry unavailable"));
        assert_eq!(fs::read(&path).unwrap(), b"previous");
        assert_eq!(fs::read_dir(&out.0).unwrap().count(), 1);
    }

    #[test]
    fn rejects_read_only_existing_capture_before_encoding() {
        let out = Output::new();
        let path = out.path();
        fs::write(&path, b"keep original").unwrap();
        let original = fs::metadata(&path).unwrap().permissions();
        let mut read_only = original.clone();
        read_only.set_readonly(true);
        fs::set_permissions(&path, read_only).unwrap();
        let result = publish_capture(&path, |_| panic!("read-only capture accepted"));
        // Reset before assertions so cleanup also works on Windows.
        fs::set_permissions(&path, original).unwrap();
        assert!(result.is_err());
        assert_eq!(fs::read(&path).unwrap(), b"keep original");
        assert_eq!(fs::read_dir(&out.0).unwrap().count(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn replacement_preserves_mode_and_keeps_staging_private() {
        let out = Output::new();
        let path = out.path();
        let img = RgbImage::from_raw(2, 1, vec![1, 2, 3, 4, 5, 6]).unwrap();
        let mut complete = Vec::new();
        write_png(&mut complete, &img).unwrap();
        for mode in [0o600, 0o640, 0o660, 0o664, 0o666, 0o700, 0o1600] {
            fs::write(&path, b"old capture").unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(mode)).unwrap();
            let observed = fs::metadata(&path).unwrap().permissions().mode() & 0o7777;
            publish_capture(&path, |sink| {
                // Inspect the live file descriptor rather than trusting
                // the default umask or the name of the temporary file.
                assert_eq!(sink.get_ref().metadata()?.permissions().mode() & 0o077, 0);
                sink.write_all(&complete[..complete.len() - 12])?;
                sink.flush()?;
                assert_eq!(fs::read(&path)?, b"old capture");
                assert_eq!(fs::metadata(&path)?.permissions().mode() & 0o7777, observed);
                sink.write_all(&complete[complete.len() - 12..])?;
                Ok(())
            })
            .unwrap();
            assert_eq!(
                fs::metadata(&path).unwrap().permissions().mode() & 0o7777,
                mode & 0o777
            );
            assert_eq!(fs::read(&path).unwrap(), complete);
            assert_eq!(out.pixels(), img);
            assert_eq!(fs::read_dir(&out.0).unwrap().count(), 1);
            fs::remove_file(&path).unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    fn failed_replacement_preserves_mode_and_latest_valid_mode_is_used() {
        let out = Output::new();
        let path = out.path();
        fs::write(&path, b"original").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        let error = publish_capture(&path, |sink| {
            sink.write_all(b"partial replacement")?;
            sink.flush()?;
            assert_eq!(sink.get_ref().metadata()?.permissions().mode() & 0o077, 0);
            Err(io::Error::other("late error"))
        })
        .unwrap_err();
        assert!(error.to_string().contains("late error"));
        assert_eq!(fs::read(&path).unwrap(), b"original");
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(fs::read_dir(&out.0).unwrap().count(), 1);

        // A change to a still-writable mode before the last validation
        // must not be overwritten with a stale initial mode.
        publish_capture(&path, |sink| {
            sink.write_all(b"complete replacement")?;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o640))?;
            Ok(())
        })
        .unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"complete replacement");
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o640
        );

        // A transition to read-only still prevents publication.
        assert!(publish_capture(&path, |sink| {
            sink.write_all(b"discard")?;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o400))?;
            Ok(())
        })
        .is_err());
        assert_eq!(fs::read(&path).unwrap(), b"complete replacement");
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o400
        );
        assert_eq!(fs::read_dir(&out.0).unwrap().count(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn new_capture_uses_normal_creation_mode() {
        let out = Output::new();
        let control = out.0.join("control");
        fs::write(&control, b"control").unwrap();
        let mode = fs::metadata(&control).unwrap().permissions().mode() & 0o777;
        out.save(&[0.0; 4], 1, 1, 1).unwrap();
        assert_eq!(
            fs::metadata(out.path()).unwrap().permissions().mode() & 0o777,
            mode
        );
        assert_eq!(out.pixels().dimensions(), (1, 1));
        assert_eq!(fs::read_dir(&out.0).unwrap().count(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn refuses_symlink_destinations_without_touching_the_target() {
        let out = Output::new();
        let actual = out.0.join("target");
        fs::write(&actual, b"keep target").unwrap();
        std::os::unix::fs::symlink(&actual, out.path()).unwrap();
        assert!(out.save(&[0.0; 4], 1, 1, 1).is_err());
        assert_eq!(fs::read(&actual).unwrap(), b"keep target");
        assert!(fs::symlink_metadata(out.path()).unwrap().is_symlink());
        assert_eq!(fs::read_dir(&out.0).unwrap().count(), 2);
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
