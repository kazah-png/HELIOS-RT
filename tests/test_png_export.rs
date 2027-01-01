//! Public CPU-only PNG writer API; no rendering device or window.
use helios_rt::export::accumulate_to_png_writer;

#[test]
fn encode_public_writer_from_an_existing_accumulation() {
    let rgba = [0.0, 0.5, 2.0, f32::NAN, 2.0, 0.0, 0.5, f32::INFINITY];
    let mut png = Vec::new();
    accumulate_to_png_writer(&rgba, 2, 1, 2, &mut png).unwrap();
    let decoded = image::load_from_memory(&png).unwrap().to_rgb8();
    assert_eq!(decoded.dimensions(), (2, 1));
    assert_eq!(decoded.into_raw(), [0, 79, 244, 244, 0, 79]);
}
