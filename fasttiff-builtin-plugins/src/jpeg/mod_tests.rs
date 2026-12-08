use super::*;
use fasttiff_plugin_api::{
    Confidence, DisplayMode, ImportHost, ImportRequest, Importer, Params, PixelType, PlaneData,
};
use image::ImageEncoder;
use std::path::Path;

struct Quiet;

impl ImportHost for Quiet {
    fn progress(&mut self, _: f32) -> bool {
        true
    }
    fn log(&mut self, _: &str) {}
}

#[test]
fn probe_uses_the_signature_and_falls_back_on_short_headers() {
    let jpg = Path::new("photo.JPG");
    assert_eq!(
        JpegImport.probe(Path::new("no-extension"), &[255, 216, 255, 225]),
        Confidence::Certain
    );
    assert_eq!(
        JpegImport.probe(Path::new("photo.JPEG"), &[255, 216]),
        Confidence::Maybe
    );
    assert_eq!(JpegImport.probe(jpg, b""), Confidence::Maybe);
    assert_eq!(JpegImport.probe(jpg, b"II*\0"), Confidence::No);
    assert_eq!(
        JpegImport.probe(Path::new("other.tif"), &[255]),
        Confidence::No
    );
}

#[test]
fn grayscale_and_color_open_with_their_own_planes() {
    for (color, samples, mode) in [
        (ExtendedColorType::L8, &[73][..], DisplayMode::Grayscale),
        (
            ExtendedColorType::Rgb8,
            &[210, 80, 20][..],
            DisplayMode::Composite,
        ),
    ] {
        let path =
            std::env::temp_dir().join(format!("ft-jpeg-{color:?}-{}.jpg", std::process::id()));
        let mut encoded = Vec::new();
        JpegEncoder::new_with_quality(&mut encoded, 95)
            .encode(&samples.repeat(16 * 8), 16, 8, color)
            .unwrap();
        std::fs::write(&path, encoded).unwrap();
        let request = ImportRequest {
            path: path.clone(),
            params: Params::new(),
        };
        let result = JpegImport.import(&request, &mut Quiet).unwrap();
        std::fs::remove_file(path).unwrap();
        let img = result.image;
        assert_eq!(
            (img.width, img.height, img.channels, img.slices, img.frames),
            (16, 8, samples.len(), 1, 1)
        );
        assert_eq!(img.pixel_type, PixelType::U8);
        assert_eq!(result.info.unwrap().mode, mode);
        assert_eq!(img.planes.len(), samples.len());
        for (plane, &sample) in img.planes.iter().zip(samples) {
            let PlaneData::U8(pixels) = plane else {
                panic!("expected 8-bit pixels")
            };
            assert_eq!(pixels.len(), 16 * 8);
            assert!(pixels.iter().all(|v| v.abs_diff(sample) <= 2));
        }
    }
}

#[test]
fn camera_orientation_rotates_dimensions_and_samples_together() {
    // A little-endian Exif IFD with one SHORT tag: Orientation = 6 (90 degrees clockwise).
    let exif = b"II\x2a\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0";
    let mut encoded = Vec::new();
    let mut encoder = JpegEncoder::new_with_quality(&mut encoded, 95);
    encoder.set_exif_metadata(exif.to_vec()).unwrap();
    let pixels = [[0; 8], [255; 8]].concat().repeat(8);
    encoder
        .encode(&pixels, 16, 8, ExtendedColorType::L8)
        .unwrap();
    let path = std::env::temp_dir().join(format!("ft-jpeg-orientation-{}.jpg", std::process::id()));
    std::fs::write(&path, encoded).unwrap();
    let request = ImportRequest {
        path: path.clone(),
        params: Params::new(),
    };
    let img = JpegImport.import(&request, &mut Quiet).unwrap().image;
    std::fs::remove_file(path).unwrap();
    assert_eq!((img.width, img.height), (8, 16));
    let PlaneData::U8(gray) = &img.planes[0] else {
        panic!("expected a grayscale plane")
    };
    assert!(gray[..64].iter().all(|&v| v < 3));
    assert!(gray[64..].iter().all(|&v| v > 252));
}
