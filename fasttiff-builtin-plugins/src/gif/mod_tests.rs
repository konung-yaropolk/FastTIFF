use super::*;
use fasttiff_plugin_api::{Confidence, ImportHost, ImportRequest, Importer, Params, PlaneData};
use std::borrow::Cow;

struct Quiet;
impl ImportHost for Quiet {
    fn progress(&mut self, _: f32) -> bool {
        true
    }
    fn log(&mut self, _: &str) {}
}

#[test]
fn probe_accepts_both_versions_and_rejects_mislabeled_files() {
    let path = Path::new("movie.GIF");
    for header in [b"GIF87a", b"GIF89a"] {
        assert_eq!(
            GifImport.probe(Path::new("unknown"), header),
            Confidence::Certain
        );
    }
    assert_eq!(GifImport.probe(path, b"GIF8"), Confidence::Maybe);
    assert_eq!(GifImport.probe(path, b"GIF89x"), Confidence::No);
}

#[test]
fn decoder_budget_limits_each_canvas_but_allows_long_animations() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("movie.gif");
    let mut encoder =
        ::gif::Encoder::new(std::fs::File::create(&path).unwrap(), 8, 8, &[]).unwrap();
    for value in 0..12 {
        encoder
            .write_frame(&::gif::Frame::from_rgb(8, 8, &[value; 8 * 8 * 3]))
            .unwrap();
    }
    drop(encoder.into_inner().unwrap());
    let request = ImportRequest {
        path,
        params: Params::new(),
    };
    // Enough for four RGBA canvases, less than the combined RGB planes.
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(4 * 8 * 8 * 4);
    let result = import::decode(&request, &mut Quiet, limits.clone()).unwrap();
    assert_eq!(result.image.frames, 12);
    assert_eq!(result.image.planes[35], PlaneData::U8(vec![11; 64]));

    limits.max_alloc = Some(8 * 8 * 4 - 1);
    assert!(import::decode(&request, &mut Quiet, limits).is_err());
}

#[test]
fn partial_frames_respect_offsets_transparency_disposal_and_delays() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("partial.gif");
    let palette = [0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255];
    let mut enc =
        ::gif::Encoder::new(std::fs::File::create(&path).unwrap(), 2, 1, &palette).unwrap();
    for (left, pixels, delay, dispose) in [
        (0, vec![1, 1], 2, ::gif::DisposalMethod::Keep),
        (0, vec![0, 2], 4, ::gif::DisposalMethod::Previous),
        (0, vec![3], 6, ::gif::DisposalMethod::Keep),
        (1, vec![2], 4, ::gif::DisposalMethod::Keep),
    ] {
        enc.write_frame(&::gif::Frame {
            left,
            width: pixels.len() as u16,
            height: 1,
            transparent: Some(0),
            delay,
            dispose,
            buffer: Cow::Owned(pixels),
            ..Default::default()
        })
        .unwrap();
    }
    drop(enc.into_inner().unwrap());
    let result = GifImport
        .import(
            &ImportRequest {
                path,
                params: Params::new(),
            },
            &mut Quiet,
        )
        .unwrap();
    let img = result.image;
    assert_eq!(
        (img.width, img.height, img.channels, img.frames),
        (2, 1, 3, 4)
    );
    let expected = [
        [255, 255],
        [0, 0],
        [0, 0],
        [255, 0],
        [0, 255],
        [0, 0],
        [0, 255],
        [0, 0],
        [255, 0],
        [0, 0],
        [0, 255],
        [255, 0],
    ];
    assert_eq!(img.planes, expected.map(|p| PlaneData::U8(p.to_vec())));
    assert!((result.info.unwrap().frame_interval_s.unwrap() - 0.04).abs() < 1e-9);
}
