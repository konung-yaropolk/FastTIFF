use super::*;
use std::io::Write;

fn header(kind: u8) -> Vec<u8> {
    let mut b = vec![0; 64];
    b[..4].copy_from_slice(b"Iout");
    b[4..6].copy_from_slice(&228u16.to_be_bytes());
    b[6] = kind;
    for (at, v) in [(8, 3u16), (10, 2), (12, 11), (14, 7)] {
        b[at..at + 2].copy_from_slice(&v.to_be_bytes());
    }
    b
}

const SPACE: ImageSpace = ImageSpace {
    size: [32, 16],
    czt: [2, 1, 3],
    planes: 6,
};

fn zip(files: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut w = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for (name, bytes) in files {
        w.start_file(
            *name,
            zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated),
        )
        .unwrap();
        w.write_all(bytes).unwrap();
    }
    w.finish().unwrap().into_inner()
}

#[test]
fn subpixel_oval_style_and_manager_label_survive_embedding() {
    let mut b = header(2);
    b[50..52].copy_from_slice(&128u16.to_be_bytes());
    for (offset, v) in [(18, 2.25f32), (22, 5.5), (26, 3.5), (30, 1.25)] {
        b[offset..offset + 4].copy_from_slice(&v.to_be_bytes());
    }
    b[40..44].copy_from_slice(&[128, 45, 85, 200]);
    let item = from_bytes(Path::new("0003-0010-0002.ROI"), &b, SPACE)
        .unwrap()
        .pop()
        .unwrap();
    let saved = Region::decode(&item.bytes, "").unwrap();
    assert!(matches!(saved.geometry, Geometry::Oval));
    assert_eq!(saved.bounds, [2.25, 5.5, 5.75, 6.75]);
    assert_eq!(saved.stroke, [45, 85, 200, 128]);
    assert_eq!(saved.plane, 3);
    assert_eq!(saved.name, "0003-0010-0002");
}

#[test]
fn sets_ignore_non_rois_and_reject_the_whole_set_on_mismatch() {
    let mut b = header(1);
    let valid = [
        ("one.roi", b.clone()),
        ("notes.txt", vec![0]),
        ("dir/two.ROI", b.clone()),
    ];
    let entries = from_bytes(Path::new("set.ZIP"), &zip(&valid), SPACE).unwrap();
    assert_eq!(
        entries
            .iter()
            .map(|a| a.region.name.as_str())
            .collect::<Vec<_>>(),
        ["one", "two"]
    );
    b[14..16].copy_from_slice(&33u16.to_be_bytes());
    let files = [valid[0].clone(), ("wrong.roi", b)];
    assert!(from_bytes(Path::new("set.zip"), &zip(&files), SPACE)
        .err()
        .unwrap()
        .to_string()
        .contains("wrong.roi"));
    assert!(from_bytes(
        Path::new("empty.zip"),
        &zip(&[("notes.txt", vec![])]),
        SPACE
    )
    .is_err());
}

#[test]
fn hyperstack_axes_override_old_flat_position_and_must_fit() {
    let mut b = header(1);
    b[56..60].copy_from_slice(&100i32.to_be_bytes());
    b[60..64].copy_from_slice(&64i32.to_be_bytes());
    b.resize(128, 0);
    b[68..72].copy_from_slice(&2i32.to_be_bytes());
    b[76..80].copy_from_slice(&3i32.to_be_bytes());
    assert!(from_bytes(Path::new("c2.roi"), &b, SPACE).is_ok());
    b[72..76].copy_from_slice(&2i32.to_be_bytes());
    assert!(from_bytes(Path::new("z2.roi"), &b, SPACE).is_err());
}

#[test]
fn composite_hole_is_cut_out_of_the_fill() {
    let mut b = header(1);
    let words: &[f32] = &[
        0., 1., 1., 1., 11., 1., 1., 11., 11., 1., 1., 11., 4., 0., 3., 3., 1., 5., 3., 1., 5., 5.,
        1., 3., 5., 4.,
    ];
    b[36..40].copy_from_slice(&(words.len() as u32).to_be_bytes());
    b[44..48].copy_from_slice(&[255, 0, 255, 0]);
    b.extend(words.iter().flat_map(|f| f.to_be_bytes()));
    let r = Region::decode(&b, "").unwrap();
    let Geometry::Paths {
        outlines,
        fill_vertices,
        triangles,
    } = r.geometry
    else {
        panic!()
    };
    assert_eq!(outlines.len(), 2);
    let area: f32 = triangles
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| fill_vertices[i as usize]);
            ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs() / 2.
        })
        .sum();
    assert!((area - 96.).abs() < 1e-4);
}

#[test]
fn image_stamp_decodes_its_own_pixels_and_opacity() {
    use fast_tiff_lib::{SampleType, TiffWriter, WriterOptions};
    let mut writer = TiffWriter::new(
        Cursor::new(Vec::new()),
        WriterOptions::new(2, 1, SampleType::U8),
    )
    .unwrap();
    writer.write_frame_u8(&[0, 180]).unwrap();
    let tiff = writer.finish().unwrap().into_inner();
    let mut b = header(1);
    b[48..50].copy_from_slice(&4u16.to_be_bytes());
    b[50..52].copy_from_slice(&512u16.to_be_bytes());
    b.extend(&tiff);
    let h = b.len();
    b[60..64].copy_from_slice(&(h as u32).to_be_bytes());
    b.resize(h + 64, 0);
    b[h + 31] = 177;
    b[h + 32..h + 36].copy_from_slice(&(tiff.len() as u32).to_be_bytes());
    let region = Region::decode(&b, "stamp").unwrap();
    let Geometry::Image { size, rgba } = region.geometry else {
        panic!()
    };
    assert_eq!(size, [2, 1]);
    assert_eq!(rgba, [0, 0, 0, 0, 180, 180, 180, 177]);
}

#[test]
fn spline_preserves_ends_and_closes_at_the_seam() {
    let vertices = [[1., 1.], [3., 6.], [7., 2.], [10., 6.]];
    for closed in [false, true] {
        let samples = super::spline::fit(&vertices, closed).unwrap();
        assert_eq!(samples.len(), 100);
        assert_eq!(samples[0], vertices[0]);
        assert_eq!(samples[99], vertices[if closed { 0 } else { 3 }]);
    }
}

#[test]
fn text_annotation_keeps_justification_and_rotation() {
    let mut b = header(1);
    b[48..50].copy_from_slice(&1u16.to_be_bytes());
    for n in [14i32, 2 << 8, 0, 2] {
        b.extend(n.to_be_bytes());
    }
    b.extend("μm".encode_utf16().flat_map(u16::to_be_bytes));
    b.extend(90f32.to_be_bytes());
    let Geometry::Text {
        text,
        size,
        justification,
        angle,
    } = Region::decode(&b, "scale").unwrap().geometry
    else {
        panic!()
    };
    assert_eq!((text.as_str(), size, justification), ("μm", 14., 2));
    assert_eq!(angle, std::f32::consts::FRAC_PI_2);
}
