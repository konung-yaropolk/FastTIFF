//! The crop's arithmetic. The whole run, on a real stack and through the
//! plugin boundary, is in `tests/it/plugin_parity.rs`.

use super::*;

fn rect(x: i32, y: i32, w: u32, h: u32) -> Roi {
    Roi::rect(x, y, w, h).expect("a rectangle")
}

#[test]
fn a_rectangle_inside_the_image_is_kept_as_drawn() {
    assert_eq!(bounds(&rect(1, 2, 3, 4), 10, 10), Some((1, 2, 3, 4)));
    // Up to the far edges exactly.
    assert_eq!(bounds(&rect(0, 0, 10, 8), 10, 8), Some((0, 0, 10, 8)));
}

/// A selection the host clamped to another image: refused, not cut short.
#[test]
fn a_rectangle_past_the_edge_is_refused() {
    assert_eq!(bounds(&rect(8, 0, 3, 1), 10, 10), None);
    assert_eq!(bounds(&rect(0, 9, 1, 2), 10, 10), None);
    assert_eq!(bounds(&rect(-1, 0, 2, 1), 10, 10), None);
    assert_eq!(bounds(&rect(0, -3, 2, 4), 10, 10), None);
    assert_eq!(bounds(&rect(i32::MAX - 1, 0, 1, 1), 10, 10), None);
}

/// An ellipse keeps its box: the image is rectangular.
#[test]
fn an_ellipse_keeps_its_box() {
    let e = rect(2, 1, 4, 3).inscribed_ellipse();
    assert_eq!(bounds(&e, 10, 10), Some((2, 1, 4, 3)));
    assert_eq!(bounds(&rect(8, 0, 4, 3).inscribed_ellipse(), 10, 10), None);
}

/// A polygon, a polyline or points keep the tight box of the pixels they
/// cover, which is not their bounds: a polygon's vertex at (6, 2) holds no
/// pixel centre to its left, and a polyline's bounds leave room for its
/// stroke — reaching past the image for one along its edge, which is still a
/// selection on this image.
#[test]
fn a_shape_with_vertices_keeps_the_box_of_its_pixels() {
    let p = Roi::polygon(vec![(2, 1), (6, 2), (3, 4)]).expect("a polygon");
    assert_eq!(p.bounds().width(), 4);
    assert_eq!(bounds(&p, 10, 10), Some((2, 1, 3, 3)));

    let line = Roi::polyline(vec![(10, 10), (20, 10)], 1).expect("a polyline");
    let tight = line.spans(32, 32).bounds().expect("covers pixels");
    assert_eq!(tight.3, 1, "one row");
    assert_eq!(bounds(&line, 32, 32), Some(tight_usize(tight)));
    assert!(line.bounds().height() > 1, "the loose box is taller");

    let edge = Roi::polyline(vec![(0, 5), (10, 5)], 1).expect("a polyline");
    assert!(edge.bounds().x0 < 0, "the loose box reaches past the image");
    let tight = edge.spans(32, 32).bounds().expect("covers pixels");
    assert_eq!(bounds(&edge, 32, 32), Some(tight_usize(tight)));

    let pts = Roi::points(vec![(3, 3), (5, 7)]).expect("points");
    assert_eq!(bounds(&pts, 10, 10), Some((3, 3, 3, 5)));
    // Off the image, nothing to keep.
    let away = Roi::polygon(vec![(20, 20), (30, 20), (25, 30)]).expect("a polygon");
    assert_eq!(bounds(&away, 10, 10), None);
}

fn tight_usize((x, y, w, h): (u32, u32, u32, u32)) -> (usize, usize, usize, usize) {
    (x as usize, y as usize, w as usize, h as usize)
}

#[test]
fn the_cut_is_the_rows_and_columns_inside() {
    // 5 x 4, each sample its own index.
    let plane: Vec<f32> = (0..20).map(|i| i as f32).collect();
    let mut into = Vec::new();
    assert_eq!(
        cut(&plane, 5, (1, 1, 3, 2), &mut into),
        [6.0, 7.0, 8.0, 11.0, 12.0, 13.0]
    );
    assert_eq!(cut(&plane, 5, (0, 0, 5, 4), &mut into), plane);
    // A smaller cut into the same buffer replaces what it held.
    assert_eq!(cut(&plane, 5, (4, 3, 1, 1), &mut into), [19.0]);
}

/// The cut moves samples of any width as they are: a signed one's bits, in
/// the lane it travels in, come out as they went in.
#[test]
fn the_cut_keeps_the_samples_of_any_width_as_they_are() {
    let signed: Vec<u16> = (0..20).map(|i| (i as i16 - 10) as u16).collect();
    let cut16 = cut(&signed, 5, (1, 1, 3, 2), &mut Vec::new()).to_vec();
    let back: Vec<i16> = cut16.iter().map(|&v| v as i16).collect();
    assert_eq!(back, [-4, -3, -2, 1, 2, 3]);
    let bytes: Vec<u8> = (0..20).collect();
    assert_eq!(
        cut(&bytes, 5, (3, 2, 2, 2), &mut Vec::new()),
        [13, 14, 18, 19]
    );
}

/// The buffer a run cuts into for every plane is allocated at the first and
/// only written over after: the rectangle is the same size every time.
#[test]
fn cutting_again_into_the_same_buffer_keeps_its_allocation() {
    let plane: Vec<u16> = (0..64).collect();
    let mut into = Vec::new();
    cut(&plane, 8, (2, 1, 4, 5), &mut into);
    let (at, capacity) = (into.as_ptr(), into.capacity());
    assert_eq!(capacity, 20, "reserved exactly");
    for _ in 0..10 {
        cut(&plane, 8, (2, 1, 4, 5), &mut into);
    }
    assert_eq!((into.as_ptr(), into.capacity()), (at, capacity));
}

// ------------------------------------------- the samples, as they were read

use crate::image_tools::test_host::{signed, Mock, Reads};
use fasttiff_plugin_api::{PixelType, PlaneData};

/// The rectangle `rect` of plane `p` as `host` hands the plane over.
fn cut_of(host: &Mock, p: Plane, width: usize, rect: (usize, usize, usize, usize)) -> PlaneData {
    match host.plane(p) {
        PlaneData::U8(v) => PlaneData::U8(cut(&v, width, rect, &mut Vec::new()).to_vec()),
        PlaneData::U16(v) => PlaneData::U16(cut(&v, width, rect, &mut Vec::new()).to_vec()),
        PlaneData::F32(v) => PlaneData::F32(cut(&v, width, rect, &mut Vec::new()).to_vec()),
        PlaneData::U32(v) => PlaneData::U32(cut(&v, width, rect, &mut Vec::new()).to_vec()),
        PlaneData::F64(v) => PlaneData::F64(cut(&v, width, rect, &mut Vec::new()).to_vec()),
    }
}

/// A crop reads every plane once, in the stack's own type — never as `f32`,
/// never for display — and its result, in that type, is each plane's
/// rectangle exactly as the host handed the plane over, on a host that takes
/// it whole and on one that takes it as it is made. It used to read `f32`
/// and round it back.
#[test]
fn a_crop_moves_each_plane_as_read_and_never_reads_f32() {
    for ty in [
        PixelType::U8,
        PixelType::U16,
        PixelType::I16,
        PixelType::F32,
        PixelType::U32,
        PixelType::I32,
        PixelType::F64,
    ] {
        for streams in [false, true] {
            let mut host = Mock::new(ty, (9, 7), [2, 3, 2]).with_rect(2, 1, 5, 4);
            if streams {
                host = host.streaming();
            }
            let out = Crop.run(&mut host, &Params::new()).unwrap();
            let results = host.results(out);
            assert_eq!(results.len(), 1);
            let (kind, planes) = &results[0];
            assert_eq!(*kind, ty, "the stack's type, kept");
            assert_eq!(planes.len(), 12);
            for (i, plane) in planes.iter().enumerate() {
                let p = Plane::new(i % 2, (i / 2) % 3, i / 6);
                assert_eq!(
                    plane,
                    &cut_of(&host, p, 9, (2, 1, 5, 4)),
                    "{ty:?} {p:?} streamed {streams}"
                );
            }
            assert_eq!(
                host.reads,
                Reads {
                    native: 12,
                    f32: 0,
                    u16: 0
                },
                "{ty:?}"
            );
        }
    }
}

/// A signed 16-bit stack's samples, the most negative included, come out of
/// a crop as the bits they went in as.
#[test]
fn a_crop_keeps_signed_samples_bit_for_bit() {
    let mut host = Mock::new(PixelType::I16, (64, 40), [1, 1, 2]).with_rect(0, 0, 50, 39);
    let out = Crop.run(&mut host, &Params::new()).unwrap();
    let (_, planes) = host.results(out).remove(0);
    for (t, plane) in planes.iter().enumerate() {
        let want = signed(&cut_of(&host, Plane::new(0, 0, t), 64, (0, 0, 50, 39)));
        let got = signed(plane);
        assert_eq!(got, want, "frame {t}");
        assert!(got.iter().filter(|&&v| v < 0).count() > got.len() / 3);
    }
    for extreme in [i16::MIN, -1, i16::MAX] {
        assert!(signed(&planes[1]).contains(&extreme), "{extreme} kept");
    }
    assert_eq!(host.reads.f32, 0);
}
