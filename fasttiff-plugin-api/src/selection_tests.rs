//! The geometry of a region, checked against counts worked out by hand.
//!
//! This arithmetic decides which pixels a measurement includes, and getting it
//! wrong produces a number that is wrong by a plausible-looking amount rather
//! than one that is obviously broken. Every expectation below is derived
//! independently of the code under test.

use super::*;

fn rect(x: i32, y: i32, w: u32, h: u32) -> Roi {
    Roi::rect(x, y, w, h).expect("a rectangle")
}

fn ellipse(x: i32, y: i32, w: u32, h: u32) -> Roi {
    Roi::ellipse(x, y, w, h).expect("an ellipse")
}

#[test]
fn a_rectangle_covers_its_whole_extent() {
    let r = rect(2, 3, 4, 5);
    assert_eq!(r.spans(16, 16).pixel_count(), 20);
    assert!(r.contains(2, 3));
    assert!(r.contains(5, 7));
    // One past each edge is outside.
    assert!(!r.contains(1, 3));
    assert!(!r.contains(2, 2));
    assert!(!r.contains(6, 7));
    assert!(!r.contains(5, 8));
}

/// An ellipse is not its bounding box, and the corners are exactly the
/// difference.
#[test]
fn an_ellipse_excludes_its_corners() {
    let box_ = rect(0, 0, 8, 8);
    let e = box_.inscribed_ellipse();

    assert!(box_.contains(0, 0) && box_.contains(7, 7));
    assert!(
        !e.contains(0, 0),
        "the top-left corner is outside an ellipse"
    );
    assert!(!e.contains(7, 0));
    assert!(!e.contains(0, 7));
    assert!(!e.contains(7, 7));
    assert!(e.contains(4, 4), "the centre is inside");
    assert!(e.spans(8, 8).pixel_count() < box_.spans(8, 8).pixel_count());
}

/// The count is of pixel centres inside, not the continuous area. For an 8x8
/// circle those differ: pi*4*4 = 50.27, and the centres come to a whole number
/// that is its own answer.
#[test]
fn the_pixel_count_is_counted_not_computed() {
    let e = ellipse(0, 0, 8, 8);

    // Worked out independently, by the same rule stated in the doc comment.
    let mut n = 0;
    for y in 0..8u32 {
        for x in 0..8u32 {
            let dx = (x as f64 + 0.5 - 4.0) / 4.0;
            let dy = (y as f64 + 0.5 - 4.0) / 4.0;
            if dx * dx + dy * dy <= 1.0 {
                n += 1;
            }
        }
    }
    let counted = e.spans(8, 8).pixel_count();
    assert_eq!(counted, n);
    assert_ne!(
        counted,
        (std::f64::consts::PI * 16.0).round() as u64,
        "the continuous area is a different number, and using it would scale \
         every mean by a few percent"
    );
}

/// A one-pixel region is a region. The smallest useful selection is one bright
/// spot, and an ellipse that small must still contain its own single pixel.
#[test]
fn a_single_pixel_region_covers_that_pixel() {
    for r in [rect(5, 6, 1, 1), ellipse(5, 6, 1, 1)] {
        assert_eq!(r.spans(16, 16).pixel_count(), 1, "{r:?}");
        assert!(r.contains(5, 6), "{r:?}");
        assert!(!r.contains(6, 6), "{r:?}");
    }
}

/// An ellipse thinner than a pixel in one axis still has to behave — this is
/// what a careless drag produces, and a divide-by-zero here would be a panic in
/// the middle of the user's selection.
#[test]
fn a_degenerate_ellipse_does_not_panic() {
    assert!(ellipse(0, 0, 1, 9).spans(16, 16).pixel_count() >= 1);
    assert!(ellipse(0, 0, 9, 1).spans(16, 16).pixel_count() >= 1);
}

// --------------------------------------------------------------- building

/// What is not a shape is not built: every constructor says so rather than
/// handing back something with no outline.
#[test]
fn what_is_not_a_shape_is_not_built() {
    assert!(Roi::rect(0, 0, 0, 5).is_none());
    assert!(Roi::ellipse(0, 0, 5, 0).is_none());
    assert!(Roi::polygon(vec![(0, 0), (4, 4)]).is_none(), "two vertices");
    assert!(Roi::polyline(vec![(3, 3)], 1).is_none(), "one vertex");
    assert!(
        Roi::polyline(vec![(3, 3), (3, 3), (3, 3)], 1).is_none(),
        "one vertex, repeated"
    );
    assert!(Roi::points(Vec::new()).is_none());
}

/// A shape can still cover no pixel, as ImageJ's can: a polygon whose
/// vertices are in a line, one traced back over itself, and a triangle with
/// area that holds no pixel centre. They are built, and cover nothing, so
/// what reads through a region has to expect empty spans.
#[test]
fn a_polygon_can_cover_no_pixel() {
    for v in [
        vec![(0, 0), (5, 0), (10, 0)],
        vec![(5, 5), (5, 5), (5, 5)],
        vec![(1, 1), (4, 4), (7, 7), (4, 4)],
        vec![(0, 0), (2, 1), (1, 1)],
    ] {
        let p = Roi::polygon(v.clone()).expect("built");
        assert!(p.spans(16, 16).is_empty(), "{v:?}");
        assert!((0..16).all(|y| (0..16).all(|x| !p.contains(x, y))), "{v:?}");
    }
}

/// A box past the end of the coordinate range would wrap into a box somewhere
/// else entirely.
#[test]
fn a_box_past_the_coordinate_range_is_refused() {
    assert!(Roi::rect(i32::MAX - 2, 0, 3, 1).is_none());
    assert!(Roi::rect(i32::MAX - 3, 0, 3, 1).is_some());
    assert!(Roi::ellipse(0, i32::MAX, 1, 1).is_none());
}

#[test]
fn a_polyline_drops_repeated_vertices_and_is_at_least_one_pixel_wide() {
    let l = Roi::polyline(vec![(1, 1), (1, 1), (5, 1), (5, 1), (5, 9)], 0).expect("a line");
    assert_eq!(l.vertices(), &[(1, 1), (5, 1), (5, 9)]);
    assert_eq!(l.shape(), Shape::Polyline { width: 1 });
}

/// Points are the user's marks, so two on one pixel are two marks — but one
/// pixel.
#[test]
fn a_point_given_twice_is_kept_twice_and_covers_its_pixel_once() {
    let p = Roi::points(vec![(2, 3), (2, 3), (4, 3)]).expect("points");
    assert_eq!(p.vertices().len(), 3);
    assert_eq!(p.spans(8, 8).pixel_count(), 2);
}

/// Cloning a selection is handing it to another run; it must not copy the
/// outline of a large traced region each time.
#[test]
fn a_clone_shares_its_vertices() {
    let p = Roi::polygon(vec![(0, 0), (9, 0), (9, 9), (0, 9)]).expect("a polygon");
    let q = p.clone();
    assert!(std::ptr::eq(p.vertices(), q.vertices()));
    assert_eq!(p, q);
}

#[test]
fn bounds_hold_every_covered_pixel() {
    assert_eq!(
        rect(-2, 3, 4, 5).bounds(),
        Bounds {
            x0: -2,
            y0: 3,
            x1: 2,
            y1: 8
        }
    );
    let poly = Roi::polygon(vec![(3, 1), (9, 4), (-1, 7)]).expect("a polygon");
    assert_eq!(
        poly.bounds(),
        Bounds {
            x0: -1,
            y0: 1,
            x1: 9,
            y1: 7
        }
    );
    // A point at (6, 2) covers pixel (6, 2), which ends at corner (7, 3).
    let pts = Roi::points(vec![(6, 2), (1, 4)]).expect("points");
    assert_eq!(
        pts.bounds(),
        Bounds {
            x0: 1,
            y0: 2,
            x1: 7,
            y1: 5
        }
    );
    // Whatever a shape is, its covered pixels are inside its bounds.
    let line = Roi::polyline(vec![(4, 4), (20, 9), (7, 30)], 7).expect("a line");
    for r in [rect(-2, 3, 4, 5), poly, pts, line] {
        let b = r.bounds();
        for s in r.spans(64, 64).spans() {
            assert!(s.y as i32 >= b.y0 && (s.y as i32) < b.y1, "{r:?}: {s:?}");
            assert!(s.x0 as i32 >= b.x0 && s.x1 as i32 <= b.x1, "{r:?}: {s:?}");
        }
    }
}

#[test]
fn bounds_clip_to_the_image() {
    let b = rect(-2, 3, 10, 10).bounds();
    assert_eq!(b.clip(6, 8), Some((0, 3, 6, 5)));
    assert_eq!(rect(20, 20, 3, 3).bounds().clip(6, 8), None);
    assert_eq!((b.width(), b.height()), (10, 10));
}

#[test]
fn the_bounding_rect_and_the_inscribed_ellipse_keep_the_box() {
    let poly = Roi::polygon(vec![(3, 1), (9, 4), (-1, 7)]).expect("a polygon");
    let r = poly.bounding_rect();
    assert_eq!((r.shape(), r.bounds()), (Shape::Rect, poly.bounds()));
    assert!(r.vertices().is_empty());
    let e = r.inscribed_ellipse();
    assert_eq!((e.shape(), e.bounds()), (Shape::Ellipse, poly.bounds()));
}

#[test]
fn every_shape_has_a_label() {
    let labels = [
        Shape::Rect,
        Shape::Ellipse,
        Shape::Polygon,
        Shape::Polyline { width: 3 },
        Shape::Points,
    ]
    .map(Shape::label);
    assert_eq!(
        labels,
        ["Rectangle", "Ellipse", "Polygon", "Polyline", "Points"]
    );
}

// ------------------------------------------------------------- from a drag

#[test]
fn a_backwards_drag_is_the_same_region() {
    let a = Roi::from_corners((1, 1), (5, 4), 16, 16).expect("a");
    let b = Roi::from_corners((5, 4), (1, 1), 16, 16).expect("b");
    assert_eq!(a, b);
    assert_eq!(a.bounds(), rect(1, 1, 4, 3).bounds());
}

#[test]
fn a_drag_off_the_image_keeps_the_part_that_is_on_it() {
    let r = Roi::from_corners((-5, -5), (3, 3), 8, 6).expect("a region");
    assert_eq!(r.bounds(), rect(0, 0, 3, 3).bounds());

    let past = Roi::from_corners((6, 4), (100, 100), 8, 6).expect("a region");
    assert_eq!(past.bounds(), rect(6, 4, 2, 2).bounds());
}

#[test]
fn a_click_or_a_drag_entirely_outside_is_not_a_region() {
    assert!(Roi::from_corners((3, 3), (3, 3), 8, 6).is_none(), "a click");
    assert!(
        Roi::from_corners((20, 20), (30, 30), 8, 6).is_none(),
        "entirely past the right edge"
    );
    assert!(
        Roi::from_corners((-30, -30), (-20, -20), 8, 6).is_none(),
        "entirely past the top-left"
    );
}

/// The shape a drag starts as is the caller's to set — `from_corners` is
/// geometry, and defaulting to a rectangle keeps it from guessing.
#[test]
fn a_drag_starts_rectangular_and_is_reshaped_by_the_caller() {
    let r = Roi::from_corners((0, 0), (4, 4), 8, 8).expect("a region");
    assert_eq!(r.shape(), Shape::Rect);
    let e = r.inscribed_ellipse();
    assert_eq!(e.shape(), Shape::Ellipse);
    // Reshaping keeps the extent — it is the same drag, read differently.
    assert_eq!(r.bounds(), e.bounds());
}

// --------------------------------------------------------------- addressing

#[test]
fn indices_address_a_row_major_plane() {
    // Rows 2 and 3, columns 1 and 2, of a 5-wide plane.
    assert_eq!(rect(1, 2, 2, 2).indices(5, 5), vec![11, 12, 16, 17]);
}

/// A region reaching past the plane must not address past its end — the
/// clamping in `from_corners` is not the only way one can be built.
#[test]
fn indices_stay_inside_the_plane() {
    let idx = rect(3, 3, 10, 10).indices(5, 5);
    assert!(
        idx.iter().all(|&i| i < 25),
        "an index past the plane would read another row's pixels, or past the buffer"
    );
    // Rows 3 and 4, columns 3 and 4.
    assert_eq!(idx, vec![18, 19, 23, 24]);
}

#[test]
fn an_ellipses_indices_match_its_own_containment_rule() {
    let e = ellipse(0, 0, 6, 6);
    let idx = e.indices(6, 6);
    assert_eq!(idx.len() as u64, e.spans(6, 6).pixel_count());
    for &i in &idx {
        let (x, y) = ((i % 6) as u32, (i / 6) as u32);
        assert!(e.contains(x, y), "index {i} is outside the ellipse");
    }
}
