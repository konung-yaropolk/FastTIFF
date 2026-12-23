//! Row spans against independent statements of each shape's rule.
//!
//! The rectangle and the ellipse are checked against the per-pixel test the
//! spans replaced, kept here verbatim, so a selection drawn before covers the
//! same pixels now. Polygons are checked against an even-odd count worked out
//! a different way. Polylines and the ImageJ agreement of every shape are
//! checked against ImageJ's own masks, in `tests/it/imagej.rs`.

use super::*;
use crate::selection::Roi;

/// The rectangle-or-ellipse test `Roi::contains` used to be, for an `x, y, w,
/// h` box of unsigned pixels.
fn old_contains(ellipse: bool, (bx, by, bw, bh): (u32, u32, u32, u32), x: u32, y: u32) -> bool {
    if x < bx || y < by || x >= bx + bw || y >= by + bh {
        return false;
    }
    if !ellipse {
        return true;
    }
    let (rx, ry) = (bw as f64 / 2.0, bh as f64 / 2.0);
    let (cx, cy) = (bx as f64 + rx, by as f64 + ry);
    let dx = (x as f64 + 0.5 - cx) / rx;
    let dy = (y as f64 + 0.5 - cy) / ry;
    dx * dx + dy * dy <= 1.0
}

/// What `Roi::indices` used to return: every pixel of the box in row-major
/// order that passes the test and lies on the plane.
fn old_indices(ellipse: bool, b: (u32, u32, u32, u32), width: u32, height: u32) -> Vec<usize> {
    let mut out = Vec::new();
    for y in b.1..b.1 + b.3 {
        for x in b.0..b.0 + b.2 {
            if old_contains(ellipse, b, x, y) && x < width && y < height {
                out.push(y as usize * width as usize + x as usize);
            }
        }
    }
    out
}

/// Every box from 1x1 to 23x23, at offsets inside the image and reaching past
/// its right and bottom edges, on images that clip it or do not.
#[test]
fn rectangles_and_ellipses_cover_what_they_covered_before() {
    for (width, height) in [(9u32, 7u32), (30, 30), (64, 20)] {
        for w in 1..24u32 {
            for h in 1..24u32 {
                for (x, y) in [
                    (0u32, 0u32),
                    (3, 1),
                    (width - 2, height / 2),
                    (5, height - 1),
                ] {
                    for ellipse in [false, true] {
                        let roi = if ellipse {
                            Roi::ellipse(x as i32, y as i32, w, h)
                        } else {
                            Roi::rect(x as i32, y as i32, w, h)
                        }
                        .expect("a box");
                        assert_eq!(
                            roi.indices(width, height),
                            old_indices(ellipse, (x, y, w, h), width, height),
                            "{roi:?} on {width}x{height}"
                        );
                    }
                }
            }
        }
    }
}

/// Large ellipses, where the square-root estimate of a row's ends has the most
/// room to be a pixel off before the test corrects it.
#[test]
fn large_ellipses_cover_what_they_covered_before() {
    for (w, h) in [
        (1001u32, 999u32),
        (2048, 3),
        (5, 1500),
        (1024, 1024),
        (777, 778),
    ] {
        let roi = Roi::ellipse(0, 0, w, h).expect("an ellipse");
        assert_eq!(
            roi.indices(w, h),
            old_indices(true, (0, 0, w, h), w, h),
            "{w}x{h}"
        );
    }
}

/// A box partly above or left of the image keeps the part on it: the same
/// pixels as the box's own test, which the old unsigned box could not express.
#[test]
fn a_box_past_the_top_left_is_cut_off() {
    for ellipse in [false, true] {
        let roi = if ellipse {
            Roi::ellipse(-4, -3, 11, 9)
        } else {
            Roi::rect(-4, -3, 11, 9)
        }
        .expect("a box");
        let spans = roi.spans(20, 20);
        // Shift everything 10 right and down, onto an image where nothing is
        // cut off, and cut the same rows and columns off by hand.
        let shifted = if ellipse {
            Roi::ellipse(6, 7, 11, 9)
        } else {
            Roi::rect(6, 7, 11, 9)
        }
        .expect("a box");
        let mut expect = Vec::new();
        for i in shifted.indices(40, 40) {
            let (x, y) = (i % 40, i / 40);
            if x >= 10 && y >= 10 {
                expect.push((y - 10) * 20 + (x - 10));
            }
        }
        assert_eq!(spans.indices().collect::<Vec<_>>(), expect, "{roi:?}");
    }
}

// ------------------------------------------------------------------ polygon

fn polygon(v: &[(i32, i32)]) -> Roi {
    Roi::polygon(v.to_vec()).expect("a polygon")
}

/// Even-odd by pixel centre, stated as a count: a centre is inside when an
/// odd number of the edges crossing its row cross strictly to its left. That
/// puts a centre exactly on an edge inside when the edge is the region's
/// right-hand side and outside when it is the left-hand one. Compared in
/// integers: `xc < x + 1/2` with `xc = x1 + (y + 1/2 - y1) * dx / dy`, times
/// `2 dy > 0`.
fn centre_inside(v: &[(i32, i32)], x: i64, y: i64) -> bool {
    let n = v.len();
    let mut left = 0;
    for i in 0..n {
        let (mut a, mut b) = (v[i], v[(i + 1) % n]);
        if a.1 == b.1 {
            continue;
        }
        if a.1 > b.1 {
            std::mem::swap(&mut a, &mut b);
        }
        let (x1, y1, dx, dy) = (
            a.0 as i128,
            a.1 as i128,
            (b.0 - a.0) as i128,
            (b.1 - a.1) as i128,
        );
        let (x, y) = (x as i128, y as i128);
        if y1 <= y && y < y1 + dy && 2 * x1 * dy + (2 * (y - y1) + 1) * dx < (2 * x + 1) * dy {
            left += 1;
        }
    }
    left % 2 == 1
}

/// A small deterministic generator: the tests need varied polygons, not good
/// randomness.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, n: u64) -> i64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) % n) as i64
    }
}

#[test]
fn polygons_follow_the_even_odd_centre_rule() {
    let mut rng = Lcg(7);
    for case in 0..400 {
        let n = 3 + rng.below(8) as usize;
        let v: Vec<(i32, i32)> = (0..n)
            .map(|_| (rng.below(40) as i32 - 6, rng.below(34) as i32 - 5))
            .collect();
        let roi = polygon(&v);
        let (width, height) = (28u32, 24u32);
        let spans = roi.spans(width, height);
        for y in 0..height as i64 {
            for x in 0..width as i64 {
                assert_eq!(
                    spans.contains(x as u32, y as u32),
                    centre_inside(&v, x, y),
                    "case {case}: {v:?} at ({x}, {y})"
                );
            }
        }
    }
}

#[test]
fn a_polygon_traced_like_a_rectangle_is_that_rectangle() {
    let p = polygon(&[(2, 3), (9, 3), (9, 8), (2, 8)]);
    let r = Roi::rect(2, 3, 7, 5).expect("a rectangle");
    assert_eq!(p.spans(16, 16), r.spans(16, 16));
    // Wound the other way round, too.
    let q = polygon(&[(2, 8), (9, 8), (9, 3), (2, 3)]);
    assert_eq!(q.spans(16, 16), r.spans(16, 16));
}

/// Cut a square along its diagonal: the halves share the pixels whose centres
/// are on the cut, and the rule gives each of those to exactly one of them.
#[test]
fn two_polygons_sharing_an_edge_share_none_of_its_pixels() {
    let a = polygon(&[(0, 0), (10, 0), (10, 10)]);
    let b = polygon(&[(0, 0), (10, 10), (0, 10)]);
    let square = Roi::rect(0, 0, 10, 10).expect("a square");
    for y in 0..10 {
        for x in 0..10 {
            let (in_a, in_b) = (a.contains(x, y), b.contains(x, y));
            assert!(!(in_a && in_b), "({x}, {y}) is in both halves");
            assert_eq!(in_a || in_b, square.contains(x, y), "({x}, {y})");
        }
    }
    // The diagonal runs through the centres of (k, k): the right-hand edge of
    // the lower-left half, so they are its.
    assert!((0..10).all(|k| b.contains(k, k) && !a.contains(k, k)));
}

/// Where the outline crosses itself, the part enclosed twice is outside.
#[test]
fn a_polygon_is_filled_even_odd() {
    // A square traced twice encloses everything twice.
    let twice = polygon(&[
        (0, 0),
        (6, 0),
        (6, 6),
        (0, 6),
        (0, 0),
        (6, 0),
        (6, 6),
        (0, 6),
    ]);
    assert!(twice.spans(8, 8).is_empty());
    // A pentagram's middle is enclosed twice.
    let star = polygon(&[(24, 2), (31, 24), (12, 10), (36, 10), (17, 24)]);
    assert!(!star.contains(24, 14));
    assert!(star.contains(24, 5), "a point of the star is enclosed once");
}

/// Exact arithmetic does not drift with size: a sliver one pixel high and
/// tens of thousands wide still covers its centres by the rule.
#[test]
fn a_long_thin_polygon_is_exact() {
    let v = [(0, 0), (60_000, 1), (0, 2)];
    let roi = polygon(&v);
    let spans = roi.spans(60_000, 2);
    for x in (0..60_000).step_by(997).chain(29_990..30_010) {
        for y in 0..2 {
            assert_eq!(
                spans.contains(x as u32, y),
                centre_inside(&v, x, y as i64),
                "({x}, {y})"
            );
        }
    }
}

// ------------------------------------------------------------------- points

#[test]
fn a_point_covers_the_pixel_whose_corner_it_is() {
    let p = Roi::points(vec![(3, 4), (4, 4), (-1, 2), (9, 9), (0, 0)]).expect("points");
    let spans = p.spans(8, 8);
    assert_eq!(
        spans.spans(),
        &[
            Span { y: 0, x0: 0, x1: 1 },
            // Neighbours on a row are one run.
            Span { y: 4, x0: 3, x1: 5 },
        ]
    );
}

// ----------------------------------------------------------------- polyline

/// A horizontal line 3 wide along the corner row y = 10, from corner 0 to
/// corner 10, worked by hand: the band spans y 8.5..11.5 and, half a pixel
/// past each end, x -0.5..10.5. Centres on its bottom and right edges are in.
#[test]
fn a_horizontal_polyline_covers_its_band() {
    let line = Roi::polyline(vec![(0, 10), (10, 10)], 3).expect("a line");
    let spans = line.spans(20, 20);
    let rows: Vec<Span> = (9..12).map(|y| Span { y, x0: 0, x1: 11 }).collect();
    assert_eq!(spans.spans(), rows.as_slice());
}

/// The stroke is a union of bands, not a polygon filled even-odd: where a line
/// crosses itself, the crossing is covered.
#[test]
fn a_polyline_crossing_itself_covers_the_crossing() {
    let line = Roi::polyline(vec![(2, 2), (20, 20), (20, 2), (2, 20)], 3).expect("a line");
    assert!(line.contains(11, 11));
}

/// Laying a region on a smaller image cuts it off and changes nothing else —
/// for a polyline, whose crossings are stepped down from row 0 whatever part
/// of the image is asked for, as much as for the shapes worked out per row.
#[test]
fn a_smaller_image_cuts_spans_off_and_changes_nothing_else() {
    let shapes = [
        Roi::polyline(vec![(3, 50), (40, 7), (61, 44), (12, 60)], 5).expect("a line"),
        polygon(&[(5, 5), (60, 9), (30, 62), (50, 30)]),
        Roi::ellipse(-5, 10, 70, 41).expect("an ellipse"),
        Roi::points(vec![(1, 1), (40, 40), (63, 63)]).expect("points"),
    ];
    for roi in shapes {
        let whole = roi.spans(64, 64);
        let cut = roi.spans(37, 29);
        let expect: Vec<usize> = whole
            .indices()
            .map(|i| (i % 64, i / 64))
            .filter(|&(x, y)| x < 37 && y < 29)
            .map(|(x, y)| y * 37 + x)
            .collect();
        assert_eq!(cut.indices().collect::<Vec<_>>(), expect, "{roi:?}");
    }
}

/// `Roi::contains` works a single pixel out on its own — every shape but a
/// polyline by its own test, without the spans — and must agree with the
/// spans for every pixel and every shape.
#[test]
fn contains_agrees_with_the_spans() {
    let shapes = [
        Roi::polyline(vec![(3, 30), (20, 7), (31, 24)], 4).expect("a line"),
        Roi::polyline(vec![(-3, -2), (12, 6)], 2).expect("a line"),
        polygon(&[(5, 5), (30, 9), (18, 31), (25, 15)]),
        // Self-intersecting, with edges at 45 degrees and horizontal ones.
        polygon(&[(2, 2), (20, 20), (20, 2), (2, 20)]),
        polygon(&[
            (0, 0),
            (12, 0),
            (12, 6),
            (8, 6),
            (8, 2),
            (4, 2),
            (4, 6),
            (0, 6),
        ]),
        polygon(&[(-5, -3), (10, -2), (8, 9), (-4, 12)]),
        polygon(&[(0, 0), (5, 0), (10, 0)]),
        Roi::ellipse(2, 3, 25, 17).expect("an ellipse"),
        Roi::ellipse(-7, 20, 16, 30).expect("an ellipse"),
        Roi::ellipse(30, 0, 2, 32).expect("an ellipse"),
        Roi::rect(-2, 4, 9, 30).expect("a rectangle"),
        Roi::points(vec![(1, 1), (20, 20), (31, 0), (40, 3), (-1, 5)]).expect("points"),
    ];
    for roi in shapes {
        let spans = roi.spans(32, 32);
        for y in 0..32 {
            for x in 0..32 {
                assert_eq!(
                    roi.contains(x, y),
                    spans.contains(x, y),
                    "{roi:?} ({x}, {y})"
                );
            }
        }
    }
}

// --------------------------------------------------------------- the spans

#[test]
fn spans_are_sorted_disjoint_and_counted() {
    let roi = polygon(&[
        (0, 0),
        (12, 0),
        (12, 6),
        (8, 6),
        (8, 2),
        (4, 2),
        (4, 6),
        (0, 6),
    ]);
    let spans = roi.spans(16, 8);
    // Rows 0 and 1 whole; rows 2 to 5 split by the notch.
    assert_eq!(spans.pixel_count(), 2 * 12 + 4 * 8);
    for w in spans.spans().windows(2) {
        assert!(
            (w[0].y, w[0].x1) < (w[1].y, w[1].x0),
            "{:?} then {:?}",
            w[0],
            w[1]
        );
    }
    assert!(spans.spans().iter().all(|s| !s.is_empty()));
    assert_eq!(spans.bounds(), Some((0, 0, 12, 6)));
    assert!(spans.contains(0, 2) && !spans.contains(4, 2) && spans.contains(8, 2));
    assert_eq!((spans.width(), spans.height()), (16, 8));
}

#[test]
fn a_region_off_the_image_has_no_spans() {
    let spans = Roi::rect(20, 20, 4, 4).expect("a rectangle").spans(8, 8);
    assert!(spans.is_empty());
    assert_eq!(spans.bounds(), None);
    assert_eq!(spans.pixel_count(), 0);
    assert_eq!(spans.indices().count(), 0);
}

/// Java's `Math.round` inside the `int` range, saturating past it.
#[test]
fn rounding_takes_halves_up_and_saturates() {
    assert_eq!(round_half_up(2.5), 3);
    assert_eq!(round_half_up(-2.5), -2);
    assert_eq!(round_half_up(-2.5000001), -3);
    assert_eq!(round_half_up(0.49999999999999994), 0);
    assert_eq!(round_half_up(f64::NAN), 0);
    // Where Java's narrowing to `int` wraps to -2^31.
    assert_eq!(round_half_up(2_147_483_648.0), 2_147_483_648);
    assert_eq!(round_half_up(1e300), 1 << 40);
    assert_eq!(round_half_up(-1e300), -(1 << 40));
    assert_eq!(truncate_half_up(-0.7), 0);
    assert_eq!(truncate_half_up(2_147_483_648.0), 2_147_483_648);
    assert_eq!(truncate_half_up(f64::NAN), 0);
}

/// A stroke reaching near the end of the `i32` range stays where it is. Its
/// far end rounds, in `f32`, to 2^31 and past, where Java's `int` would wrap
/// the row to -2^31: the stroke would then run from the top of the coordinate
/// range down to its start and cover exactly the wrong rows.
#[test]
fn a_stroke_near_the_end_of_the_coordinate_range_stays_where_it_is() {
    let down = |y1: i32, w: u32| {
        Roi::polyline(vec![(5, 10), (5, y1)], w)
            .expect("a line")
            .spans(16, 16)
    };
    let near = down(1000, 1);
    assert_eq!(near.spans().first().map(|s| s.y), Some(10));
    assert_eq!(down(i32::MAX - 10, 1), near);
    assert_eq!(down(i32::MAX, 1), near);
    assert_eq!(down(i32::MAX, 9), down(1000, 9));
    // From the top of the range down through the image, and back up: the
    // whole column, as a line from just above the image covers it.
    let column = |y0: i32| {
        Roi::polyline(vec![(5, y0), (5, i32::MAX - 1)], 1)
            .expect("a line")
            .spans(20, 20)
    };
    assert_eq!(column(0).pixel_count(), 20);
    assert_eq!(column(i32::MIN), column(-1000));
    assert_eq!(column(i32::MIN).pixel_count(), 20);
    // Along a row near the end of the range in x, on the other axis.
    let across = |x1: i32| {
        Roi::polyline(vec![(3, 4), (x1, 4)], 3)
            .expect("a line")
            .spans(16, 16)
    };
    assert_eq!(across(i32::MAX), across(1000));
    // At an angle, where the band's corners spread past the end of the range.
    let slant = |far: i32| {
        Roi::polyline(vec![(2, 2), (far, far)], 50)
            .expect("a line")
            .spans(16, 16)
    };
    assert_eq!(slant(i32::MAX - 3), slant(1 << 20));
}

/// A width past `MAX_LINE_WIDTH` is that width, where the `f32` ImageJ keeps a
/// width in can still count it; a stroke that wide covers a band across any
/// image, rather than nothing.
#[test]
fn a_width_past_the_widest_is_the_widest() {
    let wide = |w: u32| Roi::polyline(vec![(10, 10), (12, 10)], w).expect("a line");
    assert_eq!(
        wide(u32::MAX).shape(),
        Shape::Polyline {
            width: Roi::MAX_LINE_WIDTH
        }
    );
    // A horizontal line from corner 10 to corner 12, half a pixel past each
    // end, covers columns 10 to 12 of every row, as a horizontal line does
    // (see `a_horizontal_polyline_covers_its_band`).
    let spans = wide(u32::MAX).spans(20, 20);
    let rows: Vec<Span> = (0..20).map(|y| Span { y, x0: 10, x1: 13 }).collect();
    assert_eq!(spans.spans(), rows.as_slice());
    assert_eq!(wide(Roi::MAX_LINE_WIDTH).spans(20, 20), spans);
    // At an angle the band still covers what a band merely wider than the
    // image does: the pixels between the two caps.
    let slant = |w: u32| {
        Roi::polyline(vec![(10, 10), (12, 13)], w)
            .expect("a line")
            .spans(20, 20)
    };
    assert_eq!(slant(2_000_000_000), slant(1_000));
    assert!(!slant(2_000_000_000).is_empty());
}

/// What `RowSpans` says of moving a region, held to: a polyline's stroke is
/// computed in ImageJ's `f32` steps from the image's origin, so moved by whole
/// pixels it can cover a few other pixels, where a polygon through the same
/// vertices covers the same ones moved. So a region is laid on the whole
/// image and its spans offset, never moved into a crop's coordinates. Should
/// this start failing because the polyline came out the same, the docs of
/// `RowSpans` and `Roi::spans` can drop the warning.
#[test]
fn a_polyline_moved_by_whole_pixels_can_cover_other_pixels() {
    let v = [(60, 118), (109, 63), (38, 119), (29, 49), (104, 89)];
    let (dx, dy) = (364, 608);
    let moved: Vec<(i32, i32)> = v.iter().map(|&(x, y)| (x + dx, y + dy)).collect();
    let (w, h) = (512, 768);
    let here = Roi::polyline(v.to_vec(), 1).expect("a line").spans(w, h);
    let there = Roi::polyline(moved.clone(), 1).expect("a line").spans(w, h);
    assert_eq!((here.pixel_count(), there.pixel_count()), (311, 307));

    let shifted = |s: &RowSpans| -> Vec<Span> {
        s.spans()
            .iter()
            .map(|s| Span {
                y: s.y + dy as u32,
                x0: s.x0 + dx as u32,
                x1: s.x1 + dx as u32,
            })
            .collect()
    };
    let here = polygon(&v).spans(w, h);
    let there = polygon(&moved).spans(w, h);
    assert!(here.pixel_count() > 0);
    assert_eq!(shifted(&here), there.spans());
}
