//! Which pixels a region covers on an image, as runs along its rows.
//!
//! A region's shape is applied here once, row by row, and everything that
//! reads through the region afterwards walks runs of contiguous samples: a
//! mean over an ellipse is a few hundred slices summed, not a containment test
//! per pixel per plane. The rules are the ones the [`selection`](crate::selection)
//! module states, and these are the only implementation of them.

use crate::selection::{Roi, Shape, Vertex};

/// A run of pixels on one row: columns `x0..x1` of row `y`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Span {
    pub y: u32,
    pub x0: u32,
    pub x1: u32,
}

impl Span {
    /// Pixels in the run.
    pub fn len(&self) -> u32 {
        self.x1 - self.x0
    }

    /// Never true of a span [`RowSpans`] holds.
    pub fn is_empty(&self) -> bool {
        self.x1 <= self.x0
    }
}

/// A region laid on a `width`x`height` image: the pixels it covers there, as
/// [`Span`]s in row-major order.
///
/// The spans are sorted by row and then by column, none is empty, and two on
/// the same row neither overlap nor touch — so each pixel is in at most one,
/// and the number of pixels is the sum of their lengths. Everything outside
/// the image is cut off. A region may cover no pixel at all — one off the
/// image, or a polygon too thin to hold a pixel centre — so code reading
/// through one has to expect no spans.
///
/// Lay a region on the whole image, and read part of it by offsetting the
/// spans (as [`RegionStats::add_box`](crate::RegionStats::add_box) does);
/// never move the region into a crop's coordinates instead. A polyline's
/// stroke is ImageJ's, computed in its `f32` steps from the image's origin, so
/// the same polyline moved by whole pixels can cover a few pixels more or
/// fewer — as it would in ImageJ. Rectangles, ellipses, polygons and points
/// move without changing.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct RowSpans {
    width: u32,
    height: u32,
    spans: Vec<Span>,
}

impl RowSpans {
    /// The pixels `roi` covers on a `width`x`height` image.
    pub fn new(roi: &Roi, width: u32, height: u32) -> RowSpans {
        let mut spans = Vec::new();
        let whole = Clip {
            x0: 0,
            y0: 0,
            x1: width as i64,
            y1: height as i64,
        };
        rasterize(roi, whole, &mut spans);
        RowSpans {
            width,
            height,
            spans,
        }
    }

    /// The width of the image the region was laid on.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The height of the image the region was laid on.
    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn spans(&self) -> &[Span] {
        &self.spans
    }

    /// Whether the region covers no pixel of the image.
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// How many pixels the region covers.
    ///
    /// Counted rather than computed: `pi*rx*ry` is the area of the continuous
    /// ellipse, and the number of pixel centres inside it is a different — and,
    /// for a small region, quite different — number. Anything averaging over a
    /// region has to divide by what it summed.
    pub fn pixel_count(&self) -> u64 {
        self.spans.iter().map(|s| s.len() as u64).sum()
    }

    /// The tight box of what is covered, as its top-left pixel and its extent:
    /// the rectangle a region read has to fetch. `None` when nothing is.
    pub fn bounds(&self) -> Option<(u32, u32, u32, u32)> {
        let first = self.spans.first()?;
        let last = self.spans.last()?;
        let x0 = self.spans.iter().map(|s| s.x0).min()?;
        let x1 = self.spans.iter().map(|s| s.x1).max()?;
        Some((x0, first.y, x1 - x0, last.y - first.y + 1))
    }

    /// Whether the pixel at `(x, y)` is covered.
    pub fn contains(&self, x: u32, y: u32) -> bool {
        let i = self.spans.partition_point(|s| (s.y, s.x1) <= (y, x));
        self.spans.get(i).is_some_and(|s| s.y == y && s.x0 <= x)
    }

    /// The covered pixels as indices into the row-major, `width`-wide plane, in
    /// order.
    pub fn indices(&self) -> impl Iterator<Item = usize> + '_ {
        let width = self.width as usize;
        self.spans.iter().flat_map(move |s| {
            let row = s.y as usize * width;
            row + s.x0 as usize..row + s.x1 as usize
        })
    }
}

/// Whether `roi` covers pixel `(x, y)`, worked out for that pixel alone.
///
/// Without allocating for every shape but a polyline, whose stroke has to be
/// built and stepped down to row `y` to answer for one pixel of it.
pub(crate) fn covers(roi: &Roi, x: u32, y: u32) -> bool {
    let (px, py) = (x as i64, y as i64);
    let b = roi.bounds();
    let in_box = || px >= b.x0 as i64 && px < b.x1 as i64 && py >= b.y0 as i64 && py < b.y1 as i64;
    match roi.shape() {
        Shape::Rect => in_box(),
        Shape::Ellipse => in_box() && EllipseRule::of(roi).inside(px, py),
        Shape::Points => roi
            .vertices()
            .iter()
            .any(|&(vx, vy)| vx as i64 == px && vy as i64 == py),
        Shape::Polygon => {
            // Inside when an odd number of the row's crossings are at or left
            // of the pixel: the runs `polygon` pairs the sorted crossings into.
            let v = roi.vertices();
            let mut inside = false;
            for i in 0..v.len() {
                if let Some(e) = Edge::between(v[i], v[(i + 1) % v.len()]) {
                    if e.y1 <= py && py < e.y2 && e.crossing(py) <= px {
                        inside = !inside;
                    }
                }
            }
            inside
        }
        Shape::Polyline { .. } => {
            let mut spans = Vec::new();
            let one = Clip {
                x0: px,
                y0: py,
                x1: px + 1,
                y1: py + 1,
            };
            rasterize(roi, one, &mut spans);
            !spans.is_empty()
        }
    }
}

/// The pixels to produce spans for: columns `x0..x1` of rows `y0..y1`.
#[derive(Clone, Copy)]
struct Clip {
    x0: i64,
    y0: i64,
    x1: i64,
    y1: i64,
}

/// Appends the spans of `roi` inside `clip` to `out`, in order and merged.
fn rasterize(roi: &Roi, clip: Clip, out: &mut Vec<Span>) {
    if clip.x0 >= clip.x1 || clip.y0 >= clip.y1 {
        return;
    }
    match roi.shape() {
        Shape::Rect => rect(roi, clip, out),
        Shape::Ellipse => ellipse(roi, clip, out),
        Shape::Polygon => polygon(roi.vertices(), clip, out),
        Shape::Polyline { width } => polyline(roi.vertices(), width, clip, out),
        Shape::Points => points(roi.vertices(), clip, out),
    }
}

/// Appends columns `x0..x1` of row `y`, cut to `clip`, joining it to the
/// previous span when they meet. Spans of a row must come in column order.
fn push(out: &mut Vec<Span>, clip: Clip, y: i64, x0: i64, x1: i64) {
    let (x0, x1) = (x0.max(clip.x0), x1.min(clip.x1));
    if x0 >= x1 || y < clip.y0 || y >= clip.y1 {
        return;
    }
    let (y, x0, x1) = (y as u32, x0 as u32, x1 as u32);
    if let Some(last) = out.last_mut() {
        if last.y == y && last.x1 >= x0 {
            last.x1 = last.x1.max(x1);
            return;
        }
    }
    out.push(Span { y, x0, x1 });
}

fn rect(roi: &Roi, clip: Clip, out: &mut Vec<Span>) {
    let b = roi.bounds();
    let y0 = (b.y0 as i64).max(clip.y0);
    let y1 = (b.y1 as i64).min(clip.y1);
    for y in y0..y1 {
        push(out, clip, y, b.x0 as i64, b.x1 as i64);
    }
}

/// A pixel is inside when its centre is inside the ellipse inscribed in the
/// box, tested in exactly this arithmetic: the same expression, evaluated the
/// same way, as the per-pixel test this replaced, so no selection changed
/// which pixels it covers.
///
/// Along a row that test can only change once on each side of the centre
/// (each step is a correctly rounded operation of a distance that grows), and
/// it is mirror-symmetric about the centre (the distances are exact half
/// integers), so a row is one run: its left end is found from the square root
/// and confirmed with the test, and its right end is the left end's mirror.
fn ellipse(roi: &Roi, clip: Clip, out: &mut Vec<Span>) {
    let b = roi.bounds();
    let e = EllipseRule::of(roi);
    let (cx, rx) = (e.cx, e.rx);
    // Columns `px` and `twice_centre - 1 - px` are mirror images.
    let twice_centre = 2 * b.x0 as i64 + b.width() as i64;
    let middle = (twice_centre - 1).div_euclid(2);
    let y0 = (b.y0 as i64).max(clip.y0);
    let y1 = (b.y1 as i64).min(clip.y1);
    for y in y0..y1 {
        let dyy = e.dyy(y);
        let inside = |px: i64| e.inside_row(px, dyy);
        if !inside(middle) {
            continue;
        }
        let half = rx * (1.0 - dyy).max(0.0).sqrt();
        let guess = (cx - half - 0.5).ceil();
        let mut left = if guess.is_finite() {
            (guess as i64).clamp(b.x0 as i64, middle)
        } else {
            b.x0 as i64
        };
        if inside(left) {
            while left > b.x0 as i64 && inside(left - 1) {
                left -= 1;
            }
        } else {
            while !inside(left) {
                left += 1;
            }
        }
        push(out, clip, y, left, twice_centre - left);
    }
}

/// The ellipse inscribed in a box, and its test for a pixel: the centre
/// inside, in one fixed arithmetic that the spans and the single-pixel test
/// both evaluate.
struct EllipseRule {
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
}

impl EllipseRule {
    fn of(roi: &Roi) -> EllipseRule {
        let (bx, by, w, h) = roi.box_f64();
        let (rx, ry) = (w / 2.0, h / 2.0);
        EllipseRule {
            cx: bx + rx,
            cy: by + ry,
            rx,
            ry,
        }
    }

    /// The squared, scaled distance of row `y`'s centres from the middle row.
    fn dyy(&self, y: i64) -> f64 {
        let dy = (y as f64 + 0.5 - self.cy) / self.ry;
        dy * dy
    }

    /// Whether pixel `px` of the row whose [`dyy`](Self::dyy) this is is in.
    fn inside_row(&self, px: i64, dyy: f64) -> bool {
        let dx = (px as f64 + 0.5 - self.cx) / self.rx;
        dx * dx + dyy <= 1.0
    }

    fn inside(&self, px: i64, py: i64) -> bool {
        self.inside_row(px, self.dyy(py))
    }
}

/// An edge of an integer polygon, `y1 < y2`.
#[derive(Clone, Copy)]
struct Edge {
    x1: i64,
    y1: i64,
    y2: i64,
    dx: i64,
    dy: i64,
}

impl Edge {
    /// The edge from `a` to `b`, or `None` for a horizontal one, which no
    /// row of centres crosses.
    fn between(a: Vertex, b: Vertex) -> Option<Edge> {
        let (mut p, mut q) = ((a.0 as i64, a.1 as i64), (b.0 as i64, b.1 as i64));
        if p.1 == q.1 {
            return None;
        }
        if p.1 > q.1 {
            std::mem::swap(&mut p, &mut q);
        }
        Some(Edge {
            x1: p.0,
            y1: p.1,
            y2: q.1,
            dx: q.0 - p.0,
            dy: q.1 - p.1,
        })
    }

    /// The first pixel of row `y` whose centre is right of where the edge
    /// crosses the row: `floor(xc + 0.5)`, `xc = x1 + (y + 0.5 - y1) * dx /
    /// dy`, in integers.
    fn crossing(&self, y: i64) -> i64 {
        let num = (2 * self.x1 as i128 + 1) * self.dy as i128
            + (2 * (y - self.y1) as i128 + 1) * self.dx as i128;
        num.div_euclid(2 * self.dy as i128) as i64
    }
}

/// Even-odd, by pixel centre, in exact integer arithmetic.
///
/// Row `y` is the horizontal line through its pixel centres, `y + 0.5`; an
/// edge crosses it when `y1 <= y < y2`, which no vertex can be on (vertices
/// are whole numbers). A crossing at `xc` makes pixel `floor(xc + 0.5)` the
/// first one whose centre is right of it, and the crossings, sorted, pair up
/// into the runs inside. A centre exactly on a crossing is thereby outside a
/// run's left end and inside its right end — ImageJ's `PolygonFiller` rule,
/// which ImageJ gets by nudging each crossing right by 1e-8. Here it is exact,
/// so it holds for a polygon of any size, where ImageJ's floating point would
/// eventually drift past its nudge.
fn polygon(vertices: &[Vertex], clip: Clip, out: &mut Vec<Span>) {
    let n = vertices.len();
    let mut edges: Vec<Edge> = (0..n)
        .filter_map(|i| Edge::between(vertices[i], vertices[(i + 1) % n]))
        .collect();
    if edges.is_empty() {
        return;
    }
    edges.sort_unstable_by_key(|e| e.y1);
    let top = edges[0].y1.max(clip.y0);
    let bottom = edges.iter().map(|e| e.y2).max().unwrap_or(0).min(clip.y1);
    let mut next = 0;
    let mut active: Vec<Edge> = Vec::new();
    let mut crossings: Vec<i64> = Vec::new();
    for y in top..bottom {
        while next < edges.len() && edges[next].y1 <= y {
            active.push(edges[next]);
            next += 1;
        }
        active.retain(|e| e.y2 > y);
        crossings.clear();
        crossings.extend(active.iter().map(|e| e.crossing(y)));
        crossings.sort_unstable();
        for &[x0, x1] in crossings.as_chunks::<2>().0 {
            push(out, clip, y, x0, x1);
        }
    }
}

fn points(vertices: &[Vertex], clip: Clip, out: &mut Vec<Span>) {
    let mut at: Vec<(i64, i64)> = vertices
        .iter()
        .map(|&(x, y)| (y as i64, x as i64))
        .filter(|&(y, x)| y >= clip.y0 && y < clip.y1 && x >= clip.x0 && x < clip.x1)
        .collect();
    at.sort_unstable();
    at.dedup();
    for (y, x) in at {
        push(out, clip, y, x, x + 1);
    }
}

/// A convex piece of a polyline's stroke: a segment's band or a bend's bevel.
struct Piece {
    x: [f32; 4],
    y: [f32; 4],
    n: usize,
}

/// The stroke, as ImageJ's `Roi.convertLineToArea` builds it (ImageJ 1.54p),
/// and filled piece by piece as its `PolygonFiller` fills each one.
///
/// Replayed operation for operation — the same `f64` and `f32` steps in the
/// same order, so the same roundings — because a stroke at an angle puts its
/// corners between pixel centres, often a rounding away from one, and only the
/// same arithmetic decides those pixels the same way.
///
/// ImageJ takes a line's whole coordinates as pixel centres, where the
/// contract has corners, so each vertex is handed to it half a pixel up and to
/// the left: the same place on the image. Its filler adds the half pixel back.
fn polyline(vertices: &[Vertex], width: u32, clip: Clip, out: &mut Vec<Span>) {
    let mut runs: Vec<Span> = Vec::new();
    let mut xs: Vec<f64> = Vec::new();
    for piece in stroke(vertices, width) {
        fill_piece(&piece, clip, &mut xs, &mut runs);
    }
    runs.sort_unstable_by_key(|s| (s.y, s.x0));
    for s in runs {
        push(out, clip, s.y as i64, s.x0 as i64, s.x1 as i64);
    }
}

/// The pieces of the stroke, in ImageJ's order and arithmetic.
fn stroke(vertices: &[Vertex], width: u32) -> Vec<Piece> {
    let p: Vec<(f32, f32)> = vertices
        .iter()
        .map(|&(x, y)| ((x as f64 - 0.5) as f32, (y as f64 - 0.5) as f32))
        .collect();
    let n = p.len();
    let radius = width.max(1) as f32 as f64 / 2.0;
    // The unit direction of segment `i`, from a float difference as ImageJ
    // takes it.
    let unit = |i: usize| {
        let dx = (p[i + 1].0 - p[i].0) as f64;
        let dy = (p[i + 1].1 - p[i].1) as f64;
        let len = (dx * dx + dy * dy).sqrt();
        (dx / len, dy / len)
    };
    let mut pieces = Vec::with_capacity(2 * n);
    let (mut dx, mut dy) = unit(0);
    let (mut dx_old, mut dy_old) = (dx, dy);
    // The line starts and ends half a pixel past its end vertices, so a
    // one-pixel line from one pixel's centre to another's covers both.
    let mut x_start = p[0].0 as f64 - 0.5 * dx;
    let mut y_start = p[0].1 as f64 - 0.5 * dy;
    for (i, &(px, py)) in p.iter().enumerate().skip(1) {
        let mut x_end = px as f64;
        let mut y_end = py as f64;
        if i == n - 1 {
            x_end += 0.5 * dx;
            y_end += 0.5 * dy;
        }
        pieces.push(Piece {
            x: [
                (x_start + radius * dy) as f32,
                (x_start - radius * dy) as f32,
                (x_end - radius * dy) as f32,
                (x_end + radius * dy) as f32,
            ],
            y: [
                (y_start - radius * dx) as f32,
                (y_start + radius * dx) as f32,
                (y_end + radius * dx) as f32,
                (y_end - radius * dx) as f32,
            ],
            n: 4,
        });
        if i > 1 {
            // The bevel closing the outside of the bend at the segment's
            // start, from its far corners to a point inside the bend.
            let right_turn = dx * dy_old > dx_old * dy;
            let mut x0 = x_start as f32;
            let mut y0 = y_start as f32;
            let (x1, y1, x2, y2);
            let lean_x = (0.5 * (radius * dy_old + radius * dy)) as f32;
            let lean_y = (0.5 * (radius * dx_old + radius * dx)) as f32;
            if right_turn {
                x1 = (x_start - radius * dy_old) as f32;
                y1 = (y_start + radius * dx_old) as f32;
                x2 = (x_start - radius * dy) as f32;
                y2 = (y_start + radius * dx) as f32;
                x0 += lean_x;
                y0 -= lean_y;
            } else {
                x1 = (x_start + radius * dy_old) as f32;
                y1 = (y_start - radius * dx_old) as f32;
                x2 = (x_start + radius * dy) as f32;
                y2 = (y_start - radius * dx) as f32;
                x0 -= lean_x;
                y0 += lean_y;
            }
            pieces.push(Piece {
                x: [x0, x1, x2, 0.0],
                y: [y0, y1, y2, 0.0],
                n: 3,
            });
        }
        dx_old = dx;
        dy_old = dy;
        x_start = x_end;
        y_start = y_end;
        if i < n - 1 {
            (dx, dy) = unit(i);
        }
    }
    pieces
}

/// An edge as ImageJ's float `PolygonFiller` keeps it: active on rows
/// `ey1..ey2`, crossing at `ex` on the current one.
struct FloatEdge {
    ey1: i64,
    ey2: i64,
    ex: f64,
    slope: f64,
}

/// How far from the origin a stroke's rows and columns are taken: past every
/// pixel an image (`u32` rows and columns) can have, and far enough inside
/// `i64` that no sum or difference of two such values overflows.
const LIMIT: f64 = (1u64 << 40) as f64;

/// `Math.round(double)`: the nearest whole number, halves rounded up — NaN, as
/// in Java, is 0 — and saturated at [`LIMIT`].
///
/// ImageJ narrows the `long` it returns to an `int`, and that wraps. ImageJ
/// never meets the wrap in practice: a stroke reaching that far is one it
/// could not allocate a mask for. Here a stroke lies in the image's
/// coordinates wherever its vertices put it, and a wrapped row would land a
/// stroke ending near 2^31 on the far side of the coordinate range, covering
/// exactly the wrong rows. Saturating changes nothing inside the `int` range.
fn round_half_up(v: f64) -> i64 {
    if v.is_nan() {
        return 0;
    }
    let f = v.floor();
    let r = if v - f >= 0.5 { f + 1.0 } else { f };
    r.clamp(-LIMIT, LIMIT) as i64
}

/// `(int)(v + 0.5)`: truncated toward zero, as Java's cast truncates, and
/// saturated at [`LIMIT`] rather than at Java's `int` range, for the reason
/// [`round_half_up`] gives. NaN is 0, as in Java.
fn truncate_half_up(v: f64) -> i64 {
    (v + 0.5).clamp(-LIMIT, LIMIT) as i64
}

/// One piece filled as `PolygonFiller.fillByteProcessorMask` fills it, its
/// runs appended to `runs` unsorted. ImageJ fills from image row 0, so the
/// crossings are stepped from there whatever `clip` asks for: a crossing is
/// the sum of its steps, and starting the sum elsewhere would round it
/// differently.
fn fill_piece(piece: &Piece, clip: Clip, xs: &mut Vec<f64>, runs: &mut Vec<Span>) {
    let n = piece.n;
    let mut edges: Vec<FloatEdge> = Vec::with_capacity(n);
    for i in 0..n {
        let j = if i == n - 1 { 0 } else { i + 1 };
        let (mut y1, mut y2) = (piece.y[i] as f64 + 0.5, piece.y[j] as f64 + 0.5);
        let (mut x1, mut x2) = (piece.x[i] as f64 + 0.5, piece.x[j] as f64 + 0.5);
        let (mut iy1, mut iy2) = (round_half_up(y1), round_half_up(y2));
        if iy1 == iy2 || (iy1 <= 0 && iy2 <= 0) {
            continue;
        }
        if iy1 > iy2 {
            std::mem::swap(&mut iy1, &mut iy2);
            std::mem::swap(&mut y1, &mut y2);
            std::mem::swap(&mut x1, &mut x2);
        }
        let slope = (x2 - x1) / (y2 - y1);
        edges.push(FloatEdge {
            ey1: iy1,
            ey2: iy2,
            ex: x1 + (iy1 as f64 - y1 + 0.5) * slope + 1.0e-8,
            slope,
        });
    }
    let (Some(y_min), Some(y_max)) = (
        edges.iter().map(|e| e.ey1).min(),
        edges.iter().map(|e| e.ey2).max(),
    ) else {
        return;
    };
    let start = y_min.max(0);
    for e in edges.iter_mut() {
        if e.ey1 < start && e.ey2 >= start {
            e.ex += e.slope * (start - e.ey1) as f64;
        }
    }
    let end = clip.y1.min(y_max + 1);
    for y in start..end {
        xs.clear();
        xs.extend(
            edges
                .iter()
                .filter(|e| e.ey1 <= y && y < e.ey2)
                .map(|e| e.ex),
        );
        if y >= clip.y0 {
            xs.sort_unstable_by(f64::total_cmp);
            for &[a, b] in xs.as_chunks::<2>().0 {
                let x0 = truncate_half_up(a).max(clip.x0);
                let x1 = truncate_half_up(b).min(clip.x1);
                if x0 < x1 {
                    runs.push(Span {
                        y: y as u32,
                        x0: x0 as u32,
                        x1: x1 as u32,
                    });
                }
            }
        }
        for e in edges.iter_mut() {
            if e.ey1 <= y && y < e.ey2 {
                e.ex += e.slope;
            }
        }
    }
}

#[cfg(test)]
#[path = "spans_tests.rs"]
mod tests;
