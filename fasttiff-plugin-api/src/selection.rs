//! Regions a user drew on the picture.
//!
//! The host owns the drawing — a plugin cannot draw, and that is not going to
//! change — but the *shape* has to be a type both sides name, or the host and
//! the plugin would each have their own idea of which pixels an ellipse covers
//! and quietly disagree. So the geometry lives here, in the contract, and is
//! the same arithmetic wherever it runs: [`Roi`] says what was drawn, and
//! [`RowSpans`] says which pixels that is.
//!
//! # Why pixels, and why integers
//!
//! A selection is over samples. Half a pixel is not something the data has, and
//! a region whose edge fell between samples would measure differently depending
//! on how it was rounded later. The interface snaps a drag to this grid, so what
//! is drawn is exactly what is measured.
//!
//! Every coordinate is therefore a whole number, and every vertex is a pixel
//! **corner**: `(x, y)` is the top-left corner of pixel `(x, y)`, so pixel
//! `(x, y)` spans `x..x + 1` and `y..y + 1` and its centre is at
//! `(x + 0.5, y + 0.5)`. A rectangle from `(2, 3)` to `(6, 5)` covers columns 2
//! to 5 of rows 3 and 4 — the same convention ImageJ uses for its polygons.
//!
//! # Which pixels a shape covers
//!
//! ImageJ's rules, so a measurement here and the same selection measured in
//! ImageJ count the same pixels:
//!
//! * A pixel is inside an area — a rectangle, an ellipse, a polygon — when its
//!   **centre** is. A pixel is a sample, not an area, and a rule that weighted
//!   partial coverage would be inventing a value the detector never produced.
//! * A polygon is filled **even-odd**: where its outline crosses itself, the
//!   part enclosed twice is outside, as ImageJ fills one.
//! * A centre exactly on a polygon's edge is inside when the edge is on the
//!   polygon's right or bottom, and outside when it is on its left or top — so
//!   two polygons sharing an edge share none of its pixels, and none is lost.
//! * A **point** covers the one pixel whose corner it is.
//! * A **polyline** of width `w` covers its stroke: a band `w` wide along every
//!   segment, half a pixel past each end, with the outside of every bend
//!   bevelled — the area ImageJ's *Edit › Selection › Line to Area* makes of
//!   one of its polyline selections. A polyline's corners land between pixel
//!   centres wherever it runs at an angle, so this one is computed in floating
//!   point, the way ImageJ computes it, step for step, which is what makes the
//!   two agree on every pixel, with two exceptions:
//!   * A vertex repeating the one before it is dropped here. ImageJ keeps it,
//!     takes a direction from a segment of no length, and loses the end cap
//!     or the bevel at that vertex.
//!   * The rule is ImageJ's for its *polyline* type. ImageJ turns a
//!     *straight-line* selection into an area another way (a rotated
//!     rectangle, with no half pixel past the ends, its ties broken on the
//!     other side of the band), so a two-vertex polyline here covers other
//!     pixels than an ImageJ straight line through the same points. Reading
//!     ImageJ's straight lines as regions needs a rule of their own.
//!
//! A region these rules give no pixel is still a region: one off the image,
//! a polygon whose vertices are in a line, or one too thin to hold a pixel
//! centre. The constructors refuse only what is not a shape at all, so code
//! reading through a region has to expect it to cover nothing.

use std::sync::Arc;

use crate::spans::RowSpans;

/// A vertex: a pixel corner, `(x, y)` being the top-left corner of pixel
/// `(x, y)`. Signed, because a region may reach past the image's top or left.
pub type Vertex = (i32, i32);

/// What a region is shaped like.
///
/// A rectangle and an ellipse are defined by their [`Bounds`]; the others by
/// their [`Roi::vertices`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Shape {
    Rect,
    /// The ellipse inscribed in the region's bounds.
    Ellipse,
    /// A closed outline through the vertices, filled even-odd.
    Polygon,
    /// An open line through the vertices, `width` pixels wide: from 1 to
    /// [`Roi::MAX_LINE_WIDTH`].
    Polyline {
        width: u32,
    },
    /// The pixels at the vertices.
    Points,
}

impl Shape {
    /// What to call it in the tool's controls.
    pub fn label(self) -> &'static str {
        match self {
            Shape::Rect => "Rectangle",
            Shape::Ellipse => "Ellipse",
            Shape::Polygon => "Polygon",
            Shape::Polyline { .. } => "Polyline",
            Shape::Points => "Points",
        }
    }
}

/// A box in pixel corners: it covers columns `x0..x1` of rows `y0..y1`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Bounds {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
}

impl Bounds {
    /// Columns covered.
    pub fn width(&self) -> u32 {
        (self.x1 as i64 - self.x0 as i64).max(0) as u32
    }

    /// Rows covered.
    pub fn height(&self) -> u32 {
        (self.y1 as i64 - self.y0 as i64).max(0) as u32
    }

    /// The part inside a `width`x`height` image, as its top-left pixel and its
    /// extent, or `None` when no pixel of it is on the image.
    pub fn clip(&self, width: u32, height: u32) -> Option<(u32, u32, u32, u32)> {
        let x0 = (self.x0 as i64).clamp(0, width as i64);
        let x1 = (self.x1 as i64).clamp(0, width as i64);
        let y0 = (self.y0 as i64).clamp(0, height as i64);
        let y1 = (self.y1 as i64).clamp(0, height as i64);
        (x0 < x1 && y0 < y1).then(|| (x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32))
    }
}

/// A region of interest, in whole image pixels.
///
/// Built by the constructors, which refuse what is not a shape — a box of no
/// extent, a polygon of fewer than three vertices — but not every region that
/// covers no pixel (see the [module](self) docs). Cloning is cheap: the
/// vertices are shared, not copied, so a selection handed to every run of a
/// plugin costs one count each.
///
/// Which pixels it covers depends on the image it is laid on, because the image
/// cuts it off at its edges; [`Roi::spans`] answers that.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Roi {
    shape: Shape,
    bounds: Bounds,
    vertices: Arc<[Vertex]>,
}

impl Roi {
    /// The widest polyline, 2^24 pixels. ImageJ holds a line's width as an
    /// `f32`, which counts whole pixels only that far, and the stroke is
    /// worked out from it. A band reaching 8 million pixels to either side of
    /// its line is wider than images get.
    pub const MAX_LINE_WIDTH: u32 = 1 << 24;

    /// A `w`x`h` rectangle with its top-left pixel at `(x, y)`; `None` for a
    /// zero extent, or one reaching past the `i32` coordinate range.
    pub fn rect(x: i32, y: i32, w: u32, h: u32) -> Option<Roi> {
        Roi::boxed(Shape::Rect, x, y, w, h)
    }

    /// The ellipse inscribed in the `w`x`h` box at `(x, y)`, refused as
    /// [`Roi::rect`] refuses one.
    pub fn ellipse(x: i32, y: i32, w: u32, h: u32) -> Option<Roi> {
        Roi::boxed(Shape::Ellipse, x, y, w, h)
    }

    fn boxed(shape: Shape, x: i32, y: i32, w: u32, h: u32) -> Option<Roi> {
        if w == 0 || h == 0 {
            return None;
        }
        let x1 = i32::try_from(x as i64 + w as i64).ok()?;
        let y1 = i32::try_from(y as i64 + h as i64).ok()?;
        Some(Roi {
            shape,
            bounds: Bounds {
                x0: x,
                y0: y,
                x1,
                y1,
            },
            vertices: Arc::new([]),
        })
    }

    /// A rectangle from two corners in any order, clamped to a
    /// `width`x`height` image.
    ///
    /// Takes corners rather than an origin and a size because that is what a
    /// drag produces, and normalising here means no caller has to think about a
    /// drag that went up and to the left. Clamping happens before the extent is
    /// worked out, so a drag that wandered off the image keeps the part that did
    /// not rather than being refused whole.
    ///
    /// `None` when nothing is left — a click rather than a drag, or a drag
    /// entirely outside the image.
    pub fn from_corners(a: (i64, i64), b: (i64, i64), width: u32, height: u32) -> Option<Roi> {
        let (w, h) = (
            width.min(i32::MAX as u32) as i64,
            height.min(i32::MAX as u32) as i64,
        );
        let x0 = a.0.min(b.0).clamp(0, w);
        let x1 = a.0.max(b.0).clamp(0, w);
        let y0 = a.1.min(b.1).clamp(0, h);
        let y1 = a.1.max(b.1).clamp(0, h);
        Roi::rect(x0 as i32, y0 as i32, (x1 - x0) as u32, (y1 - y0) as u32)
    }

    /// A polygon through `vertices`, closed back to the first.
    ///
    /// `None` with fewer than three: two points enclose nothing. Three or
    /// more can enclose no pixel centre either — vertices in a line, or a
    /// sliver between two centres — and such a polygon is built, and covers
    /// nothing, as ImageJ's does.
    pub fn polygon(vertices: impl Into<Arc<[Vertex]>>) -> Option<Roi> {
        let vertices = vertices.into();
        if vertices.len() < 3 {
            return None;
        }
        let bounds = extent(&vertices, 0, 0);
        Some(Roi {
            shape: Shape::Polygon,
            bounds,
            vertices,
        })
    }

    /// A polyline through `vertices`, `width` pixels wide. 0 is taken as 1,
    /// the narrowest line there is, as ImageJ takes it, and a width past
    /// [`MAX_LINE_WIDTH`](Self::MAX_LINE_WIDTH) as that.
    ///
    /// A vertex repeating the one before it is dropped: it starts a segment of
    /// no length, which has no direction to draw a band across. ImageJ keeps
    /// it and, from the direction it cannot work out, loses the end cap or the
    /// bevel at that vertex; this is where a polyline knowingly covers other
    /// pixels than ImageJ's. `None` when fewer than two vertices are left.
    ///
    /// This is the stroke ImageJ makes of its *polyline* selections. An
    /// ImageJ *straight-line* selection is turned into an area another way,
    /// so it is not this polyline's two vertices.
    pub fn polyline(vertices: impl Into<Arc<[Vertex]>>, width: u32) -> Option<Roi> {
        let mut vertices = vertices.into();
        if vertices.windows(2).any(|w| w[0] == w[1]) {
            let mut kept: Vec<Vertex> = Vec::with_capacity(vertices.len());
            for &v in vertices.iter() {
                if kept.last() != Some(&v) {
                    kept.push(v);
                }
            }
            vertices = kept.into();
        }
        if vertices.len() < 2 {
            return None;
        }
        let width = width.clamp(1, Roi::MAX_LINE_WIDTH);
        // How far past a vertex a pixel of the stroke can be: half the width
        // across it, half a pixel along it at an end, the pixel's own extent,
        // and one more for the rounding the stroke is computed with.
        let reach = (width as i64 + 1) / 2 + 2;
        let bounds = extent(&vertices, reach, reach);
        Some(Roi {
            shape: Shape::Polyline { width },
            bounds,
            vertices,
        })
    }

    /// The pixels at `points`, each covering the pixel whose corner it is.
    ///
    /// A point given twice is kept twice — a count of marks is the user's —
    /// but covers its pixel once. `None` for no points.
    pub fn points(points: impl Into<Arc<[Vertex]>>) -> Option<Roi> {
        let vertices = points.into();
        if vertices.is_empty() {
            return None;
        }
        let mut bounds = extent(&vertices, 0, 0);
        bounds.x1 = bounds.x1.saturating_add(1);
        bounds.y1 = bounds.y1.saturating_add(1);
        Some(Roi {
            shape: Shape::Points,
            bounds,
            vertices,
        })
    }

    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// A box no pixel of the region is outside.
    ///
    /// The region's own box for a rectangle or an ellipse, the vertices' for a
    /// polygon, and around a polyline enough room for its stroke — a few
    /// pixels more than it covers on every side, so not the box to crop to or
    /// to read. [`RowSpans::bounds`] is the tight box of what is covered on a
    /// particular image.
    pub fn bounds(&self) -> Bounds {
        self.bounds
    }

    /// The vertices of a polygon or a polyline, or the points; empty for a
    /// rectangle and an ellipse, which their bounds define.
    pub fn vertices(&self) -> &[Vertex] {
        &self.vertices
    }

    /// The rectangle of this region's [`bounds`](Roi::bounds).
    pub fn bounding_rect(&self) -> Roi {
        Roi {
            shape: Shape::Rect,
            bounds: self.bounds,
            vertices: Arc::new([]),
        }
    }

    /// The ellipse inscribed in this region's [`bounds`](Roi::bounds) — what
    /// a drag is when the tool draws ellipses.
    pub fn inscribed_ellipse(&self) -> Roi {
        Roi {
            shape: Shape::Ellipse,
            bounds: self.bounds,
            vertices: Arc::new([]),
        }
    }

    /// The pixels this region covers on a `width`x`height` image.
    ///
    /// Worked out once by anything that will read many planes through the same
    /// region: applying the shape's rule per plane is the same answer computed
    /// a thousand times.
    ///
    /// Lay the region on the whole image, even to read part of it: offset the
    /// spans into the part, never the region. A polyline moved by whole
    /// pixels can cover slightly different pixels, as in ImageJ; see
    /// [`RowSpans`].
    pub fn spans(&self, width: u32, height: u32) -> RowSpans {
        RowSpans::new(self, width, height)
    }

    /// Whether the pixel at `(x, y)` is inside.
    ///
    /// A question about one pixel. Every shape but a polyline answers it in a
    /// pass over its vertices at most; a polyline builds its stroke and steps
    /// down to row `y` for each call. A loop over pixels asks
    /// [`spans`](Self::spans) once and then [`RowSpans::contains`] or
    /// [`RowSpans::indices`].
    pub fn contains(&self, x: u32, y: u32) -> bool {
        crate::spans::covers(self, x, y)
    }

    /// Indices into a row-major `width`-wide plane of `height` rows, for the
    /// pixels inside, in row-major order.
    pub fn indices(&self, width: u32, height: u32) -> Vec<usize> {
        self.spans(width, height).indices().collect()
    }

    /// The box, for a rectangle or an ellipse: `(x, y, w, h)` with `w` and `h`
    /// in `f64`, which the ellipse's arithmetic is in.
    pub(crate) fn box_f64(&self) -> (f64, f64, f64, f64) {
        let b = self.bounds;
        (
            b.x0 as f64,
            b.y0 as f64,
            b.width() as f64,
            b.height() as f64,
        )
    }
}

/// The box of `vertices` in corners, widened by `dx`/`dy` each side and kept in
/// the `i32` range.
fn extent(vertices: &[Vertex], dx: i64, dy: i64) -> Bounds {
    let (mut x0, mut y0, mut x1, mut y1) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
    for &(x, y) in vertices {
        x0 = x0.min(x as i64);
        y0 = y0.min(y as i64);
        x1 = x1.max(x as i64);
        y1 = y1.max(y as i64);
    }
    let fit = |v: i64| v.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    Bounds {
        x0: fit(x0 - dx),
        y0: fit(y0 - dy),
        x1: fit(x1 + dx),
        y1: fit(y1 + dy),
    }
}

#[cfg(test)]
#[path = "selection_tests.rs"]
mod tests;
