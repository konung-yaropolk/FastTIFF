//! Crop: keep a rectangle of every plane.
//!
//! No dialog. The first run has no selection, and asks the host for one
//! ([`Outcome::SelectRegion`]): the host shows the image in 2D, says in its
//! status line to drag a rectangle and press Enter, and runs this again with
//! the rectangle once Enter is pressed. That second run is the crop.
//!
//! # Only X and Y
//!
//! A crop is a rectangle of the picture, so it changes width and height and
//! nothing else. Every channel, slice and frame is cut the same way and kept:
//! a z-stack or a timelapse comes back as long as it went in, only smaller
//! across. The file's calibration comes too, since a pixel is as wide after a
//! crop as before.
//!
//! # A rectangle, whatever was drawn
//!
//! The host's tool can draw ellipses for a plot, and an image is rectangular,
//! so a crop keeps a selection's bounding box: a rectangle's or an ellipse's
//! own box, and for a polygon, a polyline or points the tight box of the
//! pixels it covers. Only the first selection counts: a crop has one answer.
//!
//! # The samples as they are
//!
//! A crop moves samples and computes none, so each plane is read in the
//! stack's own type ([`HostContextExt::read_plane_native_buf`]) and the
//! rectangle is cut from it at that width: a 16-bit sample is read once,
//! copied once into the cut and pushed, never widened to `f32` and rounded
//! back, and a signed one keeps its bits. The result is the stack's type.

use fasttiff_plugin_api::{
    HostContext, HostContextExt, ImageSpec, ImageStream, NativeBuf, Outcome, ParamDecl, Params,
    Plane, PlaneRef, Plugin, PluginError, PluginInfo, Roi, Shape, StreamTarget,
};

/// What the status line says while the rectangle is being drawn.
pub(crate) const PROMPT: &str =
    "Crop: drag a rectangle over the part to keep, then press Enter (Esc cancels)";

/// Keep a rectangle of every plane of whatever is loaded.
#[derive(Default)]
pub struct Crop;

impl Plugin for Crop {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.fasttiff.crop", "Crop")
            .menu_path("Image")
            .version(env!("CARGO_PKG_VERSION"))
            .author("FastTIFF")
            .description(
                "Keep a rectangle of the image: drag it on the picture and press Enter. \
                 Every channel, slice and frame is cropped the same way; only the width \
                 and height change.",
            )
    }

    fn params(&self, _host: &dyn HostContext) -> Vec<ParamDecl> {
        Vec::new()
    }

    fn run(
        &mut self,
        host: &mut dyn HostContext,
        _params: &Params,
    ) -> Result<Outcome, PluginError> {
        let info = host.image();
        if info.plane_len() == 0 {
            return Err(PluginError::unsupported("the stack has no pixels"));
        }
        let Some(roi) = host.selection().first().cloned() else {
            return Ok(Outcome::SelectRegion {
                prompt: PROMPT.to_string(),
            });
        };
        let (x0, y0, w, h) = bounds(&roi, info.width, info.height).ok_or_else(|| {
            let b = roi.bounds();
            PluginError::unsupported(match roi.shape() {
                Shape::Rect | Shape::Ellipse => format!(
                    "the rectangle ({} x {} at {}, {}) is not inside the {} x {} image",
                    b.width(),
                    b.height(),
                    b.x0,
                    b.y0,
                    info.width,
                    info.height
                ),
                _ => format!(
                    "the selection covers no pixel of the {} x {} image",
                    info.width, info.height
                ),
            })
        })?;

        let channels = info.channels.max(1);
        let slices = info.slices.max(1);
        let frames = info.frames.max(1);
        let n_planes = channels * slices * frames;
        let width = info.width as usize;

        // Every plane is kept, so the result is the stack's length: it is
        // handed over a plane at a time as it is cut, never held whole.
        let spec = ImageSpec {
            width: w as u32,
            height: h as u32,
            channels,
            slices,
            frames,
            pixel_type: info.pixel_type,
            channel_colors: Vec::new(),
            metadata: Some(host.stack_info().clone()),
            name: format!("{}-crop", host.stack_info().stem()),
        };
        let mut out = ImageStream::begin(host, spec)?;
        // The plane as read and the rectangle cut from it, each one buffer
        // kept for the run: sized at the first plane, written over after.
        let mut read = NativeBuf::new();
        let mut kept = Cuts::default();
        let mut done = 0usize;
        for t in 0..frames {
            for z in 0..slices {
                for c in 0..channels {
                    if !host.progress(done as f32 / n_planes as f32) {
                        return Ok(Outcome::Cancelled);
                    }
                    let plane = host.read_plane_native_buf(Plane::new(c, z, t), &mut read)?;
                    out.push(host, kept.cut(plane, width, (x0, y0, w, h)))?;
                    done += 1;
                }
            }
        }

        host.log(&format!("kept {w} x {h} pixels from ({x0}, {y0})"));
        out.finish(StreamTarget::NewDocument)
    }
}

/// The rectangle to keep, as `(x, y, width, height)` in pixels.
///
/// For a rectangle or an ellipse, its box; `None` when that does not fit a
/// `width` x `height` image. The host clamps what is dragged to the image, so
/// that is a selection made for a different image.
///
/// For a polygon, a polyline or points, the tight box of the pixels it covers
/// on the image; `None` when it covers none. Not [`Roi::bounds`]: around a
/// polyline that leaves room for the stroke on every side, a few pixels it
/// does not cover, and reaches past the image for a line drawn along its
/// edge.
pub(crate) fn bounds(roi: &Roi, width: u32, height: u32) -> Option<(usize, usize, usize, usize)> {
    if !matches!(roi.shape(), Shape::Rect | Shape::Ellipse) {
        let (x, y, w, h) = roi.spans(width, height).bounds()?;
        return Some((x as usize, y as usize, w as usize, h as usize));
    }
    let b = roi.bounds();
    let fits = b.x0 >= 0
        && b.y0 >= 0
        && i64::from(b.x1) <= i64::from(width)
        && i64::from(b.y1) <= i64::from(height);
    fits.then_some((
        b.x0 as usize,
        b.y0 as usize,
        b.width() as usize,
        b.height() as usize,
    ))
}

/// The rows of `plane` (`width` samples a row) inside the rectangle, into
/// `into`, and lent back. Whatever `into` held is replaced; its allocation is
/// kept, so a buffer cut into for every plane is allocated at the first.
pub(crate) fn cut<'a, T: Copy>(
    plane: &[T],
    width: usize,
    (x0, y0, w, h): (usize, usize, usize, usize),
    into: &'a mut Vec<T>,
) -> &'a [T] {
    into.clear();
    into.reserve_exact(w * h);
    for row in plane.chunks_exact(width).skip(y0).take(h) {
        into.extend_from_slice(&row[x0..x0 + w]);
    }
    into
}

/// Where the rectangle of each plane is cut to: one buffer for each lane a
/// plane can come in, of which a run uses the one its stack's type travels
/// in.
#[derive(Default)]
struct Cuts {
    u8: Vec<u8>,
    u16: Vec<u16>,
    f32: Vec<f32>,
    u32: Vec<u32>,
    f64: Vec<f64>,
}

impl Cuts {
    /// The rectangle of `plane`, in `plane`'s own lane: a signed sample is
    /// cut as the bits it travels as.
    fn cut<'a>(
        &'a mut self,
        plane: PlaneRef<'_>,
        width: usize,
        rect: (usize, usize, usize, usize),
    ) -> PlaneRef<'a> {
        match plane {
            PlaneRef::U8(s) => PlaneRef::U8(cut(s, width, rect, &mut self.u8)),
            PlaneRef::U16(s) => PlaneRef::U16(cut(s, width, rect, &mut self.u16)),
            PlaneRef::F32(s) => PlaneRef::F32(cut(s, width, rect, &mut self.f32)),
            PlaneRef::U32(s) => PlaneRef::U32(cut(s, width, rect, &mut self.u32)),
            PlaneRef::F64(s) => PlaneRef::F64(cut(s, width, rect, &mut self.f64)),
        }
    }
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;
