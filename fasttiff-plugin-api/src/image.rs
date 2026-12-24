//! What a plugin is looking at, and how it asks for pixels.

use crate::PluginError;

/// The sample format a plane's pixels arrive in.
///
/// This is the *file's* format, not the display's. A plugin that wants to work
/// in one type regardless can always ask for `f32` and let the host convert;
/// one that keeps the samples as they are reads them in this type with
/// [`read_plane_native`](crate::HostContext::read_plane_native).
///
/// A file's depth is reported as the one of these that holds its every
/// value: FastTIFF reports 4- and 8-bit unsigned samples as `U8` (4-bit
/// palette indices one to a byte), signed 8-bit as `I16`, 16-bit integers as
/// `U16` or `I16`, 32-bit integers as `U32` or `I32`, 32-bit floats as `F32`
/// and doubles as `F64`. 64-bit integers, which no type here holds, are `F64`:
/// exact to 2^53, the nearest double past it. 16-bit floats are `F32`, which
/// holds every half exactly, and are read as every `F32` plane is, by all
/// three reads: their values from `read_plane_f32` and `read_plane_native`,
/// rescaled through the window from
/// [`read_plane_u16`](crate::HostContext::read_plane_u16_into). So are the
/// wide types' planes, which are drawn as floats: their `u16` read is their
/// values through the window.
///
/// `U32`, `I32` and `F64` came with plugin ABI minor 10. A host reports a
/// stack in them only to a plugin built against that minor or later, and
/// reads their planes exactly through
/// [`read_plane_f64_into`](crate::HostContext::read_plane_f64_into) and
/// `read_plane_native`; a plugin built before them is told `F32` for such a
/// stack, as every plugin was before, and reads it as `f32`. A result may be
/// declared in them too, so a plugin computing in wide types, or an importer
/// reading them, hands back what it made. A plugin that computes in `f32`
/// should not declare its result in a wide type it was given: `f32` has
/// already rounded the values a `U32`, `I32` or `F64` would promise.
///
/// Signed integers travel in the unsigned lane of their width as their bits:
/// an `I16` plane in [`PlaneData::U16`](crate::PlaneData::U16), an `I32`
/// plane in [`PlaneData::U32`](crate::PlaneData::U32).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PixelType {
    U8,
    U16,
    I16,
    F32,
    U32,
    I32,
    F64,
}

impl PixelType {
    /// Bytes in one sample.
    pub fn bytes(self) -> usize {
        match self {
            PixelType::U8 => 1,
            PixelType::U16 | PixelType::I16 => 2,
            PixelType::F32 | PixelType::U32 | PixelType::I32 => 4,
            PixelType::F64 => 8,
        }
    }
}

/// The shape of the stack, in **file** terms.
///
/// `channels` here is the number of channels the *file* has, not the number the
/// viewer is compositing. Those differ: the renderer has six texture slots
/// (`scivis_render::MAX_CHANNELS`), so a 12-channel spectral stack displays six
/// and the seventh is simply not on screen. That is a rendering limit and has
/// nothing to do with processing — a plugin that could only reach the channels
/// that happened to fit in the shader would be useless on exactly the data that
/// most needs processing. Plane requests are therefore in file coordinates, and
/// [`crate::ViewParams`] describes the display separately.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageInfo {
    pub width: u32,
    pub height: u32,
    /// Channels in the file, under the viewer's resolved c/z/t interpretation.
    pub channels: usize,
    /// Z slices, likewise resolved.
    pub slices: usize,
    /// Timepoints, likewise resolved.
    pub frames: usize,
    /// Samples per pixel in the file's IFDs: 3 for chunky RGB, 1 otherwise.
    /// A plugin rarely needs this — plane requests are per channel either way —
    /// but a plugin writing a result has to know what it is reproducing.
    pub samples_per_pixel: u16,
    pub pixel_type: PixelType,
}

impl ImageInfo {
    /// Pixels in one plane.
    pub fn plane_len(&self) -> usize {
        self.width as usize * self.height as usize
    }

    /// Total planes addressable as (c, z, t).
    pub fn plane_count(&self) -> usize {
        self.channels.max(1) * self.slices.max(1) * self.frames.max(1)
    }

    /// Whether `(c, z, t)` is in range.
    pub fn contains(&self, c: usize, z: usize, t: usize) -> bool {
        c < self.channels.max(1) && z < self.slices.max(1) && t < self.frames.max(1)
    }

    /// Samples in the box `(x, y, width, height)` of a plane — its top-left
    /// pixel and its extent, the shape
    /// [`RowSpans::bounds`](crate::RowSpans::bounds) gives a selection's —
    /// or `None` when it is not a box a region read takes: one with no
    /// pixel, or one reaching past the plane's right or bottom edge.
    pub fn region_len(&self, (x, y, w, h): (u32, u32, u32, u32)) -> Option<usize> {
        let inside = w > 0
            && h > 0
            && u64::from(x) + u64::from(w) <= u64::from(self.width)
            && u64::from(y) + u64::from(h) <= u64::from(self.height);
        if !inside {
            return None;
        }
        (w as usize).checked_mul(h as usize)
    }

    /// The samples a region read of the box `region` of `plane` takes into a
    /// buffer `len` long, or why it cannot: a plane outside the stack, or a
    /// box with no pixel or reaching past the plane's edge
    /// ([`region_len`](Self::region_len)), is
    /// [`PluginError::OutOfRange`]; a buffer that is not exactly the box's
    /// samples long is [`PluginError::Failed`]. Each error names the plane.
    ///
    /// What a host checks before a region read writes anything, and what a
    /// region read made from a whole-plane read checks before it reads the
    /// plane; [`NativeMut::fits_region`](crate::NativeMut::fits_region)
    /// checks the lane too.
    pub fn fits_region(
        &self,
        plane: Plane,
        region: (u32, u32, u32, u32),
        len: usize,
    ) -> Result<usize, PluginError> {
        let n = self.region_samples(plane, region)?;
        if len == n {
            return Ok(n);
        }
        let (x, y, w, h) = region;
        Err(PluginError::failed(format!(
            "a buffer of {len} samples cannot hold the {w}x{h} box at ({x}, {y}) of plane \
             (c{}, z{}, t{}), which has {n}",
            plane.c, plane.z, plane.t
        )))
    }

    /// The samples in the box `region` of `plane`, or why a region read of
    /// it cannot be: [`fits_region`](Self::fits_region) without the buffer.
    pub(crate) fn region_samples(
        &self,
        plane: Plane,
        (x, y, w, h): (u32, u32, u32, u32),
    ) -> Result<usize, PluginError> {
        let at = || format!("plane (c{}, z{}, t{})", plane.c, plane.z, plane.t);
        if !self.contains(plane.c, plane.z, plane.t) {
            return Err(PluginError::OutOfRange(at()));
        }
        self.region_len((x, y, w, h)).ok_or_else(|| {
            PluginError::OutOfRange(format!(
                "the {w}x{h} box at ({x}, {y}) is not inside the {}x{} {}",
                self.width,
                self.height,
                at()
            ))
        })
    }

    /// Copy the box `region` of `whole`, one plane of this image row by
    /// row, into `out`, row by row: what a region read made from a
    /// whole-plane read hands back, and what a tool cutting a box out of a
    /// plane it holds does — the same samples a region read of the box
    /// gives.
    ///
    /// Refused with nothing written, as [`fits_region`](Self::fits_region)
    /// refuses, when the box is not in the plane or `out` is not its
    /// samples long, and when `whole` is not one plane long.
    pub fn copy_region<T: Copy>(
        &self,
        whole: &[T],
        region: (u32, u32, u32, u32),
        out: &mut [T],
    ) -> Result<(), PluginError> {
        let (x, y, w, h) = region;
        if self.region_len(region) != Some(out.len()) || whole.len() != self.plane_len() {
            return Err(PluginError::failed(format!(
                "the {w}x{h} box at ({x}, {y}) of a {}x{} plane cannot be copied from {} \
                 samples into {}",
                self.width,
                self.height,
                whole.len(),
                out.len()
            )));
        }
        let (x, y, w, width) = (x as usize, y as usize, w as usize, self.width as usize);
        for (r, row) in out.chunks_exact_mut(w).enumerate() {
            let at = (y + r) * width + x;
            row.copy_from_slice(&whole[at..at + w]);
        }
        Ok(())
    }
}

/// Which plane: channel `c`, slice `z`, timepoint `t`, in file coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Plane {
    pub c: usize,
    pub z: usize,
    pub t: usize,
}

impl Plane {
    pub fn new(c: usize, z: usize, t: usize) -> Self {
        Plane { c, z, t }
    }
}

/// A 256-entry RGB lookup table — the same shape the renderer and
/// `fast-tiff-lib`'s metadata use.
pub type Lut = [[u8; 3]; 256];

/// One channel's display state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChannelView {
    /// Contrast window low end — the value shown black — in the channel's own
    /// sample units: the file's values, as
    /// [`read_plane_f32`](crate::HostContextExt::read_plane_f32) returns them. An
    /// 8-bit channel's window is within `0..=255`, a signed channel's can be
    /// negative, a float channel's, and a 32- or 64-bit integer one's, is in
    /// the data's own values. Compare it with `read_plane_f32` samples, not
    /// with `read_plane_u16` ones, which are on a display scale of their own.
    pub min: f32,
    /// Contrast window high end — the value shown at full intensity — in the
    /// same units as [`min`](Self::min).
    pub max: f32,
    /// Whether the channel is currently composited.
    pub enabled: bool,
}

/// What the viewer is showing — the "viewing params" a plugin may want to
/// respect (or export).
///
/// Everything here is a *snapshot* taken when the run started. The user can
/// move a contrast slider while a plugin works; the plugin does not see it, on
/// purpose, so that a long run cannot produce a result computed from two
/// different states.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewParams {
    /// The timepoint on screen when the run started.
    pub frame_index: usize,
    /// True when the 3D ray-marched view is showing rather than the 2D movie.
    pub volume_view: bool,
    /// Per *displayed* channel, in display order. This is the capped list — at
    /// most `scivis_render::MAX_CHANNELS` entries — because it describes what is
    /// on screen. Use [`ImageInfo::channels`] to reach the rest of the file.
    pub channels: Vec<ChannelView>,
    /// Lookup tables in channel order. Displayed channels use the rendered
    /// tables; additional entries can carry file LUTs for undisplayed channels.
    pub luts: Vec<Lut>,
    /// 3D parameters, present whether or not the 3D view is currently showing,
    /// so a plugin can export a render without the user having switched to it.
    pub volume: VolumeView,
}

/// The 3D ray-marching parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VolumeView {
    pub mode: VolumeMode,
    /// Alpha-DVR opacity scale. Ignored by the other modes.
    pub density: f32,
    /// Isosurface threshold, 0..1 in windowed units. Surface mode only.
    pub iso: f32,
    /// Camera position and basis, in volume space.
    pub eye: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub right: [f32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VolumeMode {
    /// Maximum intensity projection.
    Mip,
    /// Alpha compositing (direct volume rendering).
    Dvr,
    /// Isosurface.
    Surface,
}
