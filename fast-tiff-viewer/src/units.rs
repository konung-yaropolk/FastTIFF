//! Contrast windows, and the units they are in, as types.
//!
//! A contrast window is two sample values: the one shown black and the one
//! shown at full intensity. Which *units* those two numbers were in used to be
//! a convention, worked out again wherever a window met pixels. An 8-bit window
//! was held widened onto the 16-bit scale so one slider served every depth, a
//! signed 16-bit one sat offset into unsigned, a 32-bit integer one was in
//! whatever range its plane had been rescaled through, and a float one was in
//! the data's own values. Every site that converted keyed the conversion on
//! something different — the texture kind, the bit depth, the first frame — and
//! getting one wrong raised no error. It produced a black or blown-out picture,
//! which looks like a contrast setting rather than a units bug.
//!
//! So a window now has one unit: the file's own, what
//! a [`File`](fast_tiff_lib::units::File) read gives. An 8-bit
//! channel's window is in `0..=255`, a signed 16-bit one's can be negative, a
//! float one's, or a 32- or 64-bit integer one's, is in the data's own values.
//! That is the unit the sliders move in, the labels show, a plugin is handed
//! and a measurement is made in.
//!
//! [`Window`] is such a pair. [`SampleUnits`], fixed per channel when its
//! settings are built, is the only place a window is converted: into what the
//! channel's GPU texture holds ([`SampleUnits::to_texture`], for the 2D shader
//! and the CPU compositor that has to match it), into the 3D view's normalized
//! texels ([`SampleUnits::to_unorm`]), from a decoded texture sample back
//! ([`SampleUnits::texture_to_file`]), and to and from the display range an
//! ImageJ file declares ([`SampleUnits::to_imagej`],
//! [`SampleUnits::window_from_imagej`]). The numbers those conversions are made of
//! live in [`fast_tiff_lib::DisplayMap`], the decoder's own statement of what
//! its `u16` readers do, so they cannot drift from the decode either.
//!
//! Every conversion here is per window, never per sample: a window is two
//! numbers, converted once, and the pixels go to the GPU exactly as decoded.

use fast_tiff_lib::{DisplayMap, FrameInfo};
use scivis_render::pack::TexelFormat;
use scivis_render::{ChannelKind, VolumeKind};

/// What an `R8Uint` texel is divided by to become a normalized one: the
/// largest byte.
///
/// The 3D view samples normalized textures, because only those filter. The
/// volume builder encodes an 8-bit channel's samples with this, and
/// [`SampleUnits::to_unorm`] divides that channel's window by it, which is
/// what keeps a window and the voxels it is applied to on one scale.
pub(crate) const UNORM8_MAX: f32 = u8::MAX as f32;

/// The same for an `R16Uint` texel: the largest `u16`.
pub(crate) const UNORM16_MAX: f32 = u16::MAX as f32;

/// The least span a channel of 32- or 64-bit integers normalizes its 3D
/// volume over: the whole range of a 32-bit integer over the largest half
/// float, 65504.
///
/// A float channel's volume is normalized over the data's span, which is the
/// opening frame's ([`SampleUnits::float`]). A half float holds nothing past
/// 65504, so a frame or slice of a counting stack far brighter than the one
/// the span was taken from, a thousand counts against tens of millions, would
/// be stored infinite, past any window. Over at least this span every value a
/// 32-bit integer can hold, from wherever the span starts, is stored finite
/// and in order. It costs integers nothing: a float keeps its relative
/// precision at any scale, which down to half float's least normal value is
/// a unit in two thousand, and below it, near the span's start, a 250th of
/// one count.
///
/// No wider: one count is a 65568th here, above the volume shader's floor on
/// a window's span (`1e-6`), so a window one count wide is still drawn as
/// one, and a span for every 64-bit value would put the counts of a dim
/// frame below the least half float. A channel whose opening frame spans
/// more is normalized over that, and holds 65504 times it.
///
/// 64-bit integers can run past that, so their volume is a full float
/// wherever the GPU filters one ([`SampleUnits::volume_kind`]), which holds
/// every value. Where none does, a value past what a half float holds is
/// stored as the largest half float ([`SampleUnits::volume_limit`]): it shows
/// as that value, at the brightness of the start of the span plus 65504
/// spans, but its voxels and the mips over them stay finite.
const INTEGER_VOLUME_SPAN: f32 = 4_294_967_296.0 / 65_504.0;

/// The largest finite half float: what a finite value past it is stored as
/// in a half-float volume ([`SampleUnits::volume_limit`]).
const LARGEST_HALF: f32 = 65_504.0;

/// A contrast window, in the file's own sample units: `lo` is shown black and
/// `hi` at full intensity, with the channel's LUT colouring what lies between.
///
/// Used for slider tracks ([`ChannelSettings::bounds`](crate::ChannelSettings::bounds))
/// as well as windows, since a track is a span of the same values.
///
/// Nothing stops `lo > hi` being written into the fields; the controls keep
/// them ordered, and every consumer clamps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window {
    pub lo: f32,
    pub hi: f32,
}

impl Window {
    pub const fn new(lo: f32, hi: f32) -> Self {
        Window { lo, hi }
    }

    /// `hi - lo`.
    pub fn width(self) -> f32 {
        self.hi - self.lo
    }

    /// Whether `v` lies inside the window, ends included.
    pub fn contains(self, v: f32) -> bool {
        self.lo <= v && v <= self.hi
    }

    /// Both ends moved into `bounds`, each on its own: a window that lies
    /// wholly past one end of `bounds` comes back as that end, twice, and it is
    /// for the caller to decide what an empty window should become.
    ///
    /// Panics, as [`f32::clamp`] does, when `bounds` is inverted or NaN.
    pub fn clamp_to(self, bounds: Window) -> Window {
        Window {
            lo: self.lo.clamp(bounds.lo, bounds.hi),
            hi: self.hi.clamp(bounds.lo, bounds.hi),
        }
    }

    /// The smallest window holding both.
    pub fn union(self, other: Window) -> Window {
        Window {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }
}

impl From<(f32, f32)> for Window {
    fn from((lo, hi): (f32, f32)) -> Self {
        Window { lo, hi }
    }
}

impl From<Window> for (f32, f32) {
    fn from(w: Window) -> Self {
        (w.lo, w.hi)
    }
}

/// How one channel's samples are written down: in the file, in the channel's
/// GPU texture, and in the display range an ImageJ file states.
///
/// Fixed when the channel's settings are built (see
/// [`ChannelSettings::units`](crate::ChannelSettings::units)), from the frame
/// and the texture kind it is uploaded as. It also says which kind that is
/// ([`kind`](Self::kind)), so the texture format and the conversions a window
/// goes through cannot disagree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleUnits {
    texture: Texture,
}

/// What a channel's texture holds, relative to the file's values.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Texture {
    /// `R8Uint` of the file's own unsigned bytes: 8-bit samples, and 4-bit
    /// ones one to a byte. The texture's units are the file's.
    Raw8,
    /// `R32F` of the file's own values (64-bit ones narrowed, 16-bit floats
    /// widened, 32- and 64-bit integers to the nearest `f32`). The texture's
    /// units are the file's. `span` is what the 3D volume normalizes the
    /// values by (see [`SampleUnits::volume_affine`]); `values` says what the
    /// file holds them as.
    Float { span: Window, values: FloatValues },
    /// `R16Uint` of the `*_u16` readers' display scale: the map's
    /// [`to_display`](DisplayMap::to_display) of the file's values.
    Display(DisplayMap),
}

/// What the values of a float channel's texture are in the file. The texture
/// holds them all alike, as `f32`; they differ in how a window over them
/// reads, whether the slider track grows with what is shown, and how a 3D
/// volume holds them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FloatValues {
    /// 32- or 64-bit floats.
    Floats,
    /// 16-bit floats.
    Halves,
    /// Integers of 32 bits.
    Int32,
    /// Integers of 64 bits.
    Int64,
}

impl SampleUnits {
    /// An [`Int8`](ChannelKind::Int8) channel's: an `R8Uint` texture of the
    /// file's own unsigned bytes, so the window needs no conversion on its way
    /// to the shader.
    pub const RAW8: SampleUnits = SampleUnits {
        texture: Texture::Raw8,
    };

    /// A [`Float`](ChannelKind::Float) channel's: an `R32F` texture of the
    /// file's own values, so here too the window goes to the shader as it is.
    ///
    /// `span` is the range the channel's 3D volume is normalized over: its
    /// data's range, fixed when the channel's settings are built. A float
    /// volume is stored as half floats on wgpu, which hold nothing past 65504
    /// and only about three significant digits; stored raw, photon counts or a
    /// deconvolution's output saturated to white, and data far from zero kept
    /// a dozen levels across its range. Normalized to its span it sits near
    /// `0..=1`, where the half float is at its finest.
    pub const fn float(span: Window) -> SampleUnits {
        Self::float_of(span, FloatValues::Floats)
    }

    /// A [`Float`](ChannelKind::Float) channel of 16-bit floats: what
    /// [`float`](Self::float) is to floats of 32 and 64 bits, widened to
    /// `f32` exactly.
    pub const fn half_float(span: Window) -> SampleUnits {
        Self::float_of(span, FloatValues::Halves)
    }

    /// A [`Float`](ChannelKind::Float) channel of 32- or 64-bit integers
    /// (`bits`): what [`float`](Self::float) is to floats. Its texture holds
    /// the values as `f32`, which tells integers apart up to 2^24 and is
    /// within a part in sixteen million of them past that, and the window is
    /// applied to them in the shader: one scale for every frame, with nothing
    /// rescaled or clamped on the way in.
    ///
    /// The integers show in the window's ends being whole numbers
    /// ([`integer_valued`](Self::integer_valued)), and in a 3D volume
    /// normalized over a span every 32-bit value fits in a half float
    /// ([`volume_affine`](Self::volume_affine)), and a 64-bit one in a full
    /// float wherever the GPU has one to give ([`volume_kind`](Self::volume_kind)).
    pub const fn integers_as_float(span: Window, bits: u16) -> SampleUnits {
        let values = match bits {
            64 => FloatValues::Int64,
            _ => FloatValues::Int32,
        };
        Self::float_of(span, values)
    }

    const fn float_of(span: Window, values: FloatValues) -> SampleUnits {
        SampleUnits {
            texture: Texture::Float { span, values },
        }
    }

    /// An [`Int16`](ChannelKind::Int16) channel's: an `R16Uint` texture
    /// holding the decoder's `u16` display scale of the file's values, `map`.
    pub const fn display(map: DisplayMap) -> SampleUnits {
        SampleUnits {
            texture: Texture::Display(map),
        }
    }

    /// The units of a channel of `frame` uploaded as `kind`.
    ///
    /// For `Int16` that is the map the `*_u16` readers apply to `frame`
    /// ([`DisplayMap::of`]), which is fixed for the 8- and 16-bit integers
    /// that are uploaded so. Without a frame, or for a depth with no such map,
    /// the display scale is taken as the channel's own units: there is nothing
    /// to convert it by, and a window held in it is exactly the window the
    /// texture is shown with.
    pub(crate) fn of(kind: ChannelKind, frame: Option<&FrameInfo>) -> Self {
        match kind {
            ChannelKind::Int8 => Self::RAW8,
            // No data to take a span from: the unit one, the window a float
            // channel opens on when there is nothing to measure.
            ChannelKind::Float => Self::float(Window::new(0.0, 1.0)),
            ChannelKind::Int16 => Self::display(
                frame
                    .and_then(|f| DisplayMap::of(f, None))
                    .unwrap_or(DisplayMap::Identity),
            ),
        }
    }

    /// The GPU texture format the channel uploads to.
    pub fn kind(self) -> ChannelKind {
        match self.texture {
            Texture::Raw8 => ChannelKind::Int8,
            Texture::Float { .. } => ChannelKind::Float,
            Texture::Display(_) => ChannelKind::Int16,
        }
    }

    /// Whether the file's values are integers, so that a window reads best
    /// with whole numbers at its ends: every channel but one of floats.
    pub fn integer_valued(self) -> bool {
        match self.texture {
            Texture::Raw8 | Texture::Display(_) => true,
            Texture::Float { values, .. } => {
                matches!(values, FloatValues::Int32 | FloatValues::Int64)
            }
        }
    }

    /// Whether the channel's slider track grows to hold the planes shown
    /// ([`Display::widen_bounds`](crate::display::Display::widen_bounds)):
    /// every float channel's, of floats of any depth or of 32- or 64-bit
    /// integers, whose track starts as the opening scan's range of one plane.
    /// Not an 8- or 16-bit channel's, whose track is its type.
    pub fn track_grows(self) -> bool {
        matches!(self.texture, Texture::Float { .. })
    }

    /// How the channel's 3D volume is stored, of the kinds a renderer
    /// knows: as its 2D texture is ([`ChannelKind::volume_kind`]), but for a
    /// channel of 64-bit integers, which no span fits in a half float
    /// ([`INTEGER_VOLUME_SPAN`]): [`VolumeKind::F32Wide`], a full float
    /// wherever the GPU filters one.
    pub(crate) fn volume_kind(self) -> VolumeKind {
        match self.texture {
            Texture::Float {
                values: FloatValues::Int64,
                ..
            } => VolumeKind::F32Wide,
            _ => self.kind().volume_kind(),
        }
    }

    /// The largest magnitude the channel's normalized values are stored at in
    /// a volume of `format` ([`volume_affine`](Self::volume_affine)), past
    /// which they saturate: the largest half float, in a half-float volume,
    /// for a channel of 64-bit integers, of floats or of half floats. Each is
    /// normalized over a span its values can run more than 65504 times past
    /// (a float's over its opening plane's, which may be narrow), and a half
    /// float would hold such a value as infinite, every mip over it with it,
    /// and the brick maximum the slider track is widened to in 3D would be
    /// passed over. Saturated, it shows as the brightest the volume holds, and
    /// the track reaches that. Only finite values saturate: a value infinite
    /// (or NaN) in the file stays so. `None` where nothing needs it: every
    /// 32-bit integer fits its span ([`INTEGER_VOLUME_SPAN`]), and a
    /// full-float volume holds every value an `f32` texture does.
    pub(crate) fn volume_limit(self, format: TexelFormat) -> Option<f32> {
        match (self.texture, format) {
            (Texture::Float { values, .. }, TexelFormat::Float16)
                if values != FloatValues::Int32 =>
            {
                Some(LARGEST_HALF)
            }
            _ => None,
        }
    }

    /// The decoder's map between the file's values and the texture's, for an
    /// `Int16` channel; `None` for the two kinds whose textures hold the file's
    /// values themselves.
    #[cfg(test)]
    pub(crate) fn display_map(self) -> Option<DisplayMap> {
        match self.texture {
            Texture::Display(map) => Some(map),
            Texture::Raw8 | Texture::Float { .. } => None,
        }
    }

    /// `w` in the units the channel's texture holds: what the 2D shader's
    /// window uniforms are, and what the CPU compositor compares decoded
    /// samples against so that it agrees with the shader.
    pub(crate) fn to_texture(self, w: Window) -> (f32, f32) {
        (self.file_to_texture(w.lo), self.file_to_texture(w.hi))
    }

    /// `w` for the 3D view, whose volumes are normalized: the texture window
    /// put through [`volume_affine`](Self::volume_affine), the same map the
    /// volume builder encodes that channel's samples with.
    pub(crate) fn to_unorm(self, w: Window) -> (f32, f32) {
        let (lo, hi) = self.to_texture(w);
        let (scale, offset) = self.volume_affine();
        (lo * scale + offset, hi * scale + offset)
    }

    /// The map from a value in the channel's texture units to the value its 3D
    /// volume stores: `v * scale + offset`, returned as `(scale, offset)`.
    ///
    /// One map for the voxels and the window both, so the two cannot be put on
    /// different scales. An integer channel is divided by the largest value
    /// its texture holds ([`UNORM8_MAX`], [`UNORM16_MAX`]), as a unorm texel
    /// is; a float channel is normalized over its span (see
    /// [`float`](Self::float)), `lo` to 0 and `hi` to 1, and one of integers
    /// over at least [`INTEGER_VOLUME_SPAN`] from `lo`.
    pub(crate) fn volume_affine(self) -> (f32, f32) {
        match self.texture {
            Texture::Raw8 => (1.0 / UNORM8_MAX, 0.0),
            Texture::Display(_) => (1.0 / UNORM16_MAX, 0.0),
            Texture::Float { span, values } => {
                let width = span.width();
                let width = if width.is_finite() && width > 0.0 {
                    width
                } else {
                    1.0
                };
                let width = match values {
                    FloatValues::Int32 | FloatValues::Int64 => width.max(INTEGER_VOLUME_SPAN),
                    FloatValues::Floats | FloatValues::Halves => width,
                };
                let lo = if span.lo.is_finite() { span.lo } else { 0.0 };
                (1.0 / width, -lo / width)
            }
        }
    }

    /// The file value of a sample as the channel's texture holds it: for code
    /// that has decoded texture samples in hand and needs to say what they
    /// are worth. The inverse of [`to_texture`](Self::to_texture).
    pub(crate) fn texture_to_file(self, v: f32) -> f32 {
        match self.texture {
            Texture::Raw8 | Texture::Float { .. } => v,
            Texture::Display(map) => map.to_file(v as f64) as f32,
        }
    }

    /// Everything the channel's texture can hold, in file units: `0..=255` for
    /// an 8-bit channel, the sample type's whole range for an `Int16` one.
    ///
    /// What a channel shows when there is nothing to fit a window to: an RGB or
    /// CMYK component, which is meant to be seen whole, or a channel whose
    /// pixels could not be scanned. A float texture has no whole range; a float
    /// channel gets `0..1`, the window it has always opened with when there was
    /// nothing to measure.
    pub(crate) fn full_range(self) -> Window {
        match self.texture {
            Texture::Raw8 => Window::new(0.0, UNORM8_MAX),
            Texture::Float { .. } => Window::new(0.0, 1.0),
            Texture::Display(_) => {
                Window::new(self.texture_to_file(0.0), self.texture_to_file(UNORM16_MAX))
            }
        }
    }

    /// `w` as an ImageJ file states it: the `min=`/`max=` a save writes.
    ///
    /// ImageJ gives a display range in the file's own units, with one
    /// exception: it holds a signed 16-bit image offset into unsigned (showing
    /// the signed values through a calibration function), and states that
    /// image's range in the offset space. So a signed 16-bit window is written
    /// offset — by the decoder's own map for it — and every other channel's is
    /// written as it is. [`window_from_imagej`](Self::window_from_imagej) is the inverse, so
    /// a range read from a file and saved again comes back unchanged.
    pub(crate) fn to_imagej(self, w: Window) -> (f64, f64) {
        match self.texture {
            Texture::Display(map @ DisplayMap::Signed16) => {
                (map.to_display(w.lo as f64), map.to_display(w.hi as f64))
            }
            _ => (w.lo as f64, w.hi as f64),
        }
    }

    /// The window an ImageJ file's display range `(min, max)` describes: the
    /// inverse of [`to_imagej`](Self::to_imagej).
    pub(crate) fn window_from_imagej(self, (lo, hi): (f64, f64)) -> Window {
        match self.texture {
            Texture::Display(map @ DisplayMap::Signed16) => {
                Window::new(map.to_file(lo) as f32, map.to_file(hi) as f32)
            }
            _ => Window::new(lo as f32, hi as f32),
        }
    }

    /// One file value on the texture's scale; see [`to_texture`](Self::to_texture).
    fn file_to_texture(self, v: f32) -> f32 {
        match self.texture {
            Texture::Raw8 | Texture::Float { .. } => v,
            Texture::Display(map) => map.to_display(v as f64) as f32,
        }
    }
}

#[cfg(test)]
#[path = "units_tests.rs"]
mod tests;
