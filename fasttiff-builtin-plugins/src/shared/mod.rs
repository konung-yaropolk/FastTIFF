//! The pieces more than one built-in plugin is built from.
//!
//! Three things every tool that hands back an image needs, and which have to
//! agree between them: the "open in a new window" checkbox, the key it is read
//! by, and how a result is stored.

#[cfg(feature = "_shared-display-rgb")]
pub(crate) mod display_rgb;

#[cfg(any(
    feature = "plugin-suite2p-stabilize",
    feature = "plugin-turboreg-stabilize"
))]
pub(crate) mod measurement;

// Each piece is compiled for the plugins that use it, so a build with only
// some of them carries no unused code — and no warnings saying so.
#[cfg(any(feature = "_shared-edges", feature = "_shared-store"))]
use fasttiff_plugin_api::PluginError;
#[cfg(feature = "_shared-store")]
use fasttiff_plugin_api::{
    HostContext, HostContextExt, ImageStream, NativeBuf, NativeMut, PixelType, Plane, PlaneData,
    PlaneRef,
};
#[cfg(feature = "_shared-deliver")]
use fasttiff_plugin_api::{ImageResult, Outcome, StreamTarget};
#[cfg(any(feature = "_shared-deliver", feature = "_shared-edges"))]
use fasttiff_plugin_api::{ParamDecl, ParamKind, Params};

/// The key of the "open in a new window" checkbox.
#[cfg(feature = "_shared-deliver")]
pub(crate) const NEW_WINDOW: &str = "new_window";

/// The checkbox every tool here offers.
///
/// `Filters > Invert` offers it too, so this is `pub(crate)` rather than
/// private to this module.
///
/// Declared in one place so the four of them cannot drift — a tool that spelled
/// the key differently would read the default on every run and silently always
/// open a window.
#[cfg(feature = "_shared-deliver")]
pub(crate) fn in_new_window() -> ParamDecl {
    ParamDecl::new(
        "new_window",
        "Open in a new window",
        ParamKind::Bool { default: true },
    )
    .help(
        "On, the result opens in its own window and this one is left alone. Off, it \
         replaces the image in this window — which cannot be undone.",
    )
}

#[cfg(feature = "_shared-edges")]
/// What a stabilizer writes where a moved frame no longer covers the frame.
///
/// Both registration plugins offer the same four, and each maps them onto its
/// own crate's `Border`: the two crates share the idea, not a type.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Edges {
    /// Zero: plainly no data, and easy to mask out. The default here.
    Zero,
    /// The nearest edge pixel, repeated outward.
    Replicate,
    /// Whatever the algorithm writes by itself.
    Raw,
    /// No strip: every frame cut to the largest rectangle every frame covers.
    Crop,
}

#[cfg(feature = "_shared-edges")]
/// The key of the edge choice.
pub(crate) const EDGES: &str = "edges";

/// The edge choice, as both stabilizers offer it. `raw` says what the
/// algorithm's own output is, which differs between them.
#[cfg(feature = "_shared-edges")]
pub(crate) fn edges_param(raw: &str) -> ParamDecl {
    ParamDecl::new(
        EDGES,
        "Uncovered edges",
        ParamKind::Choice {
            default: 0,
            options: vec![
                "Fill with 0".to_string(),
                "Edge replicate".to_string(),
                "Crop to the common area".to_string(),
                "Algorithm's raw output".to_string(),
            ],
        },
    )
    .help(format!(
        "Moving a frame onto the reference uncovers a strip along the edge it moved away \
         from, with nothing measured behind it. Fill with 0 marks it as no data, which an \
         analysis can mask out. Edge replicate repeats the nearest edge pixel: it looks \
         continuous, but copies real values into the strip. The raw output is what the \
         algorithm writes by itself: {raw}. Crop keeps only the largest rectangle that \
         every frame covers, so nothing is filled: the result is smaller, at the same pixel \
         spacing. When the frames turned, that rectangle can be at an angle; it is then \
         turned upright in the result, which is no longer aligned with the original image. \
         A recording that moved so far that no pixel is covered by every frame cannot be \
         cropped, and the run stops and says so."
    ))
}

/// Read the edge choice back.
#[cfg(feature = "_shared-edges")]
pub(crate) fn edges_from(params: &Params) -> Edges {
    match params.choice(EDGES, 0) {
        1 => Edges::Replicate,
        2 => Edges::Crop,
        3 => Edges::Raw,
        _ => Edges::Zero,
    }
}

/// The run's end when a crop was asked for and the frames share no pixel.
///
/// Said in the dialog's terms, with the way out: a fill keeps every frame
/// whole, so any of the other three runs where this one cannot. `if_not_real`
/// is the plugin's own advice for a recording that did not really move that
/// far — the settings that keep its search in bounds.
#[cfg(feature = "_shared-edges")]
pub(crate) fn no_common_area(why: impl std::fmt::Display, if_not_real: &str) -> PluginError {
    PluginError::failed(format!(
        "cannot crop to the common area: {why}. Fill with 0, Edge replicate or the \
         algorithm's raw output for the uncovered edges keep every frame whole. If the \
         recording did not really move that far, {if_not_real}."
    ))
}

/// Hand an image back the way the dialog asked for it.
///
/// For a result that comes back whole. One the size of the stack is streamed
/// instead, to [`target`].
#[cfg(feature = "_shared-deliver")]
#[cfg_attr(not(feature = "plugin-deconvolve"), allow(dead_code))]
pub(crate) fn deliver(image: ImageResult, params: &Params) -> Outcome {
    match target(params) {
        StreamTarget::NewDocument => Outcome::NewDocument(Box::new(image)),
        _ => Outcome::ReplaceDocument(Box::new(image)),
    }
}

/// Where the dialog asked a streamed result to go: a new window unless the
/// box was unchecked. See [`ImageStream::finish`].
///
/// [`ImageStream::finish`]: fasttiff_plugin_api::ImageStream::finish
#[cfg(feature = "_shared-deliver")]
pub(crate) fn target(params: &Params) -> StreamTarget {
    if params.bool(NEW_WINDOW, true) {
        StreamTarget::NewDocument
    } else {
        StreamTarget::ReplaceDocument
    }
}

/// What a result's samples are stored as, so a tool gives back what it was
/// given.
///
/// A tool here changes which planes there are, or where a sample sits, not
/// what a sample means, so a 16-bit recording must come back 16-bit. Widening
/// everything to float — which is what reading through `read_plane_f32` and
/// storing the result would do — doubles every file for nothing.
///
/// Two ways in, by what the tool does with a sample:
///
/// - One that moves samples — a crop, a subset or a reordering of the
///   planes, a split — reads each plane in the stack's own type and hands it
///   on as it came ([`push_native`](Self::push_native)): each sample is read
///   once and written once, at its own width, and nothing is rounded.
/// - One that computes — an inversion, a registration, a deconvolution —
///   reads `f32`, works on it, and stores what it made through
///   [`encode`](Self::encode) or [`plane`](Self::plane), in the store
///   [`for_compute`](Self::for_compute) picks: the source's width where an
///   `f32` holds every value of it, rounded and clamped by the plugin
///   contract's one narrowing, [`NativeMut::narrow_from`], the one a host
///   narrows with as well, so a value is stored the same whoever stores it;
///   and `F32` for 32-bit integers and doubles, whose values the `f32` read
///   has already rounded. Stored back in an `I32` they would look exact and
///   not be.
#[cfg(feature = "_shared-store")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Store {
    U8,
    U16,
    I16,
    F32,
    U32,
    I32,
    F64,
}

#[cfg(feature = "_shared-store")]
impl Store {
    pub(crate) fn of(source: PixelType) -> Self {
        match source {
            PixelType::U8 => Store::U8,
            PixelType::U16 => Store::U16,
            PixelType::I16 => Store::I16,
            PixelType::F32 => Store::F32,
            PixelType::U32 => Store::U32,
            PixelType::I32 => Store::I32,
            PixelType::F64 => Store::F64,
        }
    }

    /// The store for a tool that computes in `f32`: the source's own type
    /// where an `f32` holds every value of it — `U8`, `U16`, `I16` and `F32`
    /// — and `F32` for `U32`, `I32` and `F64`, whose values past 2^24 (or past
    /// a double's seventh digit) the tool's `f32` read rounded. Its result is
    /// then the values it computed, in the type they are in, rather than
    /// those values in a type that promises the file's precision.
    pub(crate) fn for_compute(source: PixelType) -> Self {
        match source {
            PixelType::U32 | PixelType::I32 | PixelType::F64 => Store::F32,
            other => Store::of(other),
        }
    }

    pub(crate) fn pixel_type(self) -> PixelType {
        match self {
            Store::U8 => PixelType::U8,
            Store::U16 => PixelType::U16,
            Store::I16 => PixelType::I16,
            Store::F32 => PixelType::F32,
            Store::U32 => PixelType::U32,
            Store::I32 => PixelType::I32,
            Store::F64 => PixelType::F64,
        }
    }

    /// The range a sample of this width can hold, for the tools that need one.
    /// `None` for float, which has no range of its own to invert about. The
    /// 32-bit integer ranges are the nearest `f32`s to their ends; a tool
    /// computing in `f32` stores such a stack as `F32`
    /// ([`for_compute`](Self::for_compute)), and so does not ask.
    ///
    /// `Filters > Invert` is the only one that needs it, and can be compiled
    /// out — hence the conditional allow rather than a plain one, so that the
    /// method is still held to being used in the build that has its user.
    #[cfg_attr(not(feature = "plugin-image-tools"), allow(dead_code))]
    pub(crate) fn range(self) -> Option<(f32, f32)> {
        match self {
            Store::U8 => Some((0.0, 255.0)),
            Store::U16 => Some((0.0, 65535.0)),
            Store::I16 => Some((-32768.0, 32767.0)),
            Store::U32 => Some((0.0, u32::MAX as f32)),
            Store::I32 => Some((i32::MIN as f32, i32::MAX as f32)),
            Store::F32 | Store::F64 => None,
        }
    }

    /// Store a plane of `f32` samples as this width: each rounded to the
    /// nearest whole sample, half away from zero, and clamped into the
    /// width's range, `NaN` to the bottom of it rather than to zero — which
    /// for a signed stack is mid-grey, data rather than nothing.
    ///
    /// The signed arms are the ones to be careful with: the contract has no
    /// `PlaneData::I16` or `I32`, so signed samples travel as the same bits in
    /// the `U16` or `U32` lane and are declared `PixelType::I16` or `I32`.
    /// Getting that wrong makes every negative sample read as a very bright
    /// one — a picture that still looks like a picture.
    #[cfg_attr(not(feature = "plugin-deconvolve"), allow(dead_code))]
    pub(crate) fn plane(self, v: Vec<f32>) -> PlaneData {
        match self {
            Store::U8 => {
                let mut out = vec![0; v.len()];
                self.narrow(NativeMut::U8(&mut out), &v);
                PlaneData::U8(out)
            }
            Store::U16 | Store::I16 => {
                let mut out = vec![0; v.len()];
                self.narrow(NativeMut::U16(&mut out), &v);
                PlaneData::U16(out)
            }
            Store::F32 => PlaneData::F32(v),
            Store::U32 | Store::I32 => {
                let mut out = vec![0; v.len()];
                self.narrow(NativeMut::U32(&mut out), &v);
                PlaneData::U32(out)
            }
            Store::F64 => {
                let mut out = vec![0.0; v.len()];
                self.narrow(NativeMut::F64(&mut out), &v);
                PlaneData::F64(out)
            }
        }
    }

    /// [`plane`](Self::plane), into a buffer kept from one plane to the next,
    /// lent out for the push: what a tool streaming its result uses, so a
    /// recording of a thousand planes costs one buffer rather than a thousand,
    /// sized at the first and written over after. A float plane is lent as
    /// it is.
    pub(crate) fn encode<'a>(self, v: &'a [f32], into: &'a mut Stored) -> PlaneRef<'a> {
        match self {
            Store::U8 => {
                into.u8.resize(v.len(), 0);
                self.narrow(NativeMut::U8(&mut into.u8), v);
                PlaneRef::U8(&into.u8)
            }
            Store::U16 | Store::I16 => {
                into.u16.resize(v.len(), 0);
                self.narrow(NativeMut::U16(&mut into.u16), v);
                PlaneRef::U16(&into.u16)
            }
            Store::F32 => PlaneRef::F32(v),
            Store::U32 | Store::I32 => {
                into.u32.resize(v.len(), 0);
                self.narrow(NativeMut::U32(&mut into.u32), v);
                PlaneRef::U32(&into.u32)
            }
            Store::F64 => {
                into.f64.resize(v.len(), 0.0);
                self.narrow(NativeMut::F64(&mut into.f64), v);
                PlaneRef::F64(&into.f64)
            }
        }
    }

    /// `v` into `out` as this width's samples, through the contract's
    /// narrowing: [`NativeMut::narrow_from`], which into the 32-bit and
    /// double lanes is [`NativeMut::narrow_from_f64`] of each value widened.
    /// `out` is always the lane this width travels in and as long as `v` —
    /// [`plane`](Self::plane) and [`encode`](Self::encode) make it so —
    /// which is all the narrowing refuses, so it cannot refuse here.
    fn narrow(self, mut out: NativeMut<'_>, v: &[f32]) {
        out.narrow_from(self.pixel_type(), v)
            .expect("a store narrows into its own lane, one sample for each value");
    }
}

#[cfg(feature = "_shared-store")]
impl Store {
    /// Read `plane` in this store's own type and push it to `out` as it came:
    /// what a tool that keeps planes as they are does with each one, rather
    /// than reading float and storing it back through
    /// [`encode`](Self::encode).
    ///
    /// The host's native read ([`HostContextExt::read_plane_native_buf`])
    /// into `buf`, which the tool keeps for its run, so one buffer holds
    /// every plane, at the plane's own width: each sample is written once
    /// coming in and read once going out, and nothing is rounded on the way.
    /// The store has to be the stack's own type, `Store::of(pixel_type)`,
    /// which is what a result declared with it takes unchanged; another is
    /// refused before anything is read.
    ///
    /// Its users — the slice tools and the two splits — are all
    /// `plugin-image-tools`, which can be compiled out; hence the conditional
    /// allow, as on [`range`](Self::range).
    #[cfg_attr(not(feature = "plugin-image-tools"), allow(dead_code))]
    pub(crate) fn push_native(
        self,
        host: &mut dyn HostContext,
        plane: Plane,
        buf: &mut NativeBuf,
        out: &mut ImageStream,
    ) -> Result<(), PluginError> {
        let source = host.image().pixel_type;
        if Store::of(source) != self {
            return Err(PluginError::failed(format!(
                "a plane of a {source:?} stack cannot be pushed as it is into a {:?} result",
                self.pixel_type()
            )));
        }
        let read = host.read_plane_native_buf(plane, buf)?;
        out.push(host, read)
    }
}

/// The buffer [`Store::encode`] fills, kept by the tool for its whole run.
#[cfg(feature = "_shared-store")]
#[derive(Default)]
pub(crate) struct Stored {
    u8: Vec<u8>,
    u16: Vec<u16>,
    u32: Vec<u32>,
    f64: Vec<f64>,
}

// The tests are of the window and storage pieces, so they build with them.
#[cfg(all(
    test,
    any(
        feature = "plugin-suite2p-stabilize",
        feature = "plugin-turboreg-stabilize"
    )
))]
#[path = "edges_tests.rs"]
mod edges_tests;
// Built with the store, which every plugin built from this module brings in.
// Suite2p stabilization stores through it but offers no window checkbox, so
// gating on the store, not on the plugins with the checkbox, is what keeps a
// build of it alone testing the narrowing it stores with. The checkbox's
// tests are held to `_shared-deliver` inside.
#[cfg(all(test, feature = "_shared-store"))]
#[path = "mod_tests.rs"]
mod tests;
