//! The contract between FastTIFF and a plugin.
//!
//! A plugin implements [`Plugin`]: it says who it is ([`PluginInfo`]), declares
//! the dialog it wants ([`ParamDecl`]), and does the work in
//! [`Plugin::run`], reaching the open stack through a [`HostContext`] and
//! handing back an [`Outcome`].
//!
//! ```no_run
//! use fasttiff_plugin_api::*;
//!
//! struct Invert;
//!
//! impl Plugin for Invert {
//!     fn info(&self) -> PluginInfo {
//!         PluginInfo::new("org.example.invert", "Invert").menu_path("Filters")
//!     }
//!
//!     fn run(&mut self, host: &mut dyn HostContext, _p: &Params)
//!         -> Result<Outcome, PluginError>
//!     {
//!         let info = host.image();
//!         let t = host.view().frame_index;
//!         let mut px = Vec::new();
//!         host.read_plane_f32(Plane::new(0, 0, t), &mut px)?;
//!         let hi = px.iter().copied().fold(f32::MIN, f32::max);
//!         for v in &mut px { *v = hi - *v; }
//!         Ok(Outcome::NewDocument(Box::new(ImageResult {
//!             width: info.width, height: info.height,
//!             channels: 1, slices: 1, frames: 1,
//!             pixel_type: PixelType::F32,
//!             planes: vec![PlaneData::F32(px)],
//!             channel_colors: Vec::new(),
//!             metadata: None,
//!             name: "Inverted".into(),
//!         })))
//!     }
//! }
//! ```
//!
//! # Why the API looks like this
//!
//! Three constraints shaped every awkward-looking corner of it, and they are
//! worth knowing before proposing a nicer-looking alternative.
//!
//! **Rust has no stable ABI.** A plugin compiled by a different `rustc`, at a
//! different optimisation level, or against different dependency versions,
//! cannot safely exchange `Vec`, `String`, `&mut` or a trait object with the
//! host. This crate is the *Rust-native* face of the contract, and every
//! plugin reaches the host through a narrow `extern "C"` boundary that only
//! `#[repr(C)]` types cross — a plugin in a `.dll`/`.so`, and equally one
//! compiled into the app, which the host registers through the same boundary
//! in its own process. Everything here is therefore shaped so it can be
//! marshalled: owned data, no borrows of host memory, no callbacks holding host
//! types.
//!
//! # One set of rules
//!
//! Because there is only one way in, a plugin is held to the same rules
//! wherever its code lives:
//!
//! * **A fresh value for every call.** [`Plugin::params`] and [`Plugin::run`]
//!   are each called on a newly built `Default` value; nothing carries over in
//!   the plugin's fields from one call to the next. State that must outlive a
//!   call belongs in a static of the plugin's own.
//! * **One thread at a time** for any one plugin; different plugins may run at
//!   once. The trait is `Send`, not `Sync`.
//! * **Results are checked.** An [`ImageResult`] must [`validate`]; a plot
//!   needs a finite x axis; a [`Table`]'s columns must all be as long as the
//!   first ([`Table::validate`]). Each has size limits a runaway loop would
//!   hit first — a table's are 4096 columns, 2^25 cells and 256 MiB of text.
//!   A result that fails is an error naming the plugin, not a document.
//! * **A panic is contained** and reported as a failure naming the plugin, in
//!   the dialog as well as the run. A dialog that cannot be built is reported,
//!   and the plugin is not run.
//! * **What crosses, crosses whole**: the stack's shape, calibration, channel
//!   windows and colour tables, the selection, the dialog's pending values in;
//!   pixels, colours, channel names and metadata, plots, tables and messages out.
//!
//! [`validate`]: ImageResult::validate
//!
//! **A plugin cannot draw.** Handing an `&mut egui::Ui` across that boundary is
//! precisely the unsound case, so dialogs are *declared* and the host renders
//! them — the same choice ImageJ made with `GenericDialog`. See [`params`].
//!
//! **Stacks do not fit in memory.** A 4 GB stack cannot be copied to a plugin,
//! and lending a slice of the host's memory map stops being sound the moment
//! the plugin is a separate library. So pixels are pulled one plane at a time
//! into a buffer the plugin owns. See [`HostContext`].
//!
//! **Nor do results.** A stabilised copy of a 4 GB recording is another 4 GB,
//! so a result that size is not returned at all: it is declared up front and
//! pushed to the host one plane at a time while the run goes, through an
//! [`ImageStream`], and the run ends with [`Outcome::Streamed`]. The host
//! writes each plane into the result's file as it arrives. A small result —
//! a projection, a plane — can still come back whole as an [`ImageResult`].
//!
//! **A run is one call that returns.** So a plugin that wants something to
//! keep happening — a chart that follows the selection, a volume that turns —
//! declares it and the host carries it out: a [`Plot`] the host re-asks for
//! when the regions change, an [`Animation`] the host plays on the 3D view.
//! And a dialog that is used more than once, Play then Stop, declares buttons
//! ([`ParamKind::Action`]) and becomes a panel that stays open, each press a
//! run of its own. See [`animation`]. A tool whose input is a region asks for
//! one with [`Outcome::SelectRegion`] and is run again once it is drawn.
//!
//! **A measurement is the same number wherever it is made.** Which pixels a
//! selection covers, and what their statistics are, is decided here rather
//! than by each plugin: a [`Roi`] is rasterized to [`RowSpans`] by ImageJ's
//! rules, [`RegionStats`] sums the samples under them exactly and in a fixed
//! order, and a [`Table`] writes the results as CSV that reads back to the
//! same bits. So the host's outline, one plugin's mean and another's agree
//! with each other, and with ImageJ's on the same region — apart from two
//! differences kept on purpose: a polyline with a vertex repeated covers the
//! pixels of the same line without the repeat (see [`selection`]), and
//! *RawIntDen* is the sum of the raw samples on every image, where ImageJ
//! reports the sum of calibrated values for a 16-bit image with a value
//! calibration (see [`Measurement::RawIntDen`]). See [`selection`],
//! [`measure`] and [`table`].
//!
//! # Licence
//!
//! MPL-2.0 — deliberately weaker copyleft than the GPL-3.0 application, because
//! a plugin must depend on this crate and a copyleft SDK would force its licence
//! on every plugin, including ones a hardware vendor might ship.

pub mod animation;
pub mod export;
pub mod host;
pub mod image;
pub mod import;
pub mod measure;
pub mod meta;
pub mod params;
pub mod plot;
pub mod plugin;
pub mod selection;
pub mod spans;
pub mod stream;
pub mod table;

pub use animation::{Animation, AnimationOutput, MovieResolution, Pose};
pub use export::{ExportRequest, Exporter};
pub use host::{HostContext, HostContextExt, Lane, NativeBuf, NativeMut};
pub use image::{
    ChannelView, ImageInfo, Lut, PixelType, Plane, ViewParams, VolumeMode, VolumeView,
};
pub use import::{Confidence, FileType, ImportHost, ImportRequest, ImportResult, Importer};
pub use measure::{Calibration, Measurement, RegionStats, Sample, Summary};
pub use meta::{DisplayMode, Spacing, StackInfo};
pub use params::{ParamDecl, ParamKind, ParamValue, Params};
pub use plot::{Plot, Selection, SelectionKind, Series};
pub use plugin::{
    DocumentResult, ImageResult, ImageSpec, Outcome, PlaneData, PlaneRef, Plugin, PluginError,
    PluginInfo, StreamTarget,
};
pub use selection::{Bounds, Roi, Shape, Vertex};
pub use spans::{RowSpans, Span};
pub use stream::ImageStream;
pub use table::{Column, ColumnData, Table};

/// The contract's version.
///
/// Bumped only when the *shape* of the contract changes. The `.dll` lane puts
/// the major version in the exported symbol name, so a host looking for v2 does
/// not find a v1 plugin's entry point at all — the mismatch is a clean missing
/// symbol at load rather than two sides disagreeing about a struct layout after
/// the call has already begun.
pub const API_VERSION_MAJOR: u32 = 1;
/// 4: results streamed during the run — [`ImageStream`], [`ImageSpec`],
/// [`PlaneRef`], [`Outcome::Streamed`] and the four [`HostContext`] methods
/// behind them. Carried by the C ABI's existing sink, so the ABI is unchanged.
/// 5: [`Outcome::NewDocuments`] lets a plugin return several independent
/// images, with each image carrying its own display LUTs.
/// 6: planes read into the plugin's own memory. The reads a host provides
/// take a slice ([`HostContext::read_plane_f32_into`] and
/// [`HostContext::read_plane_u16_into`]), with the `Vec` forms in
/// [`HostContextExt`]; and [`HostContext::read_plane_native`], with
/// [`NativeMut`], [`NativeBuf`] and [`HostContextExt::read_plane_native_buf`],
/// reads a plane in the stack's own type, carried by the C ABI's minor 9.
/// 7: wide samples. [`PixelType`] gains `U32`, `I32` and `F64`, and
/// [`PlaneData`], [`PlaneRef`], [`NativeMut`] and [`NativeBuf`] the `U32`
/// and `F64` lanes they travel in, an `I32`'s samples as their bits in `U32`;
/// [`NativeMut::narrow_from_f64`] stores a double in any of them, exactly
/// for every 32-bit integer. [`HostContext::read_plane_f64_into`] reads a
/// plane in the file's units without `f32`'s rounding, and
/// [`HostContext::check_plane`], which was `plane_len`, is asked across the
/// C table too. Carried by the C ABI's minor 10.
/// 8: selections with vertices and the analysis vocabulary. [`Shape`] gains
/// `Polygon`, `Polyline` and `Points`, and [`Roi`] carries the vertices and
/// is no longer `Copy`; [`RowSpans`] says which pixels a region covers
/// (ImageJ's rule), [`RegionStats`] measures them and [`Table`] holds
/// results. No C ABI change: a host hands a vertex shape across it as the
/// tight box of the pixels it covers.
/// 9: reads of part of a plane. [`HostContext::read_region_f32_into`],
/// [`HostContext::read_region_f64_into`] and [`HostContext::read_region_native`]
/// read a box of a plane, with the `Vec` forms in [`HostContextExt`];
/// [`ImageInfo::region_len`], [`ImageInfo::fits_region`] and
/// [`NativeMut::fits_region`] check a box, and [`ImageInfo::copy_region`]
/// cuts one out of a plane held whole. The reads are provided from
/// the whole-plane reads, so a host that does not override them still
/// answers. Carried by the C ABI's minor 11, which also carries a selection's
/// vertices, so a polygon, a polyline or points reach a plugin across it as
/// themselves.
/// 10: [`Outcome::Table`], a [`Table`] of results for the host to show and
/// save as CSV, and [`table::CsvF64`], a number as that CSV writes it.
/// Carried by the C ABI's minor 12, a column a call.
pub const API_VERSION_MINOR: u32 = 10;
