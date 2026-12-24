//! A [`HostContext`] backed by a loaded [`Document`].
//!
//! This is what a plugin actually talks to for the in-process lane. The
//! `.dll`/`.so` lane will wrap the same object behind a C vtable rather than
//! replace it, which is why the trait is implemented here — against the viewer's
//! own state — and not in the app.

use fasttiff_plugin_api::{
    ChannelView, DisplayMode, HostContext, ImageInfo, ImageSpec, Lut, NativeMut, PixelType, Plane,
    PlaneRef, PluginError, Spacing, StackInfo, ViewParams, VolumeMode, VolumeView,
};

use super::result::{ResultDest, ResultTiff, ResultWriter};
use crate::dimensions::plane_index;
use crate::display::Dims;
use crate::document::{Document, SampleUnits, Window};
use crate::snapshot::{span_floor, windowed};
use anyhow::{bail, Context};
use fast_tiff_lib::units::{Display, File, FileF64, Stored, Units};
use fast_tiff_lib::{ByteOrder, Crop, DecodeScratch, Frame, SampleFormat, TiffStack};
use scivis_render::ChannelKind;
use std::sync::Arc;

/// Everything a plugin can reach for one run.
///
/// Owns what it needs rather than borrowing the [`Document`], which is what lets a
/// run happen on a worker thread while the window keeps drawing. The pixels are
/// not copied to get there: `tiff` is a second handle on the *same* indexed
/// file — one memory map, shared — and the two fields beside it are the plane
/// layout, which is three `usize`s and a `bool`.
///
/// Everything here is read-only for the run's duration. That is the whole
/// reason no lock is needed: a `TiffStack` is never mutated after it is
/// indexed, so a worker reading it cannot race the window reading it.
pub struct StackHost {
    tiff: Arc<TiffStack>,
    /// The c/z/t interpretation in force when the run started, copied because
    /// the user may change it while a long run is going and a plugin must not
    /// see the axes move underneath it.
    dims: Dims,
    /// Whether display channels are an IFD's sample planes rather than separate
    /// IFDs. Part of the same frozen layout as `dims`.
    rgb: bool,
    /// How each displayed channel is drawn, which a `u16` read reproduces:
    /// from an integer texture, or as floats. Part of the same frozen state.
    units: Vec<SampleUnits>,
    image: ImageInfo,
    view: ViewParams,
    info: StackInfo,
    /// What a plane read needs between the file and the plugin's buffer — a
    /// strip's worth of decompressed bytes — reused between reads, so a run
    /// that reads a thousand planes of a compressed stack does not allocate a
    /// thousand of them.
    ///
    /// Only the reads that genuinely need an intermediate touch it. The
    /// common case — an uncompressed, native-order frame, which is what this
    /// library's own writer and ImageJ both produce — is read straight from
    /// the memory map into the plugin's buffer and leaves this empty. That
    /// buffer is the plugin's own memory, across the C boundary too: the
    /// host's callbacks hand this the plugin's slice rather than one of their
    /// own to copy from.
    scratch: DecodeScratch,
    /// A plane in the file's units, for the reads that have to go through
    /// one: a `u16` read of a float channel, windowed from its values, and a
    /// native read of a frame whose samples are not of the type
    /// [`image`](HostContext::image) reports, frame 0's, narrowed from them.
    /// (The index holds every frame to frame 0's size and depth, but not to
    /// its sign or format.) Kept for the run; empty unless such a plane is
    /// read.
    values: Vec<f32>,
    /// `values` in `f64`, for a native read into a lane `f32` would round —
    /// 32-bit integers and doubles — of a frame not of the reported type.
    /// Kept for the run; empty unless such a plane is read.
    values64: Vec<f64>,
    /// The strips or tiles covering a region a plugin reads, decoded, when
    /// they are more than the region — a stripped frame's full-width rows,
    /// or tiles reaching past the box — and are not the file's own bytes to
    /// borrow: the box is copied out of them, at most `pieces_at_once` bytes
    /// of them at a time. In `u64`s, so it is aligned for every sample type
    /// and one buffer serves them all; kept for the run, grown to the
    /// largest such read and never shrunk, so this buffer is allocated once
    /// for a trace of a region through a thousand planes. Empty unless such
    /// a region is read.
    pieces: Vec<u64>,
    /// The most bytes of `pieces` a region read decodes at once:
    /// [`PIECES_AT_ONCE`], or less in a test, to make every box go a group
    /// of pieces at a time.
    pieces_at_once: usize,
    /// Whether a native read has said, this run, that it changed a plane's
    /// values to store them in the stack's type: said once, at the first.
    narrowed: bool,
    /// The regions the user has drawn, if any. See
    /// [`HostContext::selection`](fasttiff_plugin_api::HostContext::selection).
    selection: Vec<fasttiff_plugin_api::Roi>,
    /// What the dialog holds, while this host exists to answer a `params`
    /// call. Empty for a run.
    pending: fasttiff_plugin_api::Params,
    /// Whether an animation the plugin being asked started is running. See
    /// [`HostContext::animating`].
    animating: bool,
    /// Messages the plugin logged, drained by the caller when the run ends.
    pub messages: Vec<String>,
    /// Set by the UI thread to ask the plugin to stop.
    cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Last reported progress, `0.0..=1.0`.
    pub progress: std::sync::Arc<std::sync::atomic::AtomicU32>,
    /// Where a result the plugin streams is written, when this host takes
    /// results plane by plane. `None` takes them only whole.
    results: Option<ResultDest>,
    /// The result being streamed, from the plugin's `begin_image` until the
    /// caller takes it. Dropping it unfinished deletes its file.
    streamed: Option<ResultWriter>,
    /// Completed members of a multi-document streamed result. Kept apart from
    /// `streamed` so beginning channel two cannot overwrite channel one.
    completed: Vec<ResultTiff>,
    /// Explicit tables for the result currently being declared. Normally a
    /// result inherits `view.luts`; a channel split deliberately supplies one
    /// source table for its one output channel.
    result_luts: Option<Vec<Lut>>,
}

impl StackHost {
    pub fn new(stack: &Document, view: ViewParams) -> Self {
        StackHost {
            image: describe_image(stack),
            info: describe_stack(stack),
            view,
            tiff: Arc::clone(&stack.tiff),
            dims: stack.display.dims(),
            rgb: stack.display.layout().shown_as_rgb(),
            units: stack.display.settings().iter().map(|s| s.units).collect(),
            scratch: DecodeScratch::new(),
            values: Vec::new(),
            values64: Vec::new(),
            pieces: Vec::new(),
            pieces_at_once: PIECES_AT_ONCE,
            narrowed: false,
            selection: Vec::new(),
            pending: Default::default(),
            animating: false,
            messages: Vec::new(),
            cancel: None,
            progress: std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0)),
            results: None,
            streamed: None,
            completed: Vec::new(),
            result_luts: None,
        }
    }

    /// Say, once a run, that a native read of `plane`, whose frame stores
    /// `depth`, changed values to store them in the stack's type: what a
    /// tool keeping that type (Z Project's Max and Min, Crop, the slice
    /// tools) made of them is then not the file's values. Not said again,
    /// so a stack of a thousand such frames logs one line.
    fn note_narrowed(&mut self, plane: Plane, (bits, format): (u16, SampleFormat)) {
        self.narrowed = true;
        let format = match format {
            SampleFormat::UnsignedInt => "unsigned integers",
            SampleFormat::SignedInt => "signed integers",
            SampleFormat::Float => "floats",
        };
        let ty = self.image.pixel_type;
        self.log(&format!(
            "plane (c{}, z{}, t{}) holds values the stack's type, {ty:?}, cannot: its \
             samples are {bits}-bit {format}, and they were rounded and clamped into \
             {ty:?} as they were read. Planes after it are not reported.",
            plane.c, plane.z, plane.t
        ));
    }

    /// Take a result plane by plane, writing it to `dest` as it arrives.
    ///
    /// What the app's runs are built with, so a registration's result is
    /// never whole in memory: each plane the plugin pushes is written to the
    /// result's file and let go, and [`take_result`](Self::take_result) has
    /// the file when the run is over. Without this the host takes results
    /// only whole, which is what a test that wants an [`ImageResult`] in hand
    /// wants — and what every host did before.
    ///
    /// The result is written with the colour tables of the view the run was
    /// given (`ViewParams::luts`), the source's tables as the run started.
    ///
    /// [`ImageResult`]: fasttiff_plugin_api::ImageResult
    pub fn streaming_to(mut self, dest: ResultDest) -> Self {
        self.results = Some(dest);
        self
    }

    /// Where a streamed result is written, if this host takes one.
    pub fn result_dest(&self) -> Option<&ResultDest> {
        self.results.as_ref()
    }

    /// The result the plugin streamed in this run, finished: its file closed
    /// and readable. `None` when nothing was streamed.
    ///
    /// Fails, deleting what was written, when fewer planes arrived than were
    /// declared.
    pub fn take_result(&mut self) -> Option<anyhow::Result<ResultTiff>> {
        self.streamed.take().map(ResultWriter::finish)
    }

    /// Close the current streamed document and retain it for a multi-document
    /// result. Called by the ABI sink between documents.
    pub fn finish_document(&mut self) -> Result<(), PluginError> {
        let Some(result) = self.take_result() else {
            return Err(PluginError::failed(
                "the plugin finished a document without declaring one",
            ));
        };
        self.completed
            .push(result.map_err(|e| PluginError::failed(format!("{e:#}")))?);
        self.result_luts = None;
        Ok(())
    }

    /// Use explicit lookup tables for the result currently being declared.
    /// The ABI sink calls this before its first plane, so `begin_image` picks
    /// them when it creates the writer.
    pub fn set_result_luts(&mut self, luts: Vec<Lut>) -> Result<(), PluginError> {
        if let Some(writer) = &mut self.streamed {
            // The C sink may receive the tables after its first plane. TIFF's
            // directory is still pending, so the writer can amend them.
            writer
                .set_luts(luts)
                .map_err(|e| PluginError::failed(format!("{e:#}")))?;
        } else {
            self.result_luts = Some(luts);
        }
        Ok(())
    }

    /// Take all documents a multi-document result streamed.
    pub fn take_documents(&mut self) -> Vec<ResultTiff> {
        std::mem::take(&mut self.completed)
    }

    /// Throw away whatever the plugin streamed: the run did not end with it.
    /// Its file goes with it.
    pub fn discard_result(&mut self) {
        self.streamed = None;
        self.completed.clear();
        self.result_luts = None;
    }

    /// Whether the user has asked this run to stop.
    pub fn cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// A run's outcome with a streamed result read back into the image outcome
    /// its target names: the answer [`Plugin::run`] gave before results could
    /// be streamed.
    ///
    /// For tests and tools that want the pixels in hand. The app never does
    /// this — it opens the file — and anything else is handed back as it was,
    /// a result streamed for it discarded.
    ///
    /// [`Plugin::run`]: fasttiff_plugin_api::Plugin::run
    pub fn collect(
        &mut self,
        outcome: Result<fasttiff_plugin_api::Outcome, PluginError>,
    ) -> Result<fasttiff_plugin_api::Outcome, PluginError> {
        use fasttiff_plugin_api::{Outcome, StreamTarget};
        let outcome = match outcome {
            Ok(o) => o,
            Err(e) => {
                self.discard_result();
                return Err(e);
            }
        };
        let Outcome::Streamed { target } = outcome else {
            self.discard_result();
            return Ok(outcome);
        };
        if matches!(target, StreamTarget::NewDocuments) {
            self.discard_result();
            return Err(PluginError::unsupported(
                "this host cannot collect multiple streamed documents",
            ));
        }
        let finished = self.take_result().ok_or_else(|| {
            PluginError::failed("the plugin said it streamed a result, and none arrived")
        })?;
        let image = finished
            .and_then(|r| r.to_image())
            .map_err(|e| PluginError::failed(format!("{e:#}")))?;
        let image = Box::new(image);
        Ok(match target {
            StreamTarget::NewDocument => Outcome::NewDocument(image),
            StreamTarget::NewDocuments => unreachable!("handled above"),
            StreamTarget::ReplaceDocument => Outcome::ReplaceDocument(image),
            StreamTarget::SaveToFile { path } => Outcome::SaveToFile { image, path },
        })
    }

    /// Replace the metadata this host reports.
    ///
    /// The stack's own is right almost always; this exists for the cases where
    /// the caller knows better — a document assembled from a plugin result,
    /// which has metadata the written bytes do not carry — and for tests, which
    /// need to state exactly what a plugin should see.
    pub fn with_info(mut self, info: StackInfo) -> Self {
        self.info = info;
        self
    }

    /// Hand the plugin the dialog values chosen so far.
    ///
    /// Only meaningful for the host built to ask a plugin what its dialog
    /// should be: the plugin reads these and may declare a different set of
    /// controls, which is how a dialog follows the method chosen in it. For a
    /// run the values arrive as the run's own argument and this stays empty.
    pub fn with_pending_params(mut self, pending: fasttiff_plugin_api::Params) -> Self {
        self.pending = pending;
        self
    }

    /// Hand the plugin the regions the user has drawn.
    ///
    /// Snapshotted for the run, like the view is: a selection that changed
    /// underneath a running measurement would give a trace of two different
    /// regions at once. The host runs the plugin again for the new one instead.
    pub fn with_selection(mut self, selection: Vec<fasttiff_plugin_api::Roi>) -> Self {
        self.selection = selection;
        self
    }

    /// Say whether an animation this plugin started is running — what its
    /// dialog reads to offer Play or Stop.
    ///
    /// The caller answers for the plugin it is about to ask, not for the view:
    /// another plugin's animation is not this one's to stop.
    pub fn with_animating(mut self, animating: bool) -> Self {
        self.animating = animating;
        self
    }

    /// Wire up a cancel flag the UI can set while the run is in flight.
    pub fn with_cancel(
        mut self,
        flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
        progress: std::sync::Arc<std::sync::atomic::AtomicU32>,
    ) -> Self {
        self.cancel = Some(flag);
        self.progress = progress;
        self
    }

    /// Resolve `(c, z, t)` to the IFD and sample plane holding it.
    ///
    /// Goes through [`plane_index`], the one definition the 2D and 3D views also
    /// use — a second formula here is exactly the bug that made that function
    /// necessary.
    fn locate(&self, p: Plane) -> Result<(usize, usize), PluginError> {
        if !self.image.contains(p.c, p.z, p.t) {
            return Err(PluginError::OutOfRange(format!(
                "plane (c{}, z{}, t{}) is outside {}x{}x{}",
                p.c, p.z, p.t, self.image.channels, self.image.slices, self.image.frames
            )));
        }
        let (ifd, sample) = plane_index(self.dims, self.rgb, p.c, p.z, p.t);
        if ifd >= self.tiff.frames.len() {
            // Reachable: the metadata can describe more planes than the file
            // holds (a multi-file OME set gives every file the whole
            // dataset's dimensions). `dimensions::clamp_to_available` trims
            // that at load, but a plugin asking directly deserves the reason
            // rather than a panic.
            return Err(PluginError::OutOfRange(format!(
                "plane (c{}, z{}, t{}) maps to IFD {ifd}, but the file has {}",
                p.c,
                p.z,
                p.t,
                self.tiff.frames.len()
            )));
        }
        Ok((ifd, sample))
    }

    /// `part` of `plane`, which is sample `sample` of IFD `ifd`, decoded in
    /// `units` into `out`: what the `f32` and `f64` region reads are.
    fn read_part<U: Units>(
        &mut self,
        plane: Plane,
        (ifd, sample): (usize, usize),
        part: Part,
        units: U,
        out: &mut [U::Sample],
    ) -> Result<(), PluginError> {
        let failed = |e: anyhow::Error| decoding_failed(plane, &e);
        let frame = self.tiff.frame(ifd).map_err(|e| failed(e.into()))?;
        let mut reader = Reader {
            frame: &frame,
            size: (self.image.width, self.image.height),
            sample,
            part,
            scratch: &mut self.scratch,
            pieces: &mut self.pieces,
            pieces_at_once: self.pieces_at_once,
        };
        reader.read(units, out).map_err(failed)
    }

    // Straight into `out`, and in one pass where the frame stores its
    // samples in the type `image()` reports, which is every frame of a stack
    // whose frames are frame 0's kind: read as stored, in this machine's
    // byte order, so an uncompressed frame is one copy out of the memory
    // map. 32-bit integers are read so too, the U32 lane taking an I32
    // stack's samples as their bits. Signed 8-bit, reported as I16, is
    // widened inside `out`. An F32 stack (32-bit floats and half floats,
    // which `f32` holds exactly) is read in the file's units, and an F64
    // stack (doubles, and 64-bit integers, exact to 2^53) in the file's units
    // as `f64`, which for a frame of doubles in this machine's order is one
    // copy too. A frame of another sign or format than frame 0's is read in
    // the file's units — as `f64` for the wide lanes, which `f32` would round
    // — and narrowed, which is what a plugin reading them and narrowing gets;
    // a depth the `f32` read refuses (8-bit floats) is refused here too
    // rather than handed over as raw bits. Narrowing such a frame can change
    // a value — 40 000 in a frame of unsigned samples, read into a stack
    // whose frame 0 is signed, is 32 767 — and a tool keeping the type would
    // then give a result smaller than its own source, so the first plane that
    // loses a value says so in the run's log.
    //
    // All of it for `part` of the plane, the whole of it or a box: `out` is
    // that part's samples, and so is every buffer read through on the way.
    fn read_native(
        &mut self,
        plane: Plane,
        (ifd, sample): (usize, usize),
        part: Part,
        out: NativeMut<'_>,
    ) -> Result<(), PluginError> {
        let failed = |e: anyhow::Error| decoding_failed(plane, &e);
        let frame = self.tiff.frame(ifd).map_err(|e| failed(e.into()))?;
        let depth = (frame.info().bits_per_sample, frame.info().sample_format);
        let stored = Stored(ByteOrder::host());
        let mut reader = Reader {
            frame: &frame,
            size: (self.image.width, self.image.height),
            sample,
            part,
            scratch: &mut self.scratch,
            pieces: &mut self.pieces,
            pieces_at_once: self.pieces_at_once,
        };
        use SampleFormat::{SignedInt, UnsignedInt};
        // Whether a narrowed plane lost a value, while that has not been said.
        let mut changed = false;
        let read = match (out, self.image.pixel_type, depth) {
            (NativeMut::U8(o), PixelType::U8, (4, _) | (8, UnsignedInt)) => reader.read(stored, o),
            (NativeMut::U16(o), PixelType::U16, (16, UnsignedInt))
            | (NativeMut::U16(o), PixelType::I16, (16, SignedInt)) => {
                reader.read(stored, bytemuck::cast_slice_mut(o))
            }
            (NativeMut::U16(o), PixelType::I16, (8, SignedInt)) => read_i8_widened(&mut reader, o),
            (NativeMut::F32(o), PixelType::F32, _) => reader.read(File, o),
            (NativeMut::U32(o), PixelType::U32, (32, UnsignedInt))
            | (NativeMut::U32(o), PixelType::I32, (32, SignedInt)) => {
                reader.read(stored, bytemuck::cast_slice_mut(o))
            }
            (NativeMut::F64(o), PixelType::F64, _) => reader.read(FileF64, o),
            (mut out, ty, _) if out.is_wide() => {
                let values = plane_of_values(&mut self.values64, out.len())?;
                reader.read(FileF64, values).map_err(failed)?;
                changed = !self.narrowed && narrowing_changes(ty, values);
                out.narrow_from_f64(ty, values)?;
                Ok(())
            }
            (mut out, ty, _) => {
                let values = plane_of_values(&mut self.values, out.len())?;
                reader.read(File, values).map_err(failed)?;
                changed = !self.narrowed && narrowing_changes(ty, values);
                out.narrow_from(ty, values)?;
                Ok(())
            }
        };
        read.map_err(failed)?;
        if changed {
            self.note_narrowed(plane, depth);
        }
        Ok(())
    }
}

/// What part of a plane a read is of.
#[derive(Clone, Copy, Debug)]
enum Part {
    /// All of it.
    Whole,
    /// The box `(x, y, width, height)`, which is inside the plane and has a
    /// pixel: the read's caller checked ([`ImageInfo::fits_region`]).
    Region((u32, u32, u32, u32)),
}

/// What a read of part of one frame's plane needs: the frame, which plane of
/// it, which part, and the host's buffers to decode through.
struct Reader<'r, 'f> {
    frame: &'r Frame<'f>,
    /// The stack's plane size, `image()`'s, which a region is a box of.
    size: (u32, u32),
    sample: usize,
    part: Part,
    scratch: &'r mut DecodeScratch,
    pieces: &'r mut Vec<u64>,
    /// The most bytes of `pieces` decoded at once.
    pieces_at_once: usize,
}

/// The most bytes of the pieces covering a box a region read decodes into
/// the host's buffer at once. A box over more is read a group of whole
/// strips or tile rows at a time, each group's rows of the box copied out
/// before the next is decoded: the same pieces, each decoded once, with the
/// buffer held to this (or one piece row, when that is more) rather than to
/// every covering row at full width — a whole plane of `f64`, 128 MiB of a
/// 4096x4096 one, for the box around a vertical line.
///
/// Measured on 2048- and 4096-wide 16-bit planes, read as `f64` and `f32`:
/// a bound of 1 to 4 MiB reads as fast as any, a box over many groups
/// about twice as fast as holding them all (the groups stay in cache),
/// 8 MiB a little slower and 32 MiB as slow as all at once.
const PIECES_AT_ONCE: usize = 2 << 20;

impl<'f> Reader<'_, 'f> {
    /// The part, in `units`, into `out`, which is exactly the part's samples
    /// long: a plane read's [`plane_len`](Frame::plane_len), or a box's
    /// pixels times the elements one pixel takes in `units` (its bytes, for
    /// [`Stored`]).
    ///
    /// A box decodes only the strips or tiles covering it, the frame cropped
    /// to them ([`Frame::crop`]) — for a stripped frame its full-width rows,
    /// from a frame stored uncompressed a plane to a run just the box's rows
    /// ([`Frame::uncompressed_rows`]). Pieces that are exactly the box are
    /// decoded straight into `out`; otherwise the box is copied out of the
    /// file's own bytes where the read would borrow them, or out of the
    /// pieces decoded into the host's buffer, at most `pieces_at_once`
    /// bytes of them ([`PIECES_AT_ONCE`]) at a time.
    fn read<U: Units>(&mut self, units: U, out: &mut [U::Sample]) -> anyhow::Result<()> {
        let (x, y, w, h) = match self.part {
            Part::Whole => {
                self.frame
                    .read_into(units, self.sample, &mut [out], self.scratch)?;
                return Ok(());
            }
            Part::Region(region) => region,
        };
        let (width, height) = (self.frame.info().width, self.frame.info().height);
        if (width, height) != self.size {
            // As a plane read refuses a frame whose plane is not frame 0's
            // length: a box of it would be other pixels than the plugin asked.
            bail!(
                "its frame is {width}x{height} pixels where the stack's planes are {}x{}",
                self.size.0,
                self.size.1
            );
        }
        let (rows, cols) = (y..y + h, x..x + w);
        let (sub, cov_cols, cov_rows, any_rows) = self.cover(cols.clone(), rows.clone())?;
        let n = sub.plane_len(units)?;
        let held = (cov_cols.len(), cov_rows.len());
        // Elements one pixel takes: 1, or a sample's bytes in `Stored`.
        let k = n.checked_div(held.0 * held.1).unwrap_or(0);
        if k == 0 || k * held.0 * held.1 != n || out.len() != w as usize * h as usize * k {
            bail!(
                "the {w}x{h} box at ({x}, {y}) is {} elements, and its pieces {n}",
                out.len()
            );
        }
        if cov_cols == cols && cov_rows == rows {
            sub.read_into(units, self.sample, &mut [out], self.scratch)?;
            return Ok(());
        }
        if let Some(pixels) = sub.borrowed(units, self.sample) {
            copy_box(
                &pixels,
                (cov_cols.start, cov_rows.start),
                held.0,
                (x, y, w),
                k,
                out,
            );
            return Ok(());
        }
        // Rows of the pieces, at their full width, that fit the bound: whole
        // pieces of them, at least one.
        let row_bytes = held.0 * k * std::mem::size_of::<U::Sample>();
        let piece_rows = if any_rows {
            1
        } else {
            let info = self.frame.info();
            info.tile_size
                .map_or(info.rows_per_strip, |(_, th)| th)
                .max(1) as usize
        };
        let fit = (self.pieces_at_once / row_bytes.max(1)).max(1);
        let group = (fit / piece_rows).max(1).saturating_mul(piece_rows);
        if group >= held.1 {
            let decoded = typed::<U::Sample>(self.pieces, n)?;
            sub.read_into(units, self.sample, &mut [&mut *decoded], self.scratch)?;
            copy_box(
                decoded,
                (cov_cols.start, cov_rows.start),
                held.0,
                (x, y, w),
                k,
                out,
            );
            return Ok(());
        }
        let run = w as usize * k;
        let mut top = y;
        while top < y + h {
            // To the end of the group the row `top` starts in: a piece
            // boundary, so the next group starts on one and no piece is
            // decoded twice.
            let first = top - top % piece_rows as u32;
            let end = first
                .saturating_add(u32::try_from(group).unwrap_or(u32::MAX))
                .min(y + h);
            let (sub, cols_held, rows_held, _) = self.cover(cols.clone(), top..end)?;
            let into = &mut out[(top - y) as usize * run..(end - y) as usize * run];
            if cols_held == cols && rows_held == (top..end) {
                sub.read_into(units, self.sample, &mut [into], self.scratch)?;
            } else {
                let n = sub.plane_len(units)?;
                if n != cols_held.len() * rows_held.len() * k {
                    bail!("the pieces covering rows {top}..{end} are {n} elements");
                }
                let decoded = typed::<U::Sample>(self.pieces, n)?;
                sub.read_into(units, self.sample, &mut [&mut *decoded], self.scratch)?;
                let at = (cols_held.start, rows_held.start);
                copy_box(decoded, at, cols_held.len(), (x, top, w), k, into);
            }
            top = end;
        }
        Ok(())
    }

    /// The pieces of the frame covering the box `cols` x `rows`, as a frame
    /// of their own, the columns and rows of the frame they hold, and
    /// whether they could have been cut at any row: just the box's rows of a
    /// frame stored uncompressed a plane to a run, or the frame cropped to
    /// its strips or tiles, snapped outward to them.
    fn cover(
        &self,
        cols: std::ops::Range<u32>,
        rows: std::ops::Range<u32>,
    ) -> anyhow::Result<(Frame<'f>, std::ops::Range<u32>, std::ops::Range<u32>, bool)> {
        if let Some(band) = self.frame.uncompressed_rows(rows.clone()) {
            return Ok((band, 0..self.frame.info().width, rows, true));
        }
        let (sub, cov) = self.frame.crop(Crop::Region { cols, rows })?;
        Ok((sub, cov.cols, cov.rows, false))
    }
}

/// Copy the box `(x, y, w)` — `out`'s rows, `w` pixels wide — out of
/// `from`, pieces whose top-left pixel is `at` in the frame and that are
/// `across` pixels wide, `k` elements a pixel.
fn copy_box<S: Copy>(
    from: &[S],
    at: (u32, u32),
    across: usize,
    (x, y, w): (u32, u32, u32),
    k: usize,
    out: &mut [S],
) {
    let (row, run) = (across * k, w as usize * k);
    let left = (x - at.0) as usize * k;
    let top = (y - at.1) as usize;
    for (r, dst) in out.chunks_exact_mut(run).enumerate() {
        let start = (top + r) * row + left;
        dst.copy_from_slice(&from[start..start + run]);
    }
}

/// The first `n` samples of `S` of `words`, grown fallibly to hold them if
/// it does not: the host's buffer for a region's pieces, whatever their type.
fn typed<S: bytemuck::Pod>(words: &mut Vec<u64>, n: usize) -> anyhow::Result<&mut [S]> {
    let bytes = n
        .checked_mul(std::mem::size_of::<S>())
        .context("the pieces covering the region are more than memory holds")?;
    let need = bytes.div_ceil(8);
    if words.len() < need {
        words
            .try_reserve_exact(need - words.len())
            .ok()
            .with_context(|| format!("{bytes} bytes for the pieces covering the region"))?;
        words.resize(need, 0);
    }
    // A sample is 1, 2, 4 or 8 bytes, each dividing a `u64`'s 8 and
    // aligned by its alignment.
    let all: &mut [S] = bytemuck::cast_slice_mut(&mut words[..need]);
    Ok(&mut all[..n])
}

impl HostContext for StackHost {
    fn frame_axis_is_z(&self) -> bool {
        let meta = &self.tiff.meta;
        self.dims.slices == 1
            && self.dims.frames > 1
            && meta.frames == 1
            && meta.slices >= self.dims.frames
            && meta.channels.max(1) == self.dims.channels
    }

    fn image(&self) -> ImageInfo {
        self.image
    }

    fn view(&self) -> &ViewParams {
        &self.view
    }

    fn stack_info(&self) -> &StackInfo {
        &self.info
    }

    fn selection(&self) -> fasttiff_plugin_api::Selection<'_> {
        &self.selection
    }

    fn pending_params(&self) -> &fasttiff_plugin_api::Params {
        &self.pending
    }

    fn animating(&self) -> bool {
        self.animating
    }

    // Both reads decode straight into `out` — the plugin's own buffer, across
    // the C boundary as well — and write every sample of it or fail. The
    // decode checks `out` against the plane's length before it writes, so a
    // frame whose size is not frame 0's (the `image()` every plugin sizes
    // from) is refused rather than read short.

    fn read_plane_u16_into(&mut self, plane: Plane, out: &mut [u16]) -> Result<(), PluginError> {
        let (ifd, sample) = self.locate(plane)?;
        fits_plane(&self.image, plane, out.len())?;
        let failed = |e: fast_tiff_lib::Error| decoding_failed(plane, &anyhow::Error::from(e));
        let frame = self.tiff.frame(ifd).map_err(failed)?;
        // Chosen by how the channel is drawn, which is the stack's, rather
        // than by what this frame holds: a frame of 16-bit integers in a
        // half-float stack is a float channel's too.
        let float = match self.units.get(plane.c) {
            Some(units) => units.kind() == ChannelKind::Float,
            None => matches!(
                self.image.pixel_type,
                PixelType::F32 | PixelType::U32 | PixelType::I32 | PixelType::F64
            ),
        };
        // An integer channel's samples come as they are, on the display
        // scale: the plugin applies the window.
        if !float {
            let units = Display { range: None };
            return frame
                .read_into(units, sample, &mut [out], &mut self.scratch)
                .map(drop)
                .map_err(failed);
        }
        // A float channel's, floats of any depth or 32- and 64-bit integers,
        // come through the contrast window, as they are drawn: from their
        // values, with the shader's floor on the window's span, which for a
        // float channel lets a window narrower than `f32::EPSILON` over data
        // that small be drawn as it is set. The window is in the channel's
        // own units, the file's values. A plugin wanting the values
        // themselves asks for f32 instead.
        let window = self
            .view
            .channels
            .get(plane.c)
            .map(|c| Window::new(c.min, c.max));
        let values = plane_of_values(&mut self.values, out.len())?;
        frame
            .read_into(File, sample, &mut [&mut *values], &mut self.scratch)
            .map_err(failed)?;
        window_values(values, window, out);
        Ok(())
    }

    fn read_plane_f32_into(&mut self, plane: Plane, out: &mut [f32]) -> Result<(), PluginError> {
        let (ifd, sample) = self.locate(plane)?;
        fits_plane(&self.image, plane, out.len())?;
        // One definition of a sample's value in the file's units, so a
        // plugin's mean and anything else measuring the same pixels cannot
        // disagree. See `crate::planes`.
        crate::planes::plane_f32_into(&self.tiff, ifd, sample, out, &mut self.scratch)
            .map_err(|e| decoding_failed(plane, &e))
    }

    // The values `read_plane_f32_into` gives without its rounding, straight
    // into `out` too: fast-tiff-lib's `FileF64` units, exact for every
    // integer of 32 bits or fewer and every double, where `f32` holds
    // integers exactly only to 2^24. A 64-bit integer past 2^53 is the
    // nearest double.
    fn read_plane_f64_into(&mut self, plane: Plane, out: &mut [f64]) -> Result<(), PluginError> {
        let (ifd, sample) = self.locate(plane)?;
        fits_plane(&self.image, plane, out.len())?;
        let failed = |e: fast_tiff_lib::Error| decoding_failed(plane, &anyhow::Error::from(e));
        let frame = self.tiff.frame(ifd).map_err(failed)?;
        frame
            .read_into(FileF64, sample, &mut [out], &mut self.scratch)
            .map(drop)
            .map_err(failed)
    }

    // Straight into `out` as well, in the stack's own type: see
    // `StackHost::read_native`, which the region read shares.
    fn read_plane_native(&mut self, plane: Plane, out: NativeMut<'_>) -> Result<(), PluginError> {
        let at = self.locate(plane)?;
        out.fits(&self.image, plane)?;
        self.read_native(plane, at, Part::Whole, out)
    }

    // A box of a plane: only the strips or tiles covering it are decoded
    // (`Reader::read`), and the box is copied out of them, or decoded
    // straight into the plugin's buffer when they are exactly the box. The
    // values are the whole-plane reads' at those pixels, by the same units.
    fn read_region_f32_into(
        &mut self,
        plane: Plane,
        region: (u32, u32, u32, u32),
        out: &mut [f32],
    ) -> Result<(), PluginError> {
        let at = self.locate(plane)?;
        self.image.fits_region(plane, region, out.len())?;
        self.read_part(plane, at, Part::Region(region), File, out)
    }

    fn read_region_f64_into(
        &mut self,
        plane: Plane,
        region: (u32, u32, u32, u32),
        out: &mut [f64],
    ) -> Result<(), PluginError> {
        let at = self.locate(plane)?;
        self.image.fits_region(plane, region, out.len())?;
        self.read_part(plane, at, Part::Region(region), FileF64, out)
    }

    fn read_region_native(
        &mut self,
        plane: Plane,
        region: (u32, u32, u32, u32),
        out: NativeMut<'_>,
    ) -> Result<(), PluginError> {
        let at = self.locate(plane)?;
        out.fits_region(&self.image, plane, region)?;
        self.read_native(plane, at, Part::Region(region), out)
    }

    /// The plane's frame, vetted against its strips before a plugin's buffer
    /// is grown for it: a header claiming more pixels than the file holds is
    /// refused here rather than sized from. Asked in the file's units, then in
    /// the display's, so a depth only one of the reads takes is that read's to
    /// refuse; the length is the same in both.
    fn check_plane(&self, plane: Plane) -> Result<usize, PluginError> {
        let (ifd, _) = self.locate(plane)?;
        let vetted = self.tiff.frame(ifd).and_then(|frame| {
            frame
                .plane_len(File)
                .or_else(|_| frame.plane_len(Display { range: None }))
        });
        let n = vetted.map_err(|e| decoding_failed(plane, &anyhow::Error::from(e)))?;
        // A frame of another size than frame 0, which `image()` describes, is
        // one the reads refuse; say so before the buffer is grown to it.
        if n != self.image.plane_len() {
            return Err(PluginError::failed(format!(
                "plane (c{}, z{}, t{}) has {n} samples where the stack's planes have {}",
                plane.c,
                plane.z,
                plane.t,
                self.image.plane_len()
            )));
        }
        Ok(n)
    }

    fn progress(&mut self, fraction: f32) -> bool {
        // Through the shared encoding, which the bar decodes. This stored basis
        // points while the bar read permille, so a tenth drew a full bar.
        super::progress::store(&self.progress, fraction);
        !self
            .cancel
            .as_ref()
            .is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed))
    }

    fn log(&mut self, message: &str) {
        // Bounded: a plugin logging in a loop must not grow until the machine
        // runs out of memory. The cap is generous enough for real reporting.
        const MAX: usize = 1000;
        if self.messages.len() < MAX {
            self.messages.push(message.to_string());
        } else if self.messages.len() == MAX {
            self.messages.push("… further messages suppressed".into());
        }
    }

    fn streams_results(&self) -> bool {
        self.results.is_some()
    }

    fn begin_image(&mut self, spec: &ImageSpec) -> Result<(), PluginError> {
        let Some(dest) = &self.results else {
            return Err(PluginError::unsupported(
                "this host takes a result only whole, not plane by plane",
            ));
        };
        // Declaring again before any plane only restates the result, as it
        // does across the C boundary; after one, it would be a second result
        // the first's planes belong to.
        if self.streamed.as_ref().is_some_and(|w| w.pushed() > 0) {
            return Err(PluginError::failed(super::result::SECOND_RESULT));
        }
        // The restated one replaces the first, whose empty file goes with it.
        self.streamed = None;
        let luts = self.result_luts.as_deref().unwrap_or(&self.view.luts);
        let w = ResultWriter::begin(spec.clone(), luts, dest)
            .map_err(|e| PluginError::failed(format!("{e:#}")))?;
        self.streamed = Some(w);
        Ok(())
    }

    fn describe_image(&mut self, spec: &ImageSpec) -> Result<(), PluginError> {
        let Some(w) = &mut self.streamed else {
            return Err(PluginError::failed(
                "the result was described before it was declared",
            ));
        };
        w.redescribe(spec.clone())
            .map_err(|e| PluginError::failed(format!("{e:#}")))
    }

    fn push_plane(&mut self, plane: PlaneRef<'_>) -> Result<(), PluginError> {
        let Some(w) = &mut self.streamed else {
            return Err(PluginError::failed(
                "a plane was pushed before the result was declared",
            ));
        };
        w.push(plane)
            .map_err(|e| PluginError::failed(format!("{e:#}")))
    }

    fn set_result_luts(&mut self, luts: Vec<Lut>) -> Result<(), PluginError> {
        StackHost::set_result_luts(self, luts)
    }

    fn finish_document(&mut self) -> Result<(), PluginError> {
        StackHost::finish_document(self)
    }
}

/// Refuse a buffer that is not one plane of `image` long, before the file is
/// touched: the contract's slice reads take exactly `plane_len()` samples.
fn fits_plane(image: &ImageInfo, plane: Plane, len: usize) -> Result<(), PluginError> {
    let n = image.plane_len();
    if len == n {
        return Ok(());
    }
    Err(PluginError::failed(format!(
        "a buffer of {len} samples cannot hold plane (c{}, z{}, t{}), which has {n}",
        plane.c, plane.z, plane.t
    )))
}

/// Signed 8-bit samples into `out` as the bits of `i16`s, the lane an I16
/// stack's samples travel in: the reader's part, the whole plane or a box.
///
/// The part is read as stored into the upper half of `out`'s own bytes,
/// then widened from the front, in place: sample `i` is read from byte
/// `n + i` and then written to bytes `2i` and `2i + 1`. No earlier write
/// reached byte `n + i` (they end at `2i`, and `2i <= n + i` for `i < n`),
/// and this one ends before byte `n + i + 1`, the next to be read; so the
/// part needs no buffer of its own, and every byte read was written by this
/// call.
fn read_i8_widened(reader: &mut Reader<'_, '_>, out: &mut [u16]) -> anyhow::Result<()> {
    let n = out.len();
    let bytes: &mut [u8] = bytemuck::cast_slice_mut(out);
    reader.read(Stored(ByteOrder::host()), &mut bytes[n..])?;
    for i in 0..n {
        let v = bytes[n + i] as i8 as i16;
        bytes[2 * i..2 * i + 2].copy_from_slice(&v.to_ne_bytes());
    }
    Ok(())
}

/// `buf` as `n` samples to read a plane's values into, grown fallibly: the
/// host keeps it from one plane to the next.
fn plane_of_values<T: Copy + Default>(buf: &mut Vec<T>, n: usize) -> Result<&mut [T], PluginError> {
    if buf.len() != n {
        buf.clear();
        buf.try_reserve_exact(n).map_err(|_| {
            PluginError::failed(format!(
                "a plane of {n} samples is more than this process can allocate"
            ))
        })?;
        buf.resize(n, T::default());
    }
    Ok(buf)
}

/// Whether storing `values` as `ty`'s samples changes any of them: one
/// outside the type's range, with a fraction, or not a number. What a native
/// read narrowing a plane not stored in `ty` asks, to say so (see
/// `StackHost::note_narrowed`). Stops at the first, so a plane that loses a
/// value early costs little more than its narrowing.
fn narrowing_changes<T: Copy + Into<f64>>(ty: PixelType, values: &[T]) -> bool {
    let (lo, hi) = match ty {
        PixelType::U8 => (0.0, 255.0),
        PixelType::U16 => (0.0, 65_535.0),
        PixelType::I16 => (-32_768.0, 32_767.0),
        PixelType::U32 => (0.0, f64::from(u32::MAX)),
        PixelType::I32 => (f64::from(i32::MIN), f64::from(i32::MAX)),
        // Floats are read in their own lane, and nothing is narrowed.
        PixelType::F32 | PixelType::F64 => return false,
    };
    values.iter().any(|&v| {
        let v: f64 = v.into();
        // A value in range truncates exactly, so this is the test for a
        // fraction without a call into the C library for `trunc`, which a
        // target without SSE4.1 makes once a sample. `NaN` fails the range.
        !((lo..=hi).contains(&v) && v as i64 as f64 == v)
    })
}

/// The `u16` read of a float channel's plane: its `values` through `window`,
/// as the 2D view draws them ([`windowed`], with a float texture's floor), or
/// through the plane's own range when the channel has no window.
///
/// A stack of floats or of 32- and 64-bit integers is `F32`, `U32`, `I32` or
/// `F64` to a plugin ([`describe_image`]), drawn as a float channel, and the
/// contract windows such a plane's `u16` read: the image exporters draw such
/// a plane as it arrives, and so draw what the view does.
fn window_values(values: &[f32], window: Option<Window>, out: &mut [u16]) {
    let window = window
        .or_else(|| crate::channels::finite_range(values).map(Into::into))
        .unwrap_or(Window::new(0.0, 1.0));
    let floor = span_floor(ChannelKind::Float);
    for (o, &v) in out.iter_mut().zip(values) {
        *o = to_u16(windowed(v, window.lo, window.hi, floor));
    }
}

/// A place in a window, `0..=1`, on the 16-bit scale. NaN is 0, as the decoder
/// has it.
fn to_u16(t: f32) -> u16 {
    (t * f32::from(u16::MAX)).round() as u16
}

/// A plane read's error, saying which plane.
fn decoding_failed(plane: Plane, e: &anyhow::Error) -> PluginError {
    PluginError::failed(format!(
        "decoding (c{}, z{}, t{}): {e:#}",
        plane.c, plane.z, plane.t
    ))
}

/// The stack's shape in file terms — see [`ImageInfo`] on why this is not the
/// display's channel count.
///
/// The pixel type is frame 0's samples in the contract's type that holds
/// every value, so a tool keeping the type keeps the values:
///
/// - 4-bit palette indices are `U8`, the indices 0 to 15 one to a byte, which
///   is how every read gives them. They were `U16`, by the catch-all arm, so
///   a crop of one came back twice the size it needed.
/// - Signed 8-bit is `I16`. The contract has no signed 8-bit type, and `U8`,
///   which it was, cannot hold a negative sample: a tool storing what it read
///   in the stack's own type clamped every one to 0.
/// - 32-bit integers are `U32` or `I32`, and doubles `F64`: their own types,
///   which they were not before the contract had them. As `F32` a tool
///   keeping the type rounded every integer past 2^24 (16 777 217 to
///   16 777 216) and every double to about seven digits.
/// - 64-bit integers are `F64`, the contract having no 64-bit integer type:
///   exact to 2^53, the nearest double past it.
/// - 16-bit floats are `F32`, which holds every half exactly. The catch-all
///   arm would make them `U16`, and a tool keeping the type would round each
///   value into 0..=65535 (0.25 to 0, -1000 to 0). As `F32` their `u16` read
///   is windowed like any float plane's (see `window_values`).
///
/// That is what a plugin built against the wide types is told. One built
/// before them, which would not know `U32`, `I32` or `F64`, is told `F32` for
/// those stacks, as every plugin was before; the C boundary holds them back
/// by the minor the plugin registered at (`library::reported_type`).
pub fn describe_image(stack: &Document) -> ImageInfo {
    let (width, height) = stack.dimensions().unwrap_or((0, 0));
    let f0 = stack.tiff.frames.first();
    use SampleFormat::{Float, SignedInt, UnsignedInt};
    let pixel_type = match f0.map(|f| (f.bits_per_sample, f.sample_format)) {
        Some((4, _)) => PixelType::U8,
        Some((8, SignedInt)) => PixelType::I16,
        Some((8, _)) => PixelType::U8,
        Some((16, Float) | (32, Float)) => PixelType::F32,
        Some((32, UnsignedInt)) => PixelType::U32,
        Some((32, SignedInt)) => PixelType::I32,
        Some((64, _)) => PixelType::F64,
        Some((_, SignedInt)) => PixelType::I16,
        _ => PixelType::U16,
    };
    ImageInfo {
        width,
        height,
        channels: file_channels(stack),
        slices: stack.display.dims().slices.max(1),
        frames: stack.display.dims().frames.max(1),
        samples_per_pixel: f0.map(|f| f.samples_per_pixel).unwrap_or(1),
        pixel_type,
    }
}

/// The channels a plugin can read. For chunky RGB that is the samples of each
/// pixel: the viewer's dimensions count one channel there, because the three
/// colours share an IFD, and the plane reader addresses them as samples (see
/// `plane_index`). Reporting that one channel left every plugin reading red
/// alone and writing it back as a grayscale stack. CMYK is left as it was:
/// its samples are inks, which are not what is shown.
fn file_channels(stack: &Document) -> usize {
    let display = &stack.display;
    if display.layout() == crate::display::ChannelLayout::Rgb {
        display.channel_count().max(1)
    } else {
        display.dims().channels.max(1)
    }
}

/// The file's metadata, flattened into the dependency-free shape the contract
/// uses.
pub fn describe_stack(stack: &Document) -> StackInfo {
    let meta = &stack.tiff.meta;
    // `Document::path` is a real path for a file-opened stack and a bare label for
    // one loaded from bytes (dropped, or picked in the browser build). Only the
    // former is something a plugin can reopen, so say which it is rather than
    // handing over a path that does not exist. A plugin's result shown here has
    // a real file, but a scratch one in a temporary folder that goes when the
    // document does — not a source to tell a plugin about, or to write beside.
    let path = stack.source_path().map(|p| p.display().to_string());
    StackInfo {
        name: stack
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| stack.path.display().to_string()),
        path,
        // RGB is shown composited, its channels red, green and blue, whatever
        // the file says; a result made from it should open looking the same.
        mode: match meta.mode {
            _ if stack.display.layout() == crate::display::ChannelLayout::Rgb => {
                DisplayMode::Composite
            }
            fast_tiff_lib::DisplayMode::Composite => DisplayMode::Composite,
            fast_tiff_lib::DisplayMode::Color => DisplayMode::Color,
            _ => DisplayMode::Grayscale,
        },
        unit: meta.unit.clone(),
        spacing: Spacing {
            x: meta.pixel_width,
            y: meta.pixel_height,
            z: meta.spacing,
        },
        frame_interval_s: meta.frame_interval_s.or_else(|| {
            meta.fps
                .filter(|fps| fps.is_finite() && *fps > 0.0)
                .map(f64::recip)
        }),
        channel_names: Vec::new(),
        calibration: meta.calibration,
        description: stack.tiff.description.clone(),
    }
}

/// The viewer's display state, snapshotted for the run.
///
/// The windows go out in the file's own sample units, which is what the
/// contract promises ([`ChannelView::min`]) and what the viewer holds them in,
/// so they are copied rather than converted.
pub fn describe_view(
    stack: &Document,
    frame_index: usize,
    volume_view: bool,
    volume: VolumeView,
) -> ViewParams {
    let channels = stack
        .display
        .settings()
        .iter()
        .map(|s| ChannelView {
            min: s.window.lo,
            max: s.window.hi,
            enabled: s.enabled,
        })
        .collect();
    let mut luts = stack.display.luts().to_vec();
    // The renderer has a channel limit. A stack operation can still copy the
    // other channels, including lookup tables that came from the file.
    let source_channels = &stack.tiff.meta.channel_display;
    let end = file_channels(stack).min(source_channels.len());
    if let Some(extra) = source_channels.get(luts.len()..end) {
        luts.extend(extra.iter().map(|channel| channel.lut));
    }
    ViewParams {
        frame_index,
        volume_view,
        channels,
        luts,
        volume,
    }
}

/// The 3D parameters, in the contract's shape.
pub fn describe_volume(
    mode: u32,
    density: f32,
    iso: f32,
    eye: [f32; 3],
    forward: [f32; 3],
    up: [f32; 3],
    right: [f32; 3],
) -> VolumeView {
    VolumeView {
        mode: match mode {
            1 => VolumeMode::Dvr,
            2 => VolumeMode::Surface,
            _ => VolumeMode::Mip,
        },
        density,
        iso,
        eye,
        forward,
        up,
        right,
    }
}

#[cfg(test)]
#[path = "host_tests.rs"]
mod tests;
