//! Writing the open stack back out as a TIFF.
//!
//! The promise is "what is open, in a file" — every plane, and the metadata
//! needed to open it again the same way: the c/z/t interpretation, the display
//! mode and per-channel LUTs, the calibration, and whatever the source said
//! about itself in tag 270.
//!
//! # It is a re-encode, not a copy
//!
//! The planes are decoded and written again rather than the original bytes
//! being copied through. That is the point rather than a cost: what is open may
//! never have been a file — a plugin's result, or an OIR the importer built in
//! memory — and even when it was, the axes may have been reinterpreted since.
//! Writing what the viewer holds is what makes the saved file agree with the
//! window it came from.
//!
//! What it does *not* do is re-interpret the samples. A frame goes out in the
//! type it came in as, its samples copied as the file's own bytes rather than
//! through any of the decoders' display transforms. A frame the file already
//! stores as the writer wants it — uncompressed, little-endian — goes to the
//! writer straight from the file, with no copy between (see
//! `write_frames`).
//!
//! # Every sample type, whoever else reads it
//!
//! That type is any [`FrameInfo::sample_type`] names: 8-, 16-, 32- and 64-bit
//! unsigned and signed integers, and 16-, 32- and 64-bit floats. A 32-bit
//! count past 2^24, a 64-bit one past 2^53 and a double are written as
//! themselves, where an `f32` read of them would have rounded. 4-bit palette
//! indices go out one to a byte, as `U8`, since that is how every read gives
//! them. The values survive. The packing does not, and neither does a
//! SampleFormat of signed or float, which a 4-bit index has no use for. What
//! has no type is refused: an 8-bit float, which has no one meaning, and any
//! other depth (1, 12, 24 bits). So is a stack whose frames are of different
//! types, or interleaved in some and planar in others.
//!
//! Not every reader takes every type back. Measured on stacks this module
//! saved, with Fiji's ImageJ 1.54p and the Bio-Formats it bundles, called
//! directly (2026-12-08):
//!
//! ```text
//!              ImageJ's own reader              Bio-Formats
//!   i32        32-bit float image, values       the same
//!              past 2^24 rounded
//!   u32        read as signed: 2^32-1 is -1     the same
//!   f16        refused: "ImageJ cannot open     32-bit float, every value
//!              16-bit float TIFFs"              exact
//!   f64        refused: "Unsupported            narrowed to 32-bit float:
//!              BitsPerSample: 64"               1e300 is inf, subnormals 0
//!   i64, u64   refused, as f64                  refused: "64-bit int data
//!                                               not supported"
//! ```
//!
//! tifffile reads every one of them back exactly, as does this viewer. The
//! file holds what was open; converting it for one reader would make it
//! something else, so nothing here works around them. The refusals change
//! one thing only: a stack ImageJ does not open is not saved uncompressed for
//! an overlay ImageJ would never show (below, and [`imagej_overlay`]).
//!
//! The display range a half-float stack is saved with (`min=`/`max=`) is in
//! the units its window is in, which until the viewer shows a half-float
//! channel as float (step B7 of the analysis design) are its stored bits
//! under Identity: tifffile reads `min=1 max=64512` from a stack running from
//! 1.0 to -inf. Once B7 puts that window in float units the save writes float
//! units with no change here, and a file saved before then reopens with a
//! window of two bit patterns read as floats.
//!
//! # Compressed: Deflate, level 1, no predictor
//!
//! Lossless, and read by everything that reads TIFF — ImageJ and Fiji,
//! Bio-Formats, tifffile, MATLAB, libtiff.
//!
//! The level and predictor were chosen on real two-photon recordings rather
//! than taken from convention. On a 1,463-frame, 512x512, 16-bit acquisition
//! (732 MB uncompressed, compressed in parallel):
//!
//! ```text
//!   Deflate               write    size    decode per frame
//!   level 1               0.93 s   66.5%   1.82 ms
//!   level 4               3.71 s   68.9%   2.44 ms
//!   level 6               6.39 s   68.0%   2.35 ms
//!   level 6 + predictor   4.26 s   71.9%   2.66 ms
//! ```
//!
//! Level 1 is the smallest *and* the fastest both ways, and the predictor makes
//! these files larger: shot noise is what a two-photon frame is mostly made
//! of, and differencing noise from its neighbour only makes more of it. On
//! smooth images — averaged, widefield, electron microscopy — a predictor and a
//! higher level can do better, so this is a choice for the data this viewer is
//! mostly pointed at, not a universal one.
//!
//! # Except with an overlay: uncompressed
//!
//! A stack carrying an ImageJ overlay ([`Document::overlay`]: the points the file
//! came with, or the point counter's) is written uncompressed instead, and the
//! overlay with it. ImageJ reads the overlay of a multi-image TIFF only when it
//! opens the file as one contiguous stack, and it does that only for an
//! uncompressed one: its `TiffDecoder` takes `images=` from the description
//! only when the compression is none, and its other route through a
//! multi-image file never looks at the overlay. Compressed, the points would be
//! in the file and ImageJ would not show them. The writer's uncompressed layout
//! is the contiguous one it needs — see [`write_all`].
//!
//! Unless uncompressed is too big for a classic TIFF. Past 4 GiB the writer
//! turns to BigTIFF, which ImageJ 1.x does not open at all, so such a stack is
//! compressed as any other: the overlay is still written, for this viewer to
//! read back, and ImageJ — when the compressed file is small enough for it to
//! open — shows the image without it.
//!
//! And unless ImageJ does not open the samples at all: a half float, a double
//! or a 64-bit integer (the table above). Uncompressed would only make that
//! file bigger, so it too is compressed, with the overlay in it for this
//! viewer. Bio-Formats opens the half floats and doubles, but in the probe it
//! did not show the overlay of an uncompressed stack either.
//!
//! # Two destinations, one encoder
//!
//! [`save_source`] writes a file; [`save_to_bytes`] fills a `Vec<u8>`. They are
//! the same encode — [`write_all`] takes any `Write + Seek` — and differ only
//! in where the bytes land and in what can be promised about the result.
//!
//! The file path is the careful one: it writes beside the target and renames,
//! so nothing is destroyed until the write has succeeded (see [`save_source`]).
//! The byte path cannot destroy anything, having nothing to overwrite, and so
//! needs none of that. It exists for the browser, where a download *is* a
//! buffer handed to the user agent and there is no filesystem to be careful
//! with — and the whole file is therefore in memory at once, which is the one
//! real difference between the two. A stack larger than the tab can hold fails
//! here where the desktop would have streamed it.

use crate::display::Dims;
use crate::document::Document;
use anyhow::{bail, Context, Result};
use fast_tiff_lib::metadata::{self, MetadataFormat};
use fast_tiff_lib::{
    ByteOrder, Compression, DecodeScratch, FrameInfo, Pixels, SampleType, StackMetaWrite,
    TiffStack, TiffWriter, WriterOptions,
};

/// How files are compressed. See the module docs for why these.
const COMPRESSION: Compression = Compression::Deflate;
const COMPRESSION_LEVEL: i32 = 1;

/// How many bytes of decoded frames are gathered before they are compressed
/// together. Compression is per strip, and a frame under a megapixel is one or
/// two strips, so frames handed over singly compress on one core; a batch gives
/// every core a strip. This bounds the memory that costs.
const BATCH_BYTES: usize = 64 << 20;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

/// Everything a save reads, owned.
///
/// A save is a decode-and-encode of every frame, which on a big stack is
/// seconds — long enough that it belongs on a worker thread. This is what goes
/// there. It is not a copy of the image: `tiff` is a second handle on the same
/// indexed file, and `display` is the axis/contrast model, which is a few
/// vectors of settings. Taking it costs a refcount bump and one small clone.
///
/// Owned rather than borrowed because the window carries on being used while
/// the write runs, and a `&Document` held across that would stop it.
pub struct SaveSource {
    tiff: std::sync::Arc<fast_tiff_lib::TiffStack>,
    display: crate::display::Display,
    #[cfg(all(feature = "mmap", not(target_arch = "wasm32")))]
    scratch: Option<std::sync::Arc<crate::plugins::ScratchFile>>,
    #[cfg(all(feature = "mmap", not(target_arch = "wasm32")))]
    reuse_scratch: bool,
    /// [`Document::overlay`], as it was when the snapshot was taken.
    overlay: Vec<fast_tiff_lib::PointRoi>,
    overlay_records: Vec<std::sync::Arc<[u8]>>,
}

impl SaveSource {
    /// Snapshot the stack as it is being looked at *now*.
    ///
    /// The metadata written comes from the display model, so changing the
    /// contrast or the axes after pressing Save must not change the file that
    /// is already being written — hence a snapshot rather than a live borrow.
    pub fn of(stack: &Document) -> Self {
        SaveSource {
            tiff: std::sync::Arc::clone(&stack.tiff),
            display: stack.display.snapshot(),
            overlay: stack.overlay.clone(),
            overlay_records: stack.overlay_records.clone(),
            #[cfg(all(feature = "mmap", not(target_arch = "wasm32")))]
            scratch: stack.derived.as_ref().and_then(|d| d.scratch.clone()),
            #[cfg(all(feature = "mmap", not(target_arch = "wasm32")))]
            reuse_scratch: stack
                .derived
                .as_ref()
                .and_then(|d| d.initial_display.as_ref())
                .is_some_and(|initial| {
                    initial.dims() == stack.display.dims()
                        && initial.mode() == stack.display.mode()
                        && initial.luts() == stack.display.luts()
                        && initial.window(0) == stack.display.window(0)
                        && stack.overlay == stack.tiff.meta.overlay
                        && stack.overlay_records == stack.tiff.meta.overlay_records
                }),
        }
    }

    /// How many frames the write will step through, for a progress readout.
    pub fn frames(&self) -> usize {
        self.tiff.frames.len()
    }
}

/// A saved scratch document. The source identity prevents a late save from
/// adopting the destination in a window that has since opened another stack.
#[cfg(all(feature = "mmap", not(target_arch = "wasm32")))]
pub struct SavedScratch {
    pub(crate) original: std::sync::Arc<fast_tiff_lib::TiffStack>,
    pub(crate) mapped: Option<fast_tiff_lib::TiffStack>,
    pub(crate) path: std::path::PathBuf,
}

#[cfg(all(feature = "mmap", not(target_arch = "wasm32")))]
impl SaveSource {
    /// Promote an unchanged file in place. Across volumes copy its encoded
    /// bytes once. Edited metadata still uses the regular TIFF encoder.
    pub fn save_document(
        &self,
        path: &Path,
        report: &mut dyn FnMut(f32) -> bool,
    ) -> Result<Option<SavedScratch>> {
        let Some(file) = &self.scratch else {
            save_source(self, path, report)?;
            return Ok(None);
        };
        if !report(0.0) {
            anyhow::bail!("cancelled");
        }
        check_save_name(path)?;
        let mut mapped = None;
        if self.reuse_scratch {
            match std::fs::rename(file.path(), path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::CrossesDevices => {
                    copy_scratch(&self.tiff.data, path, report)?;
                    mapped = Some(fast_tiff_lib::TiffStack::open(path)?);
                }
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!("moving the temporary TIFF to {}", path.display())
                    })
                }
            }
        } else {
            save_source(self, path, report)?;
            mapped = Some(fast_tiff_lib::TiffStack::open(path)?);
        }
        Ok(Some(SavedScratch {
            original: self.tiff.clone(),
            mapped,
            path: path.into(),
        }))
    }
}

/// Stage on the destination volume so a failed or cancelled copy preserves
/// both the open result and any existing destination.
#[cfg(all(feature = "mmap", not(target_arch = "wasm32")))]
fn copy_scratch(bytes: &[u8], path: &Path, report: &mut dyn FnMut(f32) -> bool) -> Result<()> {
    use crate::plugins::result::create_file;
    use std::io::Write;
    let path = std::path::absolute(path)?;
    let (file, stage) = create_file(
        path.parent().context("missing destination directory")?,
        "saving",
        None,
    )?;
    let mut file = file; // Close before the scratch guard on a cancelled or failed copy.
    let mut written = 0;
    for chunk in bytes.chunks(8 << 20) {
        if !report(written as f32 / bytes.len() as f32) {
            anyhow::bail!("cancelled");
        }
        file.write_all(chunk)?;
        written += chunk.len();
    }
    file.flush()?;
    drop(file);
    if !report(1.0) {
        anyhow::bail!("cancelled");
    }
    std::fs::rename(stage.path(), path)?;
    Ok(())
}

/// Write `stack` to `path` as a TIFF.
///
/// The blocking form, for callers with nothing to report progress to — tests,
/// and any future headless use. [`save_source`] is what the app calls.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_stack(stack: &Document, path: &Path) -> Result<()> {
    save_source(&SaveSource::of(stack), path, &mut |_| true)
}

/// Write a snapshot to `path`, reporting progress and stopping when asked.
///
/// Streams: frames are decoded and written a batch at a time, so saving a stack
/// costs a few tens of megabytes of memory rather than a second copy of the
/// whole thing. [`save_to_bytes`] is the same encode without that property, for
/// a host that has no file to stream into.
///
/// `on_progress` is called once per frame with the fraction completed and
/// returns `false` to cancel.
///
/// # Nothing is destroyed until the write has succeeded
///
/// The pixels go to a temporary file beside the target and are renamed over it
/// at the end. Two things make that worth the extra step rather than writing
/// straight to `path`:
///
/// * A half-written TIFF has a valid header and a short IFD chain, so it
///   *opens* — as a file with fewer frames than it should have. Nothing
///   downstream can tell it is incomplete. Cancelling a save, or having one
///   fail, must not produce one.
/// * Saving over an existing file truncates it the moment the writer is
///   created. A save that then fails half way would have destroyed the file it
///   was supposed to replace — and "save over the file I am looking at" is a
///   thing people do. Writing beside it means the original survives every
///   failure, including the one where the rename itself is refused because
///   another window has that file memory-mapped (Windows os error 1224).
#[cfg(not(target_arch = "wasm32"))]
pub fn save_source(
    source: &SaveSource,
    path: &Path,
    on_progress: &mut dyn FnMut(f32) -> bool,
) -> Result<()> {
    check_save_name(path)?;
    let dest = std::path::absolute(path)?;
    let (file, stage) = crate::plugins::result::create_file(
        dest.parent().context("missing destination directory")?,
        "saving",
        None,
    )
    .with_context(|| format!("could not create temporary TIFF for {}", path.display()))?;
    write_to_file(source, file, path, on_progress, BATCH_BYTES)?;
    std::fs::rename(stage.path(), path)
        .with_context(|| format!("could not put the finished file at {}", path.display()))
}

#[cfg(not(target_arch = "wasm32"))]
use crate::plugins::result::check_save_name;

/// Encode a snapshot into memory, reporting progress and stopping when asked.
///
/// The same TIFF [`save_source`] would have written — same compression, same
/// metadata, same bytes — built in a buffer instead of a file, for a host with
/// nowhere to put one. The browser build's only route, and the counterpart to
/// [`plugins::to_tiff_bytes`](crate::plugins::to_tiff_bytes), which does this
/// for a plugin's result rather than for what is open.
///
/// Not a replacement for [`save_source`] where a path exists. This holds the
/// finished file in memory, so it peaks at roughly its own size on top of
/// everything else; the path version streams and peaks at a batch.
///
/// Cancelling yields `Err`, as it does there, and the buffer is dropped. There
/// is no half-written file to clean up, which is the one way this is the
/// simpler of the two.
pub fn save_to_bytes(
    source: &SaveSource,
    on_progress: &mut dyn FnMut(f32) -> bool,
) -> Result<Vec<u8>> {
    let sink = write_all(
        source,
        std::io::Cursor::new(Vec::new()),
        on_progress,
        BATCH_BYTES,
    )?;
    Ok(sink.into_inner())
}

/// Create `path` and encode into it, buffered.
///
/// Split from [`write_all`] so that the encoder does not know what a file is:
/// everything above this line is shared with the browser, and everything below
/// it is the part that needs a filesystem.
#[cfg(not(target_arch = "wasm32"))]
fn write_to_file(
    source: &SaveSource,
    file: std::fs::File,
    path: &Path,
    on_progress: &mut dyn FnMut(f32) -> bool,
    batch_bytes: usize,
) -> Result<()> {
    use std::io::Write;
    let mut sink = write_all(
        source,
        std::io::BufWriter::new(file),
        on_progress,
        batch_bytes,
    )?;
    // Explicitly, rather than on drop: a `BufWriter` dropped with bytes still
    // in it flushes and discards the error, which for the last strip of a save
    // would mean a truncated file reported as a success.
    sink.flush()
        .with_context(|| format!("finishing {}", path.display()))?;
    Ok(())
}

/// The encode itself, into any sink, returning it.
///
/// Split out twice over: so [`save_source`] can clean up after it without an
/// early `return` skipping the cleanup, and so that the same code serves a file
/// and a `Vec<u8>`. Nothing in here knows which it has.
///
/// `batch_bytes` is [`BATCH_BYTES`] outside of tests, which need several
/// batches from a stack small enough to build in one.
pub(crate) fn write_all<W: std::io::Write + std::io::Seek>(
    source: &SaveSource,
    sink: W,
    on_progress: &mut dyn FnMut(f32) -> bool,
    batch_bytes: usize,
) -> Result<W> {
    // A save is something the user waits for, on a thread of its own: its
    // decodes and its compression use every core, whatever the view is doing.
    let _parallel = fast_tiff_lib::parallel_decode_scope(true);
    let stack = source;
    let first = stack
        .tiff
        .frames
        .first()
        .context("this stack has no frames to save")?;
    // The frames' own type, whatever it is: they are copied as the file's
    // bytes, so the writer writes them as they were, a 64-bit integer or a
    // half float as surely as a byte.
    let sample = first
        .sample_type()
        .context("these samples cannot be saved")?;
    let spp = first.samples_per_pixel.max(1);

    // One TIFF, one shape. The reader will happily index a file whose frames
    // differ — some scanners write a thumbnail as the first IFD — but a stack
    // of mixed shapes is not something this can write back out, and saying so
    // beats writing a file whose later frames are the wrong size.
    for (i, f) in stack.tiff.frames.iter().enumerate() {
        if (f.width, f.height, f.samples_per_pixel.max(1)) != (first.width, first.height, spp) {
            bail!(
                "frame {i} is {}x{}x{} where the first is {}x{}x{spp}; a stack of mixed \
                 frame shapes cannot be saved as one TIFF",
                f.width,
                f.height,
                f.samples_per_pixel.max(1),
                first.width,
                first.height
            );
        }
        let theirs = f
            .sample_type()
            .with_context(|| format!("frame {i}'s samples cannot be saved"))?;
        if theirs != sample {
            bail!(
                "frame {i} is {theirs:?} where the first is {sample:?}; a stack of mixed \
                 sample types cannot be saved as one TIFF"
            );
        }
        // The writer lays every frame out as the first is laid out, and a
        // planar frame's bytes, the same length as an interleaved one's,
        // would go into an interleaved IFD with their samples scrambled.
        // The reader's own uniformity check does not look at this.
        if f.is_planar() != first.is_planar() {
            let layout = |planar: bool| if planar { "planar" } else { "interleaved" };
            bail!(
                "frame {i} is {} where the first is {}; a stack of mixed sample layouts \
                 cannot be saved as one TIFF",
                layout(f.is_planar()),
                layout(first.is_planar())
            );
        }
    }

    let bytes_per_frame = frame_bytes(first, sample);

    // The frames are copied as the file lays them out, so a planar source is
    // written planar.
    let options = WriterOptions::new(first.width, first.height, sample)
        .samples_per_pixel(spp)
        .planar(spp > 1 && first.is_planar())
        .metadata(metadata_of(stack));
    // An overlay is only seen by ImageJ in an uncompressed stack (module docs).
    // Uncompressed, the writer puts each frame in one strip (no
    // `rows_per_strip` is set here), every strip straight after the last from
    // offset 16, and the IFDs after all of them at `finish` — so frame `i`
    // starts at `16 + i * frame_bytes`, which is the contiguous layout ImageJ
    // reads `images=N` frames from.
    //
    // Not when that is past what a classic TIFF holds, nor for samples ImageJ
    // does not open at all (module docs).
    let uncompressed = (!stack.overlay.is_empty()
        || !stack.overlay_records.is_empty()
        || stack.tiff.meta.selection_roi.is_some())
        && imagej_overlay_of(sample, stack.tiff.frames.len(), bytes_per_frame)
            == ImageJOverlay::Shown;
    let options = if !uncompressed {
        options
            .compression(COMPRESSION)
            .compression_level(COMPRESSION_LEVEL)
    } else {
        options.compression(Compression::None)
    };
    let mut writer = TiffWriter::new(sink, options).context("starting the TIFF")?;

    let per_batch = (batch_bytes / bytes_per_frame).max(1);
    write_frames(&stack.tiff, per_batch, on_progress, |frames, batch| {
        writer
            .write_frames_bytes(frames)
            .with_context(|| format!("writing frames {}..={}", batch.start, batch.end - 1))
    })?;
    writer.finish().context("finishing the TIFF")
}

/// Every frame of `tiff` as the file stores it — its own samples, nothing
/// widened or rescaled, laid out as the file lays them out — in little-endian
/// byte order, the writer's, handed to `write` `per_batch` frames at a time
/// with which frames they are. `on_progress` is asked before each frame, and
/// stops the save when it says no.
///
/// A frame the file already holds that way — uncompressed, its strips one
/// run, its samples little-endian or a byte wide — is handed over where it
/// lies: the file's own bytes, in its mapping for a file on disk, copied
/// nowhere on the way to the writer. Any other is decoded into a buffer kept
/// from one batch to the next, through one decode scratch for the whole save,
/// so after the first batch a save allocates nothing frame-sized.
fn write_frames(
    tiff: &TiffStack,
    per_batch: usize,
    on_progress: &mut dyn FnMut(f32) -> bool,
    mut write: impl FnMut(&[&[u8]], std::ops::Range<usize>) -> Result<()>,
) -> Result<()> {
    let total = tiff.frame_count();
    let mut scratch = DecodeScratch::new();
    // One per frame of a batch, reused from batch to batch; a frame handed
    // over where it lies leaves its own empty.
    let mut buffers: Vec<Vec<u8>> = Vec::new();
    let mut first = 0;
    while first < total {
        let batch = first..first.saturating_add(per_batch).min(total);
        if buffers.len() < batch.len() {
            buffers.resize_with(batch.len(), Vec::new);
        }
        let mut frames: Vec<Pixels<'_, u8>> = Vec::with_capacity(batch.len());
        for (i, buffer) in batch.clone().zip(buffers.iter_mut()) {
            // Before the frame, not after: a stack of one frame should still
            // show that the write started, and the `finish` after the last
            // batch is the tail this can never account for.
            if !on_progress(i as f32 / total as f32) {
                bail!("cancelled");
            }
            let frame = tiff
                .frame(i)
                .and_then(|frame| frame.stored_frame(ByteOrder::Little, buffer, &mut scratch))
                .with_context(|| format!("writing frame {i}"))?;
            frames.push(frame);
        }
        let refs: Vec<&[u8]> = frames.iter().map(|frame| &**frame).collect();
        write(&refs, batch.clone())?;
        first = batch.end;
    }
    Ok(())
}

/// Whether `frames` frames of `bytes_per_frame` each fit a classic TIFF
/// uncompressed — under 4 GiB, with room to spare for the IFDs (a kilobyte a
/// frame is several times what one takes), the description and the overlay.
/// Past it the writer would make a BigTIFF, which ImageJ 1.x cannot open.
fn fits_classic_uncompressed(frames: usize, bytes_per_frame: usize) -> bool {
    let size = (frames as u64)
        .saturating_mul((bytes_per_frame as u64).saturating_add(1024))
        .saturating_add(64 << 20);
    size <= u64::from(u32::MAX)
}

/// Whether ImageJ opens a stack of these axes, as a save writes them, as a
/// hyperstack: one with more than one channel (a composite), or with slices
/// and frames both. An RGB stack's channels are its samples, not an axis.
pub(crate) fn opens_as_imagej_hyperstack(dims: Dims, rgb: bool) -> bool {
    let channels = if rgb { 1 } else { dims.channels };
    channels > 1 || (dims.slices > 1 && dims.frames > 1)
}

/// The hyperstack position — channel, slice, frame, each from 1 — of flat
/// stack position `position` (the IFD index plus one) in a stack of `dims`,
/// whose IFDs are in the channel-fastest order
/// [`plane_index`](crate::dimensions::plane_index) gives. In RGB the channels
/// are samples of one IFD, and ImageJ has a single channel: 0 for it, which is
/// "all".
pub(crate) fn flat_to_hyperstack(position: u32, dims: Dims, rgb: bool) -> [u32; 3] {
    let ifd = position.saturating_sub(1) as usize;
    let (channels, slices) = (dims.channels.max(1), dims.slices.max(1));
    let (c, rest) = if rgb {
        (0, ifd)
    } else {
        (ifd % channels + 1, ifd / channels)
    };
    let (z, t) = (rest % slices + 1, rest / slices + 1);
    let n = |v: usize| u32::try_from(v).unwrap_or(u32::MAX);
    [n(c), n(z), n(t)]
}

/// The flat stack position (the IFD index plus one) of hyperstack position
/// `[c, z, t]` in a stack of `dims`: [`flat_to_hyperstack`] the other way. An
/// axis at 0 — all of it — is taken at its first index, or at its last with
/// `last`, so the two give the span such a position covers. `None` for an
/// index past the axes.
pub(crate) fn hyperstack_to_flat(
    [c, z, t]: [u32; 3],
    dims: Dims,
    rgb: bool,
    last: bool,
) -> Option<u32> {
    let channels = if rgb { 1 } else { dims.channels.max(1) };
    let (slices, frames) = (dims.slices.max(1), dims.frames.max(1));
    let index = |v: u32, n: usize| -> Option<usize> {
        match v as usize {
            0 if last => Some(n - 1),
            0 => Some(0),
            v if v <= n => Some(v - 1),
            _ => None,
        }
    };
    let (c, z, t) = (index(c, channels)?, index(z, slices)?, index(t, frames)?);
    let ifd = (t * slices + z) * channels + c;
    u32::try_from(ifd + 1).ok()
}

/// `roi` placed so that ImageJ draws it where its points are, on a stack
/// saved with axes `dims`; `read_in` are the axes its hyperstack position, if
/// it has one, is in — the file's own, for a ROI read from it.
///
/// On a hyperstack ImageJ reads a point ROI's one shared position as a slice
/// or frame number rather than the flat stack index it is, and draws the ROI
/// on no plane or the wrong one (see
/// [`PointRoi::hyperstack_position`](fast_tiff_lib::PointRoi::hyperstack_position)).
/// So:
///
/// * a ROI whose points share one position gets the hyperstack position of
///   that plane, worked out afresh for `dims` — the flat position is what
///   stays put when the axes are reassigned, where a hyperstack position
///   worked out for other axes would point at a plane that is not there;
/// * a ROI tied to a plane by its hyperstack position alone, or whose points
///   are spread over planes, keeps it, moved from `read_in` to `dims` when
///   they differ — an axis that was "all" stays all;
/// * on a stack that is not a hyperstack, ImageJ goes by the ROI's position,
///   and a ROI that has one carries no hyperstack position to mislead it.
pub(crate) fn placed_for_imagej(
    mut roi: fast_tiff_lib::PointRoi,
    dims: Dims,
    rgb: bool,
    read_in: Dims,
) -> fast_tiff_lib::PointRoi {
    let shared = roi
        .points
        .first()
        .map(|p| p.position)
        .filter(|&first| first != 0 && roi.points.iter().all(|p| p.position == first));
    if !opens_as_imagej_hyperstack(dims, rgb) {
        if shared.is_some() {
            roi.hyperstack_position = [0; 3];
        }
        return roi;
    }
    if let Some(position) = shared {
        roi.hyperstack_position = flat_to_hyperstack(position, dims, rgb);
    } else if roi.hyperstack_position != [0; 3] && read_in != dims {
        let old = roi.hyperstack_position;
        if let Some(flat) = hyperstack_to_flat(old, read_in, rgb, false) {
            let mut new = flat_to_hyperstack(flat, dims, rgb);
            for (axis, was) in new.iter_mut().zip(old) {
                if was == 0 {
                    *axis = 0;
                }
            }
            roi.hyperstack_position = new;
        }
    }
    roi
}

/// Keep the bytes describing a region intact when the viewer folds a
/// single Z or channel axis into time. Only its ImageJ placement changes.
fn place_record(
    raw: &std::sync::Arc<[u8]>,
    old: Dims,
    new: Dims,
    rgb: bool,
) -> std::sync::Arc<[u8]> {
    let axes = |d: Dims| {
        [
            if rgb { 1 } else { d.channels.max(1) },
            d.slices.max(1),
            d.frames.max(1),
        ]
    };
    let (a, b) = (axes(old), axes(new));
    if a.into_iter().try_fold(1usize, usize::checked_mul).is_none() {
        return raw.clone();
    }
    let get = |i: usize| {
        raw.get(i..i.checked_add(4)?)
            .map(|s| u32::from_be_bytes(s.try_into().unwrap()))
    };
    let Some(flat) = get(56) else {
        return raw.clone();
    };
    let Some(h) = get(60).map(|h| h as usize) else {
        return raw.clone();
    };
    let hs = if h >= 64 && h <= raw.len().saturating_sub(16) {
        [4, 8, 12].map(|i| get(h + i).unwrap_or(0))
    } else {
        [0; 3]
    };
    if a == b || (hs == [0; 3] && (flat == 0 || flat > i32::MAX as u32)) {
        return raw.clone();
    }
    let (new_flat, new_hs) = if hs == [0; 3] {
        if !opens_as_imagej_hyperstack(new, rgb) {
            return raw.clone();
        }
        (flat, flat_to_hyperstack(flat, new, rgb))
    } else {
        let Some(first) = hyperstack_to_flat(hs, old, rgb, false) else {
            return raw.clone();
        };
        if Some(first) == hyperstack_to_flat(hs, old, rgb, true) {
            (
                first,
                if opens_as_imagej_hyperstack(new, rgb) {
                    flat_to_hyperstack(first, new, rgb)
                } else {
                    [0; 3]
                },
            )
        } else {
            let mut active = a.into_iter().zip(hs).filter(|&(n, _)| n > 1);
            let mut mapped = [0; 3];
            for (i, &n) in b.iter().enumerate().filter(|&(_, n)| *n > 1) {
                let Some((len, pos)) = active.next() else {
                    return raw.clone();
                };
                if len != n {
                    return raw.clone();
                }
                mapped[i] = pos;
            }
            if active.next().is_some() {
                return raw.clone();
            }
            (0, mapped)
        }
    };
    if new_hs == hs && flat == new_flat {
        return raw.clone();
    }
    let mut data = raw.to_vec();
    let h = if h == 0 && new_hs != [0; 3] {
        let h = data.len();
        data.resize(h + 64, 0);
        data[60..64].copy_from_slice(&(h as u32).to_be_bytes());
        h
    } else {
        h
    };
    data[56..60].copy_from_slice(&new_flat.to_be_bytes());
    if h >= 64 && h <= data.len().saturating_sub(16) {
        for (i, v) in new_hs.into_iter().enumerate() {
            data[h + 4 + i * 4..h + 8 + i * 4].copy_from_slice(&v.to_be_bytes());
        }
    }
    data.into()
}

/// What ImageJ makes of the overlay a save writes (see the module docs). In
/// every case the overlay is in the file, for this viewer to read back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageJOverlay {
    /// The save is uncompressed, and ImageJ shows the overlay when it opens
    /// the file.
    Shown,
    /// Uncompressed would be past what a classic TIFF holds (4 GiB), so the
    /// save is compressed, and ImageJ shows the image without the overlay.
    TooBigForClassic,
    /// ImageJ does not open samples of this type at all: a half float, a
    /// double or a 64-bit integer. The save is compressed.
    SamplesNotOpened(SampleType),
}

/// What ImageJ will make of the overlay of a save of `stack`: whether it
/// shows it, and if not, why not.
pub fn imagej_overlay(stack: &Document) -> ImageJOverlay {
    let Some(first) = stack.tiff.frames.first() else {
        return ImageJOverlay::Shown;
    };
    let Ok(sample) = first.sample_type() else {
        // Not a stack this writer saves at all; the save says why.
        return ImageJOverlay::Shown;
    };
    imagej_overlay_of(sample, stack.tiff.frames.len(), frame_bytes(first, sample))
}

/// [`imagej_overlay`] for `frames` frames of `sample`, `bytes_per_frame`
/// each uncompressed: the one decision [`write_all`] goes uncompressed by.
fn imagej_overlay_of(sample: SampleType, frames: usize, bytes_per_frame: usize) -> ImageJOverlay {
    match sample {
        // Measured with ImageJ 1.54p (module docs): "ImageJ cannot open
        // 16-bit float TIFFs", and "Unsupported BitsPerSample: 64".
        SampleType::F16 | SampleType::F64 | SampleType::I64 | SampleType::U64 => {
            ImageJOverlay::SamplesNotOpened(sample)
        }
        SampleType::U8
        | SampleType::I8
        | SampleType::U16
        | SampleType::I16
        | SampleType::U32
        | SampleType::I32
        | SampleType::F32 => {
            if fits_classic_uncompressed(frames, bytes_per_frame) {
                ImageJOverlay::Shown
            } else {
                ImageJOverlay::TooBigForClassic
            }
        }
    }
}

/// One frame's uncompressed size as the writer writes it: 4-bit indices one
/// to a byte, as [`FrameInfo::sample_type`] calls them `U8`. Saturating,
/// since every factor comes from the file and a 32-bit `usize` (wasm32)
/// would wrap on a header claiming, say, 65536x65536.
fn frame_bytes(first: &FrameInfo, sample: SampleType) -> usize {
    (first.width as usize)
        .saturating_mul(first.height as usize)
        .saturating_mul(first.samples_per_pixel.max(1) as usize)
        .saturating_mul(sample.bytes())
        .max(1)
}

/// The metadata to write beside the pixels.
///
/// Taken from the *display* rather than from the file's own header wherever the
/// two can differ. A stack whose axes were reinterpreted, or whose channels were
/// recoloured, is saved as it is being looked at — which is the only reading of
/// "save" that does not surprise someone who just changed something.
fn metadata_of(stack: &SaveSource) -> StackMetaWrite {
    let dims = stack.display.dims();
    let meta = &stack.tiff.meta;
    let mut out = StackMetaWrite::new(dims.channels, dims.slices).mode(stack.display.mode);

    if let Some(unit) = &meta.unit {
        out = out.unit(unit.clone());
    }
    if let Some(fps) = meta.fps {
        out = out.fps(fps);
    }
    if let Some(interval) = meta.frame_interval_s {
        out = out.frame_interval_s(interval);
    }
    if let Some(spacing) = meta.spacing {
        out = out.spacing(spacing);
    }
    if let Some(looped) = meta.loop_playback {
        out = out.loop_playback(looped);
    }
    if let Some((c0, c1)) = meta.calibration {
        out = out.calibration(c0, c1);
    }
    if let (Some(w), Some(h)) = (meta.pixel_width, meta.pixel_height) {
        out = out.pixel_size(w, h);
    }
    // The window on screen. The format carries one for the stack, so the first
    // channel's speaks for it — the alternative is to write none and have the
    // file open on auto-contrast, which is a visible change to something the
    // user did not touch. In ImageJ's units for the samples, which are the
    // file's own except for signed 16-bit (see `SampleUnits::to_imagej`), and
    // the same definition opening a file reads the range back with. A half
    // float's window is in its stored bits until B7 (module docs).
    if let Some(first) = stack.display.settings().first() {
        let (lo, hi) = first.units.to_imagej(first.window);
        out = out.range(lo, hi);
    }
    // Every channel's LUT, always — including plain grayscale ones. They are
    // 768 bytes each, and writing them is what makes a saved file open in the
    // colours it was saved in rather than in whichever ones a reader defaults
    // to for that channel count.
    for lut in stack.display.luts() {
        out = out.channel_lut(*lut);
    }
    if let Some(text) = carried_description(stack) {
        out = out.trailing(text);
    }
    // The overlay — the file's own points, or the point counter's — as ImageJ
    // overlay ROIs, each where ImageJ will draw it on these axes.
    let rgb = stack.display.layout().shown_as_rgb();
    let read_in = Dims {
        channels: meta.channels,
        slices: meta.slices,
        frames: meta.frames,
    };
    if !stack.overlay.is_empty() && !stack.overlay_records.iter().any(|r| r.get(6) == Some(&10)) {
        out = out.overlay(
            stack
                .overlay
                .iter()
                .map(|roi| placed_for_imagej(roi.clone(), dims, rgb, read_in)),
        );
    }
    let records: Vec<_> = stack
        .overlay_records
        .iter()
        .map(|r| place_record(r, read_in, dims, rgb))
        .collect();
    out.imagej_regions(
        &records,
        meta.selection_roi
            .as_ref()
            .map(|r| place_record(r, read_in, dims, rgb)),
    )
}

/// Whatever the source's `ImageDescription` said that this writer is not about
/// to say again.
///
/// A vendor record — the FluoView export an OIR import leaves there, an OME
/// document, free text from another tool — is the part of a file that cannot be
/// reconstructed, so it travels. The ImageJ `key=value` block in front of it
/// does not: every key in it is being regenerated from the values above, and
/// carrying the old copy through would leave two of each in the file.
fn carried_description(stack: &SaveSource) -> Option<String> {
    let text = stack.tiff.description.as_deref()?;
    let kept = match metadata::detect(Some(text)) {
        MetadataFormat::ImageJ => text
            .lines()
            .skip_while(|l| is_key_value(l))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => text.to_string(),
    };
    (!kept.trim().is_empty()).then_some(kept)
}

/// Whether a line is one of ImageJ's own `key=value` entries.
///
/// Deliberately narrow: a key is a bare identifier. The `"key"\t"value"` lines
/// of an instrument's export are not one, and neither is anything with a space
/// or a quote in it, which is what keeps this from eating the record it is
/// meant to preserve.
fn is_key_value(line: &str) -> bool {
    match line.split_once('=') {
        Some((key, _)) => {
            !key.is_empty()
                && key
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
        }
        None => false,
    }
}

#[cfg(test)]
#[path = "save_tests.rs"]
mod tests;
