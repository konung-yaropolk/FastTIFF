//! The single-file decoder as it was at 3492148, the oracle the decode core
//! is held to bit for bit (see `oracle_tests.rs`). The old readers are gone and
//! this stays, frozen: it decodes any input the way they did, so a new fixture
//! or fuzz find is held to their answer rather than to a digest of today's. Not
//! something to maintain or to fix. It is compiled for tests only.
//!
//! Verbatim but for two edits: `should_parallelize` asks the crate's hint, so
//! "parallel on" means the same to both decoders, and its unit-test module is
//! not included (those tests run against the new one).
#![allow(dead_code, clippy::all)]

//! Turns a `FrameInfo` into actual pixel data. The fast path — uncompressed
//! strips, native byte order, single strip per frame (ImageJ's default when
//! saving raw stacks) — does zero decoding work at all: it's a direct
//! reinterpret-cast of the memory-mapped file bytes. Everything else
//! (LZW/Deflate/PackBits, multi-strip, predictor, byte-swap, 8-bit upcast,
//! 32-bit float) falls back to an owned `Vec<u16>`.

use crate::display::DisplayMap;
use crate::error::{bail, err, Error, ErrorKind, OptionContext, Result};
use crate::ifd::ByteOrder;
use crate::index::{Compression, FrameInfo, SampleFormat, TiffStack};
use rayon::prelude::*;
use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, Ordering};

/// Floor on frame size (pixels) below which a decode is never split across
/// cores: too small for rayon's fork-join to pay off, and such frames decode
/// fast enough that they're never the playback bottleneck.
///
/// Public for a caller that decodes a large frame a band at a time: a band is
/// a cropped [`FrameInfo`] and so a frame of its own here, and one of fewer
/// pixels than this is decoded on one core however the hint is set.
pub const PARALLEL_MIN_PIXELS: usize = 1024 * 1024;

/// How far a *compressed* frame's decoded size may exceed the compressed bytes
/// its strips actually hold, before the file is treated as malformed.
///
/// This is a heuristic, and the only one in the size guards — everything else is
/// structural. It exists because `rows_per_strip` is file-declared, so the
/// "enough strips to cover the image" check can be satisfied by any frame that
/// simply claims one enormous strip; something has to bound how far a handful of
/// input bytes may expand.
///
/// The value sits comfortably above every real codec and comfortably below the
/// absurd. Deflate tops out near 1032:1 and LZW lower; ZSTD is the outlier,
/// since an RLE block encodes ~128 KiB in a few bytes for a practical ceiling
/// around 2^15 on degenerate all-one-value data. 2^18 leaves that another eight
/// times of headroom, while still refusing the tiny-file-claims-a-terabyte case
/// that motivated these guards.
const MAX_DECODED_EXPANSION: u64 = 1 << 18;

/// Process-wide hint: split large decodes across cores when `true`, run them
/// serially when `false` (the default). Parallel decode spreads load across
/// cores but uses *more total CPU* (rayon overhead), so it's only worth it when
/// a single core can't keep up. The caller (the viewer) turns it on only while
/// real-time playback is falling behind — see `set_parallel_decode`.
static PARALLEL_DECODE: AtomicBool = AtomicBool::new(false);

/// Enable/disable parallel decoding *and* encoding for the whole process. A
/// performance hint, not a correctness knob: the pixels are identical either
/// way. The same hint governs the writer's per-strip compression (see
/// `encode`), so a host application has one switch for all CPU-heavy pixel
/// work. Off by default.
///
/// The default for every thread that has not chosen for itself
/// ([`set_thread_parallel_decode`], [`parallel_decode_scope`]). A host with
/// more than one kind of work running — a view decoding frames, a save
/// encoding in the background — should choose per thread instead, so that one
/// does not decide for the other.
pub fn set_parallel_decode(enabled: bool) {
    PARALLEL_DECODE.store(enabled, Ordering::Relaxed);
}

thread_local! {
    /// This thread's own choice, when it has made one. It wins over the
    /// process-wide hint.
    static PARALLEL_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Choose parallel decoding and encoding for work done on this thread from
/// now on, whatever [`set_parallel_decode`] says for the process; `None` goes
/// back to following it.
///
/// What a viewer's interface thread wants: it decides for its own decodes —
/// threads while playback falls behind, serial while it keeps up — without
/// that decision reaching a save or a volume build running elsewhere, which
/// a process-wide switch flipped sixty times a second did.
pub fn set_thread_parallel_decode(enabled: Option<bool>) {
    PARALLEL_HERE.with(|p| p.set(enabled));
}

/// [`set_thread_parallel_decode`] for a scope: the choice this thread had
/// before comes back when the guard is dropped.
pub fn parallel_decode_scope(enabled: bool) -> ParallelDecodeScope {
    let previous = PARALLEL_HERE.with(|p| p.replace(Some(enabled)));
    ParallelDecodeScope {
        previous,
        _this_thread: std::marker::PhantomData,
    }
}

/// The guard [`parallel_decode_scope`] returns. Not `Send`: it restores the
/// thread it was made on, and only that one.
#[must_use = "the choice lasts only as long as the guard"]
pub struct ParallelDecodeScope {
    previous: Option<bool>,
    _this_thread: std::marker::PhantomData<*const ()>,
}

impl Drop for ParallelDecodeScope {
    fn drop(&mut self) {
        PARALLEL_HERE.with(|p| p.set(self.previous));
    }
}

/// Whether a large decode or encode on this thread would be split across
/// cores: this thread's choice, or the process-wide hint when it has made
/// none. What a thread handing work to another passes along with it, so the
/// work is done as its requester would have done it.
pub fn parallel_decode_enabled() -> bool {
    PARALLEL_HERE
        .with(|p| p.get())
        .unwrap_or_else(|| PARALLEL_DECODE.load(Ordering::Relaxed))
}

/// Whether a CPU-heavy pass should use rayon: only when the caller asked for it
/// *and* the frame is big enough for the speedup to beat the fork-join cost.
/// Shared with `encode` so both directions honor the one hint.
pub(crate) fn should_parallelize(n_pixels: usize) -> bool {
    // wasm32 has no threads to fork onto: rayon compiles there, but spawning
    // would panic at runtime. Making every parallel path unreachable keeps one
    // code path for both targets, with no `#[cfg]` scattered through the
    // decoders.
    crate::decode::should_parallelize(n_pixels)
}

/// Decoded pixel data for one plane, always exposed as 16-bit samples:
/// - 8-bit sources are upcast (`v -> (v << 8) | v`, mapping 0..255 evenly
///   onto 0..65535) so the GPU window/level math stays uniform.
/// - 32-bit float sources are linearly rescaled into 0..65535 using
///   `float_range` (the channel's display range, in the float data's own
///   units — matching how ImageJ treats float images: contrast is defined
///   over the data's actual value range, not assumed to already be
///   16-bit-integer-shaped). Pass `None` to auto-range from this frame's
///   own min/max (e.g. for an initial probe before a stable per-channel
///   range has been established — see `frame_float_minmax`). Ignored for
///   non-float sources.
pub fn read_frame_u16<'a>(
    mmap: &'a [u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
    float_range: Option<(f32, f32)>,
) -> Result<Cow<'a, [u16]>> {
    let n_samples = frame.sample_count()?;

    // --- Fast path: uncompressed, single strip, native 16-bit, native byte order ---
    // Signed-int frames are excluded: they need the +32768 offset applied
    // below (see the `16 =>` arm), so they can't be a zero-copy reinterpret.
    // Predictor-differenced frames (legal even without compression) are
    // excluded too: their bytes need the undo pass first.
    if frame.compression == Compression::None
        && frame.bits_per_sample == 16
        && frame.samples_per_pixel == 1
        && frame.sample_format != SampleFormat::SignedInt
        && frame.predictor == 1
        && file_order == ByteOrder::host()
        && frame.strip_offsets.len() == 1
    {
        let offset = frame.strip_offsets[0] as usize;
        let len_bytes = n_samples * 2;
        let slice = mmap
            .get(offset..offset + len_bytes)
            .context(ErrorKind::Malformed, "strip data out of file bounds")?;
        // bytemuck guarantees this cast is sound: u8 -> u16 reinterpret of
        // an aligned, correctly-sized byte slice. mmap pages are at least
        // 2-byte aligned (page-aligned, in fact), so alignment holds.
        if let Ok(samples) = bytemuck::try_cast_slice::<u8, u16>(slice) {
            return Ok(Cow::Borrowed(samples));
        }
        // Misaligned (rare) — fall through to the owned path.
    }

    // --- General path: decode plane 0 (the whole image for single-sample
    // frames). Multi-sample (RGB) frames are deinterleaved per-plane by
    // `read_plane_u16`, which callers use directly. ---
    Ok(Cow::Owned(read_plane_u16(
        mmap,
        frame,
        file_order,
        float_range,
        0,
    )?))
}

/// [`read_frame_u16`] into a caller-provided buffer, reusing its allocation.
/// Uncompressed predictor-free 16-bit frames convert straight from the
/// mapping's strips into `out` (a plain memcpy when the byte order is native
/// and the data unsigned) — no intermediate buffer, no per-frame allocation.
///
/// Returns the [`DisplayMap`] it applied, which for a wide frame read without
/// a `float_range` is the only record of the range it chose.
pub fn read_frame_u16_into(
    mmap: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
    float_range: Option<(f32, f32)>,
    out: &mut Vec<u16>,
) -> Result<DisplayMap> {
    let spp = (frame.samples_per_pixel as usize).max(1);
    if spp == 1
        && frame.bits_per_sample == 16
        && frame.compression == Compression::None
        && frame.predictor == 1
    {
        // This path sizes `out` from the header and fills it from the strips
        // afterwards, so the size must be vetted first — otherwise the `resize`
        // below aborts before the strip shortfall is ever noticed.
        guard_frame_size(frame)?;
        ensure_len(out, frame.pixel_count()?);
        let signed = frame.sample_format == SampleFormat::SignedInt;
        let flip = if signed { 0x8000u16 } else { 0 };
        let memcpyable = !signed && file_order == ByteOrder::host();
        let map = if signed {
            DisplayMap::Signed16
        } else {
            DisplayMap::Identity
        };
        for_each_raw_strip(mmap, frame, 2, |src, start, n| {
            let dst = &mut out[start..start + n];
            if memcpyable {
                bytemuck::cast_slice_mut::<u16, u8>(dst).copy_from_slice(src);
            } else {
                match file_order {
                    ByteOrder::Little => {
                        for (o, c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                            *o = u16::from_le_bytes([c[0], c[1]]) ^ flip;
                        }
                    }
                    ByteOrder::Big => {
                        for (o, c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                            *o = u16::from_be_bytes([c[0], c[1]]) ^ flip;
                        }
                    }
                }
            }
        })?;
        return Ok(map);
    }
    read_plane_u16_into(mmap, frame, file_order, float_range, 0, out)
}

/// Decode an **unsigned 8-bit, single-sample** frame's raw bytes, *without* the
/// `0..255 -> 0..65535` widening `read_frame_u16` does for 8-bit. Zero-copy
/// (a borrow over the memory map) for the uncompressed, single-strip case;
/// otherwise an owned `Vec<u8>` (decompressed, predictor undone). Intended for
/// upload to an `R8Uint` GPU texture so the widening never touches the CPU on
/// the per-frame hot path — the caller scales the window/level into 0..255 units
/// instead (dividing by 257). Only valid for `bits_per_sample == 8`,
/// `samples_per_pixel == 1`, `UnsignedInt`; callers gate on that.
pub fn read_frame_u8<'a>(
    mmap: &'a [u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
) -> Result<Cow<'a, [u8]>> {
    if frame.bits_per_sample == 4 {
        return Ok(Cow::Owned(decode_4bit_indices(mmap, frame)?));
    }
    decode_native_bytes(mmap, frame, file_order)
}

/// [`read_frame_u8`] into a caller-provided buffer, reusing its allocation.
/// For uncompressed predictor-free frames the strips are copied straight from
/// the mapping into `out` — no intermediate buffer, no per-frame allocation.
pub fn read_frame_u8_into(
    mmap: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
    out: &mut Vec<u8>,
) -> Result<()> {
    if frame.bits_per_sample == 4 {
        let indices = decode_4bit_indices(mmap, frame)?;
        ensure_len(out, indices.len());
        out.copy_from_slice(&indices);
        return Ok(());
    }
    let sample_bytes = sample_bytes(frame)?;
    if frame.compression == Compression::None && frame.predictor == 1 {
        // Vet the header-declared size before sizing `out` from it (see
        // `guard_frame_size`).
        let total_len = guard_frame_size(frame)?;
        ensure_len(out, total_len);
        return for_each_raw_strip(mmap, frame, sample_bytes, |src, start, n| {
            out[start * sample_bytes..start * sample_bytes + n * sample_bytes].copy_from_slice(src);
        });
    }
    let native = decode_native_bytes(mmap, frame, file_order)?;
    ensure_len(out, native.len());
    out.copy_from_slice(&native);
    Ok(())
}

/// A frame's samples exactly as the file stores them: decompressed and with the
/// predictor undone, but with no widening, offset or rescale, as bytes in byte
/// order `want`, laid out as the file lays them out (chunky, or one plane after
/// another for a planar frame). 4-bit palette indices come back one per byte.
///
/// For writing a frame back out without changing a value, and for reading it
/// as `&[i16]`, `&[u32]`, ... through bytemuck (pass [`ByteOrder::host`]). One
/// decode pass, plus a byte swap only when `want` is not the file's order;
/// uncompressed predictor-free frames are copied straight from the strips.
pub fn read_frame_bytes_into(
    mmap: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
    want: ByteOrder,
    out: &mut Vec<u8>,
) -> Result<()> {
    read_frame_u8_into(mmap, frame, file_order, out)?;
    if frame.bits_per_sample != 4 && file_order != want {
        match sample_bytes(frame)? {
            2 => out
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .for_each(|c| c.reverse()),
            4 => out
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .for_each(|c| c.reverse()),
            8 => out
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .for_each(|c| c.reverse()),
            _ => {}
        }
    }
    Ok(())
}

/// Bytes per sample from the frame's bit depth (the widths this crate decodes).
fn sample_bytes(frame: &FrameInfo) -> Result<usize> {
    bytes_for_bits(frame.bits_per_sample)
}

/// Bytes per sample for a supported bit depth (8/16/32/64), or an error.
fn bytes_for_bits(bits: u16) -> Result<usize> {
    match bits {
        8 => Ok(1),
        16 => Ok(2),
        32 => Ok(4),
        64 => Ok(8),
        other => bail!(Unsupported, "unsupported bits_per_sample: {other}"),
    }
}

/// Reject a frame whose declared decoded size can't possibly be backed by the
/// bytes its strips hold — **before** anything allocates. Returns the vetted
/// decoded length.
///
/// Everything here comes from the file's header, so without this a few hundred
/// bytes can demand gigabytes. That matters more than an ordinary error path:
/// an oversized `vec![0u8; n]` *aborts* the process, because Rust's
/// allocation-failure path is not catchable — it would take any host
/// application down with it, uncatchably.
///
/// Two bounds, neither of which needs a compression-ratio constant: what the
/// declared strips can structurally *cover*, and — for uncompressed data, where
/// the strips are the pixels — what they actually supply. Callers that then
/// allocate should still do so fallibly (`try_reserve`), so a merely-large
/// frame on a memory-starved machine degrades to an `Err` rather than an abort.
fn guard_frame_size(frame: &FrameInfo) -> Result<usize> {
    let total_len = frame.decoded_len()?;

    // Structural bound, and the load-bearing one: a strip holds at most
    // `rows_per_strip` rows, so the strips a frame declares can only ever cover
    // so much image. Codec-independent — no compression-ratio constant to guess
    // — and it cannot reject a well-formed file, because declaring enough
    // strips to cover your own rows is what *makes* a frame decodable.
    let coverable = frame.strip_coverable_bytes()?;
    if total_len as u64 > coverable {
        bail!(
            Malformed,
            "frame declares {total_len} decoded bytes but its {} strip(s) of {} row(s) can cover \
             only {coverable} — refusing to allocate for a malformed or hostile file",
            frame.strip_offsets.len(),
            frame.rows_per_strip,
        );
    }

    // Input-supply bound. The structural check above is necessary but not
    // sufficient, because `rows_per_strip` is itself file-declared: setting it
    // to at least the image height makes "the strips can cover it" trivially
    // true for any height at all. So also bound the decode by the bytes the
    // strips actually hold.
    //
    // Uncompressed is exact — the strips *are* the pixels. Compressed genuinely
    // expands, so it gets [`MAX_DECODED_EXPANSION`] of headroom.
    let available = frame.strip_bytes_total();
    if frame.compression == Compression::None {
        if total_len as u64 > available {
            bail!(
                Malformed,
                "uncompressed frame declares {total_len} decoded bytes but its strips supply \
                 only {available}"
            );
        }
    } else {
        let ceiling = available.saturating_mul(MAX_DECODED_EXPANSION);
        if total_len as u64 > ceiling {
            bail!(
                Malformed,
                "frame declares {total_len} decoded bytes from only {available} compressed \
                 byte(s) ({:?}) — beyond any real codec's expansion, refusing to allocate",
                frame.compression
            );
        }
    }
    Ok(total_len)
}

/// Decode a **4-bit single-sample** frame into one byte per pixel (each an index
/// 0..=15). 4-bit samples are packed two per byte, high nibble first (TIFF's
/// FillOrder-1 default). Rows are byte-aligned — a byte is never split across
/// rows — so an odd width leaves the last nibble of its final byte unused.
///
/// Used for palette-color TIFFs whose ColorMap is indexed by a 4-bit value (the
/// widened index rides the same R8Uint upload + LUT path as an 8-bit palette).
/// Handles the compressions the strip decoder does; multi-sample 4-bit isn't a
/// thing we support.
fn decode_4bit_indices(mmap: &[u8], frame: &FrameInfo) -> Result<Vec<u8>> {
    if frame.samples_per_pixel > 1 {
        bail!(Unsupported, "4-bit multi-sample images are not supported");
    }
    let width = frame.width as usize;
    let height = frame.height as usize;
    let packed_row = width.div_ceil(2); // bytes per row (byte-aligned)
    let rows_per_strip = (frame.rows_per_strip as usize).max(1);

    // Checked, and plausibility-bounded, for the same reason as
    // `decode_native_bytes_opt`: these sizes come from the file. 4-bit geometry
    // is *not* covered by `FrameInfo::decoded_len` (a 4-bit sample has no whole
    // byte size), so this path does its own arithmetic and must guard it too.
    let overflow = || format!("4-bit frame geometry overflows address space ({width}x{height})");
    let packed_len = packed_row
        .checked_mul(height)
        .with_context(ErrorKind::TooLarge, overflow)?;
    let out_len = width
        .checked_mul(height)
        .with_context(ErrorKind::TooLarge, overflow)?;
    // Both bounds from `guard_frame_size`, in 4-bit's packed units: what the
    // strips can structurally cover, and what they actually supply.
    let coverable = (frame.strip_offsets.len() as u64)
        .saturating_mul((rows_per_strip as u64).min(height as u64))
        .saturating_mul(packed_row as u64);
    let available = frame.strip_bytes_total();
    let supply = if frame.compression == Compression::None {
        available
    } else {
        available.saturating_mul(MAX_DECODED_EXPANSION)
    };
    if packed_len as u64 > coverable.min(supply) {
        bail!(
            Malformed,
            "4-bit frame declares {packed_len} packed bytes but its {} strip(s) supply only \
             {available} and cover only {coverable} — refusing to allocate",
            frame.strip_offsets.len()
        );
    }

    // Assemble the packed bytes, decompressing each strip into its row range.
    let mut packed: Vec<u8> = Vec::new();
    packed.try_reserve_exact(packed_len).map_err(|_| {
        err!(
            TooLarge,
            "cannot allocate {packed_len} bytes for a {width}x{height} 4-bit frame"
        )
    })?;
    packed.resize(packed_len, 0);
    let mut rows_done = 0usize;
    for (&off, &len) in frame
        .strip_offsets
        .iter()
        .zip(frame.strip_byte_counts.iter())
    {
        if rows_done >= height {
            break;
        }
        let rows = rows_per_strip.min(height - rows_done);
        let src = mmap
            .get(off as usize..(off as usize).saturating_add(len as usize).min(mmap.len()))
            .with_context(ErrorKind::Malformed, || {
                format!("strip at offset {off} out of file bounds")
            })?;
        let dst = &mut packed[rows_done * packed_row..(rows_done + rows) * packed_row];
        decompress_into(src, frame.compression, dst)?;
        rows_done += rows;
    }
    if rows_done < height {
        bail!(
            Malformed,
            "4-bit strips cover only {rows_done} of {height} rows"
        );
    }

    // Unpack nibbles → one index byte per pixel.
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(out_len).map_err(|_| {
        err!(
            TooLarge,
            "cannot allocate {out_len} bytes for a {width}x{height} 4-bit frame"
        )
    })?;
    out.resize(out_len, 0);
    for (prow, orow) in packed
        .chunks_exact(packed_row)
        .zip(out.chunks_exact_mut(width.max(1)))
    {
        for (x, o) in orow.iter_mut().enumerate() {
            let byte = prow[x / 2];
            *o = if x % 2 == 0 { byte >> 4 } else { byte & 0x0f };
        }
    }
    Ok(out)
}

/// The uncompressed byte length each of the frame's strips decodes into, in
/// file order — the plan both strip walkers below carve their destination
/// buffer by, and the one place the two interleavings differ:
///
/// - **chunky** (PlanarConfiguration=1): one image of `height` rows, each row
///   holding `width * samples_per_pixel` interleaved samples.
/// - **planar** (PlanarConfiguration=2): `samples_per_pixel` such images of
///   `width`-sample rows, one whole sample plane after another, each plane
///   split into strips independently (TIFF6: StripsPerImage strips per plane).
///
/// The lengths always sum to the frame's full sample count either way; only
/// the per-strip split differs. A frame declaring more strips than the plan
/// has entries has the excess ignored; declaring fewer is caught downstream by
/// the short-data checks.
fn strip_dest_lens(frame: &FrameInfo, sample_bytes: usize) -> Vec<usize> {
    let spp = (frame.samples_per_pixel as usize).max(1);
    let (n_planes, row_bytes) = if frame.is_planar() {
        (spp, frame.width as usize * sample_bytes)
    } else {
        (1, frame.width as usize * spp * sample_bytes)
    };
    let total_rows = frame.height as usize;
    let rows_per_strip = (frame.rows_per_strip as usize).max(1);
    let mut lens = Vec::new();
    for _ in 0..n_planes {
        let mut rows_done = 0usize;
        while rows_done < total_rows {
            let rows = rows_per_strip.min(total_rows - rows_done);
            lens.push(rows * row_bytes);
            rows_done += rows;
        }
    }
    lens
}

/// Walk an uncompressed, predictor-free frame's strips, handing each strip's
/// source bytes plus its destination `(sample_start, n_samples)` range to `f`
/// — the engine of the direct read paths, which skip the assembly buffer
/// entirely. Applies the same strip-cap/short-strip policy as the general
/// path (padding dropped; short data is an error).
fn for_each_raw_strip(
    mmap: &[u8],
    frame: &FrameInfo,
    sample_bytes: usize,
    mut f: impl FnMut(&[u8], usize, usize),
) -> Result<()> {
    // `sample_count` already folds in the `.max(1)` on samples_per_pixel.
    let total_samples = frame.sample_count()?;
    let mut sample_pos = 0usize;
    for ((&offset, &len), expected) in frame
        .strip_offsets
        .iter()
        .zip(frame.strip_byte_counts.iter())
        .zip(strip_dest_lens(frame, sample_bytes))
    {
        let avail = (len as usize).min(expected);
        let src = mmap
            .get(offset as usize..offset as usize + avail)
            .with_context(ErrorKind::Malformed, || {
                format!("strip at offset {offset} out of file bounds")
            })?;
        if src.len() < expected {
            bail!(
                Malformed,
                "strip data is shorter than the declared image size ({} of {} bytes)",
                src.len(),
                expected
            );
        }
        let n_samples = expected / sample_bytes;
        f(src, sample_pos, n_samples);
        sample_pos += n_samples;
    }
    if sample_pos < total_samples {
        bail!(
            Malformed,
            "strips cover only {sample_pos} of {total_samples} samples"
        );
    }
    Ok(())
}

/// Decode a single sample plane (`plane`, `< samples_per_pixel`) of a frame
/// into `width * height` u16 values, deinterleaving chunky multi-sample data
/// such as RGB. For single-sample frames `plane` is 0 and this returns the
/// whole image. The values are in display space, not the file's units; the
/// [`DisplayMap`] for the frame says how:
/// - 8-bit is upcast (`v -> (v << 8) | v`) onto 0..65535.
/// - signed integers are offset into ImageJ's unsigned display space (sign-bit
///   flip), so signed and unsigned+calibration files render the same.
/// - 32-bit samples (int *or* float) are linearly rescaled into 0..65535 using
///   `float_range` (or this plane's own min/max when `None`).
///
/// For the file's own values use [`read_plane_f32`].
pub fn read_plane_u16(
    mmap: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
    float_range: Option<(f32, f32)>,
    plane: usize,
) -> Result<Vec<u16>> {
    let mut out = Vec::new();
    read_plane_u16_into(mmap, frame, file_order, float_range, plane, &mut out)?;
    Ok(out)
}

/// [`read_plane_u16`] into a caller-provided buffer, reusing its allocation —
/// for hot per-frame loops this avoids the allocation, the zero-fill, and (on
/// Windows especially) fresh-page faults of a new `Vec` every frame.
///
/// Returns the [`DisplayMap`] it applied (see [`read_frame_u16_into`]).
pub fn read_plane_u16_into(
    mmap: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
    float_range: Option<(f32, f32)>,
    plane: usize,
    out: &mut Vec<u16>,
) -> Result<DisplayMap> {
    refuse_4bit_for_display(frame, "read_plane_u16")?;
    let native = decode_native_bytes(mmap, frame, file_order)?;
    ensure_len(out, frame.pixel_count()?);
    plane_u16_from_native(&native, frame, file_order, float_range, plane, out)
}

/// The display readers have no widening for 4-bit samples, which are palette
/// indices (or sixteen levels of gray) that [`read_plane_u8`] and
/// [`read_plane_f32`] give as they are. So a single-sample 4-bit frame here
/// is a call to the wrong reader, [`ErrorKind::InvalidInput`]; a multi-sample
/// one, which no reader takes, the decode refuses as unsupported.
fn refuse_4bit_for_display(frame: &FrameInfo, method: &str) -> Result<()> {
    if frame.bits_per_sample == 4 && frame.samples_per_pixel <= 1 {
        bail!(
            InvalidInput,
            "{method} does not read 4-bit samples; read_plane_u8 and read_plane_f32 give them \
             as they are"
        );
    }
    Ok(())
}

/// Size `out` to exactly `n` reusing its allocation; only newly-grown
/// elements pay initialization.
fn ensure_len<T: Copy + Default>(out: &mut Vec<T>, n: usize) {
    if out.len() != n {
        out.resize(n, T::default());
    }
}

/// Decode **all** sample planes to u16 with a single decompression pass — for
/// chunky RGB this is ~3x cheaper than three [`read_plane_u16`] calls on
/// compressed data (each of which decompresses the whole frame again). Returns
/// one plane per sample, in sample order; single-sample frames return one
/// plane. With `float_range = None`, each 32-bit plane auto-ranges to its own
/// min/max, exactly like the per-plane call.
pub fn read_planes_u16(
    mmap: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
    float_range: Option<(f32, f32)>,
) -> Result<Vec<Vec<u16>>> {
    let mut out = Vec::new();
    read_planes_u16_into(mmap, frame, file_order, float_range, &mut out)?;
    Ok(out)
}

/// [`read_planes_u16`] into caller-provided buffers (outer Vec sized to the
/// sample count, inner Vecs reused).
pub fn read_planes_u16_into(
    mmap: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
    float_range: Option<(f32, f32)>,
    out: &mut Vec<Vec<u16>>,
) -> Result<()> {
    refuse_4bit_for_display(frame, "read_planes_u16")?;
    let spp = (frame.samples_per_pixel as usize).max(1);
    let n_pixels = frame.pixel_count()?;
    // Chunky multi-sample with Predictor 2: fuse the predictor undo into the
    // per-plane gather (each sample channel differences independently, so a
    // plane is just a running sum along each row) — one pass per plane over
    // untouched native bytes, instead of a full read-modify-write undo pass
    // followed by the gathers. Planar frames row up differently (one sample
    // per row position, spp planes of rows), so they take the general path.
    // Not for a tiled frame: the fusion walks whole image rows, while a tiled
    // frame's predictor runs inside each tile. Fusing would difference straight
    // across the seam between tile columns, which shows up as every tile after
    // the first being offset by its neighbour's last pixel.
    let fuse = spp > 1
        && !frame.is_planar()
        && frame.predictor == 2
        && matches!(frame.bits_per_sample, 8 | 16)
        && !frame.is_tiled();
    let native = decode_native_bytes_opt(mmap, frame, file_order, !fuse)?;
    out.resize_with(spp, Vec::new);
    for (p, plane_out) in out.iter_mut().enumerate() {
        ensure_len(plane_out, n_pixels);
        if fuse {
            plane_u16_fused_pred2(&native, frame, file_order, p, plane_out);
        } else {
            let _ = plane_u16_from_native(&native, frame, file_order, float_range, p, plane_out)?;
        }
    }
    Ok(())
}

/// Where sample plane `plane` lives inside a frame's assembled native buffer,
/// as `(first sample index, stride in samples)` — the one piece of layout the
/// per-plane gathers need:
///
/// - **chunky**: samples interleaved per pixel, so the plane starts at `plane`
///   and steps by `samples_per_pixel`.
/// - **planar**: each plane stored whole, one after another, so it starts at
///   `plane * width * height` and steps by 1 (contiguous — the gathers take
///   their bulk path for it, same as single-sample data).
///
/// `plane` is clamped to the frame's sample count, matching what the gathers
/// did before this was factored out.
fn plane_layout(frame: &FrameInfo, plane: usize) -> (usize, usize) {
    let spp = (frame.samples_per_pixel as usize).max(1);
    let plane = plane.min(spp - 1);
    if frame.is_planar() {
        // Saturating, not checked: this returns a bare tuple, and a saturated
        // offset simply fails the bounds check downstream. Wrapping would
        // silently point *into* the buffer instead.
        (
            plane
                .saturating_mul(frame.width as usize)
                .saturating_mul(frame.height as usize),
            1,
        )
    } else {
        (plane, spp)
    }
}

/// Fused Predictor-2 undo + deinterleave for one 8/16-bit plane of a chunky
/// frame: accumulate the per-row running sum for this sample channel while
/// gathering it, writing display-space u16 (widened for 8-bit sources).
fn plane_u16_fused_pred2(
    native: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
    plane: usize,
    out: &mut [u16],
) {
    let spp = (frame.samples_per_pixel as usize).max(1);
    let plane = plane.min(spp - 1);
    let width = frame.width as usize;
    let row_samples = width * spp;
    let signed = frame.sample_format == SampleFormat::SignedInt;
    match frame.bits_per_sample {
        16 => {
            let flip = if signed { 0x8000u16 } else { 0 };
            for (row_idx, out_row) in out.chunks_mut(width.max(1)).enumerate() {
                let row_base = row_idx * row_samples;
                let mut acc = 0u16;
                for (x, o) in out_row.iter_mut().enumerate() {
                    let off = (row_base + x * spp + plane) * 2;
                    acc = acc.wrapping_add(file_order.u16(&native[off..off + 2]));
                    *o = acc ^ flip;
                }
            }
        }
        _ => {
            // 8-bit: accumulate bytes, then widen into display space.
            let flip = if signed { 0x80u8 } else { 0 };
            for (row_idx, out_row) in out.chunks_mut(width.max(1)).enumerate() {
                let row_base = row_idx * row_samples;
                let mut acc = 0u8;
                for (x, o) in out_row.iter_mut().enumerate() {
                    acc = acc.wrapping_add(native[row_base + x * spp + plane]);
                    let b = acc ^ flip;
                    *o = ((b as u16) << 8) | b as u16;
                }
            }
        }
    }
}

/// The conversion core shared by the u16 plane readers: deinterleave +
/// widen/offset/rescale one plane out of already-decoded native bytes, into
/// `out` (pre-sized to `width * height`). Returns the map it applied.
///
/// The per-depth arms below are [`DisplayMap`]'s definitions written as bulk
/// loops; `display_tests` pins the two against each other for every depth.
fn plane_u16_from_native(
    native: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
    float_range: Option<(f32, f32)>,
    plane: usize,
    out: &mut [u16],
) -> Result<DisplayMap> {
    let (base, stride) = plane_layout(frame, plane);
    let n_pixels = frame.pixel_count()?;
    let signed = frame.sample_format == SampleFormat::SignedInt;
    debug_assert_eq!(out.len(), n_pixels);

    match frame.bits_per_sample {
        16 => {
            if stride == 1 {
                // Contiguous samples — the per-frame hot path for compressed
                // 16-bit playback (and every planar plane). Bulk-convert with
                // the byte-order branch hoisted out of the loop and no strided
                // indexing (the sign-bit flip folds in branchlessly: xor with
                // 0 is a no-op).
                let flip = if signed { 0x8000 } else { 0 };
                let pairs = native[base * 2..(base + n_pixels) * 2].as_chunks::<2>().0;
                match file_order {
                    ByteOrder::Little => {
                        for (o, c) in out.iter_mut().zip(pairs) {
                            *o = u16::from_le_bytes([c[0], c[1]]) ^ flip;
                        }
                    }
                    ByteOrder::Big => {
                        for (o, c) in out.iter_mut().zip(pairs) {
                            *o = u16::from_be_bytes([c[0], c[1]]) ^ flip;
                        }
                    }
                }
            } else {
                for (i, o) in out.iter_mut().enumerate() {
                    let off = (base + i * stride) * 2;
                    let v = file_order.u16(&native[off..off + 2]);
                    *o = if signed { v ^ 0x8000 } else { v };
                }
            }
        }
        8 => {
            if stride == 1 {
                let flip = if signed { 0x80 } else { 0 };
                for (o, &b) in out.iter_mut().zip(native[base..base + n_pixels].iter()) {
                    let b = b ^ flip;
                    *o = ((b as u16) << 8) | b as u16;
                }
            } else {
                for (i, o) in out.iter_mut().enumerate() {
                    let b = native[base + i * stride];
                    let b = if signed { b ^ 0x80 } else { b };
                    *o = ((b as u16) << 8) | b as u16;
                }
            }
        }
        32 | 64 => {
            // The heaviest per-pixel path: read each wide (32- or 64-bit) sample
            // as f32, then linearly rescale into 0..65535. Parallelized across
            // cores for large frames only (input is read-only, writes disjoint).
            let format = frame.sample_format;
            let sb = if frame.bits_per_sample == 64 { 8 } else { 4 };
            let parallel = should_parallelize(n_pixels);
            let floats: Vec<f32> = if parallel {
                (0..n_pixels)
                    .into_par_iter()
                    .map(|i| {
                        wide_sample_f32(&native[(base + i * stride) * sb..], file_order, format, sb)
                    })
                    .collect()
            } else {
                (0..n_pixels)
                    .map(|i| {
                        wide_sample_f32(&native[(base + i * stride) * sb..], file_order, format, sb)
                    })
                    .collect()
            };
            let (lo, hi) = float_range.unwrap_or_else(|| minmax_f32(&floats));
            let span = (hi - lo).max(f32::EPSILON);
            let map = DisplayMap::Linear { lo, hi };
            if parallel {
                out.par_iter_mut()
                    .zip(floats.par_iter())
                    .for_each(|(o, &v)| {
                        let t = ((v - lo) / span).clamp(0.0, 1.0);
                        *o = (t * 65535.0).round() as u16;
                    });
            } else {
                for (o, &v) in out.iter_mut().zip(floats.iter()) {
                    let t = ((v - lo) / span).clamp(0.0, 1.0);
                    *o = (t * 65535.0).round() as u16;
                }
            }
            return Ok(map);
        }
        other => bail!(Unsupported, "unsupported bits_per_sample: {other}"),
    }
    Ok(DisplayMap::of(frame, None).expect("8- and 16-bit frames have a fixed map"))
}

/// Decode a single sample plane (`plane`, `< samples_per_pixel`) of a frame as
/// **raw unsigned 8-bit bytes**, deinterleaving chunky multi-sample data such as
/// 8-bit RGB. The `u8` sibling of [`read_plane_u16`]: same strided gather, but it
/// keeps the bytes at native 8-bit width (no widening to 0..65535) for callers
/// that upload to an `R8Uint` texture and scale to 0..255 themselves — mirroring
/// [`read_frame_u8`].
///
/// Always allocates: a chunky plane is a strided gather, so unlike
/// [`read_frame_u8`] there's no zero-copy borrow. Only valid for unsigned 8-bit
/// frames (`bits_per_sample == 8`); callers gate on that.
pub fn read_plane_u8(
    mmap: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
    plane: usize,
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    read_plane_u8_into(mmap, frame, file_order, plane, &mut out)?;
    Ok(out)
}

/// [`read_plane_u8`] into a caller-provided buffer, reusing its allocation.
pub fn read_plane_u8_into(
    mmap: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
    plane: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    // 4-bit is single-sample (plane 0 is the whole image).
    if frame.bits_per_sample == 4 {
        let indices = decode_4bit_indices(mmap, frame)?;
        ensure_len(out, indices.len());
        out.copy_from_slice(&indices);
        return Ok(());
    }
    let native = decode_native_bytes(mmap, frame, file_order)?;
    ensure_len(out, frame.pixel_count()?);
    plane_u8_from_native(&native, frame, plane, out)
}

/// Decode **all** sample planes as raw 8-bit bytes with a single
/// decompression pass — the u8 sibling of [`read_planes_u16`], ~3x cheaper
/// than three [`read_plane_u8`] calls on compressed chunky RGB. Same validity
/// rules as the per-plane call (unsigned 8-bit frames).
pub fn read_planes_u8(
    mmap: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
) -> Result<Vec<Vec<u8>>> {
    let mut out = Vec::new();
    read_planes_u8_into(mmap, frame, file_order, &mut out)?;
    Ok(out)
}

/// [`read_planes_u8`] into caller-provided buffers.
pub fn read_planes_u8_into(
    mmap: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
    out: &mut Vec<Vec<u8>>,
) -> Result<()> {
    let spp = (frame.samples_per_pixel as usize).max(1);
    let n_pixels = frame.pixel_count()?;
    // Same predictor-2 fusion as the u16 planes path (see there), raw bytes.
    // Not for a tiled frame: the fusion walks whole image rows, while a tiled
    // frame's predictor runs inside each tile. Fusing would difference straight
    // across the seam between tile columns, which shows up as every tile after
    // the first being offset by its neighbour's last pixel.
    let fuse = spp > 1
        && !frame.is_planar()
        && frame.predictor == 2
        && frame.bits_per_sample == 8
        && !frame.is_tiled();
    let native = decode_native_bytes_opt(mmap, frame, file_order, !fuse)?;
    out.resize_with(spp, Vec::new);
    for plane_out in out.iter_mut() {
        ensure_len(plane_out, n_pixels);
    }
    if fuse {
        let width = frame.width as usize;
        let row_samples = width * spp;
        for (p, plane_out) in out.iter_mut().enumerate() {
            let plane = p.min(spp - 1);
            for (row_idx, out_row) in plane_out.chunks_mut(width.max(1)).enumerate() {
                let row_base = row_idx * row_samples;
                let mut acc = 0u8;
                for (x, o) in out_row.iter_mut().enumerate() {
                    acc = acc.wrapping_add(native[row_base + x * spp + plane]);
                    *o = acc;
                }
            }
        }
    } else if spp > 1 && !frame.is_planar() && frame.bits_per_sample == 8 {
        // Chunky: split every plane in one pass over the source (see
        // `deinterleave_u8`) instead of one strided pass per plane.
        deinterleave_u8(&native, spp, out)?;
    } else {
        for (p, plane_out) in out.iter_mut().enumerate() {
            plane_u8_from_native(&native, frame, p, plane_out)?;
        }
    }
    Ok(())
}

/// Split a chunky 8-bit frame into one plane per sample, reading the source
/// **once**.
///
/// The per-plane gather it replaces walked the whole frame once per sample,
/// each pass touching every cache line to take one byte in `spp` — three reads
/// of a 192 KB RGB frame to produce 192 KB of output, at about 4.6 GB/s. One
/// pass gets 6.7, and on x86 a `pshufb` de-interleave gets 27: for a 256x256
/// RGB8 frame, 85 us down to 14.5.
fn deinterleave_u8(native: &[u8], spp: usize, out: &mut [Vec<u8>]) -> Result<()> {
    let n = out.first().map_or(0, |p| p.len());
    if n == 0 || spp == 0 {
        return Ok(());
    }
    let need = n
        .checked_mul(spp)
        .context(ErrorKind::TooLarge, "frame size overflows")?;
    let src = native
        .get(..need)
        .context(ErrorKind::Malformed, "plane data out of file bounds")?;

    #[cfg(target_arch = "x86_64")]
    if spp == 3 && out.len() >= 3 && std::arch::is_x86_feature_detected!("ssse3") {
        let (a, rest) = out.split_at_mut(1);
        let (b, c) = rest.split_at_mut(1);
        // SAFETY: SSSE3 is confirmed present just above, and the three
        // destinations are distinct slices of `n` bytes each while `src` holds
        // exactly `n * 3` — which is what `deinterleave_rgb8_ssse3` requires.
        unsafe { deinterleave_rgb8_ssse3(src, &mut a[0], &mut b[0], &mut c[0]) };
        return Ok(());
    }

    for (i, px) in src.chunks_exact(spp).enumerate() {
        for (o, &v) in out.iter_mut().zip(px.iter()) {
            o[i] = v;
        }
    }
    Ok(())
}

/// `pshufb` de-interleave of chunky RGB8: 48 source bytes -> 16 each of R, G, B.
///
/// Each output register is assembled from all three input registers, since a
/// 16-byte window of RGB triples straddles them; `_mm_shuffle_epi8` zeroes the
/// lanes a given input does not supply, so the three shuffles OR together
/// cleanly.
///
/// # Safety
/// The caller must have confirmed SSSE3 at run time. `r`, `g` and `b` must all
/// be `n` bytes and `src` exactly `3 * n`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn deinterleave_rgb8_ssse3(src: &[u8], r: &mut [u8], g: &mut [u8], b: &mut [u8]) {
    use std::arch::x86_64::*;
    let n = r.len();
    debug_assert_eq!(src.len(), n * 3);
    debug_assert_eq!(g.len(), n);
    debug_assert_eq!(b.len(), n);

    // A 16-pixel window spans 48 source bytes, i.e. all three input registers,
    // and each channel takes a different count from each (R: 6/5/5, G: 5/6/5,
    // B: 5/5/6) at different lane positions — so the masks are written out
    // rather than derived. A mask byte with its high bit set zeroes that lane,
    // which is what lets the three shuffles OR together; a byte of 16 would
    // *not* zero it, it would select lane 0.
    const Z: i8 = -1;
    #[rustfmt::skip]
    let (mr, mg, mb) = (
        [
            _mm_setr_epi8(0, 3, 6, 9, 12, 15, Z, Z, Z, Z, Z, Z, Z, Z, Z, Z),
            _mm_setr_epi8(Z, Z, Z, Z, Z, Z, 2, 5, 8, 11, 14, Z, Z, Z, Z, Z),
            _mm_setr_epi8(Z, Z, Z, Z, Z, Z, Z, Z, Z, Z, Z, 1, 4, 7, 10, 13),
        ],
        [
            _mm_setr_epi8(1, 4, 7, 10, 13, Z, Z, Z, Z, Z, Z, Z, Z, Z, Z, Z),
            _mm_setr_epi8(Z, Z, Z, Z, Z, 0, 3, 6, 9, 12, 15, Z, Z, Z, Z, Z),
            _mm_setr_epi8(Z, Z, Z, Z, Z, Z, Z, Z, Z, Z, Z, 2, 5, 8, 11, 14),
        ],
        [
            _mm_setr_epi8(2, 5, 8, 11, 14, Z, Z, Z, Z, Z, Z, Z, Z, Z, Z, Z),
            _mm_setr_epi8(Z, Z, Z, Z, Z, 1, 4, 7, 10, 13, Z, Z, Z, Z, Z, Z),
            _mm_setr_epi8(Z, Z, Z, Z, Z, Z, Z, Z, Z, Z, 0, 3, 6, 9, 12, 15),
        ],
    );

    let mut i = 0usize;
    while i + 16 <= n {
        let p = src.as_ptr().add(i * 3) as *const __m128i;
        let x0 = _mm_loadu_si128(p);
        let x1 = _mm_loadu_si128(p.add(1));
        let x2 = _mm_loadu_si128(p.add(2));
        let pick = |m: &[__m128i; 3]| {
            _mm_or_si128(
                _mm_or_si128(_mm_shuffle_epi8(x0, m[0]), _mm_shuffle_epi8(x1, m[1])),
                _mm_shuffle_epi8(x2, m[2]),
            )
        };
        _mm_storeu_si128(r.as_mut_ptr().add(i) as *mut __m128i, pick(&mr));
        _mm_storeu_si128(g.as_mut_ptr().add(i) as *mut __m128i, pick(&mg));
        _mm_storeu_si128(b.as_mut_ptr().add(i) as *mut __m128i, pick(&mb));
        i += 16;
    }
    // Tail: fewer than 16 pixels left.
    while i < n {
        r[i] = src[i * 3];
        g[i] = src[i * 3 + 1];
        b[i] = src[i * 3 + 2];
        i += 1;
    }
}

/// The gather core shared by the u8 plane readers (`out` pre-sized).
fn plane_u8_from_native(
    native: &[u8],
    frame: &FrameInfo,
    plane: usize,
    out: &mut [u8],
) -> Result<()> {
    if frame.bits_per_sample != 8 {
        bail!(
            InvalidInput,
            "read_plane_u8 requires 8-bit samples, got {}",
            frame.bits_per_sample
        );
    }
    let (base, stride) = plane_layout(frame, plane);
    gather_u8(native, base, stride, out)
}

/// Copy every `stride`-th byte from `native[base..]` into `out`.
///
/// Written as a bounded slice plus `step_by` rather than `native[base + i *
/// stride]` per sample. The indexed form leaves a bounds check (and its panic
/// path) inside the loop unless the optimiser can prove the range, which it
/// only manages when the surrounding code happens to inline a certain way — so
/// the same source compiled twice was measured at both 88 and 168 us for one
/// 256x256 RGB frame, flipping on edits elsewhere in the crate. Bounding the
/// source once takes the check out of the loop and pins the fast form.
#[inline]
fn gather_u8(native: &[u8], base: usize, stride: usize, out: &mut [u8]) -> Result<()> {
    if out.is_empty() {
        return Ok(());
    }
    if stride == 1 {
        let end = base
            .checked_add(out.len())
            .context(ErrorKind::TooLarge, "plane offset overflows")?;
        let src = native
            .get(base..end)
            .context(ErrorKind::Malformed, "plane data out of bounds")?;
        out.copy_from_slice(src);
        return Ok(());
    }
    // Exactly the span the gather reads: the last sample is the only one whose
    // whole pixel need not be present.
    let end = (out.len() - 1)
        .checked_mul(stride)
        .and_then(|n| n.checked_add(base + 1))
        .context(ErrorKind::TooLarge, "plane offset overflows")?;
    let src = native
        .get(base..end)
        .context(ErrorKind::Malformed, "plane data out of bounds")?;
    for (o, &b) in out.iter_mut().zip(src.iter().step_by(stride)) {
        *o = b;
    }
    Ok(())
}

/// Decode a frame's samples as `f32` **in the file's own units**: an 8-bit
/// 200 is 200.0, a signed 16-bit -1 is -1.0, a float is itself. No widening,
/// no offset, no rescale — none of what the display-space `*_u16` readers do
/// (see [`DisplayMap`]). Every depth this crate decodes: 4-bit palette indices,
/// 8- and 16-bit integers, signed or not, 32- and 64-bit integers and floats
/// (64-bit narrowed to `f32`). 16-bit floats are refused.
///
/// For a float (R32F) GPU texture, where window/level happens on the GPU, and
/// for anything that measures pixels. Zero-copy (`Cow::Borrowed` over the
/// memory map) when the data is uncompressed 32-bit float, single-sample,
/// native byte order and a single strip; otherwise an owned `Vec<f32>`
/// decoded in one pass from the file's bytes.
pub fn read_frame_f32<'a>(
    mmap: &'a [u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
) -> Result<Cow<'a, [f32]>> {
    let n_pixels = frame.pixel_count()?;

    if frame.compression == Compression::None
        && frame.bits_per_sample == 32
        && frame.sample_format == SampleFormat::Float
        && frame.samples_per_pixel == 1
        // Predictor-differenced data (legal even uncompressed) needs its undo
        // pass, so it can't be borrowed raw.
        && frame.predictor == 1
        && file_order == ByteOrder::host()
        && frame.strip_offsets.len() == 1
    {
        let offset = frame.strip_offsets[0] as usize;
        let len_bytes = n_pixels * 4;
        let slice = mmap
            .get(offset..offset + len_bytes)
            .context(ErrorKind::Malformed, "strip data out of file bounds")?;
        if let Ok(samples) = bytemuck::try_cast_slice::<u8, f32>(slice) {
            return Ok(Cow::Borrowed(samples));
        }
        // Misaligned (rare) — fall through to the owned path.
    }

    Ok(Cow::Owned(read_plane_f32(mmap, frame, file_order, 0)?))
}

/// [`read_frame_f32`] into a caller-provided buffer, reusing its allocation.
/// Uncompressed predictor-free single-sample frames convert straight from the
/// mapping's strips into `out` (a plain memcpy for native-order floats) — no
/// intermediate buffer, no per-frame allocation, at every depth but 4-bit.
pub fn read_frame_f32_into(
    mmap: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
    out: &mut Vec<f32>,
) -> Result<()> {
    let spp = (frame.samples_per_pixel as usize).max(1);
    if spp == 1
        && matches!(frame.bits_per_sample, 8 | 16 | 32 | 64)
        && frame.compression == Compression::None
        && frame.predictor == 1
    {
        require_f32_samples(frame, "read_frame_f32")?;
        // Vet the header-declared size before sizing `out` from it (see
        // `guard_frame_size`).
        guard_frame_size(frame)?;
        ensure_len(out, frame.pixel_count()?);
        let bits = frame.bits_per_sample;
        let format = frame.sample_format;
        let sb = bits as usize / 8;
        let memcpyable =
            bits == 32 && format == SampleFormat::Float && file_order == ByteOrder::host();
        return for_each_raw_strip(mmap, frame, sb, |src, start, n| {
            let dst = &mut out[start..start + n];
            if memcpyable {
                bytemuck::cast_slice_mut::<f32, u8>(dst).copy_from_slice(src);
            } else {
                contiguous_to_f32(src, bits, format, file_order, dst);
            }
        });
    }
    read_plane_f32_into(mmap, frame, file_order, 0, out)
}

/// Decode a single sample plane of a frame as `f32` in the file's own units
/// (see [`read_frame_f32`]), deinterleaving chunky multi-sample data. One pass
/// from the decoded bytes, parallelized across cores for large planes.
pub fn read_plane_f32(
    mmap: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
    plane: usize,
) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    read_plane_f32_into(mmap, frame, file_order, plane, &mut out)?;
    Ok(out)
}

/// [`read_plane_f32`] into a caller-provided buffer, reusing its allocation.
pub fn read_plane_f32_into(
    mmap: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
    plane: usize,
    out: &mut Vec<f32>,
) -> Result<()> {
    if frame.bits_per_sample == 4 {
        // Palette indices, packed two to a byte: their own unpacker, one
        // plane only (multi-sample 4-bit is refused there).
        let indices = decode_4bit_indices(mmap, frame)?;
        ensure_len(out, indices.len());
        for (o, &i) in out.iter_mut().zip(&indices) {
            *o = i as f32;
        }
        return Ok(());
    }
    require_f32_samples(frame, "read_plane_f32")?;
    let native = decode_native_bytes(mmap, frame, file_order)?;
    ensure_len(out, frame.pixel_count()?);
    plane_f32_from_native(&native, frame, file_order, plane, out);
    Ok(())
}

/// Decode **all** sample planes as `f32` in the file's own units with a single
/// decompression pass — the file-units sibling of [`read_planes_u16`]. Same
/// depths as the per-plane call.
pub fn read_planes_f32(
    mmap: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
) -> Result<Vec<Vec<f32>>> {
    let mut out = Vec::new();
    read_planes_f32_into(mmap, frame, file_order, &mut out)?;
    Ok(out)
}

/// [`read_planes_f32`] into caller-provided buffers.
pub fn read_planes_f32_into(
    mmap: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
    out: &mut Vec<Vec<f32>>,
) -> Result<()> {
    if frame.bits_per_sample == 4 {
        out.resize_with(1, Vec::new);
        return read_plane_f32_into(mmap, frame, file_order, 0, &mut out[0]);
    }
    require_f32_samples(frame, "read_planes_f32")?;
    let native = decode_native_bytes(mmap, frame, file_order)?;
    let spp = (frame.samples_per_pixel as usize).max(1);
    let n_pixels = frame.pixel_count()?;
    out.resize_with(spp, Vec::new);
    for (p, plane_out) in out.iter_mut().enumerate() {
        ensure_len(plane_out, n_pixels);
        plane_f32_from_native(&native, frame, file_order, p, plane_out);
    }
    Ok(())
}

/// Guard the f32 readers' precondition: a depth and format they convert. The
/// bit depth comes from an untrusted file and these are public entry points, so
/// anything else must be an error, never a panic or a misread. 16-bit floats
/// are refused rather than read as integers, which is what the display readers
/// do with them.
fn require_f32_samples(frame: &FrameInfo, method: &str) -> Result<()> {
    match (frame.bits_per_sample, frame.sample_format) {
        (8 | 16, SampleFormat::Float) => bail!(
            Unsupported,
            "{method} does not read {}-bit floating-point samples",
            frame.bits_per_sample
        ),
        (8 | 16 | 32 | 64, _) => Ok(()),
        (other, _) => bail!(Unsupported, "{method} cannot read {other}-bit samples"),
    }
}

/// Convert a run of contiguous native samples to `f32` file units. `src`
/// holds `out.len()` samples of `bits` bits; the depth and format were
/// checked by [`require_f32_samples`].
///
/// One loop per depth, sign and byte order, each a plain map from a fixed-size
/// chunk, so the conversion vectorizes rather than branching per sample.
fn contiguous_to_f32(
    src: &[u8],
    bits: u16,
    format: SampleFormat,
    order: ByteOrder,
    out: &mut [f32],
) {
    #[inline(always)]
    fn run<const N: usize>(src: &[u8], out: &mut [f32], f: impl Fn([u8; N]) -> f32) {
        for (o, c) in out.iter_mut().zip(src.as_chunks::<N>().0) {
            *o = f(*c);
        }
    }
    let signed = format == SampleFormat::SignedInt;
    match (bits, signed, order) {
        (8, true, _) => run::<1>(src, out, |[b]| b as i8 as f32),
        (8, false, _) => run::<1>(src, out, |[b]| b as f32),
        (16, true, ByteOrder::Little) => run::<2>(src, out, |c| i16::from_le_bytes(c) as f32),
        (16, true, ByteOrder::Big) => run::<2>(src, out, |c| i16::from_be_bytes(c) as f32),
        (16, false, ByteOrder::Little) => run::<2>(src, out, |c| u16::from_le_bytes(c) as f32),
        (16, false, ByteOrder::Big) => run::<2>(src, out, |c| u16::from_be_bytes(c) as f32),
        (64, _, _) => run::<8>(src, out, |c| sample_f32_64(&c, order, format)),
        _ => run::<4>(src, out, |c| sample_f32(&c, order, format)),
    }
}

/// The conversion core shared by the f32 plane readers (`out` pre-sized): one
/// plane of already-decoded native bytes, to `f32` file units. 64-bit sources
/// (f64 / i64 / u64) are narrowed to f32 here.
fn plane_f32_from_native(
    native: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
    plane: usize,
    out: &mut [f32],
) {
    let (base, stride) = plane_layout(frame, plane);
    // `out` was sized by the caller from the checked count, so its length is
    // the pixel count — no need to recompute it from the file's own numbers.
    let n_pixels = out.len();
    let bits = frame.bits_per_sample;
    let format = frame.sample_format;
    let sb = bits as usize / 8;
    if stride == 1 {
        // Contiguous: every single-sample frame, and every planar plane.
        let src = &native[base * sb..(base + n_pixels) * sb];
        if should_parallelize(n_pixels) {
            const CHUNK: usize = 1 << 16;
            out.par_chunks_mut(CHUNK)
                .zip(src.par_chunks(CHUNK * sb))
                .for_each(|(o, s)| contiguous_to_f32(s, bits, format, file_order, o));
        } else {
            contiguous_to_f32(src, bits, format, file_order, out);
        }
    } else {
        // A strided gather out of chunky multi-sample data.
        let one = |i: usize, o: &mut f32| {
            let off = (base + i * stride) * sb;
            contiguous_to_f32(
                &native[off..off + sb],
                bits,
                format,
                file_order,
                std::slice::from_mut(o),
            );
        };
        if should_parallelize(n_pixels) {
            out.par_iter_mut().enumerate().for_each(|(i, o)| one(i, o));
        } else {
            out.iter_mut().enumerate().for_each(|(i, o)| one(i, o));
        }
    }
}

/// Eagerly decode **every** frame to 16-bit samples, in parallel *across*
/// frames (rayon). This is the load-everything-at-once counterpart to the lazy
/// per-frame [`read_frame_u16`]: it returns one owned `Vec<u16>` per frame, all
/// resident in memory. Useful when a consumer genuinely needs the whole stack in
/// RAM (e.g. batch processing) rather than scrubbing it frame by frame.
///
/// Each frame decodes its plane 0 (the whole image for single-sample frames);
/// `float_range` is applied to every frame the same way `read_frame_u16` uses
/// it. Parallelism here is across frames and is independent of the
/// [`set_parallel_decode`] hint (which controls *within*-frame threading) — for
/// a large stack the across-frame split is what scales, so leaving the hint off
/// avoids redundant nested parallelism.
///
/// Note the memory cost: this holds the entire decoded stack at once
/// (`frames * width * height * 2` bytes).
pub fn preload_frames_u16(
    stack: &TiffStack,
    float_range: Option<(f32, f32)>,
) -> Result<Vec<Vec<u16>>> {
    // Parallel across frames on native; serial on wasm, which has no threads.
    #[cfg(not(target_arch = "wasm32"))]
    let frames = stack.frames.par_iter();
    #[cfg(target_arch = "wasm32")]
    let frames = stack.frames.iter();
    frames
        .map(|frame| {
            Ok(read_frame_u16(&stack.data, frame, stack.byte_order, float_range)?.into_owned())
        })
        .collect()
}

/// Eagerly decode every frame to raw `f32`, in parallel across frames — the
/// float counterpart to [`preload_frames_u16`] (for 32-bit-float stacks, no
/// rescaling). See that function for the parallelism/memory notes.
pub fn preload_frames_f32(stack: &TiffStack) -> Result<Vec<Vec<f32>>> {
    // Parallel across frames on native; serial on wasm, which has no threads.
    #[cfg(not(target_arch = "wasm32"))]
    let frames = stack.frames.par_iter();
    #[cfg(target_arch = "wasm32")]
    let frames = stack.frames.iter();
    frames
        .map(|frame| Ok(read_frame_f32(&stack.data, frame, stack.byte_order)?.into_owned()))
        .collect()
}

/// Eagerly decode every frame to raw 8-bit bytes, in parallel across frames —
/// the byte counterpart to [`preload_frames_u16`], at half the memory (1 byte
/// per pixel, no widening). See that function for the parallelism/memory notes.
///
/// Only meaningful for **unsigned single-sample 8-bit** stacks (the same data
/// [`read_frame_u8`] handles); gate on `bits_per_sample == 8` before calling.
/// For other formats it returns the frame's raw native bytes as-is, which won't
/// be the display-ready samples — use [`preload_frames_u16`] instead.
pub fn preload_frames_u8(stack: &TiffStack) -> Result<Vec<Vec<u8>>> {
    // Parallel across frames on native; serial on wasm, which has no threads.
    #[cfg(not(target_arch = "wasm32"))]
    let frames = stack.frames.par_iter();
    #[cfg(target_arch = "wasm32")]
    let frames = stack.frames.iter();
    frames
        .map(|frame| Ok(read_frame_u8(&stack.data, frame, stack.byte_order)?.into_owned()))
        .collect()
}

/// The actual min/max of a 32-bit frame's raw values (int or float) — used to
/// establish a channel's initial display range, the same way ImageJ
/// auto-ranges a 32-bit image to its own data instead of assuming a fixed
/// scale. `None` for non-32-bit frames (8/16-bit use their native integer
/// min/max instead).
pub fn frame_float_minmax(
    mmap: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
) -> Result<Option<(f32, f32)>> {
    // Only the wide (32/64-bit) formats auto-range this way; 8/16-bit use their
    // native integer min/max instead.
    if frame.bits_per_sample != 32 && frame.bits_per_sample != 64 {
        return Ok(None);
    }
    let sb = if frame.bits_per_sample == 64 { 8 } else { 4 };
    let native = decode_native_bytes(mmap, frame, file_order)?;
    let n_samples = frame.sample_count()?;
    // Fold directly over the decoded bytes — no width*height*sb temporary.
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for chunk in native[..n_samples * sb].chunks_exact(sb) {
        let v = wide_sample_f32(chunk, file_order, frame.sample_format, sb);
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    // Same degenerate-data fallback as `minmax_f32`.
    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
        Ok(Some((0.0, 1.0)))
    } else {
        Ok(Some((lo, hi)))
    }
}

/// Reads one 32-bit sample as `f32`, interpreting the 4 bytes per the frame's
/// sample format (IEEE float, signed, or unsigned integer) and byte order.
fn sample_f32(chunk: &[u8], file_order: ByteOrder, format: SampleFormat) -> f32 {
    let arr: [u8; 4] = chunk[..4].try_into().unwrap();
    match (format, file_order) {
        (SampleFormat::Float, ByteOrder::Little) => f32::from_le_bytes(arr),
        (SampleFormat::Float, ByteOrder::Big) => f32::from_be_bytes(arr),
        (SampleFormat::SignedInt, ByteOrder::Little) => i32::from_le_bytes(arr) as f32,
        (SampleFormat::SignedInt, ByteOrder::Big) => i32::from_be_bytes(arr) as f32,
        (SampleFormat::UnsignedInt, ByteOrder::Little) => u32::from_le_bytes(arr) as f32,
        (SampleFormat::UnsignedInt, ByteOrder::Big) => u32::from_be_bytes(arr) as f32,
    }
}

/// Reads one 64-bit sample as `f32` — the 8-byte sibling of [`sample_f32`]
/// (f64/i64/u64 per the sample format, downcast to f32). Values outside f32's
/// range become ±inf, which the auto-range fold treats as non-finite; this
/// precision loss is inherent to displaying 64-bit data through an f32 GPU path.
fn sample_f32_64(chunk: &[u8], file_order: ByteOrder, format: SampleFormat) -> f32 {
    let arr: [u8; 8] = chunk[..8].try_into().unwrap();
    match (format, file_order) {
        (SampleFormat::Float, ByteOrder::Little) => f64::from_le_bytes(arr) as f32,
        (SampleFormat::Float, ByteOrder::Big) => f64::from_be_bytes(arr) as f32,
        (SampleFormat::SignedInt, ByteOrder::Little) => i64::from_le_bytes(arr) as f32,
        (SampleFormat::SignedInt, ByteOrder::Big) => i64::from_be_bytes(arr) as f32,
        (SampleFormat::UnsignedInt, ByteOrder::Little) => u64::from_le_bytes(arr) as f32,
        (SampleFormat::UnsignedInt, ByteOrder::Big) => u64::from_be_bytes(arr) as f32,
    }
}

/// Reads one wide (32- or 64-bit) sample as `f32`, dispatching on `sample_bytes`
/// (4 or 8). The width is loop-invariant at every call site, so the branch is
/// free in practice; keeping the two readers separate leaves the 32-bit hot
/// loops byte-for-byte unchanged.
#[inline]
fn wide_sample_f32(
    chunk: &[u8],
    file_order: ByteOrder,
    format: SampleFormat,
    sample_bytes: usize,
) -> f32 {
    if sample_bytes == 8 {
        sample_f32_64(chunk, file_order, format)
    } else {
        sample_f32(chunk, file_order, format)
    }
}

fn minmax_f32(values: &[f32]) -> (f32, f32) {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
        (0.0, 1.0) // empty / all-NaN / constant data -- avoid a zero-width window downstream
    } else {
        (lo, hi)
    }
}

/// Assembles a frame's full pixel data in native sample units (still
/// subject to byte-order interpretation, and with TIFF Predictor=2 already
/// undone). Decompresses **each strip independently** before concatenating.
///
/// TIFF strips are independently-compressed units — each one has its own
/// LZW dictionary / zlib stream, started fresh. Concatenating *compressed*
/// bytes across strips and decompressing once (what an earlier version of
/// this function did) feeds the decoder strip 2's stream header as if it
/// were a continuation of strip 1's stream, which is invalid input; the
/// decoder stops there, silently truncating the result to roughly strip
/// 1's worth of data. For a typical 2-strip image that's exactly "only the
/// top half is shown" — this is what that bug looked like in practice.
fn decode_native_bytes<'a>(
    mmap: &'a [u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
) -> Result<Cow<'a, [u8]>> {
    decode_native_bytes_opt(mmap, frame, file_order, true)
}

/// [`decode_native_bytes`] with the predictor undo optional: the fused
/// planes paths skip it (they fold the undo into their per-plane gather) —
/// which also lets a predictor-differenced uncompressed frame stay borrowed.
fn decode_native_bytes_opt<'a>(
    mmap: &'a [u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
    undo_pred: bool,
) -> Result<Cow<'a, [u8]>> {
    let sample_bytes = bytes_for_bits(frame.bits_per_sample)?;
    // Total decoded size is the same under either interleaving — only the
    // per-strip split differs (see `strip_dest_lens`).
    // Checked: these factors all come from the file (see `FrameInfo::decoded_len`).
    let total_len = frame.decoded_len()?;

    // Fast path: a single uncompressed strip that already covers the whole
    // image can be read straight out of the memory map — no intermediate copy.
    // (The 16-bit/native-order case is borrowed even more cheaply as `u16` by
    // `read_frame_u16`; this covers 8-bit, 32-bit, RGB and byte-swapped data.)
    if frame.is_tiled() {
        return Ok(Cow::Owned(assemble_tiles(
            mmap, frame, file_order, undo_pred,
        )?));
    }

    if frame.compression == Compression::None
        && frame.strip_offsets.len() == 1
        && frame.strip_byte_counts.first().copied().unwrap_or(0) as usize >= total_len
    {
        let offset = frame.strip_offsets[0] as usize;
        let slice = mmap
            .get(offset..offset + total_len)
            .context(ErrorKind::Malformed, "strip data out of file bounds")?;
        return if undo_pred && frame.predictor != 1 {
            // Predictor undo mutates in place, so it needs an owned copy.
            Ok(Cow::Owned(undo_predictor(
                slice.to_vec(),
                frame,
                sample_bytes,
                file_order,
            )?))
        } else {
            Ok(Cow::Borrowed(slice))
        };
    }

    // General path: multi-strip and/or compressed — assemble **directly into**
    // one pre-sized buffer, each strip decompressing into its own row range
    // (single pass; the old per-strip Vec + concat copy is gone). The last
    // strip may legitimately have fewer rows than `rows_per_strip` when the
    // image height doesn't divide evenly.
    let compression = frame.compression;
    let n_pixels = frame.pixel_count()?;

    guard_frame_size(frame)?;
    let mut native: Vec<u8> = Vec::new();
    native.try_reserve_exact(total_len).map_err(|_| {
        err!(
            TooLarge,
            "cannot allocate {total_len} bytes for a {}x{} frame",
            frame.width,
            frame.height
        )
    })?;
    native.resize(total_len, 0);

    // Carve `native` into per-strip destination slices (disjoint row ranges).
    // The plan's lengths sum to exactly `total_len`, so taking at most one per
    // declared strip can never overrun the buffer.
    let mut dests: Vec<&mut [u8]> = Vec::with_capacity(frame.strip_offsets.len());
    let mut rest: &mut [u8] = &mut native;
    for len in strip_dest_lens(frame, sample_bytes)
        .into_iter()
        .take(frame.strip_offsets.len())
    {
        let (dest, tail) = rest.split_at_mut(len);
        dests.push(dest);
        rest = tail;
    }

    // Strips are independent compressed units, so for *large* compressed frames
    // we decompress them in parallel (disjoint destination slices; each strip's
    // row span comes from its index, so the map is pure). Small/medium frames
    // stay serial: the fork-join overhead would otherwise cost more total CPU
    // than it saves during fast playback.
    let parallel = compression != Compression::None
        && frame.strip_offsets.len() > 1
        && should_parallelize(n_pixels);
    let strip_src = |offset: u64, len: u64| -> Result<&[u8]> {
        mmap.get(offset as usize..(offset + len) as usize)
            .with_context(ErrorKind::Malformed, || {
                format!("strip at offset {offset} (len {len}) out of file bounds")
            })
    };
    // Undo the predictor per strip, right here, rather than in a second pass
    // over the assembled frame: the strip's rows are still in cache from the
    // decompression that just wrote them, while a whole-frame pass reads and
    // rewrites every byte again — and, when strips decompress in parallel, it
    // runs the undo on one core after all of them. Legal because differencing
    // resets at every row and a strip holds a whole number of rows.
    let fuse_pred = undo_pred && frame.predictor != 1;
    let decode_strip = |offset: u64, len: u64, dest: &mut [u8]| -> Result<usize> {
        let n = decompress_into(strip_src(offset, len)?, compression, dest)?;
        if fuse_pred {
            undo_predictor_in_place(dest, frame, sample_bytes, file_order)?;
        }
        Ok(n)
    };

    let written: usize = if parallel {
        frame
            .strip_offsets
            .par_iter()
            .zip(frame.strip_byte_counts.par_iter())
            .zip(dests.par_iter_mut())
            .map(|((&offset, &len), dest)| decode_strip(offset, len, dest))
            .try_reduce(|| 0, |a, b| Ok(a + b))?
    } else {
        let mut total = 0usize;
        for ((&offset, &len), dest) in frame
            .strip_offsets
            .iter()
            .zip(frame.strip_byte_counts.iter())
            .zip(dests.iter_mut())
        {
            total += decode_strip(offset, len, dest)?;
        }
        total
    };

    if written < total_len {
        bail!(
            Malformed,
            "decoded {} bytes but expected {} for a {}x{} frame ({} bytes/sample) — \
             strip data is shorter than the declared image size",
            written,
            total_len,
            frame.width,
            frame.height,
            sample_bytes
        );
    }

    Ok(Cow::Owned(native))
}

/// Assemble a tiled frame.
///
/// Strips can be decompressed straight into the output because a strip's rows
/// are contiguous there. A tile's are not — it is a rectangle, so its rows land
/// `width` apart — so each tile is decompressed into a scratch buffer and then
/// copied in row by row. That extra copy is the price of tiles, and it buys the
/// thing strips cannot offer: reading a window of a huge image without touching
/// the rest of its rows.
///
/// Two details separate a working tiled reader from a subtly broken one:
///
/// - **edge tiles are stored full-size.** TIFF6 pads the tiles hanging off the
///   right and bottom edges rather than trimming them, so a tile always
///   decompresses to `tile_w * tile_h` samples and only part of it is copied.
///   Assume trimming and every row after the first tile column is shifted.
/// - **the predictor runs inside the tile**, over the tile's own width,
///   including that padding — so it has to be undone per tile, before the copy,
///   not on the assembled frame. It is undone here by handing the shared
///   routine a tile-shaped frame, which keeps one implementation of the
///   per-bit-depth differencing rather than a second one that can drift.
fn assemble_tiles(
    mmap: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
    undo_pred: bool,
) -> Result<Vec<u8>> {
    let sample_bytes = bytes_for_bits(frame.bits_per_sample)?;
    let total_len = frame.decoded_len()?;
    let (across, down, tile_w, tile_h) = frame.tile_grid().context(
        ErrorKind::Internal,
        "assemble_tiles called on a stripped frame",
    )?;

    let spp = (frame.samples_per_pixel as usize).max(1);
    let planar = frame.is_planar();
    let n_planes = if planar { spp } else { 1 };
    // Samples per pixel *within one plane*: a planar plane holds one.
    let per_px = if planar { 1 } else { spp };

    let dst_row_bytes = (frame.width as usize)
        .saturating_mul(per_px)
        .saturating_mul(sample_bytes);
    let tile_row_bytes = (tile_w as usize)
        .saturating_mul(per_px)
        .saturating_mul(sample_bytes);
    let tile_bytes = tile_row_bytes.saturating_mul(tile_h as usize);
    let plane_bytes = dst_row_bytes.saturating_mul(frame.height as usize);
    if tile_bytes == 0 || plane_bytes == 0 {
        bail!(
            Malformed,
            "degenerate tile geometry: {tile_w}x{tile_h} tiles in a {}x{} frame",
            frame.width,
            frame.height
        );
    }

    // The tile table has to describe the grid before any of it can be indexed.
    let want = frame.piece_count();
    if frame.strip_offsets.len() < want || frame.strip_byte_counts.len() < want {
        bail!(
            Malformed,
            "tile table has {} offsets / {} byte counts, need {want} for {across}x{down} tiles              across {n_planes} plane(s)",
            frame.strip_offsets.len(),
            frame.strip_byte_counts.len()
        );
    }

    guard_frame_size(frame)?;
    // ...and guard the *padded* rectangle the tiles actually cover, which is
    // what gets allocated and decompressed. The image size does not bound it:
    // tile dimensions are their own file-declared tags, so a 40x36 image may
    // claim 65535x65535 tiles, and a scratch buffer for one of those is twelve
    // gigabytes. Reusing the frame guard here is deliberate — its input-supply
    // bound (decoded bytes against compressed bytes present) is exactly the
    // check that catches this, and one implementation cannot drift from itself.
    let mut padded = frame.clone();
    padded.width = across.saturating_mul(tile_w);
    padded.height = down.saturating_mul(tile_h);
    padded.tile_size = None;
    padded.rows_per_strip = tile_h;
    guard_frame_size(&padded).map_err(|e| {
        Error::new(
            e.kind(),
            format!(
                "{tile_w}x{tile_h} tiles over a {}x{} frame: {e}",
                frame.width, frame.height
            ),
        )
    })?;

    let mut native: Vec<u8> = Vec::new();
    native.try_reserve_exact(total_len).map_err(|_| {
        err!(
            TooLarge,
            "cannot allocate {total_len} bytes for a {}x{} frame",
            frame.width,
            frame.height
        )
    })?;
    native.resize(total_len, 0);

    // A tile-shaped view of the frame, purely so the predictor undo — which
    // walks rows of `width` — can be pointed at a tile.
    let mut tile_frame = frame.clone();
    tile_frame.width = tile_w;
    tile_frame.height = tile_h;
    tile_frame.tile_size = None;

    let compression = frame.compression;
    let parallel =
        compression != Compression::None && want > 1 && should_parallelize(frame.pixel_count()?);

    for (plane, plane_dst) in native.chunks_mut(plane_bytes).enumerate().take(n_planes) {
        // One band per tile row: every tile in a row writes into it, at
        // disjoint columns, so bands can be filled independently.
        let bands: Vec<(usize, &mut [u8])> = plane_dst
            .chunks_mut(tile_h as usize * dst_row_bytes)
            .enumerate()
            .collect();

        let fill = |(ty, band): (usize, &mut [u8])| -> Result<()> {
            // Fallibly: `vec![0; n]` aborts the process when the allocator says
            // no, and an abort cannot be caught by an embedder.
            let mut scratch: Vec<u8> = Vec::new();
            scratch.try_reserve_exact(tile_bytes).map_err(|_| {
                err!(
                    TooLarge,
                    "cannot allocate {tile_bytes} bytes for a {tile_w}x{tile_h} tile"
                )
            })?;
            scratch.resize(tile_bytes, 0);
            for tx in 0..across as usize {
                let index = plane * (across as usize * down as usize) + ty * across as usize + tx;
                let (offset, len) = (frame.strip_offsets[index], frame.strip_byte_counts[index]);
                let src = mmap
                    .get(offset as usize..(offset as usize).saturating_add(len as usize))
                    .with_context(ErrorKind::Malformed, || {
                        format!("tile {index} at offset {offset} (len {len}) out of file bounds")
                    })?;
                // Zero first: a tile whose data runs short leaves the rest of
                // its rectangle blank rather than showing the previous tile.
                scratch.fill(0);
                if decompress_into(src, compression, &mut scratch)? == 0 {
                    bail!(
                        Malformed,
                        "tile {index} decoded to nothing ({len} bytes at offset {offset})"
                    );
                }
                let tile = if undo_pred && frame.predictor != 1 {
                    Cow::Owned(undo_predictor(
                        std::mem::take(&mut scratch),
                        &tile_frame,
                        sample_bytes,
                        file_order,
                    )?)
                } else {
                    Cow::Borrowed(&scratch[..])
                };

                // Copy the part of the tile that lies inside the image.
                let x_off = tx * tile_row_bytes;
                let keep = tile_row_bytes.min(dst_row_bytes.saturating_sub(x_off));
                if keep == 0 {
                    continue;
                }
                for r in 0..tile_h as usize {
                    let Some(dst_row) = band.get_mut(r * dst_row_bytes..) else {
                        break;
                    };
                    let Some(dst) = dst_row.get_mut(x_off..x_off + keep) else {
                        break;
                    };
                    dst.copy_from_slice(&tile[r * tile_row_bytes..r * tile_row_bytes + keep]);
                }
                if let Cow::Owned(buf) = tile {
                    scratch = buf; // reuse the allocation for the next tile
                    scratch.resize(tile_bytes, 0);
                }
            }
            Ok(())
        };

        if parallel {
            bands.into_par_iter().try_for_each(fill)?;
        } else {
            bands.into_iter().try_for_each(fill)?;
        }
    }

    Ok(native)
}

thread_local! {
    /// One scratch row for the floating-point predictor undo, kept across
    /// calls (see `undo_float_predictor`).
    static FLOAT_PRED_ROW: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Inflate one Deflate strip with a **reused** zlib state.
///
/// Constructing a `ZlibDecoder` per strip allocates and initialises zlib's
/// window and Huffman tables every time, which on a 128 KiB strip costs more
/// than half the decode: 47 us fresh against 20 us reused.
///
/// Its own function, not an arm of `decompress_into`: a `thread_local!` with a
/// non-const initialiser expands to a lazy-init path plus destructor
/// registration, and having two of those inline in the codec `match` showed up
/// as a several-percent slowdown in the *LZW* arm, which touches neither.
fn inflate_into(raw: &[u8], dest: &mut [u8]) -> Result<usize> {
    thread_local! {
        static INFLATE: std::cell::RefCell<flate2::Decompress> =
            std::cell::RefCell::new(flate2::Decompress::new(true));
    }
    INFLATE.with(|cell| {
        let mut d = cell.borrow_mut();
        d.reset(true);
        let mut written = 0usize;
        while written < dest.len() {
            let (before_in, before_out) = (d.total_in(), d.total_out());
            let status = d
                .decompress(
                    &raw[before_in as usize..],
                    &mut dest[written..],
                    flate2::FlushDecompress::Finish,
                )
                .map_err(|e| err!(Malformed, "Deflate decode failed: {e}"))?;
            written = d.total_out() as usize;
            if status == flate2::Status::StreamEnd {
                break;
            }
            // No forward progress: truncated or corrupt input. Stop with what
            // we have, exactly as the streaming reader did on EOF.
            if d.total_in() == before_in && d.total_out() == before_out {
                break;
            }
        }
        Ok(written)
    })
}

/// Decompress one ZSTD strip with a **reused** decompression context, for the
/// same reason as [`inflate_into`] — and it matters more here: a fresh context
/// per strip cost 40% of a 256x256 frame and 17% of a 2048x2048 one.
#[cfg(feature = "codec-zstd")]
fn zstd_into(raw: &[u8], dest: &mut [u8]) -> Result<usize> {
    thread_local! {
        static ZSTD: std::cell::RefCell<zstd::bulk::Decompressor<'static>> =
            std::cell::RefCell::new(zstd::bulk::Decompressor::new().expect("ZSTD context"));
    }
    ZSTD.with(|cell| {
        let mut d = cell.borrow_mut();
        match d.decompress_to_buffer(raw, dest) {
            Ok(n) => Ok(n),
            // One-shot decompression fails rather than truncating when the
            // frame declares more than `dest` holds — which a padded strip
            // legitimately does. Fall back to the streaming decoder, which
            // stops at the cap. Rare enough that redoing the work costs less
            // than never taking the fast path.
            Err(_) => {
                let dec = zstd::stream::read::Decoder::new(raw)
                    .map_err(|e| err!(Malformed, "ZSTD decode failed: {e}"))?;
                read_all_into(dec, dest).map_err(|e| err!(Malformed, "ZSTD decode failed: {e}"))
            }
        }
    })
}

/// Decompress one strip **directly into its destination slice** (the strip's
/// rows x row bytes), returning how many bytes were written. Writing into the
/// caller's pre-carved slice is what makes frame assembly single-pass — no
/// per-strip temporary and no concatenation copy.
///
/// The fixed-size destination also enforces the strip cap: some writers pad
/// strips (trailing alignment bytes, or whole padded rows in the compressed
/// stream), and without the cap the excess would shift every following row
/// sideways. For the streaming codecs it bounds what a corrupt/hostile stream
/// can expand into — nothing is ever allocated beyond `dest`.
fn decompress_into(raw: &[u8], compression: Compression, dest: &mut [u8]) -> Result<usize> {
    match compression {
        Compression::None => {
            let n = raw.len().min(dest.len());
            dest[..n].copy_from_slice(&raw[..n]);
            Ok(n)
        }
        Compression::Lzw => {
            let mut decoder =
                weezl::decode::Decoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8);
            let mut in_pos = 0;
            let mut out_pos = 0;
            loop {
                let res = decoder.decode_bytes(&raw[in_pos..], &mut dest[out_pos..]);
                in_pos += res.consumed_in;
                out_pos += res.consumed_out;
                match res.status {
                    Ok(weezl::LzwStatus::Done) => break,
                    Ok(weezl::LzwStatus::Ok) => {
                        // Cap reached, or no forward progress possible.
                        if out_pos == dest.len() || (res.consumed_in == 0 && res.consumed_out == 0)
                        {
                            break;
                        }
                    }
                    Ok(weezl::LzwStatus::NoProgress) => break, // input exhausted early
                    Err(e) => bail!(Malformed, "LZW decode failed: {e:?}"),
                }
            }
            Ok(out_pos)
        }
        Compression::Deflate => inflate_into(raw, dest),
        Compression::PackBits => Ok(packbits_decode_into(raw, dest)),
        #[cfg(feature = "codec-zstd")]
        Compression::Zstd => zstd_into(raw, dest),
        // Without the codec the tag is still recognized — the file just can't be
        // decoded here. Saying so beats the generic "unsupported scheme" arm,
        // which would leave a wasm user guessing why a file that opens natively
        // fails in the browser.
        #[cfg(not(feature = "codec-zstd"))]
        Compression::Zstd => bail!(
            Unavailable,
            "this frame uses ZSTD compression, but the `codec-zstd` feature is off \
             (it needs a C toolchain, so it is unavailable on wasm)"
        ),
        Compression::Other(code) => {
            bail!(Unsupported, "unsupported TIFF compression scheme: {code}")
        }
    }
}

/// Read from `r` until `dest` is full or the stream ends; returns bytes read.
///
/// Only the ZSTD fallback still streams: Deflate now inflates through a reused
/// state (see [`inflate_into`]), so without this gate the wasm build — which
/// has no `codec-zstd` — warns that the function is dead.
#[cfg(feature = "codec-zstd")]
fn read_all_into(mut r: impl std::io::Read, dest: &mut [u8]) -> std::io::Result<usize> {
    let mut filled = 0;
    while filled < dest.len() {
        match r.read(&mut dest[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

/// PackBits-decode into a fixed destination slice; returns bytes written.
/// Output beyond `dest` (padded rows) is dropped, matching the strip cap.
fn packbits_decode_into(input: &[u8], dest: &mut [u8]) -> usize {
    let mut out = 0;
    let mut i = 0;
    while i < input.len() && out < dest.len() {
        let n = input[i] as i8;
        i += 1;
        if n >= 0 {
            // Literal run of (n + 1) bytes: consume what the input actually
            // has; copy what the destination still accepts.
            let take = (n as usize + 1).min(input.len() - i);
            let copy = take.min(dest.len() - out);
            dest[out..out + copy].copy_from_slice(&input[i..i + copy]);
            i += take;
            out += copy;
        } else if n != -128 {
            // replicate next byte (1 - n) times
            if i < input.len() {
                let byte = input[i];
                i += 1;
                let count = ((1 - n as isize) as usize).min(dest.len() - out);
                dest[out..out + count].fill(byte);
                out += count;
            }
        }
        // n == -128 is a documented no-op
    }
    out
}

/// Vec-returning PackBits decode (kept for the unit tests' direct checks).
#[cfg(test)]
fn packbits_decode(input: &[u8], expected_len: usize) -> Vec<u8> {
    let mut out = vec![0u8; expected_len];
    let n = packbits_decode_into(input, &mut out);
    out.truncate(n);
    out
}

/// Undo the TIFF predictor pass: Predictor 2 (horizontal differencing, any
/// integer width) or Predictor 3 (TechNote 3 floating-point differencing).
/// Operates per scanline, per sample (so RGB/multi-sample data differences
/// each channel independently), matching the TIFF6 spec / libtiff. Reads and
/// writes in `file_order` since this runs before the final byte-order
/// normalization pass. Strip boundaries are always a whole number of rows, so
/// running this once on the full concatenated buffer (rather than per-strip
/// before concatenating) gives the same result, since differencing resets at
/// every row regardless of which strip it came from.
/// The one operation [`hor_acc_native`] needs from a sample type.
trait WrappingAdd: Copy + bytemuck::Pod {
    fn wadd(self, other: Self) -> Self;
}

macro_rules! impl_wrapping_add {
    ($($t:ty),*) => {$(
        impl WrappingAdd for $t {
            #[inline(always)]
            fn wadd(self, other: Self) -> Self {
                self.wrapping_add(other)
            }
        }
    )*};
}
impl_wrapping_add!(u16, u32, u64);

/// Undo horizontal differencing over samples in their **native machine
/// representation**, for a file whose byte order matches the host's.
///
/// The byte-wise fallback in [`undo_predictor`] loads two bytes, assembles an
/// integer, adds, splits the result and stores two bytes — for every sample.
/// When a little-endian file is read on a little-endian host, which is very
/// nearly every file, the bytes already *are* the sample, so one load, one add
/// and one store will do. This is what libtiff's `horAcc16` does, and it is
/// worth about 3x on frames large enough for the predictor to dominate: a
/// 2048x2048 u16 frame spends more time undoing the predictor than it does in
/// the codec, so this is the difference between winning and losing that run.
///
/// Returns `false` when the fast path does not apply — a foreign byte order, or
/// a buffer not aligned for the wider type. The caller then runs the byte-wise
/// loop, which has no alignment requirement. (In practice the allocator returns
/// blocks aligned well past 8 bytes, but a `Vec<u8>` makes no such promise and
/// a misaligned cast is UB, so it is checked rather than assumed.)
fn hor_acc_native<T: WrappingAdd>(
    data: &mut [u8],
    row_bytes: usize,
    row_samples: usize,
    stride: usize,
    file_order: ByteOrder,
) -> bool {
    if file_order != ByteOrder::host() {
        return false;
    }
    // Whole rows only. A trailing partial row is left untouched, exactly as
    // `chunks_exact_mut` leaves it on the byte-wise path.
    let whole = data.len() - data.len() % row_bytes;
    let Ok(samples) = bytemuck::try_cast_slice_mut::<u8, T>(&mut data[..whole]) else {
        return false;
    };
    for row in samples.chunks_exact_mut(row_samples) {
        // Serial by nature — each sample depends on the one `stride` back — so
        // this cannot vectorize. The gain is in the per-step cost, not in width.
        for i in stride..row_samples {
            row[i] = row[i].wadd(row[i - stride]);
        }
    }
    true
}

fn undo_predictor(
    mut data: Vec<u8>,
    frame: &FrameInfo,
    sample_bytes: usize,
    file_order: ByteOrder,
) -> Result<Vec<u8>> {
    undo_predictor_in_place(&mut data, frame, sample_bytes, file_order)?;
    Ok(data)
}

/// [`undo_predictor`] over a buffer the caller already owns.
///
/// Split out so the general decode path can undo the predictor **per strip**,
/// immediately after that strip decompresses, while its rows are still in
/// cache. Differencing resets at every row and a strip always holds a whole
/// number of rows, so strip-at-a-time and whole-frame give identical results —
/// but the whole-frame pass re-reads and rewrites the entire buffer from DRAM,
/// which on a 2048x2048 frame costs more than the codec does.
fn undo_predictor_in_place(
    data: &mut [u8],
    frame: &FrameInfo,
    sample_bytes: usize,
    file_order: ByteOrder,
) -> Result<()> {
    // Distance (in samples) to the pixel left of this one: `spp` when samples
    // interleave per pixel, 1 when each plane is stored whole. Rows follow the
    // same split — a planar frame has `height * spp` rows of `width` samples,
    // and `chunks_exact_mut` below walks them all.
    let spp = (frame.samples_per_pixel as usize).max(1);
    let stride = if frame.is_planar() { 1 } else { spp };
    let row_samples = frame.width as usize * stride;
    let row_bytes = row_samples * sample_bytes;
    if row_bytes == 0 {
        return Ok(()); // zero-width frame: nothing to difference
    }

    match (frame.predictor, sample_bytes) {
        (1, _) => return Ok(()),
        (2, 1) => {
            for row in data.chunks_exact_mut(row_bytes) {
                for i in stride..row_samples {
                    row[i] = row[i].wrapping_add(row[i - stride]);
                }
            }
        }
        (2, 2) => {
            if !hor_acc_native::<u16>(data, row_bytes, row_samples, stride, file_order) {
                for row in data.chunks_exact_mut(row_bytes) {
                    for i in stride..row_samples {
                        let (prev_off, cur_off) = ((i - stride) * 2, i * 2);
                        let prev = file_order.u16(&row[prev_off..prev_off + 2]);
                        let delta = file_order.u16(&row[cur_off..cur_off + 2]);
                        let val = prev.wrapping_add(delta);
                        let bytes = match file_order {
                            ByteOrder::Little => val.to_le_bytes(),
                            ByteOrder::Big => val.to_be_bytes(),
                        };
                        row[cur_off] = bytes[0];
                        row[cur_off + 1] = bytes[1];
                    }
                }
            }
        }
        (2, 4) => {
            // 32-bit integer horizontal differencing (libtiff writes these).
            if !hor_acc_native::<u32>(data, row_bytes, row_samples, stride, file_order) {
                for row in data.chunks_exact_mut(row_bytes) {
                    for i in stride..row_samples {
                        let (prev_off, cur_off) = ((i - stride) * 4, i * 4);
                        let prev = file_order.u32(&row[prev_off..prev_off + 4]);
                        let delta = file_order.u32(&row[cur_off..cur_off + 4]);
                        let val = prev.wrapping_add(delta);
                        let bytes = match file_order {
                            ByteOrder::Little => val.to_le_bytes(),
                            ByteOrder::Big => val.to_be_bytes(),
                        };
                        row[cur_off..cur_off + 4].copy_from_slice(&bytes);
                    }
                }
            }
        }
        (2, 8) => {
            // 64-bit integer horizontal differencing.
            if !hor_acc_native::<u64>(data, row_bytes, row_samples, stride, file_order) {
                for row in data.chunks_exact_mut(row_bytes) {
                    for i in stride..row_samples {
                        let (prev_off, cur_off) = ((i - stride) * 8, i * 8);
                        let prev = file_order.u64(&row[prev_off..prev_off + 8]);
                        let delta = file_order.u64(&row[cur_off..cur_off + 8]);
                        let val = prev.wrapping_add(delta);
                        let bytes = match file_order {
                            ByteOrder::Little => val.to_le_bytes(),
                            ByteOrder::Big => val.to_be_bytes(),
                        };
                        row[cur_off..cur_off + 8].copy_from_slice(&bytes);
                    }
                }
            }
        }
        (3, 4) | (3, 8) => undo_float_predictor(data, row_bytes, stride, sample_bytes, file_order),
        (2, other) => bail!(
            Unsupported,
            "predictor 2 undo not implemented for {other}-byte samples"
        ),
        (3, other) => bail!(
            Unsupported,
            "floating-point predictor requires 32- or 64-bit samples, got {other}-byte"
        ),
        (other, _) => bail!(Unsupported, "unsupported TIFF predictor: {other}"),
    }
    Ok(())
}

/// Undo TIFF Predictor 3 (TIFF TechNote 3 floating-point horizontal
/// differencing), per row: first undo the byte-level differencing (`stride` =
/// samples per pixel for chunky rows, 1 for planar ones, mirroring libtiff's
/// `fpAcc`), then gather each float's bytes back from the row's `sample_bytes`
/// byte-significance planes — the spec stores them MSB-plane-first
/// regardless of the file's byte order — and store
/// the value in `file_order` for the normal downstream reads. Handles both f32
/// (`sample_bytes == 4`) and f64 (`sample_bytes == 8`).
fn undo_float_predictor(
    data: &mut [u8],
    row_bytes: usize,
    stride: usize,
    sample_bytes: usize,
    file_order: ByteOrder,
) {
    let wc = row_bytes / sample_bytes; // float values per row
                                       // `row_bytes` is `width * stride * sample_bytes` — the one size in this file
                                       // with no `height` factor, so it is *not* bounded by `decoded_len`. It stays
                                       // safe only because `validate_frames` rejects a zero-height frame, which
                                       // makes `row_bytes <= decoded_len` and so already-vetted. Size it from what
                                       // we were actually handed rather than trusting that chain: a scratch buffer
                                       // wider than one row of `data` can never be needed, and the process must not
                                       // die allocating a buffer for rows that do not exist.
    let scratch_len = row_bytes.min(data.len());
    if scratch_len < row_bytes {
        return; // no whole row to transform; `chunks_exact_mut` would yield none
    }
    // One scratch row per thread, not per call. The predictor undo runs once
    // per strip now that it is fused into the decompression loop, so a fresh
    // `vec![0u8; row_bytes]` here would be an allocation per strip per frame —
    // 32 of them on a 2048x2048 frame where there used to be one.
    FLOAT_PRED_ROW.with(|cell| {
        let mut scratch = cell.borrow_mut();
        if scratch.len() < scratch_len {
            scratch.resize(scratch_len, 0);
        }
        let scratch = &mut scratch[..scratch_len];
        for row in data.chunks_exact_mut(row_bytes) {
            for i in stride..row_bytes {
                row[i] = row[i].wrapping_add(row[i - stride]);
            }
            for v in 0..wc {
                // Gather this value's bytes, most-significant plane first.
                for p in 0..sample_bytes {
                    // Plane `p` holds significance (sample_bytes-1-p): plane 0 = MSB.
                    let byte = row[p * wc + v];
                    let dst = match file_order {
                        ByteOrder::Little => sample_bytes - 1 - p, // little-endian: MSB last
                        ByteOrder::Big => p,                       // big-endian: MSB first
                    };
                    scratch[v * sample_bytes + dst] = byte;
                }
            }
            row.copy_from_slice(scratch);
        }
    });
}

// ---- CMYK (Separated) -> RGB ------------------------------------------------
//
// A Separated image stores *ink coverage*, not light: 0 means no ink, so the
// paper shows through. Display needs the opposite convention, and the standard
// conversion with no colour management applied is
//
//     R = (1 - C)(1 - K)     G = (1 - M)(1 - K)     B = (1 - Y)(1 - K)
//
// over values normalized to 0..1. (Verified component-for-component against
// Pillow's `CMYK -> RGB`, including mixed-ink values where the tempting
// `255 - C - K` form diverges.)
//
// These are separate entry points rather than a change to `read_plane(s)_*`,
// which are documented to return exactly one plane *per sample*, in sample
// order, and are relied on for that. Reinterpreting four inks as three colours
// is a different operation and says so in its name.
//
// The conversion runs on already-gathered planes, so chunky and planar frames,
// every codec, and the predictor undo all come along unchanged.

/// One ink pair -> one display component, in 0..=1 float space.
#[inline]
fn ink_to_component(ink: f32, black: f32) -> f32 {
    (1.0 - ink) * (1.0 - black)
}

/// Decode a CMYK frame's **three RGB planes** (red, green, blue), in one
/// decompression pass.
///
/// Requires [`FrameInfo::is_cmyk`]; anything else is an error rather than a
/// silent misreading. Samples past the fourth — an alpha channel, or spot
/// colours in a file that also carries the four process inks — take no part in
/// the composite, matching what a viewer can meaningfully show.
///
/// Returns 3 planes for a 4-plus-sample frame, so the usual "one plane per
/// sample" expectation deliberately does *not* hold here.
pub fn read_planes_rgb_u8(
    mmap: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
) -> Result<Vec<Vec<u8>>> {
    require_cmyk(frame, "read_planes_rgb_u8")?;
    let inks = read_planes_u8(mmap, frame, file_order)?;
    let (c, m, y, k) = four_inks(&inks, "read_planes_rgb_u8")?;
    let n = c.len();
    let mut rgb = vec![vec![0u8; n], vec![0u8; n], vec![0u8; n]];
    for i in 0..n {
        let black = k[i] as f32 / 255.0;
        for (plane, ink) in rgb.iter_mut().zip([c[i], m[i], y[i]]) {
            plane[i] = (ink_to_component(ink as f32 / 255.0, black) * 255.0).round() as u8;
        }
    }
    Ok(rgb)
}

/// [`read_planes_rgb_u8`]'s 16-bit sibling: the same three RGB planes, in the
/// 0..=65535 space the rest of the crate's `u16` readers use.
///
/// An 8-bit CMYK frame is widened the same way [`read_planes_u16`] widens 8-bit
/// samples, so a caller on the 16-bit path gets consistent units either way.
pub fn read_planes_rgb_u16(
    mmap: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
) -> Result<Vec<Vec<u16>>> {
    require_cmyk(frame, "read_planes_rgb_u16")?;
    let inks = read_planes_u16(mmap, frame, file_order, None)?;
    let (c, m, y, k) = four_inks(&inks, "read_planes_rgb_u16")?;
    let n = c.len();
    let mut rgb = vec![vec![0u16; n], vec![0u16; n], vec![0u16; n]];
    const FULL: f32 = u16::MAX as f32;
    for i in 0..n {
        let black = k[i] as f32 / FULL;
        for (plane, ink) in rgb.iter_mut().zip([c[i], m[i], y[i]]) {
            plane[i] = (ink_to_component(ink as f32 / FULL, black) * FULL).round() as u16;
        }
    }
    Ok(rgb)
}

/// One converted RGB plane of a CMYK frame — `0` red, `1` green, `2` blue.
///
/// All four inks have to be read to produce any one of them, so prefer
/// [`read_planes_rgb_u8`] when more than one is wanted. Out-of-range indices
/// clamp to blue, matching the per-sample readers' behaviour rather than
/// panicking.
pub fn read_plane_rgb_u8(
    mmap: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
    plane: usize,
) -> Result<Vec<u8>> {
    let mut planes = read_planes_rgb_u8(mmap, frame, file_order)?;
    Ok(std::mem::take(&mut planes[plane.min(2)]))
}

/// [`read_plane_rgb_u8`] in 16-bit units.
pub fn read_plane_rgb_u16(
    mmap: &[u8],
    frame: &FrameInfo,
    file_order: ByteOrder,
    plane: usize,
) -> Result<Vec<u16>> {
    let mut planes = read_planes_rgb_u16(mmap, frame, file_order)?;
    Ok(std::mem::take(&mut planes[plane.min(2)]))
}

/// Gate the CMYK readers on a frame the formula is actually defined for.
fn require_cmyk(frame: &FrameInfo, method: &str) -> Result<()> {
    if frame.is_cmyk() {
        return Ok(());
    }
    bail!(
        InvalidInput,
        "{method} requires a CMYK frame (PhotometricInterpretation=5, InkSet=1, 4+ unsigned \
         8- or 16-bit samples); this frame is photometric={}, ink_set={}, {} sample(s)/px, \
         {}-bit {:?}",
        frame.photometric,
        frame.ink_set,
        frame.samples_per_pixel,
        frame.bits_per_sample,
        frame.sample_format,
    );
}

/// The four plates of a CMYK frame, borrowed in C, M, Y, K order.
type InkPlanes<'a, T> = (&'a [T], &'a [T], &'a [T], &'a [T]);

/// Borrow the four process-ink planes out of a gather. `is_cmyk` already
/// guarantees four samples were declared; this re-checks what the gather
/// actually produced rather than indexing on that promise.
///
/// The equal-length check matters as much as the count: the conversion walks
/// all four planes by one index, so a short plane would be an out-of-bounds
/// panic on an untrusted file rather than an error. These are public entry
/// points reached by the fuzz target, and a panic across a library boundary is
/// a denial of service for anyone embedding this.
fn four_inks<'a, T>(planes: &'a [Vec<T>], method: &str) -> Result<InkPlanes<'a, T>> {
    if planes.len() < 4 {
        bail!(
            Internal,
            "{method}: expected 4 ink planes, decoded {}",
            planes.len()
        );
    }
    let n = planes[0].len();
    if let Some(bad) = planes[..4].iter().position(|p| p.len() != n) {
        bail!(
            Internal,
            "{method}: ink planes disagree on length (plane 0 has {n}, plane {bad} has {})",
            planes[bad].len()
        );
    }
    Ok((&planes[0], &planes[1], &planes[2], &planes[3]))
}
