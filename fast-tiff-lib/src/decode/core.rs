//! The decode core: one implementation behind every read, choosing per call
//! between four routes.
//!
//! 1. **Borrow.** The plane is a stored run — uncompressed, predictor-free,
//!    stripped, every strip at least as long as its rows and starting where
//!    the last one ended — and the units want exactly what is stored, in the
//!    byte order it is stored in. The read is the source's own bytes.
//! 2. **Direct.** The units want what is stored up to a byte swap or a sign
//!    flip. Strips decompress straight into their rows of the destination, in
//!    parallel for a big compressed frame, and each gets its length checked,
//!    its predictor undone and the swap or flip applied while it is still in
//!    cache. A planar plane decodes only its own strips.
//! 3. **Convert per piece.** Anything that changes representation — 8-bit
//!    widening, integers and half floats to `f32` or `f64`, chunky gathers,
//!    wide samples to `u16`
//!    with a range, 4-bit unpacking, CMYK. Each strip or tile is decompressed
//!    into a piece-sized buffer (or read in place, uncompressed) and converted
//!    into the destination rows straight away, while it is still in L2.
//! 4. **Assemble, then convert.** Only wide data to `u16` with no range: the
//!    plane's smallest and largest values have to be known before any sample
//!    can be converted, so the plane is assembled into the scratch first.
//!
//! Whatever the route, a destination is written in full or the read fails, and
//! is never read before it is written.

use super::codecs::decompress_into;
use super::convert::{self, MinMax};
use super::pieces::{
    apply, bytes_for_bits, decode_planes_into, each_plane, for_strips, guard_frame_size,
    guard_tiles, parallel_strips, sized, strip_native, Pool, Post, StripPlan, TileGrid,
    MAX_DECODED_EXPANSION,
};
use super::should_parallelize;
use super::tiles::for_tiles;
use crate::display::DisplayMap;
use crate::encode::SampleType;
use crate::error::{bail, ErrorKind, OptionContext, Result};
use crate::frame::{cast_run, DisplayMaps, FrameBytes};
use crate::ifd::ByteOrder;
use crate::index::{Compression, FrameInfo, SampleFormat};
use crate::DecodeScratch;
use rayon::prelude::*;

/// A frame's bytes, its description and the file's byte order: what every
/// route reads from.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Src<'a, 'f> {
    pub bytes: FrameBytes<'a>,
    pub info: &'f FrameInfo,
    pub order: ByteOrder,
}

/// A conversion from a piece's stored samples into the destinations:
/// `(native, parts, first_plane, at, n)` converts the `n` whole pixels of
/// `native` into elements `at..at + n` (in pixels) of every part, part `i`
/// being plane `first_plane + i` of the read.
pub(super) type Conv<'c, T> = dyn Fn(&[u8], &mut [&mut [T]], usize, usize, usize) + Sync + 'c;

/// The facts about a frame's layout every route needs, worked out once.
#[derive(Clone, Copy)]
struct Layout {
    sample_bytes: usize,
    spp: usize,
    /// Samples per pixel within one piece-plane: one for a planar frame.
    per_px: usize,
    planar: bool,
    width: usize,
    n_pixels: usize,
    signed: bool,
}

impl Layout {
    fn of(info: &FrameInfo, sample_bytes: usize) -> Result<Self> {
        let spp = (info.samples_per_pixel as usize).max(1);
        let planar = info.is_planar();
        Ok(Layout {
            sample_bytes,
            spp,
            per_px: if planar { 1 } else { spp },
            planar,
            width: info.width as usize,
            n_pixels: info.pixel_count()?,
            signed: info.sample_format == SampleFormat::SignedInt,
        })
    }

    /// Bytes one pixel of a piece-plane holds.
    fn px_bytes(&self) -> usize {
        self.per_px * self.sample_bytes
    }

    /// Where sample plane `plane` sits in a piece of native bytes:
    /// `(first sample, samples per pixel)` — interleaved in a chunky piece,
    /// the whole piece in a planar one.
    fn locate(&self, plane: usize) -> (usize, usize) {
        if self.per_px == 1 {
            (0, 1)
        } else {
            (plane, self.spp)
        }
    }

    /// The piece-plane sample plane `plane` lives in.
    fn piece_plane(&self, plane: usize) -> usize {
        if self.planar {
            plane
        } else {
            0
        }
    }
}

/// The size guards a frame of a decodable depth must pass before anything is
/// sized from its header. Returns the vetted tile grid for a tiled frame.
fn guard(info: &FrameInfo, sample_bytes: usize) -> Result<Option<TileGrid>> {
    info.decoded_len()?;
    if info.is_tiled() {
        guard_tiles(info, sample_bytes).map(Some)
    } else if info.whole_strip().is_some() {
        // One strip holding the whole frame: its bytes are the frame and they
        // lie in the file, which is all the guard would establish.
        Ok(None)
    } else {
        guard_frame_size(info).map(|_| None)
    }
}

/// The guards of whatever read `src` is about to get, run before a
/// destination is sized from its header. A depth no read decodes passes here
/// and fails in the read, with the read's own words.
pub(crate) fn vet(src: Src<'_, '_>) -> Result<()> {
    let info = src.info;
    if info.bits_per_sample == 4 {
        return guard_4bit(info).map(drop);
    }
    match bytes_for_bits(info.bits_per_sample) {
        Ok(sb) => guard(info, sb).map(drop),
        Err(_) => Ok(()),
    }
}

/// Convert every strip of piece-plane `piece` into `outs` (sample planes
/// `first..`, `elems` elements per pixel): each strip read in place or
/// decompressed into a piece buffer, its predictor undone when `undo_pred`,
/// then `conv` over its rows. `heavy` conversions are split across cores even
/// when the strips themselves are not.
#[allow(clippy::too_many_arguments)]
fn convert_strips<T: Send>(
    src: &Src<'_, '_>,
    lay: &Layout,
    piece: usize,
    first: usize,
    outs: &mut [&mut [T]],
    elems: usize,
    undo_pred: bool,
    heavy: bool,
    pool: &Pool<'_>,
    conv: &Conv<'_, T>,
) -> Result<()> {
    let info = src.info;
    let px_bytes = lay.px_bytes();
    if let Some(run) = info.stored_run(piece) {
        // Uncompressed, predictor-free and back to back: the whole
        // piece-plane is one run of the source, converted as it stands — on
        // several cores when the conversion is heavy and the frame big,
        // otherwise a slice at a time, with none of the per-strip walk.
        let native = src.bytes.piece(run.start, run.end - run.start)?;
        let n = lay.n_pixels;
        if heavy && should_parallelize(n) {
            convert_parallel(native, outs, first, 0, n, elems, px_bytes, conv);
        } else {
            const CHUNK: usize = 1 << 16;
            let mut at = 0;
            while at < n {
                let k = CHUNK.min(n - at);
                conv(
                    &native[at * px_bytes..(at + k) * px_bytes],
                    outs,
                    first,
                    at,
                    k,
                );
                at += k;
            }
        }
        return Ok(());
    }
    let plan = StripPlan::of(info);
    let width = lay.width;
    let row_bytes = width * px_bytes;
    let par_strips = parallel_strips(info, lay.n_pixels);
    let par_conv = !par_strips && heavy && should_parallelize(lay.n_pixels);
    for_strips(
        &plan,
        piece,
        width,
        elems,
        outs,
        par_strips,
        pool,
        &|strip, buf, parts, at| {
            let native = strip_native(src, strip, row_bytes, lay.sample_bytes, undo_pred, buf)?;
            let n = strip.rows * width;
            if par_conv {
                convert_parallel(native, parts, first, at, n, elems, px_bytes, conv);
            } else {
                conv(native, parts, first, at, n);
            }
            Ok(())
        },
    )
}

/// One piece's conversion over several cores, in chunks of pixels: each task
/// converts its stretch of the source into every destination.
#[allow(clippy::too_many_arguments)]
fn convert_parallel<T: Send>(
    native: &[u8],
    parts: &mut [&mut [T]],
    first: usize,
    at: usize,
    n: usize,
    elems: usize,
    px_bytes: usize,
    conv: &Conv<'_, T>,
) {
    const CHUNK: usize = 1 << 16;
    if let [only] = parts {
        only[at * elems..(at + n) * elems]
            .par_chunks_mut(CHUNK * elems)
            .zip(native.par_chunks(CHUNK * px_bytes))
            .for_each(|(d, s)| {
                let len = d.len() / elems;
                conv(s, &mut [d], first, 0, len)
            });
        return;
    }
    // Several destinations: a task per chunk of pixels, holding that chunk of
    // every destination, so each core reads its stretch of the source once
    // for all of them. A task per destination instead was three tasks for
    // RGB, each a whole plane on one core. As many tasks as a strip decode
    // makes, so the list of pieces stays a few hundred pointers long however
    // big the frame.
    let tasks = n
        .div_ceil(CHUNK)
        .min(rayon::current_num_threads().max(1) * 4)
        .max(1);
    let per = n.div_ceil(tasks).max(1);
    let k = parts.len();
    let mut cut: Vec<&mut [T]> = Vec::with_capacity(tasks * k);
    {
        let mut columns: Vec<std::slice::ChunksMut<'_, T>> = parts
            .iter_mut()
            .map(|p| p[at * elems..(at + n) * elems].chunks_mut(per * elems))
            .collect();
        for _ in 0..n.div_ceil(per) {
            for column in columns.iter_mut() {
                cut.push(column.next().unwrap_or_default());
            }
        }
    }
    cut.par_chunks_mut(k).enumerate().for_each(|(t, chunk)| {
        let start = t * per;
        let len = per.min(n - start);
        conv(
            &native[start * px_bytes..(start + len) * px_bytes],
            chunk,
            first,
            0,
            len,
        );
    });
}

/// Every piece of sample planes `first..first + outs.len()`, converted by
/// `conv`: tiles through the tile reader, a chunky frame's strips in one pass
/// for all its planes, a planar frame's plane by plane — side by side when
/// its pieces decompress on several cores (see [`each_plane`]).
#[allow(clippy::too_many_arguments)]
fn convert_planes<T: Send>(
    src: &Src<'_, '_>,
    lay: &Layout,
    grid: Option<&TileGrid>,
    first: usize,
    outs: &mut [&mut [T]],
    elems: usize,
    undo_pred: bool,
    heavy: bool,
    pool: &Pool<'_>,
    conv: &Conv<'_, T>,
) -> Result<()> {
    // Sample planes `p..p + these.len()`, all in piece-plane `piece_plane(p)`.
    let walk = |p: usize, these: &mut [&mut [T]]| -> Result<()> {
        match grid {
            Some(grid) => for_tiles(
                src,
                grid,
                lay.piece_plane(p),
                lay.sample_bytes,
                lay.px_bytes(),
                p,
                these,
                elems,
                undo_pred,
                pool,
                conv,
            ),
            None => convert_strips(
                src,
                lay,
                lay.piece_plane(p),
                p,
                these,
                elems,
                undo_pred,
                heavy,
                pool,
                conv,
            ),
        }
    };
    if lay.planar {
        each_plane(outs, first, parallel_strips(src.info, lay.n_pixels), &walk)
    } else {
        // A chunky frame's planes are all in its one piece-plane: one walk.
        walk(first, outs)
    }
}

/// Plane `p`'s destination as the bytes a direct decode writes.
fn plane_bytes<T: bytemuck::Pod>(out: &mut [T]) -> &mut [u8] {
    bytemuck::cast_slice_mut(out)
}

/// The direct route for one-sample-per-pixel layouts (a single-sample frame,
/// or a planar plane): every destination is the stored plane, decoded straight
/// into it, `post` turning the stored bytes into the unit's.
fn direct_planes<T: bytemuck::Pod + Send>(
    src: &Src<'_, '_>,
    lay: &Layout,
    grid: Option<&TileGrid>,
    first: usize,
    outs: &mut [&mut [T]],
    pool: &Pool<'_>,
    post: Post<'_>,
) -> Result<()> {
    debug_assert_eq!(lay.per_px, 1);
    let sb = lay.sample_bytes;
    let elems = sb / std::mem::size_of::<T>();
    match grid {
        Some(_) => {
            // Tiles have to be copied out of their piece buffer anyway; the
            // copy does what the post would.
            let copy = |seg: &[u8], parts: &mut [&mut [T]], _first: usize, at: usize, n: usize| {
                for part in parts.iter_mut() {
                    let d = plane_bytes(&mut part[at * elems..(at + n) * elems]);
                    d.copy_from_slice(&seg[..n * sb]);
                    apply(post, d);
                }
            };
            convert_planes(src, lay, grid, first, outs, elems, true, false, pool, &copy)
        }
        None => {
            let one = |p: usize, these: &mut [&mut [T]]| {
                let piece = lay.piece_plane(p);
                decode_planes_into(
                    src,
                    piece..piece + 1,
                    sb,
                    1,
                    plane_bytes(these[0]),
                    true,
                    post,
                    pool,
                )
            };
            each_plane(outs, first, parallel_strips(src.info, lay.n_pixels), &one)
        }
    }
}

/// The display readers have no widening for 4-bit samples, which are palette
/// indices (or sixteen levels of gray) that [`Stored`](crate::units::Stored)
/// and [`File`](crate::units::File) give as they are. So a single-sample 4-bit
/// frame here is a call to the wrong units, [`ErrorKind::InvalidInput`]; a
/// multi-sample one, which no read takes, the decode refuses as unsupported.
pub(crate) fn refuse_4bit_for_display(frame: &FrameInfo, method: &str) -> Result<()> {
    if frame.bits_per_sample == 4 && frame.samples_per_pixel <= 1 {
        bail!(
            InvalidInput,
            "{method} takes no 4-bit samples; Stored and File reads give them as they are"
        );
    }
    Ok(())
}

/// Elements a [`Display`](crate::units::Display) plane holds, once the depth
/// is one it reads.
pub(crate) fn display_plane_len(info: &FrameInfo) -> Result<usize> {
    refuse_4bit_for_display(info, "a Display read")?;
    bytes_for_bits(info.bits_per_sample)?;
    info.pixel_count()
}

/// Elements a [`File`](crate::units::File) or
/// [`FileF64`](crate::units::FileF64) plane holds, once the depth is one it
/// reads; `method` names the read in the refusal.
pub(crate) fn file_plane_len(info: &FrameInfo, method: &str) -> Result<usize> {
    if info.bits_per_sample == 4 {
        return guard_4bit(info).map(|(_, n)| n);
    }
    require_file_samples(info, method)?;
    info.pixel_count()
}

/// Elements a [`Native`](crate::units::Native) plane of `want` holds: the
/// frame's samples must be of that type ([`FrameInfo::sample_type`]), which
/// is [`ErrorKind::InvalidInput`] otherwise — a read of the wrong type, not a
/// file this library cannot read.
pub(crate) fn native_plane_len(info: &FrameInfo, want: SampleType) -> Result<usize> {
    require_native(info, want)?;
    if info.bits_per_sample == 4 {
        return guard_4bit(info).map(|(_, n)| n);
    }
    info.pixel_count()
}

/// That `info`'s samples are `want`s.
pub(crate) fn require_native(info: &FrameInfo, want: SampleType) -> Result<()> {
    let have = info.sample_type()?;
    if have != want {
        bail!(
            InvalidInput,
            "a Native read of {want:?} cannot read this frame, whose samples are {have:?}"
        );
    }
    Ok(())
}

/// Elements a CMYK conversion's plane holds, once the frame is CMYK.
pub(crate) fn cmyk_plane_len(info: &FrameInfo, method: &str) -> Result<usize> {
    super::cmyk::require_cmyk(info, method)?;
    info.pixel_count()
}

/// [`Display`](crate::units::Display) planes `first..`.
pub(crate) fn display(
    src: Src<'_, '_>,
    range: Option<(f32, f32)>,
    first: usize,
    outs: &mut [&mut [u16]],
    scratch: &mut DecodeScratch,
) -> Result<DisplayMaps> {
    let info = src.info;
    refuse_4bit_for_display(info, "a Display read")?;
    let sb = bytes_for_bits(info.bits_per_sample)?;
    let grid = guard(info, sb)?;
    let lay = Layout::of(info, sb)?;
    let order = src.order;
    let signed = lay.signed;
    let DecodeScratch { native, pieces } = scratch;
    let pool = Pool::new(pieces);
    // Chunky multi-sample with Predictor 2: fuse the predictor undo into the
    // per-plane gather (one pass per plane over untouched bytes). Not for a
    // tiled frame: the fusion walks whole image rows, while a tiled frame's
    // predictor runs inside each tile — fusing would difference straight across
    // the seam between tile columns.
    let fuse = lay.per_px > 1 && info.predictor == 2 && grid.is_none() && sb <= 2;
    match sb {
        2 | 1 => {
            let map = DisplayMap::of(info, None).expect("8- and 16-bit frames have a fixed map");
            if sb == 2 && lay.per_px == 1 {
                let post = |d: &mut [u8]| convert::display16_in_place(d, order, signed);
                let post: Post<'_> = (order != ByteOrder::host() || signed).then_some(&post);
                direct_planes(&src, &lay, grid.as_ref(), first, outs, &pool, post)?;
            } else if fuse {
                let width = lay.width;
                let spp = lay.spp;
                let conv =
                    |native: &[u8], parts: &mut [&mut [u16]], first: usize, at: usize, n: usize| {
                        for (i, part) in parts.iter_mut().enumerate() {
                            convert::display_fused_pred2(
                                native,
                                sb,
                                first + i,
                                spp,
                                width,
                                order,
                                signed,
                                &mut part[at..at + n],
                            );
                        }
                    };
                convert_planes(&src, &lay, None, first, outs, 1, false, false, &pool, &conv)?;
            } else {
                let conv =
                    |native: &[u8], parts: &mut [&mut [u16]], first: usize, at: usize, n: usize| {
                        for (i, part) in parts.iter_mut().enumerate() {
                            let (base, stride) = lay.locate(first + i);
                            let d = &mut part[at..at + n];
                            if sb == 2 {
                                convert::display16(native, base, stride, order, signed, d);
                            } else {
                                convert::display8(native, base, stride, signed, d);
                            }
                        }
                    };
                convert_planes(
                    &src,
                    &lay,
                    grid.as_ref(),
                    first,
                    outs,
                    1,
                    true,
                    false,
                    &pool,
                    &conv,
                )?;
            }
            Ok(DisplayMaps::One(map))
        }
        _ => {
            let format = info.sample_format;
            if let Some(range) = range {
                let conv =
                    |native: &[u8], parts: &mut [&mut [u16]], first: usize, at: usize, n: usize| {
                        for (i, part) in parts.iter_mut().enumerate() {
                            let (base, stride) = lay.locate(first + i);
                            convert::display_wide(
                                native,
                                base,
                                stride,
                                order,
                                format,
                                sb,
                                range,
                                &mut part[at..at + n],
                            );
                        }
                    };
                convert_planes(
                    &src,
                    &lay,
                    grid.as_ref(),
                    first,
                    outs,
                    1,
                    true,
                    true,
                    &pool,
                    &conv,
                )?;
                return Ok(DisplayMaps::One(DisplayMap::Linear {
                    lo: range.0,
                    hi: range.1,
                }));
            }
            // No range: each plane is ranged to its own values, which have to
            // be known before any of it is converted. A chunky frame is
            // assembled once for all its planes, a planar one plane by plane.
            // One plane, one map: kept out of a `Vec` so a single-plane read
            // allocates nothing.
            let mut one = None;
            let mut maps = Vec::new();
            let mut record = |map: DisplayMap| match one.replace(map) {
                None => {}
                Some(earlier) if maps.is_empty() => maps.extend([earlier, map]),
                Some(_) => maps.push(map),
            };
            let auto = |bytes: &[u8], base: usize, stride: usize, out: &mut [u16]| {
                let mut mm = MinMax::new();
                mm.fold_wide(bytes, base, stride, lay.n_pixels, order, format, sb);
                let range = mm.range();
                // Parallelized across cores for large frames only (input is
                // read-only, writes disjoint).
                if should_parallelize(lay.n_pixels) {
                    const CHUNK: usize = 1 << 16;
                    out.par_chunks_mut(CHUNK).enumerate().for_each(|(c, d)| {
                        let base = base + c * CHUNK * stride;
                        convert::display_wide(bytes, base, stride, order, format, sb, range, d)
                    });
                } else {
                    convert::display_wide(bytes, base, stride, order, format, sb, range, out);
                }
                DisplayMap::Linear {
                    lo: range.0,
                    hi: range.1,
                }
            };
            let k = outs.len();
            let runs = (first..first + k).all(|p| info.stored_run(p).is_some());
            if lay.planar && k > 1 && !runs {
                // Every plane read, decoded in one pass (its planes side by
                // side on several cores, as one strip per plane needs), then
                // each ranged and converted.
                let plane = lay
                    .n_pixels
                    .checked_mul(lay.px_bytes())
                    .context(ErrorKind::TooLarge, "frame size overflows")?;
                let total = plane
                    .checked_mul(k)
                    .context(ErrorKind::TooLarge, "frame size overflows")?;
                let dest = sized(native, total)?;
                assemble_into(
                    &src,
                    &lay,
                    grid.as_ref(),
                    first..first + k,
                    dest,
                    &pool,
                    None,
                )?;
                for (out, bytes) in outs.iter_mut().zip(native[..total].chunks_exact(plane)) {
                    record(auto(bytes, 0, 1, out));
                }
            } else if lay.planar {
                for (i, out) in outs.iter_mut().enumerate() {
                    let bytes = assemble(&src, &lay, grid.as_ref(), first + i, native, &pool)?;
                    record(auto(bytes, 0, 1, out));
                }
            } else {
                let bytes = assemble(&src, &lay, grid.as_ref(), 0, native, &pool)?;
                for (i, out) in outs.iter_mut().enumerate() {
                    let (base, stride) = lay.locate(first + i);
                    record(auto(bytes, base, stride, out));
                }
            }
            Ok(match (one, maps.is_empty()) {
                (Some(map), true) => DisplayMaps::One(map),
                _ => DisplayMaps::PerPlane(maps),
            })
        }
    }
}

/// Piece-plane `piece`'s stored bytes in the file's byte order and layout,
/// predictor undone: the source's own when they are a stored run, otherwise
/// decoded into `native`, which grows but is never shrunk or zero-filled
/// again.
fn assemble<'n>(
    src: &Src<'n, '_>,
    lay: &Layout,
    grid: Option<&TileGrid>,
    piece: usize,
    native: &'n mut Vec<u8>,
    pool: &Pool<'_>,
) -> Result<&'n [u8]> {
    let info = src.info;
    if let Some(run) = info.stored_run(piece) {
        return src.bytes.piece(run.start, run.end - run.start);
    }
    let plane_bytes = lay
        .n_pixels
        .checked_mul(lay.px_bytes())
        .context(ErrorKind::TooLarge, "frame size overflows")?;
    let dest = sized(native, plane_bytes)?;
    assemble_into(src, lay, grid, piece..piece + 1, dest, pool, None)?;
    Ok(&native[..plane_bytes])
}

/// Piece-planes `planes` decoded into `dest` in the file's layout, the
/// predictor undone and `post` applied to every run of bytes written.
fn assemble_into(
    src: &Src<'_, '_>,
    lay: &Layout,
    grid: Option<&TileGrid>,
    planes: std::ops::Range<usize>,
    dest: &mut [u8],
    pool: &Pool<'_>,
    post: Post<'_>,
) -> Result<()> {
    let sb = lay.sample_bytes;
    match grid {
        None => decode_planes_into(src, planes, sb, lay.per_px, dest, true, post, pool),
        Some(grid) => {
            let px = lay.px_bytes();
            let plane_bytes = lay.n_pixels * px;
            let copy = |seg: &[u8], parts: &mut [&mut [u8]], _: usize, at: usize, n: usize| {
                let d = &mut parts[0][at * px..(at + n) * px];
                d.copy_from_slice(&seg[..n * px]);
                apply(post, d);
            };
            let one = |p: usize, part: &mut [u8]| {
                for_tiles(src, grid, p, sb, px, 0, &mut [part], px, true, pool, &copy)
            };
            if planes.len() > 1 && parallel_strips(src.info, lay.n_pixels) {
                // The planes side by side, as `decode_planes_into` runs them.
                dest.par_chunks_mut(plane_bytes.max(1))
                    .zip(planes.into_par_iter())
                    .try_for_each(|(part, p)| one(p, part))
            } else {
                planes
                    .zip(dest.chunks_mut(plane_bytes.max(1)))
                    .try_for_each(|(p, part)| one(p, part))
            }
        }
    }
}

/// Guard the file-unit readers' precondition: a depth and format they
/// convert. The bit depth comes from an untrusted file and these are public
/// entry points, so anything else must be an error, never a panic or a
/// misread. A 16-bit float is an IEEE half, converted exactly; an 8-bit float
/// has no one meaning (several minifloats go by the name) and is refused
/// rather than guessed at.
pub(crate) fn require_file_samples(frame: &FrameInfo, method: &str) -> Result<()> {
    match (frame.bits_per_sample, frame.sample_format) {
        (8, SampleFormat::Float) => bail!(
            Unsupported,
            "{method} takes no {}-bit floating-point samples",
            frame.bits_per_sample
        ),
        (8 | 16 | 32 | 64, _) => Ok(()),
        (other, _) => bail!(Unsupported, "{method} cannot read {other}-bit samples"),
    }
}

/// [`File`](crate::units::File) planes `first..`.
pub(crate) fn file(
    src: Src<'_, '_>,
    first: usize,
    outs: &mut [&mut [f32]],
    scratch: &mut DecodeScratch,
) -> Result<()> {
    let info = src.info;
    if info.bits_per_sample == 4 {
        // Palette indices, packed two to a byte: their own unpacker, one
        // plane only (multi-sample 4-bit is refused there).
        return four_bit(src, outs, scratch, |i| i as f32);
    }
    require_file_samples(info, "a File read")?;
    let sb = bytes_for_bits(info.bits_per_sample)?;
    let grid = guard(info, sb)?;
    let lay = Layout::of(info, sb)?;
    let pool = Pool::new(&mut scratch.pieces);
    let order = src.order;
    let (bits, format) = (info.bits_per_sample, info.sample_format);
    if lay.per_px == 1 && bits == 32 && format == SampleFormat::Float {
        let swap = |d: &mut [u8]| convert::swap_samples(d, 4);
        let post: Post<'_> = (order != ByteOrder::host()).then_some(&swap);
        return direct_planes(&src, &lay, grid.as_ref(), first, outs, &pool, post);
    }
    let conv = |native: &[u8], parts: &mut [&mut [f32]], first: usize, at: usize, n: usize| {
        for (i, part) in parts.iter_mut().enumerate() {
            let (base, stride) = lay.locate(first + i);
            convert::file_f32(
                native,
                base,
                stride,
                bits,
                format,
                order,
                &mut part[at..at + n],
            );
        }
    };
    convert_planes(
        &src,
        &lay,
        grid.as_ref(),
        first,
        outs,
        1,
        true,
        true,
        &pool,
        &conv,
    )
}

/// [`FileF64`](crate::units::FileF64) planes `first..`: [`file`](fn@file) in
/// `f64`, the same routes. A plane of doubles is the stored plane up to a
/// byte swap, so it decodes straight into its destination; anything else
/// converts a piece at a time.
pub(crate) fn file_f64(
    src: Src<'_, '_>,
    first: usize,
    outs: &mut [&mut [f64]],
    scratch: &mut DecodeScratch,
) -> Result<()> {
    let info = src.info;
    if info.bits_per_sample == 4 {
        return four_bit(src, outs, scratch, f64::from);
    }
    require_file_samples(info, "a FileF64 read")?;
    let sb = bytes_for_bits(info.bits_per_sample)?;
    let grid = guard(info, sb)?;
    let lay = Layout::of(info, sb)?;
    let pool = Pool::new(&mut scratch.pieces);
    let order = src.order;
    let (bits, format) = (info.bits_per_sample, info.sample_format);
    if lay.per_px == 1 && bits == 64 && format == SampleFormat::Float {
        let swap = |d: &mut [u8]| convert::swap_samples(d, 8);
        let post: Post<'_> = (order != ByteOrder::host()).then_some(&swap);
        return direct_planes(&src, &lay, grid.as_ref(), first, outs, &pool, post);
    }
    let conv = |native: &[u8], parts: &mut [&mut [f64]], first: usize, at: usize, n: usize| {
        for (i, part) in parts.iter_mut().enumerate() {
            let (base, stride) = lay.locate(first + i);
            convert::file_f64(
                native,
                base,
                stride,
                bits,
                format,
                order,
                &mut part[at..at + n],
            );
        }
    };
    convert_planes(
        &src,
        &lay,
        grid.as_ref(),
        first,
        outs,
        1,
        true,
        true,
        &pool,
        &conv,
    )
}

/// Bytes a [`Stored`](crate::units::Stored) plane holds.
pub(crate) fn stored_plane_len(info: &FrameInfo) -> Result<usize> {
    if info.bits_per_sample == 4 {
        return guard_4bit(info).map(|(_, n)| n);
    }
    let sb = bytes_for_bits(info.bits_per_sample)?;
    info.pixel_count()?
        .checked_mul(sb)
        .with_context(ErrorKind::TooLarge, || {
            format!(
                "frame geometry overflows address space: {}x{} x {sb} byte(s)/sample",
                info.width, info.height
            )
        })
}

/// [`Stored`](crate::units::Stored)`(want)` planes `first..`.
pub(crate) fn stored(
    src: Src<'_, '_>,
    want: ByteOrder,
    first: usize,
    outs: &mut [&mut [u8]],
    scratch: &mut DecodeScratch,
) -> Result<()> {
    let info = src.info;
    if info.bits_per_sample == 4 {
        return four_bit(src, outs, scratch, |i| i);
    }
    let sb = bytes_for_bits(info.bits_per_sample)?;
    let grid = guard(info, sb)?;
    let lay = Layout::of(info, sb)?;
    let pool = Pool::new(&mut scratch.pieces);
    let swap = sb > 1 && want != src.order;
    if lay.per_px == 1 {
        let swap_samples = |d: &mut [u8]| convert::swap_samples(d, sb);
        let post: Post<'_> = swap.then_some(&swap_samples);
        return direct_planes(&src, &lay, grid.as_ref(), first, outs, &pool, post);
    }
    // Chunky: a gather per plane, or for 8-bit every plane in one pass.
    let (spp, width) = (lay.spp, lay.width);
    if sb == 1 && info.predictor == 2 && grid.is_none() {
        // The predictor-2 fusion, raw bytes (see `display`).
        let conv = |native: &[u8], parts: &mut [&mut [u8]], first: usize, at: usize, n: usize| {
            for (i, part) in parts.iter_mut().enumerate() {
                convert::u8_fused_pred2(native, first + i, spp, width, &mut part[at..at + n]);
            }
        };
        return convert_planes(&src, &lay, None, first, outs, 1, false, false, &pool, &conv);
    }
    let all = first == 0 && outs.len() == spp;
    let conv = |native: &[u8], parts: &mut [&mut [u8]], first: usize, at: usize, n: usize| {
        if sb == 1 && all && parts.len() == spp {
            // Chunky: split every plane in one pass over the source instead of
            // one strided pass per plane. The run is a whole number of pixels,
            // so it can only fail on a broken invariant.
            let _ = convert::deinterleave_into(native, spp, parts, at, n);
            return;
        }
        for (i, part) in parts.iter_mut().enumerate() {
            let (base, stride) = lay.locate(first + i);
            let _ = convert::stored(
                native,
                base,
                stride,
                sb,
                swap,
                &mut part[at * sb..(at + n) * sb],
            );
        }
    };
    convert_planes(
        &src,
        &lay,
        grid.as_ref(),
        first,
        outs,
        sb,
        true,
        false,
        &pool,
        &conv,
    )
}

/// The checks the 4-bit reader runs before it sizes anything: geometry that
/// fits, and strips (or tiles) that can cover and supply it, in 4-bit's packed
/// units. Returns `(packed bytes per row, pixels)`.
///
/// 4-bit geometry is *not* covered by `FrameInfo::decoded_len` (a 4-bit sample
/// has no whole byte size), so this does its own arithmetic and must guard it
/// too.
pub(crate) fn guard_4bit(frame: &FrameInfo) -> Result<(usize, usize)> {
    if frame.samples_per_pixel > 1 {
        bail!(Unsupported, "4-bit multi-sample images are not supported");
    }
    let width = frame.width as usize;
    let height = frame.height as usize;
    let packed_row = width.div_ceil(2); // bytes per row (byte-aligned)
    let rows_per_strip = (frame.rows_per_strip as usize).max(1);
    let overflow = || format!("4-bit frame geometry overflows address space ({width}x{height})");
    let packed_len = packed_row
        .checked_mul(height)
        .with_context(ErrorKind::TooLarge, overflow)?;
    let out_len = width
        .checked_mul(height)
        .with_context(ErrorKind::TooLarge, overflow)?;
    let available = frame.strip_bytes_total();
    let supply = if frame.compression == Compression::None {
        available
    } else {
        available.saturating_mul(MAX_DECODED_EXPANSION)
    };
    if let Some((across, down, tile_w, _)) = frame.tile_grid() {
        // A table that describes the grid, and the packed bytes the tiles'
        // in-image rows hold — what is decompressed — within what the tiles
        // supply. Tile width is its own tag: a narrow image may claim tiles
        // millions of pixels wide, so the image's size bounds nothing here.
        let want = (across as usize).saturating_mul(down as usize);
        if frame.strip_offsets.len() < want || frame.strip_byte_counts.len() < want {
            bail!(
                Malformed,
                "4-bit tile table has {} offsets / {} byte counts, need {want} for \
                 {across}x{down} tiles",
                frame.strip_offsets.len(),
                frame.strip_byte_counts.len()
            );
        }
        let rows_held = (tile_w as usize)
            .div_ceil(2)
            .checked_mul(across as usize)
            .and_then(|row| row.checked_mul(height))
            .with_context(ErrorKind::TooLarge, overflow)?;
        if rows_held as u64 > supply {
            bail!(
                Malformed,
                "4-bit frame's {tile_w}-pixel-wide tiles hold {rows_held} packed bytes in its \
                 rows, but supply only {available} — refusing to allocate"
            );
        }
        return Ok((packed_row, out_len));
    }
    // Both bounds from `guard_frame_size`, in 4-bit's packed units: what the
    // strips can structurally cover, and what they actually supply.
    let coverable = (frame.strip_offsets.len() as u64)
        .saturating_mul((rows_per_strip as u64).min(height as u64))
        .saturating_mul(packed_row as u64);
    if packed_len as u64 > coverable.min(supply) {
        bail!(
            Malformed,
            "4-bit frame declares {packed_len} packed bytes but its {} strip(s) supply only \
             {available} and cover only {coverable} — refusing to allocate",
            frame.strip_offsets.len()
        );
    }
    Ok((packed_row, out_len))
}

/// A **4-bit single-sample** frame, one value per pixel (each an index
/// 0..=15). 4-bit samples are packed two per byte, high nibble first (TIFF's
/// FillOrder-1 default). Rows are byte-aligned — a byte is never split across
/// rows — so an odd width leaves the last nibble of its final byte unused.
///
/// Used for palette-color TIFFs whose ColorMap is indexed by a 4-bit value.
/// A strip or tile whose data runs short leaves the rest of its rows at index
/// 0, as this reader always has, and a predictor tag is ignored, as it always
/// has been.
///
/// Tiles are read as tiles: each row of one is its own `tile_w.div_ceil(2)`
/// bytes, high nibble first, and only the part of it inside the image is
/// unpacked. (The decoder this replaced walked a tiled frame's tiles as if
/// they were strips, which was right only for a single column of tiles as
/// wide as the image, and scrambled anything else.)
fn four_bit<T: Copy>(
    src: Src<'_, '_>,
    outs: &mut [&mut [T]],
    scratch: &mut DecodeScratch,
    conv: impl Fn(u8) -> T,
) -> Result<()> {
    let info = src.info;
    let (packed_row, _) = guard_4bit(info)?;
    let [out] = outs else {
        bail!(InvalidInput, "a 4-bit frame has one plane");
    };
    let width = info.width as usize;
    let height = info.height as usize;
    let pool = Pool::new(&mut scratch.pieces);
    let mut buf = pool.take();
    let result = match info.tile_grid() {
        Some((across, down, tile_w, tile_h)) => (|| -> Result<()> {
            let (across, tile_w, tile_h) = (across as usize, tile_w as usize, tile_h as usize);
            let tile_row = tile_w.div_ceil(2);
            for ty in 0..down as usize {
                let rows = tile_h.min(height - ty * tile_h);
                for tx in 0..across {
                    let index = ty * across + tx;
                    let (off, len) = (info.strip_offsets[index], info.strip_byte_counts[index]);
                    let packed = packed_4bit(&src, off, len, rows * tile_row, &mut buf)?;
                    let x0 = tx * tile_w;
                    let keep = tile_w.min(width - x0);
                    for (r, prow) in packed.chunks_exact(tile_row).enumerate() {
                        let at = (ty * tile_h + r) * width + x0;
                        convert::unpack4(prow, &mut out[at..at + keep], &conv);
                    }
                }
            }
            Ok(())
        })(),
        None => (|| -> Result<()> {
            let rows_per_strip = (info.rows_per_strip as usize).max(1);
            let mut rows_done = 0usize;
            for (&off, &len) in info.strip_offsets.iter().zip(info.strip_byte_counts.iter()) {
                if rows_done >= height {
                    break;
                }
                let rows = rows_per_strip.min(height - rows_done);
                let packed = packed_4bit(&src, off, len, rows * packed_row, &mut buf)?;
                let dst = &mut out[rows_done * width..(rows_done + rows) * width];
                for (prow, orow) in packed
                    .chunks_exact(packed_row.max(1))
                    .zip(dst.chunks_exact_mut(width.max(1)))
                {
                    convert::unpack4(prow, orow, &conv);
                }
                rows_done += rows;
            }
            if rows_done < height {
                bail!(
                    Malformed,
                    "4-bit strips cover only {rows_done} of {height} rows"
                );
            }
            Ok(())
        })(),
    };
    pool.give(buf);
    result
}

/// A 4-bit strip's or tile's first `need` packed bytes: the file's own when
/// it holds them uncompressed, otherwise decompressed into `buf`, with what
/// the codec did not write left at index 0. That fill comes after the codec,
/// not before: a codec may write past the length it reports (ZSTD does), and
/// those bytes are not data. A piece that runs off the end of the file is cut
/// short there, as this reader has always done.
fn packed_4bit<'b>(
    src: &Src<'b, '_>,
    off: u64,
    len: u64,
    need: usize,
    buf: &'b mut Vec<u8>,
) -> Result<&'b [u8]> {
    let raw = src.bytes.piece_clamped(off, len)?;
    if src.info.compression == Compression::None && raw.len() >= need {
        return Ok(&raw[..need]);
    }
    let dst = sized(buf, need)?;
    let n = decompress_into(raw, src.info.compression, dst)?;
    dst[n..].fill(0);
    Ok(&buf[..need])
}

/// What [`stored_frame_into`] writes, in bytes.
pub(crate) fn stored_frame_len(info: &FrameInfo) -> Result<usize> {
    if info.bits_per_sample == 4 {
        return guard_4bit(info).map(|(_, n)| n);
    }
    bytes_for_bits(info.bits_per_sample)?;
    info.decoded_len()
}

/// The whole frame as stored, in the file's layout, each sample in `want`'s
/// byte order (see [`Frame::stored_frame_into`](crate::Frame::stored_frame_into)).
/// `out` is [`stored_frame_len`] bytes.
pub(crate) fn stored_frame_into(
    src: Src<'_, '_>,
    want: ByteOrder,
    out: &mut [u8],
    scratch: &mut DecodeScratch,
) -> Result<()> {
    let info = src.info;
    if info.bits_per_sample == 4 {
        return four_bit(src, &mut [out], scratch, |i| i);
    }
    let sb = bytes_for_bits(info.bits_per_sample)?;
    let grid = guard(info, sb)?;
    let lay = Layout::of(info, sb)?;
    let pool = Pool::new(&mut scratch.pieces);
    let swap = |d: &mut [u8]| convert::swap_samples(d, sb);
    let post: Post<'_> = (sb > 1 && want != src.order).then_some(&swap);
    assemble_into(
        &src,
        &lay,
        grid.as_ref(),
        0..info.piece_planes(),
        out,
        &pool,
        post,
    )
}

/// The whole stored frame, borrowed, when it is one stored run in `want`'s
/// byte order.
pub(crate) fn borrow_stored_frame<'a>(src: Src<'a, '_>, want: ByteOrder) -> Option<&'a [u8]> {
    let info = src.info;
    let sb = bytes_for_bits(info.bits_per_sample).ok()?;
    if sb > 1 && want != src.order {
        return None;
    }
    let run = info.stored_run_planes(0..info.piece_planes())?;
    src.bytes.piece(run.start, run.end - run.start).ok()
}

/// The smallest and largest finite values of a 32- or 64-bit frame, over every
/// sample in file order, as they are (see
/// [`Frame::value_range`](crate::Frame::value_range)).
pub(crate) fn value_range(
    src: Src<'_, '_>,
    scratch: &mut DecodeScratch,
) -> Result<Option<(f32, f32)>> {
    let info = src.info;
    // Only the wide (32/64-bit) formats auto-range this way; 8/16-bit use their
    // native integer min/max instead.
    if info.bits_per_sample != 32 && info.bits_per_sample != 64 {
        return Ok(None);
    }
    let sb = if info.bits_per_sample == 64 { 8 } else { 4 };
    let (order, format) = (src.order, info.sample_format);
    let mut mm = MinMax::new();
    // Folded in the order the samples are stored, a piece at a time — no
    // whole-frame temporary unless the frame has to be assembled anyway.
    if let Some(run) = info.stored_run_planes(0..info.piece_planes()) {
        let bytes = src.bytes.piece(run.start, run.end - run.start)?;
        let n = info.sample_count()?;
        mm.fold_wide(bytes, 0, 1, n, order, format, sb);
        return Ok(mm.finite());
    }
    let grid = guard(info, sb)?;
    let lay = Layout::of(info, sb)?;
    let DecodeScratch { native, pieces } = scratch;
    let pool = Pool::new(pieces);
    if grid.is_some() || parallel_strips(info, lay.n_pixels) {
        // Tiles land out of order, and strips decompressed on several cores
        // have to land somewhere: assemble, then fold in order.
        let total = info.decoded_len()?;
        let dest = sized(native, total)?;
        assemble_into(
            &src,
            &lay,
            grid.as_ref(),
            0..info.piece_planes(),
            dest,
            &pool,
            None,
        )?;
        mm.fold_wide(&native[..total], 0, 1, total / sb, order, format, sb);
        return Ok(mm.finite());
    }
    let plan = StripPlan::of(info);
    let row_bytes = lay.width * lay.px_bytes();
    let mut buf = pool.take();
    let result = (|| -> Result<()> {
        for piece in 0..info.piece_planes() {
            plan.require(piece)?;
            for k in 0..plan.per_plane {
                let strip = plan.strip(piece, k);
                let native = strip_native(&src, strip, row_bytes, sb, true, &mut buf)?;
                mm.fold_wide(native, 0, 1, native.len() / sb, order, format, sb);
            }
        }
        Ok(())
    })();
    pool.give(buf);
    result.map(|()| mm.finite())
}

/// The run plane `plane` of a read is, when it is one: a single-sample
/// frame's only plane or a planar frame's sample plane.
fn plane_run(info: &FrameInfo, plane: usize) -> Option<std::ops::Range<u64>> {
    let spp = (info.samples_per_pixel as usize).max(1);
    if plane >= spp {
        return None;
    }
    if spp == 1 {
        info.stored_run(0)
    } else if info.is_planar() {
        info.stored_run(plane)
    } else {
        None
    }
}

fn borrow_run<'a, T: bytemuck::Pod>(src: &Src<'a, '_>, plane: usize) -> Option<&'a [T]> {
    let run = plane_run(src.info, plane)?;
    cast_run(src.bytes.piece(run.start, run.end - run.start).ok()?)
}

/// A [`Display`](crate::units::Display) plane borrowed: unsigned 16-bit in
/// the host's byte order.
pub(crate) fn borrow_display<'a>(src: Src<'a, '_>, plane: usize) -> Option<&'a [u16]> {
    let info = src.info;
    // Signed frames are excluded: they need the +32768 offset, so they can't be
    // a zero-copy reinterpret.
    if info.bits_per_sample != 16
        || info.sample_format == SampleFormat::SignedInt
        || src.order != ByteOrder::host()
    {
        return None;
    }
    borrow_run(&src, plane)
}

/// A [`File`](crate::units::File) plane borrowed: 32-bit float in the host's
/// byte order.
pub(crate) fn borrow_file<'a>(src: Src<'a, '_>, plane: usize) -> Option<&'a [f32]> {
    let info = src.info;
    if info.bits_per_sample != 32
        || info.sample_format != SampleFormat::Float
        || src.order != ByteOrder::host()
    {
        return None;
    }
    borrow_run(&src, plane)
}

/// A [`FileF64`](crate::units::FileF64) plane borrowed: 64-bit float in the
/// host's byte order.
pub(crate) fn borrow_file_f64<'a>(src: Src<'a, '_>, plane: usize) -> Option<&'a [f64]> {
    let info = src.info;
    if info.bits_per_sample != 64
        || info.sample_format != SampleFormat::Float
        || src.order != ByteOrder::host()
    {
        return None;
    }
    borrow_run(&src, plane)
}

/// A [`Native`](crate::units::Native) plane of `want` borrowed: the frame's
/// samples are `want`s, stored in the host's byte order (any order, for a
/// byte), in a run aligned for `T`.
pub(crate) fn borrow_native<'a, T: bytemuck::Pod>(
    src: Src<'a, '_>,
    want: SampleType,
    plane: usize,
) -> Option<&'a [T]> {
    if src.info.sample_type().ok()? != want || src.info.bits_per_sample == 4 {
        return None;
    }
    if want.bytes() > 1 && src.order != ByteOrder::host() {
        return None;
    }
    borrow_run(&src, plane)
}

/// A [`Stored`](crate::units::Stored)`(want)` plane borrowed: any whole-byte
/// depth, in the byte order it is stored in.
pub(crate) fn borrow_stored<'a>(
    src: Src<'a, '_>,
    want: ByteOrder,
    plane: usize,
) -> Option<&'a [u8]> {
    let sb = bytes_for_bits(src.info.bits_per_sample).ok()?;
    if sb > 1 && want != src.order {
        return None;
    }
    borrow_run(&src, plane)
}

/// What the CMYK conversions need from here.
pub(super) struct Inks<'s, 'a, 'f> {
    pub src: Src<'a, 'f>,
    pub scratch: &'s mut DecodeScratch,
}

impl Inks<'_, '_, '_> {
    /// Convert every pixel of the frame's first four samples (C, M, Y, K, each
    /// read through `ink` from its stored bytes) into planes `first..` of
    /// red, green and blue, through `comp(ink, black)`.
    pub fn convert<T: Send + Copy>(
        self,
        first: usize,
        outs: &mut [&mut [T]],
        ink: &(dyn Fn(&[u8]) -> u32 + Sync),
        comp: &(dyn Fn(u32, u32) -> T + Sync),
    ) -> Result<()> {
        let src = self.src;
        let info = src.info;
        let sb = bytes_for_bits(info.bits_per_sample)?;
        let grid = guard(info, sb)?;
        let lay = Layout::of(info, sb)?;
        let DecodeScratch { native, pieces } = self.scratch;
        let pool = Pool::new(pieces);
        if !lay.planar {
            let spp = lay.spp;
            let conv =
                |native: &[u8], parts: &mut [&mut [T]], first: usize, at: usize, n: usize| {
                    for (j, px) in native.chunks_exact(spp * sb).take(n).enumerate() {
                        let k = ink(&px[3 * sb..4 * sb]);
                        for (i, part) in parts.iter_mut().enumerate() {
                            let c = first + i;
                            part[at + j] = comp(ink(&px[c * sb..(c + 1) * sb]), k);
                        }
                    }
                };
            // `convert_planes` takes chunky planes from `first` on; the ink
            // offsets above are absolute, so start the walk at plane 0 and let
            // `conv` see the real first plane through the closure argument.
            return match grid.as_ref() {
                Some(grid) => for_tiles(
                    &src,
                    grid,
                    0,
                    sb,
                    lay.px_bytes(),
                    first,
                    outs,
                    1,
                    true,
                    &pool,
                    &conv,
                ),
                None => convert_strips(&src, &lay, 0, first, outs, 1, true, false, &pool, &conv),
            };
        }
        // Planar: the four ink planes are separate runs. Assemble them (or
        // borrow them, uncompressed), then convert a pixel at a time.
        let plane_bytes = lay.n_pixels * sb;
        let inks: &[u8] = match info.stored_run_planes(0..4) {
            Some(run) => src.bytes.piece(run.start, run.end - run.start)?,
            None => {
                let total = plane_bytes
                    .checked_mul(4)
                    .context(ErrorKind::TooLarge, "frame size overflows")?;
                let dest = sized(native, total)?;
                assemble_into(&src, &lay, grid.as_ref(), 0..4, dest, &pool, None)?;
                &native[..total]
            }
        };
        let (c, rest) = inks.split_at(plane_bytes);
        let (m, rest) = rest.split_at(plane_bytes);
        let (y, k) = rest.split_at(plane_bytes);
        let planes = [c, m, y];
        for (i, out) in outs.iter_mut().enumerate() {
            let ink_plane = planes[first + i];
            for (j, o) in out.iter_mut().enumerate() {
                let black = ink(&k[j * sb..(j + 1) * sb]);
                *o = comp(ink(&ink_plane[j * sb..(j + 1) * sb]), black);
            }
        }
        Ok(())
    }
}
