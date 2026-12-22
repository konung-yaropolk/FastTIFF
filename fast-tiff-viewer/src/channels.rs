//! Per-channel display settings and LUT/color helpers: contrast bounds from
//! the data or metadata, slider tints, the grayscale color/colormap selector
//! tables, and the pseudocolor toggle. Split from `app.rs`.

use crate::display::Display;
use crate::document::{ChannelSettings, Document};
use crate::histogram::{auto_window, Histogram};
use crate::units::{SampleUnits, Window};
use anyhow::Context;
use fast_tiff_lib::units::{Display as DisplayScale, File};
use fast_tiff_lib::{
    Crop, DecodeScratch, Frame, FrameInfo, SampleFormat, TiffStack, PARALLEL_MIN_PIXELS,
};
use scivis_render::{ChannelKind, Lut};

/// How many samples an auto-contrast scan looks at, at most. The scan runs once
/// per channel while a file is opening — six of them for a 6-channel stack,
/// before the first frame can be drawn — so on a large image it is the visible
/// cost of an open. A strided sample of this many points estimates the display
/// range just as well: the result only seeds slider positions the user can
/// drag, and a range off by one outlier pixel is imperceptible.
const MINMAX_SAMPLE_BUDGET: usize = 1 << 18; // 262144

/// Actual pixel min/max of channel `c`'s first frame with contrast in it, for
/// 8- and 16-bit integer data, in the file's own units. Used as the
/// auto-contrast fallback when no display range came from the file's metadata.
///
/// Read on the decoder's display scale, whose map is fixed for these depths,
/// and put into file units through it.
///
/// Scans at most [`MINMAX_SAMPLE_BUDGET`] samples, striding across the frame
/// when it is larger. Decoding still costs a frame, but the scan itself stops
/// being O(pixels) on a 4K image.
pub(crate) fn channel_minmax(tiff: &TiffStack, channel: usize, step: usize) -> Option<Window> {
    // One buffer and one scratch for the whole scan: the probes are planes of
    // one channel, of one size.
    let mut owned = Vec::new();
    let mut scratch = DecodeScratch::new();
    let one = |idx: usize| -> Option<((f32, f32), fast_tiff_lib::DisplayMap)> {
        let frame = tiff.frame(idx).ok()?;
        // Borrowed straight from the file when it holds the plane as it is.
        let units = DisplayScale { range: None };
        let (pixels, maps) = frame.read(units, 0, &mut owned, &mut scratch).ok()?;
        let map = maps.plane(0);
        let (mut lo, mut hi) = (u16::MAX, 0u16);
        // A prime-ish stride avoids landing on the same column of every row,
        // which a power-of-two stride would do on a power-of-two-wide image and
        // could miss a whole feature.
        let stride = (pixels.len() / MINMAX_SAMPLE_BUDGET).max(1);
        for &p in pixels.iter().step_by(stride) {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        Some(((lo as f32, hi as f32), map))
    };
    // Scanned, and widened when flat, on the decoder's display scale; only the
    // answer is put into file units.
    let ((lo, hi), map) = scan_for_contrast(tiff, channel, step, one)?;
    let file = |v: f32| map.to_file(v as f64) as f32;
    Some(Window::new(file(lo), file(hi)))
}

/// The smallest and largest finite value of channel `c`'s first frame with
/// contrast in it, for a channel shown as floats: floats of any depth, and 32-
/// and 64-bit integers ([`is_float_kind`]). Matches ImageJ auto-ranging a float
/// image to its own values rather than assuming a fixed integer-shaped scale.
pub(crate) fn channel_float_minmax(
    tiff: &TiffStack,
    channel: usize,
    step: usize,
) -> Option<Window> {
    let mut values = Vec::new();
    let mut scratch = DecodeScratch::new();
    // The plane the channel shows, read once. A frame of 32- or 64-bit samples
    // that is that plane, one sample a pixel, is folded by the library as the
    // file holds it ([`Frame::value_range`]), copying nothing when it is one
    // uncompressed run. A half float's, which the library does not fold, and
    // the first of several samples are read in file units and folded here
    // ([`component_ranges`]). A frame of 8- or 16-bit integers has no float
    // range.
    let measure = |idx: usize| {
        let frame = tiff.frame(idx).ok()?;
        let info = frame.info();
        if !is_float_kind(info) {
            return None;
        }
        let range = if info.samples_per_pixel <= 1 && info.bits_per_sample >= 32 {
            frame.value_range(&mut scratch).ok()?
        } else {
            let ranges = component_ranges(&frame, &[0], &mut values, &mut scratch).ok()?;
            ranges.into_iter().next()?
        };
        Some((range?, ()))
    };
    scan_for_contrast(tiff, channel, step, measure).map(|(range, ())| range.into())
}

/// The integer after `v`, or the next `f32` past 2^24, where one no longer
/// tells neighbouring integers apart: the least window over a channel of one
/// value.
fn above(v: f32) -> f32 {
    (v + 1.0).max(v.next_up())
}

/// The smallest and largest finite of `values`; `None` if none is.
pub(crate) fn finite_range(values: &[f32]) -> Option<(f32, f32)> {
    let (lo, hi) = values
        .iter()
        .filter(|v| v.is_finite())
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
    (lo <= hi).then_some((lo, hi))
}

/// The smallest and largest finite value of `values`, a plane being shown,
/// every sample looked at; `None` if none is finite.
///
/// What a slider track that grows grows by as frames are shown
/// ([`Display::widen_bounds`]), on every frame a view uploads, so every value
/// a frame holds can be reached by the slider and by an auto contrast, a lone
/// bright pixel included. Folded in sixteen lanes without a branch, which the
/// compiler turns into vector min and max: 0.09 ms for a 512 x 512 plane and
/// 1.5 ms for 2048 x 2048, from memory, against 0.45 and 7 ms folded one
/// value at a time. Folded on the thread that holds the plane: during
/// playback the read-ahead's worker folds the frames it reads ahead, decoded
/// or read in place (`prefetch::Request::ranges`), and the window worker the
/// windows of a frame past the texture limit it builds (`window::Built::ranges`);
/// the interface thread folds only what it decodes or assembles itself (a
/// scrub, playback that has fallen behind into parallel decode, the first
/// window of a frame past the texture limit, a build without threads).
///
/// The web build has no threads, so there every frame shown is folded on the
/// one thread, and it is compiled without `simd128`, so the lanes are
/// scalar: 5.8 ms for 2048 x 2048 in a browser, against 1.5 ms built with
/// `simd128`. Accepted: it is what makes a frame's values reachable there.
pub(crate) fn shown_range(values: &[f32]) -> Option<Window> {
    #[cfg(test)]
    FOLDS.with(|f| f.set(f.get() + 1));
    const LANES: usize = 16;
    let mut lo = [f32::INFINITY; LANES];
    let mut hi = [f32::NEG_INFINITY; LANES];
    let (chunks, rest) = values.as_chunks::<LANES>();
    for chunk in chunks {
        for ((&v, lo), hi) in chunk.iter().zip(&mut lo).zip(&mut hi) {
            // An infinity or a NaN, whose exponent is all ones, stands in as
            // the end it cannot move.
            let finite = v.to_bits() & 0x7f80_0000 != 0x7f80_0000;
            let low = if finite { v } else { f32::INFINITY };
            let high = if finite { v } else { f32::NEG_INFINITY };
            *lo = if low < *lo { low } else { *lo };
            *hi = if high > *hi { high } else { *hi };
        }
    }
    let lo = lo.iter().fold(f32::INFINITY, |a, &b| a.min(b));
    let hi = hi.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let (lo, hi) = rest
        .iter()
        .filter(|v| v.is_finite())
        .fold((lo, hi), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    (lo <= hi).then_some(Window::new(lo, hi))
}

/// Where to look for a plane with contrast in it, as fractions of the
/// channel's own plane count.
///
/// Ordered, and the order is the whole idea. The first probe is plane 0, so the
/// common case costs exactly one decode and nothing about opening an ordinary
/// stack changes. After that it bisects — the middle, then the quarters, then
/// the eighths — which finds content wherever it happens to be in two or three
/// probes rather than walking towards it.
///
/// Walking was the first attempt and it is the wrong shape. "How many empty
/// planes does a volume start with" has no safe constant: the file that
/// prompted this, an SPM statistical map, begins with **exactly eight** blank
/// slices, so a budget of eight found nothing and a budget of nine would have
/// looked like it worked. Bisection has no such number in it.
const PROBES: [(usize, usize); 8] = [
    (0, 1),
    (1, 2),
    (1, 4),
    (3, 4),
    (1, 8),
    (3, 8),
    (5, 8),
    (7, 8),
];

/// A plane of channel `channel` that has some spread in it, measured with
/// `measure`, stepping by `step` to stay on the same channel.
///
/// # Why not just plane 0
///
/// Because the first plane of a volume is routinely empty, and a window fitted
/// to an empty plane has no width. The old behaviour took plane 0's min and
/// max, found them equal, and widened by exactly one unit — leaving a window
/// one value wide, which maps everything below it to black and everything above
/// to white. The picture came out as a two-tone mask, and nothing about it
/// suggested the contrast was at fault rather than the data.
///
/// Anything with air at the top of it lands here: a head CT, a brain MRI, a
/// z-stack with empty optical sections before the specimen. A statistical map
/// is the worst case, being exact zeros everywhere outside its mask.
///
/// `step` is the channel count, because planes are `xyczt` with the channel
/// fastest — so a channel's own planes are every `step`-th one. Stepping by 1
/// would sample a *different* channel and fit this channel's window to another
/// channel's data.
///
/// If every probe is flat, the first answer stands, widened by the smallest
/// amount that is still a window ([`above`]) — which is what a genuinely
/// uniform image should get and what this has always done.
///
/// `measure` returns the plane's range and whatever else the caller needs to
/// read it by (the map an integer plane was decoded through), which comes back
/// with the probe that was chosen.
fn scan_for_contrast<T: Copy>(
    tiff: &TiffStack,
    channel: usize,
    step: usize,
    mut measure: impl FnMut(usize) -> Option<((f32, f32), T)>,
) -> Option<((f32, f32), T)> {
    let mut first = None;
    for idx in probes(tiff.frames.len(), channel, step) {
        #[cfg(test)]
        MEASURED.with(|m| m.borrow_mut().push(idx));
        let Some(((lo, hi), with)) = measure(idx) else {
            continue;
        };
        if hi > lo {
            return Some(((lo, hi), with));
        }
        first = first.or(Some(((lo, hi), with)));
    }
    first.map(|((lo, hi), with)| ((lo, if hi > lo { hi } else { above(lo) }), with))
}

#[cfg(test)]
thread_local! {
    /// Every IFD [`scan_for_contrast`] has measured on this thread, in order:
    /// what a test reads to see that an open looks at each probe once.
    pub(crate) static MEASURED: std::cell::RefCell<Vec<usize>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// How many planes [`shown_range`] has folded on this thread: what a test
    /// reads to see that the interface thread took the range a worker folded
    /// rather than folding the plane again.
    pub(crate) static FOLDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The IFDs [`PROBES`] names for channel `channel` of a file of `total`, whose
/// planes are every `step`-th IFD: in the order to look, each once.
fn probes(total: usize, channel: usize, step: usize) -> impl Iterator<Item = usize> {
    let step = step.max(1);
    let start = channel.min(total.saturating_sub(1));
    // How many planes belong to this channel.
    let planes = (total - start).div_ceil(step);
    let mut tried = [usize::MAX; PROBES.len()];
    PROBES
        .iter()
        .enumerate()
        .filter_map(move |(slot, &(num, den))| {
            let n = (planes.saturating_mul(num) / den).min(planes.checked_sub(1)?);
            // A short stack maps several fractions onto one plane; decoding it
            // repeatedly would make opening a two-plane file eight times as
            // slow for no new information.
            if tried[..slot].contains(&n) {
                return None;
            }
            tried[slot] = n;
            Some(start + n * step)
        })
}

/// Whether samples of `frame`'s type are shown as floats
/// ([`ChannelKind::Float`]): floats of every depth, and integers of 32 and 64
/// bits.
///
/// Those integers are counts, labels and sums, often far past what 16 bits
/// hold and as often a few hundred, with no fixed range to show them on. As
/// floats, each value is its own texel in every frame and the window is in
/// the values themselves, as it is for a float stack: one scale for the whole
/// stack, nothing rescaled or clamped on the way to the GPU.
pub(crate) fn is_float_kind(frame: &FrameInfo) -> bool {
    matches!(
        (frame.bits_per_sample, frame.sample_format),
        (16 | 32 | 64, SampleFormat::Float)
            | (32 | 64, SampleFormat::UnsignedInt | SampleFormat::SignedInt)
    )
}

/// The units of a float channel ([`is_float_kind`]) of `frame`'s type whose
/// data spans `span`.
fn float_units(frame: &FrameInfo, span: Window) -> SampleUnits {
    match (frame.sample_format, frame.bits_per_sample) {
        (SampleFormat::Float, 16) => SampleUnits::half_float(span),
        (SampleFormat::Float, _) => SampleUnits::float(span),
        (_, bits) => SampleUnits::integers_as_float(span, bits),
    }
}

/// What the contrast scan found of one component of a float or wide-integer
/// RGB stack ([`scan_components`]), in the file's values.
#[derive(Clone, Copy, Default)]
struct Component {
    /// What the component spans in the first IFD it has any contrast in.
    range: Option<Window>,
    /// For one with none in any IFD looked at, the value it holds throughout
    /// the first of them.
    flat: Option<f32>,
}

impl Component {
    /// The window the component opens on: what it spans; for one of a single
    /// value, that value and the next ([`above`]), as a grayscale channel of
    /// one value opens; `0..=1` for one never seen.
    fn window(self) -> Window {
        match (self.range, self.flat) {
            (Some(range), _) => range,
            (None, Some(v)) => Window::new(v, above(v)),
            (None, None) => Window::new(0.0, 1.0),
        }
    }

    /// The component as a float channel of a stack whose first frame is
    /// `frame`, with a track of its own data.
    fn settings(self, frame: &FrameInfo) -> ChannelSettings {
        let window = self.window();
        ChannelSettings {
            bounds: slider_bounds(window, Some(window), None),
            ..ChannelSettings::new(window, float_units(frame, window))
        }
    }
}

/// Look for what each component of a float or wide-integer RGB stack spans, in
/// the IFDs [`probes`] names. `plan` says of each component whether it starts
/// switched on.
///
/// The IFDs are looked at until every component that starts on has shown some
/// contrast, which in most files is the first. One that starts off, an extra
/// sample, is not looked for past them: an opaque alpha has no contrast
/// anywhere, and would have every file with one decode eight IFDs to open.
/// It is measured in the first IFD, and in a chunky frame in every IFD read
/// for the others, which decodes its samples with theirs; a planar frame's is
/// a plane of its own to decode, which is not read again.
fn scan_components(tiff: &TiffStack, plan: &[bool]) -> Vec<Component> {
    let mut found = vec![Component::default(); plan.len()];
    let mut values = Vec::new();
    let mut scratch = DecodeScratch::new();
    for (n, idx) in probes(tiff.frames.len(), 0, 1).enumerate() {
        let planar = tiff.frames.get(idx).is_some_and(|f| f.is_planar());
        let missing: Vec<usize> = (0..plan.len())
            .filter(|&c| found[c].range.is_none() && (plan[c] || n == 0 || !planar))
            .collect();
        if !missing.iter().any(|&c| plan[c]) {
            break;
        }
        // An IFD that cannot be read says nothing; the next may.
        let Ok(ranges) = tiff
            .frame(idx)
            .map_err(anyhow::Error::from)
            .and_then(|f| component_ranges(&f, &missing, &mut values, &mut scratch))
        else {
            continue;
        };
        for (c, range) in missing.into_iter().zip(ranges) {
            match range {
                Some((lo, hi)) if hi > lo => found[c].range = Some(Window::new(lo, hi)),
                Some((v, _)) => found[c].flat = found[c].flat.or(Some(v)),
                None => {}
            }
        }
    }
    found
}

/// The finite range of each of `components` of `frame`, ascending sample
/// planes of it; `None` for one with no finite value.
///
/// Read a band of rows at a time, into `values`, so that a frame too large to
/// hold is measured as it is drawn, in pieces: a frame's planes as `f32` are
/// 12 bytes a pixel and up. A band is whole strips, and so the whole frame
/// when the frame is one strip; a band there is no memory for is an error
/// like any other read's rather than the end of the process.
///
/// The planes of a chunky frame come out of one pass over it, with any that
/// lies between two asked for; a planar frame's, which are strips of their
/// own, are read alone.
fn component_ranges(
    frame: &Frame<'_>,
    components: &[usize],
    values: &mut Vec<f32>,
    scratch: &mut DecodeScratch,
) -> anyhow::Result<Vec<Option<(f32, f32)>>> {
    let info = frame.info();
    let (Some(&first), Some(&last)) = (components.first(), components.last()) else {
        return Ok(Vec::new());
    };
    let passes: Vec<std::ops::Range<usize>> = if info.is_planar() {
        components.iter().map(|&c| c..c + 1).collect()
    } else {
        std::iter::once(first..last + 1).collect()
    };
    // Enough rows that a band decodes on several cores where a frame does.
    let rows = PARALLEL_MIN_PIXELS.div_ceil((info.width as usize).max(1));
    let rows = u32::try_from(rows).unwrap_or(u32::MAX);
    let mut ranges: Vec<Option<(f32, f32)>> = vec![None; components.len()];
    let mut y = 0;
    while y < info.height {
        let want = y..y.saturating_add(rows).min(info.height);
        let (band, covered) = frame.crop(Crop::Rows(want))?;
        anyhow::ensure!(covered.rows.end > y, "no rows were read for row {y}");
        y = covered.rows.end;
        let n = band.plane_len(File)?.max(1);
        for pass in &passes {
            let mut widen = |plane: usize, values: &[f32]| {
                let (Ok(at), Some((lo, hi))) =
                    (components.binary_search(&plane), finite_range(values))
                else {
                    return;
                };
                let range = ranges[at].get_or_insert((lo, hi));
                *range = (range.0.min(lo), range.1.max(hi));
            };
            if pass.len() == 1 {
                // Straight from the file where it holds the plane as it is.
                let (read, ()) = band.read(File, pass.start, values, scratch)?;
                widen(pass.start, &read);
                continue;
            }
            let need = n.checked_mul(pass.len()).context("a band too large")?;
            if values.len() < need {
                values.try_reserve_exact(need - values.len())?;
                values.resize(need, 0.0);
            }
            let mut planes: Vec<&mut [f32]> = values[..need].chunks_exact_mut(n).collect();
            band.read_into(File, pass.start, &mut planes, scratch)?;
            for (plane, values) in pass.clone().zip(&planes) {
                widen(plane, values);
            }
        }
    }
    Ok(ranges)
}

/// The channels of an RGB stack whose first frame is `frame`, one per entry of
/// `plan`, which says whether each starts switched on.
///
/// Unsigned 8-bit samples are read as their stored bytes, one plane per
/// channel, and ride the `R8Uint` path: half the texture memory and upload of
/// widening each plane to 16 bits. 16-bit and signed 8-bit integers are read
/// on the 16-bit display scale. Each of those opens on the whole of its
/// type's range, so true colours show with no contrast to adjust.
///
/// Floats and 32- and 64-bit integers have no such range to open on. Each
/// component is a float channel ([`is_float_kind`]) that opens on what its
/// data spans ([`scan_components`]), its own, as each channel of a composite
/// stack has: components need not be alike. `tifffile` writes any array of
/// three or four planes as RGB, and from one range holding them all a
/// component counting to 200 beside one counting to millions would be two
/// levels, black and white.
pub(crate) fn build_rgb_settings(
    tiff: &TiffStack,
    frame: Option<&FrameInfo>,
    plan: &[bool],
) -> Vec<ChannelSettings> {
    let channels: Vec<ChannelSettings> = match frame {
        Some(frame) if is_float_kind(frame) => scan_components(tiff, plan)
            .into_iter()
            .map(|component| component.settings(frame))
            .collect(),
        _ => {
            let kind = match frame.map(|f| (f.bits_per_sample, f.sample_format)) {
                Some((8, SampleFormat::UnsignedInt)) => ChannelKind::Int8,
                _ => ChannelKind::Int16,
            };
            let units = SampleUnits::of(kind, frame);
            vec![ChannelSettings::new(units.full_range(), units); plan.len()]
        }
    };
    channels
        .into_iter()
        .zip(plan)
        .map(|(channel, &enabled)| ChannelSettings { enabled, ..channel })
        .collect()
}

/// Apply a Shift-drag's delta from one channel's contrast handles to all the
/// others.
///
/// `before` is every channel's window as of the start of the frame, same order
/// as `settings`. Whichever channel differs now is the one the user dragged,
/// and each *enabled* other channel moves by the same amount, in file units,
/// clamped to its own bounds.
///
/// Switched-off channels are deliberately left alone. A frontend shows their
/// handles as inert and takes no input on them, so dragging a neighbour would
/// otherwise be the one way to move a control that is meant to be untouchable —
/// and it would do it invisibly, since that channel is not on screen for the
/// result to show up in.
///
/// A no-op when nothing moved, so a caller can run it unconditionally on any
/// frame the modifier is held.
pub fn shift_sync(settings: &mut [ChannelSettings], before: &[Window]) {
    let moved = settings.iter().enumerate().find_map(|(c, s)| {
        let b = before.get(c)?;
        let (dlo, dhi) = (s.window.lo - b.lo, s.window.hi - b.hi);
        (dlo != 0.0 || dhi != 0.0).then_some((c, dlo, dhi))
    });
    let Some((src, dlo, dhi)) = moved else {
        return;
    };
    for (i, s) in settings.iter_mut().enumerate() {
        if i == src || !s.enabled {
            continue;
        }
        let w = Window::new(s.window.lo + dlo, s.window.hi + dhi).clamp_to(s.bounds);
        s.window = Window::new(w.lo.min(w.hi), w.hi);
    }
}

/// Sliders of 8- and 16-bit integers span the stored sample type. Float
/// sliders, and those of the 32- and 64-bit integers shown as floats, span
/// the measured data, and grow as more of it is shown
/// ([`Display::widen_bounds`]): a track of a 32-bit type's four
/// billion values would put data counting to a few hundred in the width of
/// one pixel, and the histogram auto contrast fits its window to, binned over
/// the track, in its first bin. Include the opening window so its handles are
/// reachable.
fn slider_bounds(window: Window, data: Option<Window>, frame: Option<&FrameInfo>) -> Window {
    let integer_range = frame.and_then(|f| {
        let bits = f.bits_per_sample;
        if !(1..=16).contains(&bits) {
            return None;
        }
        let max = u64::MAX >> (64 - bits);
        match f.sample_format {
            SampleFormat::UnsignedInt => Some(Window::new(0.0, max as f32)),
            SampleFormat::SignedInt => {
                let hi = (max >> 1) as i64;
                Some(Window::new((-1 - hi) as f32, hi as f32))
            }
            SampleFormat::Float => None,
        }
    });
    let Window { mut lo, mut hi } = integer_range.or(data).map_or(window, |r| window.union(r));
    // Not `hi <= lo`: a NaN bound compares false both ways, and has to be
    // padded like an empty range rather than let through.
    if hi.partial_cmp(&lo) != Some(std::cmp::Ordering::Greater) {
        let pad = lo.abs().max(1.0);
        lo -= pad;
        hi += pad;
    }
    Window::new(lo, hi)
}

/// The channel's display color for tinting its contrast slider, taken from the
/// top (full-intensity) entry of its LUT. Returns `None` for a plain grayscale
/// LUT (`r == g == b`), so only genuinely colored channels — composite/RGB, or a
/// pseudocolored grayscale stack — get a tinted slider; grayscale ones keep the
/// frontend's default selection color.
///
/// Returns raw RGB rather than a toolkit color type: picking *whether* there is
/// a tint is display logic that belongs here, while turning it into an
/// `egui::Color32` (or a CSS string) belongs to the frontend.
pub fn channel_tint(lut: &Lut) -> Option<[u8; 3]> {
    let [r, g, b] = lut[255];
    (!(r == g && g == b)).then_some([r, g, b])
}

/// Like `channel_tint`, but taken from the LUT's *low* (index 0) entry — the
/// color the darkest samples map to. Used by the single-channel grayscale color
/// selector, where the low end better identifies a perceptual colormap (whose
/// high end washes out to near-white) than the top does. `None` for a
/// grayscale/black low entry (`r == g == b`), so plain grayscale and the pure
/// single-hue channel ramps — whose low end is black — keep the default color.
pub fn ui_tint(lut: &Lut) -> Option<[u8; 3]> {
    let [r, g, b] = lut[127];
    (!(r == g && g == b)).then_some([r, g, b])
}

/// The named channel colors the single-channel grayscale color selector offers
/// (after plain grayscale, before the perceptual colormaps). Order matches the
/// palette `fast_tiff_lib::default_composite_lut` cycles through, so color option
/// *i* maps to `default_composite_lut(i)`. White is omitted — its ramp is
/// identical to grayscale.
pub(crate) const GRAY_LUT_COLOR_NAMES: [&str; 6] =
    ["Red", "Green", "Blue", "Yellow", "Magenta", "Cyan"];

/// Number of options in the grayscale color selector: plain grayscale, then the
/// named channel colors, then the perceptual colormaps (`crate::colormap`).
pub(crate) fn gray_lut_option_count() -> usize {
    1 + GRAY_LUT_COLOR_NAMES.len() + crate::colormap::NAMES.len()
}

/// Display name for grayscale-color option `sel` (see `gray_lut_for` for the
/// index layout).
pub(crate) fn gray_lut_name(sel: usize) -> &'static str {
    let colors = GRAY_LUT_COLOR_NAMES.len();
    if sel == 0 {
        "Grayscale"
    } else if sel <= colors {
        GRAY_LUT_COLOR_NAMES[sel - 1]
    } else {
        crate::colormap::NAMES[sel - 1 - colors]
    }
}

/// The 256-entry LUT for grayscale-color option `sel`: `0` = plain grayscale,
/// `1..=6` = the named channel colors, the rest = the perceptual colormaps —
/// the same order the selector lists them in.
pub(crate) fn gray_lut_for(sel: usize) -> Lut {
    let colors = GRAY_LUT_COLOR_NAMES.len();
    if sel == 0 {
        fast_tiff_lib::grayscale_lut()
    } else if sel <= colors {
        fast_tiff_lib::default_composite_lut(sel - 1)
    } else {
        crate::colormap::LUTS[sel - 1 - colors]
    }
}

/// The tint colour for grayscale-colour option `sel` (see [`gray_lut_for`] for
/// the index layout), without materialising its LUT: entry 127, as
/// [`ui_tint`] reads it, worked out from the option's base colour for the
/// generated ramps.
pub(crate) fn gray_lut_tint(sel: usize) -> Option<[u8; 3]> {
    let colors = GRAY_LUT_COLOR_NAMES.len();
    if sel == 0 {
        None // plain grayscale: entry 127 is grey, so no tint
    } else if sel <= colors {
        // The channel ramps are `base * t`; at entry 127 that is `base * 127/255`.
        let base = fast_tiff_lib::composite_color(sel - 1);
        let scaled = [
            ((base[0] as u16 * 127) / 255) as u8,
            ((base[1] as u16 * 127) / 255) as u8,
            ((base[2] as u16 * 127) / 255) as u8,
        ];
        (!(scaled[0] == scaled[1] && scaled[1] == scaled[2])).then_some(scaled)
    } else {
        // A perceptual colormap is a `const` table — index it, don't copy it.
        ui_tint(&crate::colormap::LUTS[sel - 1 - colors])
    }
}

/// Builds the per-channel settings (window/level, enabled, float-encoding
/// range) for `channels` display channels, reporting `(done, total)` as each
/// channel's scan finishes.
///
/// Reads `tiff.meta` purely as a source of *defaults* — the file's suggested
/// display window — and never writes to it; the result is owned by
/// [`Display::settings`](crate::display::Display::settings).
///
/// This is the slow half of opening a file — every channel decodes a frame to
/// find its display range — and the only part of an open whose length is known
/// in advance, so it is the part a progress bar can be honest about.
pub(crate) fn build_channel_settings_reporting(
    tiff: &TiffStack,
    channels: usize,
    on_channel: &mut dyn FnMut(usize, usize),
) -> Vec<ChannelSettings> {
    let total = Display::shown_channels(channels);
    on_channel(0, total);
    (0..total)
        .map(|c| {
            // The *resolved* channel count, not `total`: `total` is capped at
            // what can be shown, while the plane stride is whatever the file
            // actually interleaves. A seven-channel file shows six and still
            // has its channel's planes seven apart.
            let settings = build_one(tiff, c, channels);
            on_channel(c + 1, total);
            settings
        })
        .collect()
}

/// One channel's contrast window and upload format.
///
/// `channels` is how many planes apart this channel's own planes are; see
/// [`scan_for_contrast`], which needs it to stay on one channel while looking
/// for a plane with something in it.
fn build_one(tiff: &TiffStack, c: usize, channels: usize) -> ChannelSettings {
    {
        // The metadata may describe fewer channels than we're showing (a
        // dimension override can raise the count), so fall back to "no
        // suggested window" rather than indexing past it.
        let meta_range = tiff.meta.channel_display.get(c).and_then(|d| d.range);
        let frame = tiff.frames.get(c);
        // Palette (indexed) channel: pixels are direct ColorMap indices, and
        // the ColorMap is already this channel's LUT. Pin the window to a
        // texel-centered identity so index i maps to LUT entry i exactly —
        // t = (i + 0.5)/256 lands on texel i's center, so even a linearly
        // filtered LUT returns entry i with no blend into a neighbour. The
        // indices are the file's samples, so the window is in index space.
        if !tiff.meta.is_imagej_composite() && frame.is_some_and(|f| f.is_palette()) {
            return ChannelSettings::new(Window::new(-0.5, 255.5), SampleUnits::RAW8);
        }
        // Unsigned single-sample 8-bit uploads raw (R8Uint) instead of being
        // widened to 16-bit on the CPU each frame. 4-bit indices decode to
        // one byte each, so they ride the same R8Uint path.
        let is_u8 = frame.is_some_and(|f| {
            matches!(f.bits_per_sample, 4 | 8)
                && f.sample_format == SampleFormat::UnsignedInt
                && f.samples_per_pixel == 1
        });

        let (units, data) = match frame.filter(|f| is_float_kind(f)) {
            // Floats of every depth and 32- and 64-bit integers go to the R32F
            // GPU path, as their own values (64-bit ones narrowed to f32 on
            // decode).
            Some(f) => {
                let data = channel_float_minmax(tiff, c, channels);
                (float_units(f, data.unwrap_or(Window::new(0.0, 1.0))), data)
            }
            None => {
                let units = match is_u8 {
                    true => SampleUnits::RAW8,
                    false => SampleUnits::of(ChannelKind::Int16, frame),
                };
                (units, channel_minmax(tiff, c, channels))
            }
        };
        // The file's own window when it declares one (ImageJ's `min=`/`max=`,
        // in ImageJ's units for the type), else the data's range, else the
        // whole of what the texture can show. All in file units.
        let window = meta_range
            .map(|range| units.window_from_imagej(range))
            .or(data)
            .unwrap_or_else(|| units.full_range());
        let bounds = slider_bounds(window, data, frame);
        ChannelSettings {
            bounds,
            active_bounds: data
                .filter(|r| r.lo.is_finite() && r.hi.is_finite() && r.hi > r.lo)
                .unwrap_or(bounds),
            ..ChannelSettings::new(window, units)
        }
    }
}

impl Display {
    /// What [`DisplayMut::auto_contrast`](crate::DisplayMut::auto_contrast)
    /// does.
    pub(crate) fn auto_contrast(&mut self, hists: &[Histogram]) {
        if !self.layout().has_contrast() {
            return;
        }
        for h in hists {
            let Some(s) = self.settings().get(h.channel) else {
                continue;
            };
            let (bounds, float) = (s.bounds, s.kind() == ChannelKind::Float);
            let Some(fitted) = auto_window(h) else {
                continue;
            };
            // The histogram spans the shared track, the union of every
            // channel's track (or, with the active range on, of every
            // channel's measured range), so a window fitted on it can reach a
            // bin past an integer channel's type, which its track spans:
            // clamped back into it. A float channel's track is only what of
            // its data has been seen, and the fit is to the frame on screen,
            // so it stands, and the track widens to hold it (`set_window`).
            let mut window = match float {
                true => fitted,
                false => fitted.clamp_to(bounds),
            };
            // Both ends landing on the same side of the track would leave an
            // empty window, which divides by zero on the way to the shader.
            // Fall back to showing everything, which is at least a picture.
            if window.hi <= window.lo {
                window = bounds;
            }
            self.set_window(h.channel, window);
        }
    }

    /// What [`DisplayMut::reset_contrast`](crate::DisplayMut::reset_contrast)
    /// does.
    pub(crate) fn reset_contrast(&mut self) {
        if !self.layout().has_contrast() {
            return;
        }
        for c in 0..self.channel_count() {
            let initial = self.settings()[c].initial;
            self.set_window(c, initial);
        }
    }
}

impl Document {
    /// Whether the "apply pseudocolor" option is meaningful for this stack:
    /// only multi-channel grayscale stacks (composite files already carry
    /// colors; RGB is handled separately) can be optionally tinted with the
    /// channel palette ([`Viewer::set_pseudocolor`](crate::Viewer::set_pseudocolor)).
    /// Not a palette stack's: its pixels are indices into the file's
    /// ColorMap, which every channel wears, and a tint ramp would show the
    /// indices instead of the picture.
    pub fn pseudocolor_applicable(&self) -> bool {
        self.display.layout() == crate::ChannelLayout::Intensity
            && self.display.channel_count() > 1
            && self.display.mode == fast_tiff_lib::DisplayMode::Grayscale
            // The file's own per-channel LUTs win: don't override them with
            // the grayscale/pseudocolor default.
            && !self.tiff.meta.has_explicit_luts
    }
}

/// Sets the per-channel LUTs of an applicable (multi-channel grayscale) stack:
/// the standard channel palette (ch1 red, ch2 green, …) when `apply` is true,
/// plain grayscale otherwise. No-op for stacks that carry their own colors.
///
/// A LUT that changes moves the display's LUT revision, which is what has the
/// renderer's copy uploaded again.
pub(crate) fn refresh_pseudocolor(loaded: &mut Document, apply: bool) {
    if !loaded.pseudocolor_applicable() {
        return;
    }
    for c in 0..loaded.display.channel_count() {
        let lut = if apply {
            fast_tiff_lib::default_composite_lut(c)
        } else {
            fast_tiff_lib::grayscale_lut()
        };
        loaded.display.set_lut(c, lut);
    }
}
