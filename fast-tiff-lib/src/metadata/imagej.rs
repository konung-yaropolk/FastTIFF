//! The ImageJ metadata dialect. ImageJ writes two things into the first IFD of
//! a hyperstack:
//!
//! 1. `ImageDescription` (tag 270): a plain `key=value\n`-separated ASCII block
//!    (`ImageJ=1.x`, `channels=`, `slices=`, `frames=`, `mode=`, `min=`,
//!    `max=`, ...). Well documented and stable; parsing it is straightforward.
//!
//! 2. `IJMetadata` / `IJMetadataByteCounts` (tags 50839 / 50838): a binary blob
//!    of per-channel LUTs, display ranges, slice labels, ROIs, etc. **This
//!    format is not officially documented by ImageJ** — the parser below is
//!    reconstructed from known open-source readers and is best-effort. It fills
//!    in display info the `ImageDescription` text can't carry: a per-channel
//!    display range when there's no `min=`/`max=`, and the actual per-channel
//!    LUTs. A count-matched *colored* LUT block is the genuine source of channel
//!    colors and takes priority over the mode-derived default (including over
//!    `mode=grayscale`); it never overrides the numeric values tag 270
//!    specifies. Every step is defensive and requires an exact channel-count
//!    match before trusting the block.
//!
//! The block's overlay (`over` entries, one ImageJ `.roi` each) is read too:
//! its point ROIs become [`StackMeta::overlay`]. The original records,
//! including non-point shapes, are retained in drawing order.
//!
//! The write side is two functions, one per tag. [`serialize`] renders the
//! `key=value` description (the display range goes there, as `min=`/`max=`);
//! `serialize_ij_metadata` renders the binary block, which this crate writes
//! for per-channel LUTs, overlay ROIs and the active selection.
//! Its ranges, labels and info entries are
//! read but never written.

use super::roi::{point_rois_from_imagej, PointRoi};
use super::{
    default_lut_for, resolution_to_pixel, ChannelDisplay, DisplayMode, MetadataFormat, StackMeta,
    StackMetaWrite,
};
use crate::error::Result;
use crate::ifd::ByteOrder;
use std::collections::HashMap;

/// Decode Java-style `\uXXXX` escapes that ImageJ writes into text fields for
/// non-ASCII values — most commonly `unit=µm`, which should read as `µm`.
/// Invalid escapes are left verbatim.
fn decode_ij_escapes(s: &str) -> String {
    if !s.contains("\\u") {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' && chars.peek() == Some(&'u') {
            chars.next(); // consume 'u'
            let hex: String = (0..4)
                .map_while(|_| chars.next_if(|d| d.is_ascii_hexdigit()))
                .collect();
            match u32::from_str_radix(&hex, 16)
                .ok()
                .filter(|_| hex.len() == 4)
                .and_then(char::from_u32)
            {
                Some(ch) => out.push(ch),
                None => {
                    out.push('\\');
                    out.push('u');
                    out.push_str(&hex);
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Parse the `key=value` lines of an ImageDescription tag.
fn parse_description(desc: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for line in desc.lines() {
        if let Some((k, v)) = line.split_once('=') {
            // First occurrence wins. ImageJ's own keys never repeat, so this
            // changes nothing for a plain description — but it is what makes it
            // safe to append a source file's metadata after the block (see
            // `StackMetaWrite::trailing`): an XML attribute that happens to be
            // spelled `mode="..."` cannot overwrite the real `mode=composite`.
            map.entry(k.trim().to_string())
                .or_insert_with(|| v.trim().to_string());
        }
    }
    map
}

/// The `images=N` plane count from an ImageJ description, if present. Used by
/// `index` to detect ImageJ's single-IFD contiguous big-stack layout (where
/// the IFD chain has one entry but the file carries N contiguous frames).
pub(crate) fn images_count(description: &str) -> Option<usize> {
    if !description.contains("ImageJ=") {
        return None;
    }
    parse_description(description)
        .get("images")
        .and_then(|s| s.parse().ok())
}

/// Parse ImageJ metadata (the `key=value` description + the optional binary
/// IJMetadata block) into the normalized [`StackMeta`].
pub fn parse(
    description: Option<&str>,
    ij_metadata: Option<&[u8]>,
    ij_metadata_counts: Option<&[u32]>,
    total_ifds: usize,
    x_resolution: Option<f64>,
    y_resolution: Option<f64>,
) -> StackMeta {
    // Only parse ImageDescription as ImageJ's key=value format if it actually
    // carries ImageJ's own signature. A TIFF written by something else can have
    // arbitrary free-form text here that might coincidentally contain lines
    // that look like "channels=" — silently treating those as real values would
    // be worse than not parsing anything.
    let kv = description
        .filter(|d| d.contains("ImageJ="))
        .map(parse_description)
        .unwrap_or_default();

    let get_usize = |key: &str| kv.get(key).and_then(|s| s.parse::<usize>().ok());
    let get_f64 = |key: &str| kv.get(key).and_then(|s| s.parse::<f64>().ok());

    // `channels`/`slices` are free text in an untrusted description, and
    // `channels` sizes a `Vec<ChannelDisplay>` (a 256-entry LUT each) below —
    // so `channels=4000000000` would otherwise ask for hundreds of gigabytes.
    // Clamp to the plane count, which is the format's own invariant: ImageJ
    // writes one IFD per channel per Z per T, so a stack cannot hold more
    // channels (or Z-slices) than it has planes. A file claiming otherwise is
    // inconsistent, and `resolve_dimensions` would reinterpret it anyway.
    let planes = total_ifds.max(1);
    let channels = get_usize("channels").unwrap_or(1).clamp(1, planes);
    let slices = get_usize("slices").unwrap_or(1).clamp(1, planes);
    // `frames=` may be absent for a plain single-channel time series saved
    // without hyperstack dimension tags; fall back to inferring it from the
    // total IFD count so a bare "N-page TIFF" still scrubs correctly.
    // `saturating_mul` + `max(1)`: both factors are file-controlled, and an
    // overflow to zero here would be a divide-by-zero panic.
    let frames = get_usize("frames")
        .unwrap_or_else(|| (total_ifds / channels.saturating_mul(slices).max(1)).max(1));

    // Default to grayscale when no `mode=` is present. A missing mode used to be
    // inferred as composite whenever channels>1, but a mislabeled `channels=N`
    // (really a frame count — see `resolve_dimensions`) would then wrongly tint
    // the image. Composite/color colors only apply when the file says so.
    let mode = match kv.get("mode").map(|s| s.as_str()) {
        Some("composite") => DisplayMode::Composite,
        Some("color") => DisplayMode::Color,
        _ => DisplayMode::Grayscale,
    };

    let global_range = match (get_f64("min"), get_f64("max")) {
        (Some(lo), Some(hi)) if hi > lo => Some((lo, hi)),
        _ => None,
    };

    // Linear calibration only: `cf=0` is ImageJ's straight-line function. A
    // missing `cf=` (older files that just wrote c0/c1) is treated as linear
    // too; any other `cf` is a non-linear function we don't model.
    let cf_linear = kv.get("cf").map(|s| s.trim() == "0").unwrap_or(true);
    let calibration = match (get_f64("c0"), get_f64("c1")) {
        (Some(c0), Some(c1)) if cf_linear && c1 != 0.0 => Some((c0, c1)),
        _ => None,
    };

    let fps = get_f64("fps").filter(|f| *f > 0.0);

    let mut channel_display: Vec<ChannelDisplay> = (0..channels)
        .map(|c| ChannelDisplay {
            lut: default_lut_for(mode, c),
            range: global_range,
        })
        .collect();

    // Supplement the above from the binary IJMetadata block. A correctly-formed
    // block has exactly one range-pair and one LUT per channel; require that
    // exact count match before trusting it (a mismatched block is stale — e.g.
    // left over from before the file was reduced to fewer channels).
    let mut has_explicit_luts = false;
    let mut overlay = Vec::new();
    let mut overlay_records = Vec::new();
    let mut selection_roi = None;
    if let (Some(data), Some(counts)) = (ij_metadata, ij_metadata_counts) {
        // Byte order is self-describing (the block's magic), so one call.
        if let Some(blocks) = try_parse_ij_blocks(data, counts) {
            // Display range: only as a fallback when ImageDescription gave no
            // `min=`/`max=` window at all.
            if global_range.is_none() {
                if let Some(ranges) = &blocks.ranges {
                    if ranges.len() == channels {
                        for (disp, &r) in channel_display.iter_mut().zip(ranges.iter()) {
                            if r.1 > r.0 && r.0.is_finite() && r.1.is_finite() {
                                disp.range = Some(r);
                            }
                        }
                    }
                }
            }
            // Per-channel LUTs: a count-matched block is the genuine source of
            // channel colors and takes priority over the mode-derived default.
            // Only *colored* LUTs count as "explicit": a block of plain grayscale
            // ramps is applied (a visual no-op) but leaves the pseudocolor toggle
            // available, so a truly grayscale stack can still be tinted on demand.
            if blocks.luts.len() == channels {
                let colored = blocks
                    .luts
                    .iter()
                    .any(|lut| lut.iter().any(|px| px[0] != px[1] || px[1] != px[2]));
                for (disp, lut) in channel_display.iter_mut().zip(blocks.luts.iter()) {
                    disp.lut = *lut;
                }
                has_explicit_luts = colored;
            }
            // The overlay's points, whatever the channel count: a position is
            // an IFD of the file, not a channel.
            overlay = blocks.overlay;
            overlay_records = blocks.overlay_records;
            selection_roi = blocks.selection_roi;
        }
    }

    StackMeta {
        channels,
        slices,
        frames,
        mode,
        unit: kv.get("unit").map(|u| decode_ij_escapes(u)),
        frame_interval_s: get_f64("finterval"),
        channel_display,
        calibration,
        fps,
        spacing: get_f64("spacing"),
        loop_playback: kv.get("loop").map(|s| s == "true"),
        pixel_width: resolution_to_pixel(x_resolution),
        pixel_height: resolution_to_pixel(y_resolution),
        has_explicit_luts,
        source_format: MetadataFormat::ImageJ,
        overlay,
        overlay_records,
        selection_roi,
    }
}

/// Serialize `meta` as an ImageJ `key=value` ImageDescription block. `planes`
/// is the total plane count (the derived time-frame count is `planes /
/// (channels * slices)`, which must divide evenly). Emits the description text
/// only; the binary block (LUTs, overlay) is `serialize_ij_metadata`'s.
pub(crate) fn serialize(planes: usize, meta: &StackMetaWrite) -> Result<String> {
    let frames = meta.derive_frames(planes)?;

    let mut s = String::from("ImageJ=1.54f\n");
    s += &format!("images={planes}\n");
    if meta.channels > 1 {
        s += &format!("channels={}\n", meta.channels);
    }
    if meta.slices > 1 {
        s += &format!("slices={}\n", meta.slices);
    }
    if frames > 1 {
        s += &format!("frames={frames}\n");
    }
    if [meta.channels > 1, meta.slices > 1, frames > 1]
        .iter()
        .filter(|&&b| b)
        .count()
        >= 2
    {
        s += "hyperstack=true\n";
    }
    if meta.channels > 1 || meta.mode != DisplayMode::Grayscale {
        let mode = match meta.mode {
            DisplayMode::Grayscale => "grayscale",
            DisplayMode::Composite => "composite",
            DisplayMode::Color => "color",
        };
        s += &format!("mode={mode}\n");
    }
    if let Some(unit) = &meta.unit {
        s += &format!("unit={unit}\n");
    }
    if let Some(fi) = meta.frame_interval_s {
        s += &format!("finterval={fi}\n");
    }
    if let Some(fps) = meta.fps {
        s += &format!("fps={fps}\n");
    }
    if let Some(spacing) = meta.spacing {
        s += &format!("spacing={spacing}\n");
    }
    if let Some(looped) = meta.loop_playback {
        s += &format!("loop={looped}\n");
    }
    if let Some((lo, hi)) = meta.range {
        s += &format!("min={lo}\nmax={hi}\n");
    }
    if let Some((c0, c1)) = meta.calibration {
        s += &format!("cf=0\nc0={c0}\nc1={c1}\n");
    }
    for (key, value) in &meta.extra {
        s += &format!("{key}={value}\n");
    }
    // The source file's own metadata, last — minus anything that would
    // redescribe *this* file. See `OWNED_KEYS`.
    if let Some(text) = &meta.trailing {
        for line in text.lines() {
            if owns(line) {
                continue;
            }
            s += line;
            s += "\n";
        }
    }
    Ok(s)
}

/// The keys this dialect reads, and therefore the keys a carried-over
/// description is not allowed to supply.
///
/// `parse_description` keeps the *first* occurrence of a key, which was meant to
/// be enough: the structured block is written first, so it wins. It is not
/// enough, and the gap is the keys the writer **omits**. `slices=` is only
/// emitted when the stack has more than one Z-slice — so for a stack with none,
/// a `slices=101` carried over from the source becomes the only occurrence and
/// fills the silence.
///
/// That is not hypothetical. Inverting a 101-slice ImageJ z-stack produces a
/// 101-*frame* result; the writer stated `frames=101` and said nothing about
/// slices; the source's own `slices=101` rode along; and the file read back as
/// 101 slices x 101 frames — 10,201 planes declared against 101 present, which
/// the viewer reported as a damaged file on every window it opened.
///
/// Dropping these costs nothing that `trailing` exists for. Its purpose is the
/// vendor record an importer read out of a proprietary container — Olympus OIR
/// writes `"key"\t"value"` lines, which carry no `=` at all and so pass through
/// untouched. What is dropped is only a *second* file's idea of this one's
/// shape, units and display range.
const OWNED_KEYS: &[&str] = &[
    "ImageJ",
    "images",
    "channels",
    "slices",
    "frames",
    "hyperstack",
    "mode",
    "unit",
    "spacing",
    "loop",
    "min",
    "max",
    "fps",
    "finterval",
    "cf",
    "c0",
    "c1",
];

/// Whether `line` is a `key=value` line whose key this dialect owns.
fn owns(line: &str) -> bool {
    line.split_once('=')
        .is_some_and(|(k, _)| OWNED_KEYS.contains(&k.trim()))
}

/// Serialize per-channel color LUTs and overlay ROIs into an ImageJ
/// `IJMetadata` block — the binary `(IJMetadata, IJMetadataByteCounts)` tag
/// pair (50839 / 50838) that ImageJ (and tifffile) store them in, so a
/// colorized 16-/32-bit stack keeps its colors on round-trip and ImageJ draws
/// the overlay over the image.
///
/// Emitted in the little-endian form this crate's writer uses: the `JIJI`
/// magic, then one directory entry per type present (LUTs, active selection,
/// overlay), byte-reversed for little-endian, each with its count —
/// then the bodies in the same order: a 768-byte planar R,G,B block per
/// channel, then each ROI's `.roi` bytes verbatim (those are big-endian
/// whatever the file is: `RoiEncoder` output, which ImageJ reads as-is). LUTs
/// before overlay is ImageJ's own order (info, labels, ranges, luts, plot, roi,
/// overlay, properties).
///
/// Returns `(blob, byte_counts)` for the two tags — `byte_counts` is
/// `[header, 768…, roi length…]` — or `None` when there is neither. The exact
/// inverse of [`try_parse_ij_blocks`] for both types (the overlay's points to
/// f32 rounding, as [`point_rois_from_imagej`] reads them).
pub(crate) fn serialize_ij_metadata(
    luts: &[[[u8; 3]; 256]],
    overlay: &[Vec<u8>],
    selection: Option<&[u8]>,
) -> Option<(Vec<u8>, Vec<u32>)> {
    if luts.is_empty() && overlay.is_empty() && selection.is_none() {
        return None;
    }
    // Header: the magic, then (type, count) per type present.
    let mut blob = Vec::new();
    blob.extend_from_slice(b"JIJI");
    if !luts.is_empty() {
        blob.extend_from_slice(b"stul"); // "luts" reversed for little-endian
        blob.extend_from_slice(&(luts.len() as u32).to_le_bytes());
    }
    if selection.is_some() {
        blob.extend_from_slice(b" ior");
        blob.extend_from_slice(&1u32.to_le_bytes());
    }
    if !overlay.is_empty() {
        blob.extend_from_slice(b"revo"); // "over" reversed for little-endian
        blob.extend_from_slice(&(overlay.len() as u32).to_le_bytes());
    }
    let mut byte_counts = vec![blob.len() as u32]; // [0] = header length (12 or 20)

    for lut in luts {
        let start = blob.len();
        blob.extend(lut.iter().map(|px| px[0])); // 256 R
        blob.extend(lut.iter().map(|px| px[1])); // 256 G
        blob.extend(lut.iter().map(|px| px[2])); // 256 B
        byte_counts.push((blob.len() - start) as u32); // 768
    }
    if let Some(roi) = selection {
        blob.extend_from_slice(roi);
        byte_counts.push(roi.len() as u32);
    }
    for roi in overlay {
        blob.extend_from_slice(roi);
        byte_counts.push(roi.len() as u32);
    }
    Some((blob, byte_counts))
}

struct IjBlocks {
    ranges: Option<Vec<(f64, f64)>>,
    luts: Vec<[[u8; 3]; 256]>,
    /// The point ROIs of the `over` entries, in order.
    overlay: Vec<PointRoi>,
    overlay_records: Vec<std::sync::Arc<[u8]>>,
    selection_roi: Option<std::sync::Arc<[u8]>>,
}

/// Best-effort parse of the IJMetadata directory format. Returns `None` on any
/// structural inconsistency rather than guessing — callers fall back to
/// defaults in that case. See module docs for the honesty caveat here.
///
/// Extract ranges, LUTs, the active selection and overlay entries. The byte
/// counts delimit each entry independently of its geometry.
fn try_parse_ij_blocks(data: &[u8], byte_counts: &[u32]) -> Option<IjBlocks> {
    if byte_counts.is_empty() {
        return None;
    }
    let header_len = *byte_counts.first()? as usize;
    let header = data.get(..header_len)?;

    // The block opens with a 4-byte magic whose spelling encodes its byte order
    // — `IJIJ` big-endian (ImageJ/Java's native order), `JIJI` little-endian
    // (what tifffile writes into a little-endian TIFF). The rest of the header
    // is a sequence of 8-byte records: a 4-byte type code + a u32 count, all in
    // that same order (and for little-endian the type codes are byte-reversed,
    // e.g. `luts` → `stul`). Bounds match tifffile: 12 ≤ header ≤ 804, and the
    // records fill exactly `header_len - 4` bytes.
    let order = match header.get(..4)? {
        b"IJIJ" => ByteOrder::Big,
        b"JIJI" => ByteOrder::Little,
        _ => return None,
    };
    if !(12..=804).contains(&header_len) || !(header_len - 4).is_multiple_of(8) {
        return None;
    }
    let mut plan: Vec<([u8; 4], usize)> = Vec::new();
    for chunk in header[4..].as_chunks::<8>().0.iter() {
        let mut code = [0u8; 4];
        code.copy_from_slice(&chunk[0..4]);
        if order == ByteOrder::Little {
            code.reverse(); // undo tifffile's little-endian code reversal
        }
        if !code.iter().all(|b| b.is_ascii_graphic() || *b == b' ') {
            return None; // doesn't look like a real type code; bail out
        }
        let count = order.u32(&chunk[4..8]) as usize;
        plan.push((code, count));
    }

    let expanded: usize = plan.iter().map(|(_, n)| n).sum();
    if byte_counts.len() != 1 + expanded {
        return None; // doesn't match our assumed layout
    }

    let header_order = order; // used by the `rang` block decode below
    let mut cursor = header_len;
    let mut block_idx = 1; // byte_counts[0] was the header itself
    let mut ranges: Option<Vec<(f64, f64)>> = None;
    let mut luts: Vec<[[u8; 3]; 256]> = Vec::new();
    let mut overlay: Vec<PointRoi> = Vec::new();
    let mut overlay_records = Vec::new();
    let mut selection_roi = None;

    for (code, n) in plan {
        for _ in 0..n {
            let len = *byte_counts.get(block_idx)? as usize;
            let block = data.get(cursor..cursor + len)?;
            cursor += len;
            block_idx += 1;

            match &code {
                b"rang" => {
                    // n channel pairs of f64 (min, max), same endianness as the directory.
                    let mut parsed = Vec::new();
                    for pair in block.as_chunks::<16>().0.iter() {
                        let lo = header_order.f64_from(&pair[0..8]);
                        let hi = header_order.f64_from(&pair[8..16]);
                        parsed.push((lo, hi));
                    }
                    if !parsed.is_empty() {
                        ranges = Some(parsed);
                    }
                }
                b"luts"
                    // 768 bytes: 256 R, then 256 G, then 256 B (planar, not interleaved).
                    if block.len() == 768 => {
                        let mut lut = [[0u8; 3]; 256];
                        for i in 0..256 {
                            lut[i] = [block[i], block[256 + i], block[512 + i]];
                        }
                        luts.push(lut);
                    }
                // One `.roi` per entry, big-endian whatever the block's order.
                b"over" if block.starts_with(b"Iout") && block.len() >= 64 && block[6] != 10 => overlay_records.push(block.into()),
                b"over" => {
                    let points = point_rois_from_imagej(block);
                    if !points.is_empty() {
                        overlay_records.push(block.into());
                        overlay.extend(points);
                    }
                }
                b"roi " if block.starts_with(b"Iout") && block.len() >= 64 => selection_roi = Some(block.into()),
                _ => { /* info / labl / roi / plot: not needed for rendering */ }
            }
        }
    }

    if ranges.is_none()
        && luts.is_empty()
        && overlay.is_empty()
        && overlay_records.is_empty()
        && selection_roi.is_none()
    {
        return None;
    }
    if cursor != data.len() {
        // A correct parse should land exactly on the end of the buffer.
        // Landing short or overrunning means the directory was misinterpreted.
        return None;
    }
    Some(IjBlocks {
        ranges,
        luts,
        overlay,
        overlay_records,
        selection_roi,
    })
}

/// The private tags may accompany an ordinary TIFF or an OME description.
pub(super) fn read_regions(meta: &mut StackMeta, data: &[u8], counts: &[u32]) {
    if let Some(blocks) = try_parse_ij_blocks(data, counts) {
        meta.overlay = blocks.overlay;
        meta.overlay_records = blocks.overlay_records;
        meta.selection_roi = blocks.selection_roi;
    }
}

#[cfg(test)]
#[path = "imagej_tests.rs"]
mod tests;
