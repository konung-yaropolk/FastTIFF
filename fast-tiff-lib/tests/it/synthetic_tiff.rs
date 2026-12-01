//! Builds a tiny, real, byte-for-byte valid multi-IFD TIFF in memory —
//! 3 frames, ImageDescription metadata, and a synthetic IJMetadata blob —
//! then runs it through `TiffStack::open` and checks every value against
//! what we put in. This is the test that actually exercises offset
//! arithmetic, not just type-checking.
//! Runs in both feature configurations: each case writes a temp file (or reads
//! a fixture) and opens it through `common::open_tiff`, which maps the file
//! when `mmap` is on and reads its bytes through `TiffStack::from_bytes` when
//! it is off. These used to be gated off entirely without `mmap`, which cost
//! the wasm-shaped build every test here and said nothing about it.

use crate::common;
use common::open_tiff;

use crate::common::reads;
use fast_tiff_lib::units::{Display, File, Stored};
use fast_tiff_lib::Frame;
use std::io::Write;

/// Minimal stand-in for `tempfile::tempdir()` — avoids pulling in a
/// dev-dependency whose transitive deps require a newer toolchain than
/// what's available in some environments. Each call gets a unique path
/// under the OS temp dir; the file is left behind (harmless for tests).
fn unique_temp_path(name: &str) -> std::path::PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("FastTIFF_test_{nanos}_{name}"))
}

const TAG_IMAGE_WIDTH: u16 = 256;
const TAG_IMAGE_LENGTH: u16 = 257;
const TAG_BITS_PER_SAMPLE: u16 = 258;
const TAG_COMPRESSION: u16 = 259;
const TAG_PHOTOMETRIC: u16 = 262;
const TAG_IMAGE_DESCRIPTION: u16 = 270;
const TAG_STRIP_OFFSETS: u16 = 273;
const TAG_SAMPLES_PER_PIXEL: u16 = 277;
const TAG_ROWS_PER_STRIP: u16 = 278;
const TAG_STRIP_BYTE_COUNTS: u16 = 279;
const TAG_PLANAR_CONFIG: u16 = 284;
const TAG_COLOR_MAP: u16 = 320;
const TAG_SAMPLE_FORMAT: u16 = 339;
const TAG_IJ_METADATA_BYTE_COUNTS: u16 = 50838;
const TAG_IJ_METADATA: u16 = 50839;

type IfdEntrySpec = (u16, u16, u32, [u8; 4]); // tag, type, count, inline-or-offset value

fn short_val(v: u16) -> [u8; 4] {
    let mut b = [0u8; 4];
    b[0..2].copy_from_slice(&v.to_le_bytes());
    b
}
fn long_val(v: u32) -> [u8; 4] {
    v.to_le_bytes()
}

/// Builds: header, N raw pixel planes, then (description, ij_counts,
/// ij_metadata) "extra" blocks, then N IFDs chained together. Frame 0 gets
/// the ImageDescription + IJMetadata tags; frames 1..N don't (matching how
/// ImageJ writes hyperstacks — that metadata lives only on the first IFD).
fn build_synthetic_tiff(
    width: u32,
    height: u32,
    frame_pixels: &[Vec<u16>],
    description: &str,
    ij_metadata: Option<&[u8]>,
    ij_byte_counts: Option<&[u32]>,
) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // first-IFD offset patched later

    // --- pixel planes ---
    let mut strip_offsets = Vec::new();
    for pixels in frame_pixels {
        strip_offsets.push(buf.len() as u32);
        for &p in pixels {
            buf.extend_from_slice(&p.to_le_bytes());
        }
    }

    // --- extra data (description / IJ metadata) ---
    let desc_offset = buf.len() as u32;
    buf.extend_from_slice(description.as_bytes());
    buf.push(0); // null terminator
    let desc_len = description.len() as u32 + 1;

    let mut ij_counts_offset = 0u32;
    let mut ij_counts_len = 0u32;
    if let Some(counts) = ij_byte_counts {
        ij_counts_offset = buf.len() as u32;
        for c in counts {
            buf.extend_from_slice(&c.to_le_bytes());
        }
        ij_counts_len = counts.len() as u32;
    }

    let mut ij_meta_offset = 0u32;
    let mut ij_meta_len = 0u32;
    if let Some(data) = ij_metadata {
        ij_meta_offset = buf.len() as u32;
        buf.write_all(data).unwrap();
        ij_meta_len = data.len() as u32;
    }

    // --- IFDs ---
    let n = frame_pixels.len();
    let mut ifd_sizes = Vec::with_capacity(n);
    for i in 0..n {
        let mut entries = 9; // base tags
        if i == 0 {
            entries += 1; // ImageDescription
            if ij_metadata.is_some() {
                entries += 2; // IJMetadataByteCounts + IJMetadata
            }
        }
        ifd_sizes.push(2 + entries * 12 + 4);
    }
    let ifd_start: Vec<u32> = {
        let mut starts = Vec::with_capacity(n);
        let mut cursor = buf.len() as u32;
        for &sz in &ifd_sizes {
            starts.push(cursor);
            cursor += sz as u32;
        }
        starts
    };

    // patch first-IFD offset in header
    buf[4..8].copy_from_slice(&ifd_start[0].to_le_bytes());

    for i in 0..n {
        let mut entries: Vec<IfdEntrySpec> = vec![
            (TAG_IMAGE_WIDTH, 4, 1, long_val(width)),
            (TAG_IMAGE_LENGTH, 4, 1, long_val(height)),
            (TAG_BITS_PER_SAMPLE, 3, 1, short_val(16)),
            (TAG_COMPRESSION, 3, 1, short_val(1)),
            (TAG_PHOTOMETRIC, 3, 1, short_val(1)),
            (TAG_STRIP_OFFSETS, 4, 1, long_val(strip_offsets[i])),
            (TAG_SAMPLES_PER_PIXEL, 3, 1, short_val(1)),
            (TAG_ROWS_PER_STRIP, 4, 1, long_val(height)),
            (TAG_STRIP_BYTE_COUNTS, 4, 1, long_val(width * height * 2)),
        ];
        if i == 0 {
            entries.push((TAG_IMAGE_DESCRIPTION, 2, desc_len, long_val(desc_offset)));
            if ij_metadata.is_some() {
                entries.push((
                    TAG_IJ_METADATA_BYTE_COUNTS,
                    4,
                    ij_counts_len,
                    long_val(ij_counts_offset),
                ));
                entries.push((TAG_IJ_METADATA, 1, ij_meta_len, long_val(ij_meta_offset)));
            }
        }
        // TIFF spec requires entries sorted by ascending tag.
        entries.sort_by_key(|e| e.0);

        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, ftype, count, val) in &entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&ftype.to_le_bytes());
            buf.extend_from_slice(&count.to_le_bytes());
            buf.extend_from_slice(val);
        }
        let next = if i + 1 < n { ifd_start[i + 1] } else { 0 };
        buf.extend_from_slice(&next.to_le_bytes());
    }

    buf
}

/// Build a synthetic IJMetadata blob matching our best-effort assumed
/// format: an 8-byte-record big-endian directory, then a `rang` block
/// (2 channels x (min,max) f64 pairs), then 2 `luts` blocks (768 bytes each).
fn build_ij_metadata_blob(ranges: &[(f64, f64)], luts: &[[[u8; 3]; 256]]) -> (Vec<u8>, Vec<u32>) {
    let mut header = Vec::new();
    let mut byte_counts = Vec::new();

    let mut body = Vec::new();

    // "IJIJ" magic marks a big-endian directory (codes/counts big-endian); a
    // real ImageJ block always starts with it (or "JIJI" for little-endian).
    header.extend_from_slice(b"IJIJ");
    // directory: one "rang" record covering all channels, one "luts" record per channel
    header.extend_from_slice(b"rang");
    header.extend_from_slice(&1u32.to_be_bytes());
    header.extend_from_slice(b"luts");
    header.extend_from_slice(&(luts.len() as u32).to_be_bytes());

    byte_counts.push(header.len() as u32); // byte_counts[0] = header size

    // rang block
    let mut rang_block = Vec::new();
    for &(lo, hi) in ranges {
        rang_block.extend_from_slice(&lo.to_be_bytes());
        rang_block.extend_from_slice(&hi.to_be_bytes());
    }
    byte_counts.push(rang_block.len() as u32);
    body.extend_from_slice(&rang_block);

    // luts blocks (planar R,G,B x256)
    for lut in luts {
        let mut block = vec![0u8; 768];
        for i in 0..256 {
            block[i] = lut[i][0];
            block[256 + i] = lut[i][1];
            block[512 + i] = lut[i][2];
        }
        byte_counts.push(block.len() as u32);
        body.extend_from_slice(&block);
    }

    let mut full = header;
    full.extend_from_slice(&body);
    (full, byte_counts)
}

#[test]
fn opens_multi_frame_stack_and_reads_correct_pixels() {
    let width = 4;
    let height = 3;
    let frame0: Vec<u16> = (0..12).collect();
    let frame1: Vec<u16> = (100..112).collect();
    let frame2: Vec<u16> = (1000..1012).collect();

    let bytes = build_synthetic_tiff(
        width,
        height,
        &[frame0.clone(), frame1.clone(), frame2.clone()],
        "ImageJ=1.54f\nimages=3\nchannels=1\nslices=1\nframes=3\nmode=grayscale\nmin=0.0\nmax=4095.0\nunit=micron\nfinterval=0.25\n",
        None,
        None,
    );

    let path = unique_temp_path("synthetic.tif");
    std::fs::write(&path, &bytes).unwrap();

    let stack = open_tiff(&path).expect("should parse synthetic TIFF");

    assert_eq!(stack.frames.len(), 3, "should walk all 3 IFDs in the chain");
    assert_eq!(stack.meta.channels, 1);
    assert_eq!(stack.meta.slices, 1);
    assert_eq!(stack.meta.frames, 3);
    assert_eq!(stack.meta.unit.as_deref(), Some("micron"));
    assert_eq!(stack.meta.frame_interval_s, Some(0.25));
    assert_eq!(stack.meta.channel_display[0].range, Some((0.0, 4095.0)));

    for (i, expected) in [&frame0, &frame1, &frame2].into_iter().enumerate() {
        let frame = &stack.frames[i];
        assert_eq!(frame.width, width);
        assert_eq!(frame.height, height);
        let pixels = reads::plane(
            &Frame::new(&stack.data, frame, stack.byte_order),
            Display::default(),
            0,
        )
        .unwrap();
        assert_eq!(&*pixels, expected.as_slice(), "frame {i} pixel mismatch");
    }
}

#[test]
fn infers_frame_count_when_dimension_tags_absent() {
    // A bare N-page TIFF with no ImageJ ImageDescription at all should
    // still scrub correctly — frame count falls back to the IFD count.
    let width = 2;
    let height = 2;
    let frames: Vec<Vec<u16>> = (0..5).map(|f| vec![f as u16; 4]).collect();
    let bytes = build_synthetic_tiff(width, height, &frames, "", None, None);

    let path = unique_temp_path("plain.tif");
    std::fs::write(&path, &bytes).unwrap();

    let stack = open_tiff(&path).unwrap();
    assert_eq!(stack.frames.len(), 5);
    assert_eq!(stack.meta.frames, 5);
    assert_eq!(stack.meta.channels, 1);
}

#[test]
fn ignores_non_imagej_description_text() {
    // Some other software's free-form ImageDescription that happens to
    // contain text shaped like "key=value" — including a line that would,
    // if taken at face value, falsely claim 999 channels. Since it lacks
    // ImageJ's own "ImageJ=" signature, none of it should be trusted; the
    // frame count must still fall back to the real IFD count, exactly as
    // if there were no description at all.
    let width = 2;
    let height = 2;
    let frames: Vec<Vec<u16>> = (0..6).map(|f| vec![f as u16; 4]).collect();
    let description = "Acquired with SomeOtherScope v3.2\nchannels=999\nmin=12345\nexposure=100ms";
    let bytes = build_synthetic_tiff(width, height, &frames, description, None, None);

    let path = unique_temp_path("non_imagej.tif");
    std::fs::write(&path, &bytes).unwrap();

    let stack = open_tiff(&path).unwrap();
    assert_eq!(stack.frames.len(), 6);
    assert_eq!(
        stack.meta.channels, 1,
        "should not have picked up the fake channels=999"
    );
    assert_eq!(
        stack.meta.frames, 6,
        "should fall back to the real IFD count"
    );
    assert_eq!(
        stack.meta.channel_display[0].range, None,
        "should not have picked up the fake min=12345 with no matching max="
    );
}

#[test]
fn supplements_missing_range_and_luts_from_ij_metadata() {
    // The IJMetadata block (tags 50838/50839) is a supplementary fallback: it
    // fills in display info ImageDescription didn't provide. Here the
    // description declares 2 composite channels but no min=/max= and (as
    // always) no explicit LUTs, so the per-channel ranges and the custom white
    // LUTs from the binary block should both be picked up.
    let width = 2;
    let height = 2;
    let frame0 = vec![10u16, 20, 30, 40];

    // Distinctive constant-white LUTs so they can't coincide with any of the
    // default composite channel colors (channel 0's default is a red ramp).
    let white_lut = [[255u8; 3]; 256];
    let (ij_bytes, ij_counts) =
        build_ij_metadata_blob(&[(50.0, 500.0), (60.0, 600.0)], &[white_lut, white_lut]);

    let bytes = build_synthetic_tiff(
        width,
        height,
        &[frame0.clone(), frame0.clone()],
        "ImageJ=1.54f\nimages=2\nchannels=2\nslices=1\nframes=1\nmode=composite\n",
        Some(&ij_bytes),
        Some(&ij_counts),
    );

    let path = unique_temp_path("composite.tif");
    std::fs::write(&path, &bytes).unwrap();

    let stack = open_tiff(&path).unwrap();
    // ImageDescription had no min=/max=, so the binary ranges fill in.
    assert_eq!(stack.meta.channel_display[0].range, Some((50.0, 500.0)));
    assert_eq!(stack.meta.channel_display[1].range, Some((60.0, 600.0)));
    // ImageDescription carries no LUTs, so the custom white LUTs are applied.
    assert_eq!(stack.meta.channel_display[0].lut[128], [255, 255, 255]);
    assert_eq!(stack.meta.channel_display[1].lut[200], [255, 255, 255]);
}

#[test]
fn ij_metadata_does_not_override_an_explicit_range() {
    // When ImageDescription *does* specify min=/max=, the binary block must not
    // override it — IJMetadata only fills genuinely-missing values.
    let width = 2;
    let height = 2;
    let frame0 = vec![10u16, 20, 30, 40];

    let white_lut = [[255u8; 3]; 256];
    let (ij_bytes, ij_counts) =
        build_ij_metadata_blob(&[(50.0, 500.0), (60.0, 600.0)], &[white_lut, white_lut]);

    let bytes = build_synthetic_tiff(
        width,
        height,
        &[frame0.clone(), frame0.clone()],
        "ImageJ=1.54f\nimages=2\nchannels=2\nslices=1\nframes=1\nmode=composite\nmin=100.0\nmax=200.0\n",
        Some(&ij_bytes),
        Some(&ij_counts),
    );

    let path = unique_temp_path("composite_explicit_range.tif");
    std::fs::write(&path, &bytes).unwrap();

    let stack = open_tiff(&path).unwrap();
    // The explicit 270 window wins over the block's 50..500 / 60..600.
    assert_eq!(stack.meta.channel_display[0].range, Some((100.0, 200.0)));
    assert_eq!(stack.meta.channel_display[1].range, Some((100.0, 200.0)));
}

#[test]
fn rejects_stale_lut_block_with_mismatched_channel_count() {
    // The actual reported bug: a genuinely single-channel grayscale file
    // (channels=1 in ImageDescription) whose binary IJMetadata block still
    // contains LUT/range entries for 2 channels — e.g. left over from
    // before the file was reduced from a 2-channel acquisition down to 1.
    // Applying the first of those stale entries to channel 0 would silently
    // replace its correct grayscale LUT with red. The count mismatch
    // (2 LUTs found, but only 1 channel) must be detected and the whole
    // binary block ignored, falling back to the default grayscale LUT.
    let width = 2;
    let height = 2;
    let frame0 = vec![10u16, 20, 30, 40];

    let mut stale_red_lut = [[0u8; 3]; 256];
    let mut stale_green_lut = [[0u8; 3]; 256];
    for i in 0..256 {
        stale_red_lut[i] = [i as u8, 0, 0];
        stale_green_lut[i] = [0, i as u8, 0];
    }
    let (ij_bytes, ij_counts) = build_ij_metadata_blob(
        &[(50.0, 500.0), (60.0, 600.0)],
        &[stale_red_lut, stale_green_lut],
    );

    let bytes = build_synthetic_tiff(
        width,
        height,
        std::slice::from_ref(&frame0),
        "ImageJ=1.54f\nimages=1\nchannels=1\nslices=1\nframes=1\nmode=grayscale\n",
        Some(&ij_bytes),
        Some(&ij_counts),
    );

    let path = unique_temp_path("stale_lut.tif");
    std::fs::write(&path, &bytes).unwrap();

    let stack = open_tiff(&path).unwrap();
    assert_eq!(stack.meta.channels, 1);
    // Default grayscale LUT: identity ramp, not the stale red.
    assert_eq!(stack.meta.channel_display[0].lut[128], [128, 128, 128]);
    assert_eq!(stack.meta.channel_display[0].range, None);
}

/// Builds a single-IFD TIFF with a ColorMap (tag 320) — the palette/LUT.
/// `pixel_bytes` is the raw little-endian sample data (`bits`-wide samples, or
/// packed nibbles for 4-bit), `photometric` selects palette (3) vs grayscale
/// (1), `sample_format` is the TIFF SampleFormat (1 unsigned, 2 signed, 3
/// float). The ColorMap holds `2^bits` entries for a palette and 256 for a
/// grayscale display LUT — how ImageJ stores each. Covers 4/8-bit palettes and
/// 16/32-bit grayscale-with-LUT across signed/unsigned/float.
fn build_colormap_tiff(
    width: u32,
    height: u32,
    pixel_bytes: &[u8],
    bits: u16,
    photometric: u16,
    sample_format: u16,
    colors: &[(u8, u8, u8); 256],
) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // first-IFD offset, patched below

    let strip_offset = buf.len() as u32;
    buf.extend_from_slice(pixel_bytes);
    let strip_len = pixel_bytes.len() as u32;

    // ColorMap: 3 * N SHORTs (all reds, greens, blues), each scaled to 16-bit
    // (`v << 8 | v`) as the spec expects. N = 2^bits for a palette, 256 for a
    // grayscale display LUT.
    let cm_entries: usize = if photometric == 3 {
        1usize << bits.min(8)
    } else {
        256
    };
    let colormap_offset = buf.len() as u32;
    let up16 = |v: u8| ((v as u16) << 8) | v as u16;
    for chan in 0..3 {
        for &(r, g, b) in &colors[..cm_entries] {
            let v = [r, g, b][chan];
            buf.extend_from_slice(&up16(v).to_le_bytes());
        }
    }

    let ifd_offset = buf.len() as u32;
    buf[4..8].copy_from_slice(&ifd_offset.to_le_bytes());

    let mut entries: Vec<IfdEntrySpec> = vec![
        (TAG_IMAGE_WIDTH, 4, 1, long_val(width)),
        (TAG_IMAGE_LENGTH, 4, 1, long_val(height)),
        (TAG_BITS_PER_SAMPLE, 3, 1, short_val(bits)),
        (TAG_COMPRESSION, 3, 1, short_val(1)),
        (TAG_PHOTOMETRIC, 3, 1, short_val(photometric)),
        (TAG_STRIP_OFFSETS, 4, 1, long_val(strip_offset)),
        (TAG_SAMPLES_PER_PIXEL, 3, 1, short_val(1)),
        (TAG_ROWS_PER_STRIP, 4, 1, long_val(height)),
        (TAG_STRIP_BYTE_COUNTS, 4, 1, long_val(strip_len)),
        (
            TAG_COLOR_MAP,
            3,
            (3 * cm_entries) as u32,
            long_val(colormap_offset),
        ),
        (TAG_SAMPLE_FORMAT, 3, 1, short_val(sample_format)),
    ];
    entries.sort_by_key(|e| e.0);

    buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (tag, ftype, count, val) in &entries {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&ftype.to_le_bytes());
        buf.extend_from_slice(&count.to_le_bytes());
        buf.extend_from_slice(val);
    }
    buf.extend_from_slice(&0u32.to_le_bytes()); // no next IFD
    buf
}

#[test]
fn palette_tiff_installs_colormap_as_channel_lut() {
    // A 3-color palette: index 0=red, 1=green, 2=blue, rest black.
    let mut colors = [(0u8, 0u8, 0u8); 256];
    colors[0] = (255, 0, 0);
    colors[1] = (0, 255, 0);
    colors[2] = (0, 0, 255);
    let indices: Vec<u8> = vec![0, 1, 2, 0]; // 2x2
    let bytes = build_colormap_tiff(2, 2, &indices, 8, 3, 1, &colors);
    let path = unique_temp_path("palette.tif");
    std::fs::write(&path, &bytes).unwrap();

    let stack = open_tiff(&path).expect("palette TIFF should open");
    let frame = &stack.frames[0];
    assert_eq!(frame.photometric, 3);
    assert!(frame.is_palette(), "frame should be detected as palette");

    // The ColorMap became the single channel's display LUT, marked explicit so
    // the viewer keeps it instead of showing raw gray indices.
    assert_eq!(stack.meta.channels, 1);
    assert!(
        stack.meta.has_explicit_luts,
        "palette colors are explicit LUTs"
    );
    let lut = &stack.meta.channel_display[0].lut;
    assert_eq!(lut[0], [255, 0, 0], "index 0 -> red");
    assert_eq!(lut[1], [0, 255, 0], "index 1 -> green");
    assert_eq!(lut[2], [0, 0, 255], "index 2 -> blue");

    // The pixels themselves still decode as the raw indices (the LUT maps them
    // to color on the GPU, not on decode).
    let px = reads::stored_frame(
        &Frame::new(&stack.data, frame, stack.byte_order),
        stack.byte_order,
    )
    .unwrap();
    assert_eq!(&*px, &[0, 1, 2, 0]);
}

/// The case behind the bug report: ImageJ attaches a 256-entry ColorMap to a
/// **16-bit grayscale** image (photometric=1) as a display LUT. The reader must
/// install it as the channel LUT — otherwise the viewer shows raw grays — but
/// *not* treat it as a true palette (the pixel is an intensity, not an index).
#[test]
fn colormap_on_16bit_grayscale_becomes_display_lut() {
    let mut colors = [(0u8, 0u8, 0u8); 256];
    colors[64] = (128, 0, 200); // a distinctly colored entry
    colors[200] = (255, 210, 0);
    // 2x2 of arbitrary 16-bit intensities (little-endian).
    let pixels: Vec<u8> = [10u16, 4000, 30000, 65535]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let bytes = build_colormap_tiff(2, 2, &pixels, 16, 1, 1, &colors);
    let path = unique_temp_path("lut16.tif");
    std::fs::write(&path, &bytes).unwrap();

    let stack = open_tiff(&path).expect("16-bit LUT TIFF should open");
    let frame = &stack.frames[0];
    assert_eq!(frame.photometric, 1);
    assert_eq!(frame.bits_per_sample, 16);
    assert!(
        !frame.is_palette(),
        "photometric=1 16-bit is NOT a true palette"
    );

    // The ColorMap is installed as the channel's display LUT and flagged
    // explicit, so the viewer colorizes instead of showing gray.
    assert!(
        stack.meta.has_explicit_luts,
        "colored ColorMap must be explicit"
    );
    let lut = &stack.meta.channel_display[0].lut;
    assert_eq!(lut[64], [128, 0, 200]);
    assert_eq!(lut[200], [255, 210, 0]);
}

/// The ColorMap-as-display-LUT logic is sample-format-agnostic: signed-integer
/// and float grayscale images get the LUT installed and decode fine, just like
/// unsigned. (Unsigned 16-bit is covered above; here signed 16-bit and 32-bit
/// float.)
#[test]
fn colormap_applies_to_signed_and_float() {
    let mut colors = [(0u8, 0u8, 0u8); 256];
    colors[100] = (10, 150, 240);

    // Signed 16-bit (SampleFormat=2).
    let signed: Vec<u8> = [-30000i16, -1, 1, 30000]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let path = unique_temp_path("lut_i16.tif");
    std::fs::write(&path, build_colormap_tiff(2, 2, &signed, 16, 1, 2, &colors)).unwrap();
    let stack = open_tiff(&path).unwrap();
    assert_eq!(
        stack.frames[0].sample_format,
        fast_tiff_lib::SampleFormat::SignedInt
    );
    assert!(stack.meta.has_explicit_luts);
    assert_eq!(stack.meta.channel_display[0].lut[100], [10, 150, 240]);
    // Decodes without error (signed → display space); just check it runs.
    reads::plane(&stack.frame(0).unwrap(), Display::default(), 0).unwrap();

    // 32-bit float (SampleFormat=3).
    let floats: Vec<u8> = [0.0f32, 42.5, 100.0, 255.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let path = unique_temp_path("lut_f32.tif");
    std::fs::write(&path, build_colormap_tiff(2, 2, &floats, 32, 1, 3, &colors)).unwrap();
    let stack = open_tiff(&path).unwrap();
    assert_eq!(
        stack.frames[0].sample_format,
        fast_tiff_lib::SampleFormat::Float
    );
    assert!(stack.meta.has_explicit_luts);
    assert_eq!(stack.meta.channel_display[0].lut[100], [10, 150, 240]);
    let got = reads::plane(&stack.frame(0).unwrap(), File, 0).unwrap();
    assert_eq!(&*got, &[0.0, 42.5, 100.0, 255.0]);
}

/// A **4-bit palette** (photometric=3, BitsPerSample=4): two indices packed per
/// byte (high nibble first), indexing a 16-entry ColorMap. The reader must
/// unpack the nibbles to one index byte per pixel and install the 16-color map
/// as the LUT (entries at slots 0..16).
#[test]
fn four_bit_palette_unpacks_and_colors() {
    let mut colors = [(0u8, 0u8, 0u8); 256];
    colors[0] = (255, 0, 0);
    colors[1] = (0, 255, 0);
    colors[7] = (0, 0, 255);
    // 4x2 indices 0..7, packed high-nibble-first: [0,1][2,3] / [4,5][6,7].
    let packed = vec![0x01u8, 0x23, 0x45, 0x67];
    let path = unique_temp_path("palette4.tif");
    std::fs::write(&path, build_colormap_tiff(4, 2, &packed, 4, 3, 1, &colors)).unwrap();

    let stack = open_tiff(&path).expect("4-bit palette should open");
    let frame = &stack.frames[0];
    assert_eq!(frame.bits_per_sample, 4);
    assert!(frame.is_palette(), "4-bit photometric=3 is a palette");
    assert!(stack.meta.has_explicit_luts);

    // The 16 colors land at LUT slots 0..16.
    let lut = &stack.meta.channel_display[0].lut;
    assert_eq!(lut[0], [255, 0, 0]);
    assert_eq!(lut[1], [0, 255, 0]);
    assert_eq!(lut[7], [0, 0, 255]);

    // Pixels unpack to the raw indices, one byte each.
    let px = reads::stored_frame(
        &Frame::new(&stack.data, frame, stack.byte_order),
        stack.byte_order,
    )
    .unwrap();
    assert_eq!(&*px, &[0, 1, 2, 3, 4, 5, 6, 7]);
}

fn build_rgb8_tiff(width: u32, height: u32, pixels: &[(u8, u8, u8)]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // first-IFD offset, patched below

    let strip_offset = buf.len() as u32;
    for &(r, g, b) in pixels {
        buf.extend_from_slice(&[r, g, b]);
    }
    let strip_len = (pixels.len() * 3) as u32;

    // BitsPerSample is a 3-element array (8,8,8) — too big for the 4-byte
    // inline value field, so it lives at its own offset.
    let bits_offset = buf.len() as u32;
    for _ in 0..3 {
        buf.extend_from_slice(&8u16.to_le_bytes());
    }

    let ifd_offset = buf.len() as u32;
    buf[4..8].copy_from_slice(&ifd_offset.to_le_bytes());

    let mut entries: Vec<IfdEntrySpec> = vec![
        (TAG_IMAGE_WIDTH, 4, 1, long_val(width)),
        (TAG_IMAGE_LENGTH, 4, 1, long_val(height)),
        (TAG_BITS_PER_SAMPLE, 3, 3, long_val(bits_offset)),
        (TAG_COMPRESSION, 3, 1, short_val(1)),
        (TAG_PHOTOMETRIC, 3, 1, short_val(2)), // RGB
        (TAG_STRIP_OFFSETS, 4, 1, long_val(strip_offset)),
        (TAG_SAMPLES_PER_PIXEL, 3, 1, short_val(3)),
        (TAG_ROWS_PER_STRIP, 4, 1, long_val(height)),
        (TAG_STRIP_BYTE_COUNTS, 4, 1, long_val(strip_len)),
        (TAG_PLANAR_CONFIG, 3, 1, short_val(1)), // chunky
    ];
    entries.sort_by_key(|e| e.0);

    buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (tag, ftype, count, val) in &entries {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&ftype.to_le_bytes());
        buf.extend_from_slice(&count.to_le_bytes());
        buf.extend_from_slice(val);
    }
    buf.extend_from_slice(&0u32.to_le_bytes()); // no next IFD
    buf
}

#[test]
fn opens_rgb8_tiff_and_deinterleaves_planes() {
    let pixels = [(10u8, 20, 30), (40, 50, 60), (70, 80, 90), (100, 110, 120)];
    let bytes = build_rgb8_tiff(2, 2, &pixels);
    let path = unique_temp_path("rgb8.tif");
    std::fs::write(&path, &bytes).unwrap();

    let stack = open_tiff(&path).expect("should parse RGB8 TIFF");
    let frame = &stack.frames[0];
    assert_eq!(frame.samples_per_pixel, 3);
    assert_eq!(frame.photometric, 2);
    assert_eq!(frame.bits_per_sample, 8);
    assert!(frame.is_rgb(), "frame should be detected as chunky RGB");

    let up = |b: u8| ((b as u16) << 8) | b as u16;
    let red = reads::plane(
        &Frame::new(&stack.data, frame, stack.byte_order),
        Display::default(),
        0,
    )
    .unwrap();
    let blue = reads::plane(
        &Frame::new(&stack.data, frame, stack.byte_order),
        Display::default(),
        2,
    )
    .unwrap();
    assert_eq!(red, vec![up(10), up(40), up(70), up(100)]);
    assert_eq!(blue, vec![up(30), up(60), up(90), up(120)]);
}

/// Builds a single-IFD **planar** TIFF (PlanarConfiguration=2): each sample
/// plane stored whole, one after another, and each plane split into its own
/// strips of `rows_per_strip` rows. This is what `tifffile.imwrite` emits for a
/// `(3|4, H, W)` array — it labels such an array RGB with separate component
/// planes — and what libtiff writes under `PLANARCONFIG_SEPARATE`.
///
/// `planes` holds each plane's raw little-endian sample bytes. Assumes 3+
/// samples, so the per-sample BitsPerSample/SampleFormat arrays never fit the
/// inline value field and always live at their own offset.
fn build_planar_tiff(
    width: u32,
    height: u32,
    bits: u16,
    sample_format: u16,
    planes: &[Vec<u8>],
    rows_per_strip: u32,
) -> Vec<u8> {
    let spp = planes.len() as u16;
    let row_bytes = width * (bits as u32 / 8);

    let mut buf = Vec::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // first-IFD offset, patched below

    // --- pixel data: one whole plane after another, each strip-split ---
    let mut strip_offsets = Vec::new();
    let mut strip_counts = Vec::new();
    for plane in planes {
        let mut row = 0u32;
        while row < height {
            let rows = rows_per_strip.min(height - row);
            let (start, len) = ((row * row_bytes) as usize, (rows * row_bytes) as usize);
            strip_offsets.push(buf.len() as u32);
            strip_counts.push(len as u32);
            buf.extend_from_slice(&plane[start..start + len]);
            row += rows;
        }
    }

    let bits_offset = buf.len() as u32;
    for _ in 0..spp {
        buf.extend_from_slice(&bits.to_le_bytes());
    }
    let format_offset = buf.len() as u32;
    for _ in 0..spp {
        buf.extend_from_slice(&sample_format.to_le_bytes());
    }
    let offsets_offset = buf.len() as u32;
    for &o in &strip_offsets {
        buf.extend_from_slice(&o.to_le_bytes());
    }
    let counts_offset = buf.len() as u32;
    for &c in &strip_counts {
        buf.extend_from_slice(&c.to_le_bytes());
    }

    let ifd_offset = buf.len() as u32;
    buf[4..8].copy_from_slice(&ifd_offset.to_le_bytes());

    // A one-strip array fits inline; anything longer is referenced by offset.
    let n_strips = strip_offsets.len() as u32;
    let inline_or = |values: &[u32], offset: u32| {
        if values.len() == 1 {
            long_val(values[0])
        } else {
            long_val(offset)
        }
    };

    let mut entries: Vec<IfdEntrySpec> = vec![
        (TAG_IMAGE_WIDTH, 4, 1, long_val(width)),
        (TAG_IMAGE_LENGTH, 4, 1, long_val(height)),
        (TAG_BITS_PER_SAMPLE, 3, spp as u32, long_val(bits_offset)),
        (TAG_COMPRESSION, 3, 1, short_val(1)),
        (TAG_PHOTOMETRIC, 3, 1, short_val(2)), // RGB
        (
            TAG_STRIP_OFFSETS,
            4,
            n_strips,
            inline_or(&strip_offsets, offsets_offset),
        ),
        (TAG_SAMPLES_PER_PIXEL, 3, 1, short_val(spp)),
        (TAG_ROWS_PER_STRIP, 4, 1, long_val(rows_per_strip)),
        (
            TAG_STRIP_BYTE_COUNTS,
            4,
            n_strips,
            inline_or(&strip_counts, counts_offset),
        ),
        (TAG_PLANAR_CONFIG, 3, 1, short_val(2)), // separate sample planes
        (TAG_SAMPLE_FORMAT, 3, spp as u32, long_val(format_offset)),
    ];
    entries.sort_by_key(|e| e.0);

    buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (tag, ftype, count, val) in &entries {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&ftype.to_le_bytes());
        buf.extend_from_slice(&count.to_le_bytes());
        buf.extend_from_slice(val);
    }
    buf.extend_from_slice(&0u32.to_le_bytes()); // no next IFD
    buf
}

/// A planar file must decode to exactly the same planes as the chunky file
/// holding the same pixels — the interleaving is the only difference. Run at
/// one strip per plane and at one strip per *row*, since planar splits strips
/// per plane (StripsPerImage x SamplesPerPixel of them) rather than per image.
#[test]
fn planar_rgb8_decodes_same_planes_as_chunky() {
    let pixels = [(10u8, 20, 30), (40, 50, 60), (70, 80, 90), (100, 110, 120)];
    let (w, h) = (2u32, 2u32);
    let planes: Vec<Vec<u8>> = (0..3)
        .map(|p| pixels.iter().map(|px| [px.0, px.1, px.2][p]).collect())
        .collect();

    let chunky = open_tiff({
        let path = unique_temp_path("chunky_rgb8.tif");
        std::fs::write(&path, build_rgb8_tiff(w, h, &pixels)).unwrap();
        path
    })
    .expect("chunky RGB8 should parse");

    for rows_per_strip in [h, 1] {
        let path = unique_temp_path(&format!("planar_rgb8_rps{rows_per_strip}.tif"));
        // sample_format 1 = unsigned integer, matching the chunky builder.
        std::fs::write(
            &path,
            build_planar_tiff(w, h, 8, 1, &planes, rows_per_strip),
        )
        .unwrap();
        let stack = open_tiff(&path).expect("planar RGB8 should parse");

        let frame = &stack.frames[0];
        assert_eq!(frame.samples_per_pixel, 3);
        assert_eq!(frame.planar_config, 2);
        assert!(frame.is_planar(), "frame should be detected as planar");
        assert!(frame.is_rgb(), "planar RGB is still RGB");
        assert_eq!(
            frame.strip_offsets.len(),
            3 * h.div_ceil(rows_per_strip) as usize
        );

        let cf = &chunky.frames[0];
        for p in 0..3 {
            let got = reads::plane(
                &Frame::new(&stack.data, frame, stack.byte_order),
                Display::default(),
                p,
            )
            .unwrap();
            let want = reads::plane(
                &Frame::new(&chunky.data, cf, chunky.byte_order),
                Display::default(),
                p,
            )
            .unwrap();
            assert_eq!(got, want, "u16 plane {p} @ {rows_per_strip} rows/strip");

            let got8 = reads::plane(
                &Frame::new(&stack.data, frame, stack.byte_order),
                Stored(stack.byte_order),
                p,
            )
            .unwrap();
            let want8 = reads::plane(
                &Frame::new(&chunky.data, cf, chunky.byte_order),
                Stored(chunky.byte_order),
                p,
            )
            .unwrap();
            assert_eq!(got8, want8, "u8 plane {p} @ {rows_per_strip} rows/strip");
        }
        // The single-pass all-planes reader must agree with the per-plane one.
        let all = reads::all(
            &Frame::new(&stack.data, frame, stack.byte_order),
            Display::default(),
        )
        .unwrap();
        assert_eq!(all.len(), 3);
        for (p, plane) in all.iter().enumerate() {
            assert_eq!(
                *plane,
                reads::plane(
                    &Frame::new(&stack.data, frame, stack.byte_order),
                    Display::default(),
                    p
                )
                .unwrap()
            );
        }
    }
}

/// The other half of what `gen_sample_tiff.py` produces: a `(4, H, W)` float64
/// array, which `tifffile` writes as a 4-sample planar frame (RGB + one extra
/// sample). Every plane must come back with its own values, not the first one's.
#[test]
fn opens_planar_float64_tiff() {
    let (w, h) = (2u32, 2u32);
    let values: Vec<Vec<f64>> = (0..4)
        .map(|p| (0..4).map(|i| p as f64 * 10.0 + i as f64 * 0.5).collect())
        .collect();
    let planes: Vec<Vec<u8>> = values
        .iter()
        .map(|plane| plane.iter().flat_map(|v| v.to_le_bytes()).collect())
        .collect();

    let path = unique_temp_path("planar_f64.tif");
    // sample_format 3 = IEEE float.
    std::fs::write(&path, build_planar_tiff(w, h, 64, 3, &planes, h)).unwrap();
    let stack = open_tiff(&path).expect("planar float64 should parse");

    let frame = &stack.frames[0];
    assert_eq!(frame.samples_per_pixel, 4);
    assert_eq!(frame.bits_per_sample, 64);
    assert_eq!(frame.sample_format, fast_tiff_lib::SampleFormat::Float);

    for (p, want) in values.iter().enumerate() {
        let got = reads::plane(&Frame::new(&stack.data, frame, stack.byte_order), File, p).unwrap();
        let want: Vec<f32> = want.iter().map(|&v| v as f32).collect();
        assert_eq!(got, want, "plane {p}");
    }
}

/// Builds a chained multi-IFD 16-bit grayscale TIFF with one frame per `(w, h)`
/// in `dims` — used to exercise the uniform-size validation with deliberately
/// mismatched frames (e.g. a pyramidal stack). Pixel data is just zeros.
fn build_multi_size_tiff(dims: &[(u32, u32)]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // first-IFD offset, patched below

    let mut strip_offsets = Vec::new();
    for &(w, h) in dims {
        strip_offsets.push(buf.len() as u32);
        buf.extend(std::iter::repeat_n(0u8, (w * h * 2) as usize));
    }

    let n = dims.len();
    let ifd_size = 2 + 9 * 12 + 4; // entry count + 9 entries + next-offset
    let ifd_start: Vec<u32> = {
        let mut starts = Vec::new();
        let mut cursor = buf.len() as u32;
        for _ in 0..n {
            starts.push(cursor);
            cursor += ifd_size as u32;
        }
        starts
    };
    buf[4..8].copy_from_slice(&ifd_start[0].to_le_bytes());

    for i in 0..n {
        let (w, h) = dims[i];
        let mut entries: Vec<IfdEntrySpec> = vec![
            (TAG_IMAGE_WIDTH, 4, 1, long_val(w)),
            (TAG_IMAGE_LENGTH, 4, 1, long_val(h)),
            (TAG_BITS_PER_SAMPLE, 3, 1, short_val(16)),
            (TAG_COMPRESSION, 3, 1, short_val(1)),
            (TAG_PHOTOMETRIC, 3, 1, short_val(1)),
            (TAG_STRIP_OFFSETS, 4, 1, long_val(strip_offsets[i])),
            (TAG_SAMPLES_PER_PIXEL, 3, 1, short_val(1)),
            (TAG_ROWS_PER_STRIP, 4, 1, long_val(h)),
            (TAG_STRIP_BYTE_COUNTS, 4, 1, long_val(w * h * 2)),
        ];
        entries.sort_by_key(|e| e.0);
        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, ftype, count, val) in &entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&ftype.to_le_bytes());
            buf.extend_from_slice(&count.to_le_bytes());
            buf.extend_from_slice(val);
        }
        let next = if i + 1 < n { ifd_start[i + 1] } else { 0 };
        buf.extend_from_slice(&next.to_le_bytes());
    }
    buf
}

#[test]
fn rejects_non_uniform_frame_sizes() {
    // Frame 0 is 2x2, frame 1 is 3x3 — a pyramidal / mixed-size stack that
    // can't go into one fixed-size texture. Must fail to open with a clear
    // error rather than silently mis-rendering the odd frame.
    let bytes = build_multi_size_tiff(&[(2, 2), (3, 3)]);
    let path = unique_temp_path("mismatched.tif");
    std::fs::write(&path, &bytes).unwrap();

    match open_tiff(&path) {
        Ok(_) => panic!("mismatched frame sizes should fail to open"),
        Err(e) => {
            let msg = format!("{e:#}");
            assert!(msg.contains("not uniform"), "unexpected error: {msg}");
        }
    }
}

#[test]
fn accepts_uniform_frame_sizes() {
    // The same builder with consistent dimensions opens fine (guards against
    // the uniform-size check being too strict).
    let bytes = build_multi_size_tiff(&[(4, 3), (4, 3), (4, 3)]);
    let path = unique_temp_path("uniform.tif");
    std::fs::write(&path, &bytes).unwrap();

    let stack = open_tiff(&path).expect("uniform frames should open");
    assert_eq!(stack.frames.len(), 3);
}
