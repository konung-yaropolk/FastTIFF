//! A plugin's reads of a real stack in the stack's own type, against what it
//! read before there was such a read: the `f32` read, narrowed to the type.

use super::*;
use crate::batch_oracle_tests::{every_file, VIEW};
use fasttiff_plugin_api::{HostContextExt, ImageResult, NativeBuf, PlaneData};
use std::path::{Path, PathBuf};

fn host_of(doc: &Document) -> StackHost {
    StackHost::new(doc, describe_view(doc, 0, false, VIEW))
}

/// A plane's bytes, as a plugin pushing it hands them over.
fn bytes_of(plane: PlaneRef<'_>) -> Vec<u8> {
    match plane {
        PlaneRef::U8(s) => s.to_vec(),
        PlaneRef::U16(s) => bytemuck::cast_slice(s).to_vec(),
        PlaneRef::F32(s) => bytemuck::cast_slice(s).to_vec(),
        PlaneRef::U32(s) => bytemuck::cast_slice(s).to_vec(),
        PlaneRef::F64(s) => bytemuck::cast_slice(s).to_vec(),
    }
}

/// `values` stored as `ty` the way a tool keeping the type stores what it
/// read in the file's units: narrowed, through the contract's one narrowing,
/// from `f32` or, for the wide types, from `f64`.
fn narrowed(ty: PixelType, values: Values<'_>) -> Vec<u8> {
    let n = match values {
        Values::F32(v) => v.len(),
        Values::F64(v) => v.len(),
    };
    let (mut a, mut b, mut c) = (vec![0u8; n], vec![0u16; n], vec![0f32; n]);
    let (mut d, mut e) = (vec![0u32; n], vec![0f64; n]);
    let mut out = match ty {
        PixelType::U8 => NativeMut::U8(&mut a),
        PixelType::U16 | PixelType::I16 => NativeMut::U16(&mut b),
        PixelType::F32 => NativeMut::F32(&mut c),
        PixelType::U32 | PixelType::I32 => NativeMut::U32(&mut d),
        PixelType::F64 => NativeMut::F64(&mut e),
    };
    match values {
        Values::F32(v) => out.narrow_from(ty, v).unwrap(),
        Values::F64(v) => out.narrow_from_f64(ty, v).unwrap(),
    }
    bytes_of(out.as_plane_ref())
}

/// A plane in the file's units, as one of the two reads gives it.
#[derive(Clone, Copy)]
enum Values<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

/// Whether `ty` is one of the types `f32` cannot hold every value of, which
/// a host without a native read gives from its `f64` read.
fn is_wide(ty: PixelType) -> bool {
    matches!(ty, PixelType::U32 | PixelType::I32 | PixelType::F64)
}

/// One read's bytes, or `None` where it failed.
type Read = Option<Vec<u8>>;

/// For a plane of a frame of doubles, its samples as the file stores them,
/// in this machine's byte order: what a native read of an `F64` stack must
/// give for it, read through another path than the `FileF64` one that read
/// and the `f64` read share — so that comparing those two would compare a
/// read with itself. `None` for a plane of any other frame.
fn stored_doubles(host: &mut StackHost, p: Plane) -> Option<Read> {
    let (ifd, sample) = host.locate(p).ok()?;
    let frame = host.tiff.frame(ifd).ok()?;
    let depth = (frame.info().bits_per_sample, frame.info().sample_format);
    if depth != (64, SampleFormat::Float) {
        return None;
    }
    let mut bytes = vec![0u8; host.image.plane_len() * 8];
    let read = frame.read_into(
        Stored(ByteOrder::host()),
        sample,
        &mut [&mut bytes[..]],
        &mut host.scratch,
    );
    Some(read.ok().map(|_| bytes))
}

/// Every plane of `doc` (the first 64), as `(plane, native, narrowed)`: the
/// plane read in the stack's type, and read in the file's units — as `f32`,
/// or as `f64` for the wide types, as the contract says a host without the
/// native read gives them — and narrowed to it. The native read is made into
/// a fresh buffer and into one the reads before left dirty, which must agree.
/// A plane of doubles in an `F64` stack is held to its stored samples
/// instead ([`stored_doubles`]): narrowing an `f64` read to `F64` is a copy
/// of the very read the native one makes.
fn native_and_narrowed(
    name: &str,
    doc: &Document,
    doubles: &mut usize,
) -> Vec<(Plane, Read, Read)> {
    let mut host = host_of(doc);
    let image = host.image();
    let mut dirty = NativeBuf::new();
    let mut values = Vec::new();
    let mut values64 = Vec::new();
    let mut out = Vec::new();
    'planes: for t in 0..image.frames {
        for z in 0..image.slices {
            for c in 0..image.channels {
                if out.len() >= 64 {
                    break 'planes;
                }
                let p = Plane::new(c, z, t);
                let native = host
                    .read_plane_native_buf(p, &mut NativeBuf::new())
                    .ok()
                    .map(bytes_of);
                let again = host.read_plane_native_buf(p, &mut dirty).ok().map(bytes_of);
                assert!(
                    native == again,
                    "{name} {p:?}: a dirty buffer reads differently"
                );
                let stored = match image.pixel_type {
                    PixelType::F64 => stored_doubles(&mut host, p),
                    _ => None,
                };
                let want = if let Some(stored) = stored {
                    *doubles += 1;
                    stored
                } else if is_wide(image.pixel_type) {
                    host.read_plane_f64(p, &mut values64)
                        .ok()
                        .map(|()| narrowed(image.pixel_type, Values::F64(&values64)))
                } else {
                    host.read_plane_f32(p, &mut values)
                        .ok()
                        .map(|()| narrowed(image.pixel_type, Values::F32(&values)))
                };
                out.push((p, native, want));
            }
        }
    }
    out
}

/// On every file the other plugin-read oracles read — the fixtures, the fuzz
/// seeds and regressions, and the synthetic matrix of depths, signs, channel
/// counts, RGB chunky and planar, strips and codecs — a plane read in the
/// stack's own type is the plane read in the file's units and narrowed to
/// it, bit for bit, or both reads fail: as `f32` for the types `f32` holds,
/// as `f64` for 32-bit integers and doubles. So a tool that moves onto the
/// native read keeps its results byte for byte, whatever the file.
///
/// The narrowing is exact wherever the frame is stored in the reported type,
/// which is the case the native read writes straight from the file; the
/// frames it narrows itself are exactly the ones the file's units were
/// narrowed from. A frame of doubles is held to its stored samples rather
/// than to its `f64` read, which is the native read's own.
#[test]
fn a_native_read_is_the_file_units_read_narrowed_on_every_file() {
    let files = every_file();
    assert!(files.len() > 200, "only {} files", files.len());
    let mut read = std::collections::BTreeMap::<String, usize>::new();
    let mut doubles = 0;
    for (name, bytes) in files {
        let Ok(doc) = Document::from_bytes(bytes, PathBuf::from(&name), false) else {
            continue;
        };
        let ty = host_of(&doc).image().pixel_type;
        for (p, native, want) in native_and_narrowed(&name, &doc, &mut doubles) {
            assert!(
                native == want,
                "{name} {p:?} ({ty:?}): native {} where f32 narrowed is {}",
                native
                    .as_ref()
                    .map_or("refused".into(), |v| format!("{v:02x?}")),
                want.as_ref()
                    .map_or("refused".into(), |v| format!("{v:02x?}")),
            );
            if native.is_some() {
                *read.entry(format!("{ty:?}")).or_default() += 1;
            }
        }
    }
    // Not vacuous: every type was read, many times over; the wide ones, of
    // which there are fewer files, at least twice.
    for (ty, least) in [
        ("U8", 50),
        ("U16", 50),
        ("I16", 50),
        ("F32", 50),
        ("U32", 50),
        ("I32", 1),
        ("F64", 3),
    ] {
        assert!(
            read.get(ty).is_some_and(|&n| n > least),
            "too few {ty} planes read: {read:?}"
        );
    }
    assert!(
        doubles > 3,
        "only {doubles} planes of doubles held to their stored samples"
    );
}

fn fixture(sub: &str, name: &str) -> Document {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../fast-tiff-lib")
        .join(sub)
        .join(name);
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    Document::from_bytes(bytes, path, false).expect("the fixture opens")
}

/// The samples of a native plane of an I16 stack, as the signed values its
/// `U16` lane carries the bits of.
fn signed(host: &mut StackHost, p: Plane) -> Vec<i16> {
    let mut buf = NativeBuf::new();
    match host.read_plane_native_buf(p, &mut buf).expect("read") {
        PlaneRef::U16(s) => s.iter().map(|&v| v as i16).collect(),
        other => panic!("an I16 plane travels in U16: {other:?}"),
    }
}

/// Signed 16-bit files, little- and big-endian, uncompressed and LZW with the
/// predictor: the native read is the file's own values, negatives intact, as
/// the bits of `i16`s in this machine's order.
#[test]
fn signed_16_bit_planes_arrive_as_their_bits() {
    for name in [
        "tff_i16_spp1_p2_none-le.tif",
        "tff_i16_spp1_p2_none-be.tif",
        "tff_i16_spp1_p2_lzw-pred2.tif",
    ] {
        let doc = fixture("tests/fixtures", name);
        let mut host = host_of(&doc);
        assert_eq!(host.image().pixel_type, PixelType::I16, "{name}");
        let p = Plane::new(0, 0, 0);
        let got = signed(&mut host, p);
        let mut values = Vec::new();
        host.read_plane_f32(p, &mut values).unwrap();
        let want: Vec<i16> = values.iter().map(|&v| v as i16).collect();
        assert_eq!(got, want, "{name}");
        assert!(
            got.iter().any(|&v| v < 0),
            "{name}: no negative sample to keep"
        );
    }
}

/// A signed 8-bit stack is reported as `I16`, the contract having no signed
/// 8-bit type: every value fits, and a tool keeping the stack's type keeps
/// its negatives. It was reported as `U8`, which cannot hold them, so such a
/// tool clamped every negative sample to 0.
#[test]
fn signed_8_bit_is_reported_as_i16_and_keeps_its_negatives() {
    let doc = fixture("tests/fixtures", "tff_i8_spp1_p2_none-le.tif");
    let mut host = host_of(&doc);
    assert_eq!(host.image().pixel_type, PixelType::I16);
    let p = Plane::new(0, 0, 0);
    let got = signed(&mut host, p);
    let mut values = Vec::new();
    host.read_plane_f32(p, &mut values).unwrap();
    assert_eq!(got, values.iter().map(|&v| v as i16).collect::<Vec<_>>());
    assert!(got.iter().any(|&v| v < 0), "no negative sample to keep");
    assert!(got.iter().all(|&v| (-128..=127).contains(&v)));
}

/// A 4-bit palette stack is reported as `U8`: its samples are the indices 0
/// to 15, one to a byte, which is how every read gives them. It was `U16`,
/// from the catch-all arm, which doubled the size of anything kept in the
/// stack's type for nothing.
#[test]
fn a_4_bit_palette_stack_is_u8_indices() {
    let doc = fixture("fuzz/seeds", "palette4.tif");
    let mut host = host_of(&doc);
    assert_eq!(host.image().pixel_type, PixelType::U8);
    let p = Plane::new(0, 0, 0);
    let mut buf = NativeBuf::new();
    let got = match host.read_plane_native_buf(p, &mut buf).expect("read") {
        PlaneRef::U8(s) => s.to_vec(),
        other => panic!("{other:?}"),
    };
    let mut values = Vec::new();
    host.read_plane_f32(p, &mut values).unwrap();
    assert_eq!(got, values.iter().map(|&v| v as u8).collect::<Vec<_>>());
    assert!(got.iter().all(|&v| v <= 15));
    assert!(
        got.iter().any(|&v| v > 0),
        "a plane of zeros proves nothing"
    );
}

/// A half-float stack is reported as `F32`, which holds every half exactly,
/// so a plane read in the stack's own type is its values, fractions and
/// negatives intact. As `U16`, the catch-all arm's type, a tool keeping the
/// type would round each value into 0..=65535, 0.25 to 0 and -1000 to 0.
#[test]
fn a_half_float_stack_is_f32_and_keeps_its_values() {
    for name in [
        "tff_f16_spp1_p2_none-le.tif",
        "tff_f16_spp1_p2_none-be.tif",
        "tff_f16_spp1_p2_zip-pred3.tif",
    ] {
        let doc = fixture("tests/fixtures", name);
        let mut host = host_of(&doc);
        let image = host.image();
        assert_eq!(image.pixel_type, PixelType::F32, "{name}");
        assert_eq!(image.slices * image.frames, 2, "{name}");
        for p in [
            Plane::new(0, 0, 0),
            Plane::new(0, image.slices - 1, image.frames - 1),
        ] {
            let mut buf = NativeBuf::new();
            let got = match host.read_plane_native_buf(p, &mut buf).expect("read") {
                PlaneRef::F32(s) => s.to_vec(),
                other => panic!("{name}: {other:?}"),
            };
            let mut values = Vec::new();
            host.read_plane_f32(p, &mut values).unwrap();
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&values), "{name} {p:?}");
            assert!(
                got.iter().any(|&v| v < 0.0) && got.iter().any(|&v| v.fract() != 0.0),
                "{name} {p:?}: nothing a U16 lane would lose"
            );
        }
    }
}

/// And as an `F32` plane its `u16` read is rescaled through the channel's
/// window, as a 32-bit plane's is: the window is in the samples' values, and
/// so is what it is applied to. The decoder takes no range for a 16-bit frame
/// and would hand over the samples' stored bits, so the host applies it.
/// Without a window the plane is rescaled through its own range, as a wide
/// plane is.
#[test]
fn a_half_float_planes_u16_read_is_windowed_as_it_is_drawn() {
    let doc = fixture("tests/fixtures", "tff_f16_spp1_p2_none-le.tif");
    let p = Plane::new(0, 0, 0);
    let mut values = Vec::new();
    host_of(&doc).read_plane_f32(p, &mut values).unwrap();
    let (min, max) = values
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
    assert!(min < 0.0 && max > 0.0, "the stored bits are not in order");
    let rescaled = |lo: f32, hi: f32| -> Vec<u16> {
        values
            .iter()
            .map(|&v| {
                let t = ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
                (t * 65535.0).round() as u16
            })
            .collect()
    };
    let read = |view: ViewParams| {
        let mut host = StackHost::new(&doc, view);
        assert_eq!(host.image().pixel_type, PixelType::F32);
        let mut got = Vec::new();
        host.read_plane_u16(p, &mut got).unwrap();
        got
    };

    // The middle half of the data's range: some pixels below it, some above.
    let quarter = (max - min) / 4.0;
    let (lo, hi) = (min + quarter, max - quarter);
    let mut view = describe_view(&doc, 0, false, VIEW);
    view.channels[0].min = lo;
    view.channels[0].max = hi;
    let got = read(view);
    assert_eq!(got, rescaled(lo, hi));
    assert!(got.contains(&0) && got.contains(&u16::MAX));
    assert!(got.iter().any(|&v| v != 0 && v != u16::MAX));

    // The window the channel opens with is its data's range, which is also
    // what a plane with no window is rescaled through.
    let opening = describe_view(&doc, 0, false, VIEW);
    assert_eq!(
        (opening.channels[0].min, opening.channels[0].max),
        (min, max)
    );
    assert_eq!(read(opening), rescaled(min, max));
    let mut view = describe_view(&doc, 0, false, VIEW);
    view.channels.clear();
    assert_eq!(read(view), rescaled(min, max));
}

/// The index of pixel `(x, y)` in a [`four_bit`] file.
fn four_bit_index(x: u32, y: u32) -> u8 {
    ((x + 3 * y) % 16) as u8
}

/// A little-endian 4-bit palette TIFF of one `width` x `height` frame,
/// uncompressed, `rows` rows to a strip and at least two strips. Pixel
/// `(x, y)` is [`four_bit_index`]; a row of odd width ends in a padding
/// nibble of 0xF, which is no pixel's.
fn four_bit(width: u32, height: u32, rows: u32) -> Vec<u8> {
    let strips = height.div_ceil(rows);
    assert!(
        strips >= 2,
        "the strip tables must not fit in their entries"
    );
    let row_bytes = width.div_ceil(2);
    // The IFD (count, 9 entries of 12 bytes, next-IFD offset), then the
    // colour map (3 x 16 SHORTs), the strip offsets and byte counts (LONGs),
    // and the strips.
    const ENTRIES: u16 = 9;
    let colour_map = 8 + 2 + 12 * ENTRIES as u32 + 4;
    let offsets = colour_map + 3 * 16 * 2;
    let counts = offsets + 4 * strips;
    let data = counts + 4 * strips;
    let mut f = b"II*\0".to_vec();
    f.extend(8u32.to_le_bytes());
    f.extend(ENTRIES.to_le_bytes());
    // (tag, type SHORT = 3 or LONG = 4, count, value or offset), in tag order.
    for (tag, ty, count, value) in [
        (256u16, 4u16, 1u32, width),  // ImageWidth
        (257, 4, 1, height),          // ImageLength
        (258, 3, 1, 4),               // BitsPerSample
        (259, 3, 1, 1),               // Compression: none
        (262, 3, 1, 3),               // Photometric: palette
        (273, 4, strips, offsets),    // StripOffsets
        (278, 4, 1, rows),            // RowsPerStrip
        (279, 4, strips, counts),     // StripByteCounts
        (320, 3, 3 * 16, colour_map), // ColorMap
    ] {
        f.extend(tag.to_le_bytes());
        f.extend(ty.to_le_bytes());
        f.extend(count.to_le_bytes());
        if ty == 3 && count == 1 {
            f.extend((value as u16).to_le_bytes());
            f.extend([0, 0]);
        } else {
            f.extend(value.to_le_bytes());
        }
    }
    f.extend(0u32.to_le_bytes());
    assert_eq!(f.len() as u32, colour_map);
    // Red, green and blue each a ramp: index i is grey level i.
    for _ in 0..3 {
        f.extend((0..16u16).flat_map(|i| (i * 0x1111).to_le_bytes()));
    }
    let strip_rows = |s: u32| rows.min(height - s * rows);
    let mut at = data;
    for s in 0..strips {
        f.extend(at.to_le_bytes());
        at += strip_rows(s) * row_bytes;
    }
    for s in 0..strips {
        f.extend((strip_rows(s) * row_bytes).to_le_bytes());
    }
    assert_eq!(f.len() as u32, data);
    for y in 0..height {
        for x in (0..width).step_by(2) {
            let low = if x + 1 < width {
                four_bit_index(x + 1, y)
            } else {
                0xF
            };
            f.push(four_bit_index(x, y) << 4 | low);
        }
    }
    f
}

/// 4-bit stacks of odd widths, in several strips: every row ends inside a
/// byte, behind a padding nibble, and every strip starts a row of its own.
/// Read in the stack's own type, into a fresh buffer and into a dirty one,
/// each plane is its indices one to a byte, and the `f32` read narrowed;
/// a box of it, the box of those. The every-file sweep has one 4-bit file,
/// of an even width and one strip.
#[test]
fn an_odd_width_4_bit_stack_in_strips_is_its_indices() {
    for (width, height, rows) in [(1, 3, 1), (5, 5, 2), (7, 4, 3)] {
        let name = format!("{width}x{height}, {rows} rows a strip");
        let doc = Document::from_bytes(
            four_bit(width, height, rows),
            PathBuf::from("four.tif"),
            false,
        )
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut host = host_of(&doc);
        assert_eq!(host.image().pixel_type, PixelType::U8, "{name}");
        let want: Vec<u8> = (0..height)
            .flat_map(|y| (0..width).map(move |x| four_bit_index(x, y)))
            .collect();
        let [(_, native, narrowed)] = &native_and_narrowed(&name, &doc, &mut 0)[..] else {
            panic!("{name}: one plane");
        };
        assert_eq!(native.as_deref(), Some(&want[..]), "{name}: native");
        assert_eq!(narrowed.as_deref(), Some(&want[..]), "{name}: f32 narrowed");
        let mut dirty = vec![0xEE; want.len()];
        host.read_plane_native(Plane::new(0, 0, 0), NativeMut::U8(&mut dirty))
            .unwrap();
        assert_eq!(dirty, want, "{name}: into a dirty buffer");
        // And a box of one is the box of its indices, though its rows end
        // inside a byte.
        assert!(regions_agree(&name, &mut host, Plane::new(0, 0, 0)) > 1);
    }
}

/// A little-endian TIFF of two 2x1 frames, one strip each, both 16-bit: each
/// a SampleFormat (1 unsigned, 2 signed, 3 float) and its samples' bits. The
/// index holds every frame to frame 0's size and depth, but not to its
/// format.
fn mixed_formats(frames: [(u32, [u16; 2]); 2]) -> Vec<u8> {
    // Each IFD: count, 9 entries of 12 bytes, next-IFD offset.
    const ENTRIES: u16 = 9;
    let ifd_len = 2 + 12 * ENTRIES as u32 + 4;
    let (ifd0, ifd1) = (8u32, 8 + ifd_len);
    let data0 = 8 + 2 * ifd_len;
    let data1 = data0 + 4;
    let mut f = b"II*\0".to_vec();
    f.extend(ifd0.to_le_bytes());
    let [(format0, samples0), (format1, samples1)] = frames;
    for (format, data, next) in [(format0, data0, ifd1), (format1, data1, 0)] {
        f.extend(ENTRIES.to_le_bytes());
        // (tag, type SHORT = 3 or LONG = 4, value), in tag order.
        for (tag, ty, value) in [
            (256u16, 4u16, 2u32), // ImageWidth
            (257, 4, 1),          // ImageLength
            (258, 3, 16),         // BitsPerSample
            (259, 3, 1),          // Compression: none
            (262, 3, 1),          // Photometric: black is zero
            (273, 4, data),       // StripOffsets
            (278, 4, 1),          // RowsPerStrip
            (279, 4, 4),          // StripByteCounts
            (339, 3, format),     // SampleFormat
        ] {
            f.extend(tag.to_le_bytes());
            f.extend(ty.to_le_bytes());
            f.extend(1u32.to_le_bytes());
            if ty == 3 {
                f.extend((value as u16).to_le_bytes());
                f.extend([0, 0]);
            } else {
                f.extend(value.to_le_bytes());
            }
        }
        f.extend(next.to_le_bytes());
    }
    assert_eq!(f.len() as u32, data0);
    for samples in [samples0, samples1] {
        f.extend(samples.iter().flat_map(|v| v.to_le_bytes()));
    }
    f
}

/// A frame of 16-bit integers in a half-float stack is read as `u16` as its
/// channel is drawn: its values through the window. The decoder would hand
/// over the stored bits, which the exporters took for pixels the window had
/// been applied to, as an `F32` stack's are.
#[test]
fn a_frame_of_integers_in_a_half_float_stack_is_windowed_too() {
    // 0.0 and 8.0, then 2 and 6, signed or not, then each the other way
    // round: an integer stack's samples arrive as they are, for the plugin to
    // window.
    const HALVES: (u32, [u16; 2]) = (3, [0, 0x4800]);
    for format in [1, 2] {
        let bytes = mixed_formats([HALVES, (format, [2, 6])]);
        let doc = Document::from_bytes(bytes, PathBuf::from("mixed.tif"), false).expect("open");
        let mut host = host_of(&doc);
        assert_eq!(host.image().pixel_type, PixelType::F32);
        let window = doc.display.settings()[0].window;
        assert_eq!(window, Window::new(0.0, 8.0));
        let mut read = |t| {
            let mut out = Vec::new();
            host.read_plane_u16(Plane::new(0, 0, t), &mut out).unwrap();
            out
        };
        assert_eq!(read(0), [0, 65535]);
        assert_eq!(read(1), [16384, 49151], "format {format}");
    }
    let bytes = mixed_formats([(1, [2, 6]), HALVES]);
    let doc = Document::from_bytes(bytes, PathBuf::from("mixed.tif"), false).expect("open");
    let mut host = host_of(&doc);
    assert_eq!(host.image().pixel_type, PixelType::U16);
    let mut out = Vec::new();
    host.read_plane_u16(Plane::new(0, 0, 0), &mut out).unwrap();
    assert_eq!(out, [2, 6]);
}

/// A frame whose samples are not of the type `image()` reports — frame 0's —
/// is read in the file's units and narrowed to that type: what a plugin
/// reading `f32` and narrowing got, not the frame's bits under another
/// type's name (`-5` as 65531). Into a buffer kept for the run, so a stack of
/// such frames does not allocate one a plane.
#[test]
fn a_frame_of_another_sign_is_narrowed_to_the_stacks_type() {
    let bytes = mixed_formats([(1, [7, 60000]), (2, [-5i16 as u16, 9])]);
    let doc =
        Document::from_bytes(bytes, PathBuf::from("mixed.tif"), false).expect("the stack opens");
    let mut host = host_of(&doc);
    let image = host.image();
    assert_eq!((image.pixel_type, image.frames), (PixelType::U16, 2));
    let mut buf = NativeBuf::new();
    let mut read = |host: &mut StackHost, t| match host
        .read_plane_native_buf(Plane::new(0, 0, t), &mut buf)
        .unwrap()
    {
        PlaneRef::U16(s) => s.to_vec(),
        other => panic!("{other:?}"),
    };
    assert_eq!(
        read(&mut host, 0),
        [7, 60000],
        "frame 0 is read as it is stored"
    );
    let mut values = Vec::new();
    host.read_plane_f32(Plane::new(0, 0, 1), &mut values)
        .unwrap();
    assert_eq!(values, [-5.0, 9.0]);
    assert_eq!(
        read(&mut host, 1),
        [0, 9],
        "frame 1 narrowed as its f32 read is"
    );
    let kept = host.values.as_ptr();
    read(&mut host, 1);
    assert_eq!(
        host.values.as_ptr(),
        kept,
        "the f32 buffer is kept for the run"
    );
    // And the run is told, once: -5 became 0, so a tool keeping the type
    // gave back a value the file does not hold.
    assert_eq!(host.messages.len(), 1, "{:?}", host.messages);
    let note = &host.messages[0];
    assert!(
        note.contains("(c0, z0, t1)") && note.contains("16-bit signed") && note.contains("U16"),
        "{note}"
    );
}

/// A frame of another format whose values the stack's type holds — an
/// unsigned frame's in a signed stack, all below 32 768 — is narrowed with
/// nothing lost, and nothing is said. One that does lose a value says so at
/// the first plane only, whichever lane it is read into.
#[test]
fn a_narrowing_is_reported_only_when_it_changes_a_value() {
    let bytes = mixed_formats([(2, [-7i16 as u16, 3]), (1, [5, 32_767])]);
    let doc = Document::from_bytes(bytes, PathBuf::from("mixed.tif"), false).expect("opens");
    let mut host = host_of(&doc);
    assert_eq!(host.image().pixel_type, PixelType::I16);
    let mut buf: Vec<u16> = Vec::new();
    host.read_plane_native_vec(Plane::new(0, 0, 1), &mut buf)
        .unwrap();
    assert_eq!(buf, [5, 32_767]);
    assert!(host.messages.is_empty(), "{:?}", host.messages);

    // 40 000 in the unsigned frame is past `i16::MAX`.
    let bytes = mixed_formats([(2, [-7i16 as u16, 3]), (1, [40_000, 1])]);
    let doc = Document::from_bytes(bytes, PathBuf::from("mixed.tif"), false).expect("opens");
    let mut host = host_of(&doc);
    for _ in 0..3 {
        host.read_plane_native_vec(Plane::new(0, 0, 1), &mut buf)
            .unwrap();
    }
    assert_eq!(buf, [32_767, 1], "40 000 clamped into I16");
    assert_eq!(host.messages.len(), 1, "{:?}", host.messages);
    assert!(
        host.messages[0].contains("16-bit unsigned"),
        "{:?}",
        host.messages
    );

    // Frame 0's own planes are read as they are stored, and say nothing.
    let mut host = host_of(&doc);
    host.read_plane_native_vec(Plane::new(0, 0, 0), &mut buf)
        .unwrap();
    assert!(host.messages.is_empty(), "{:?}", host.messages);
}

/// The values a narrowing changes: past either end of the type, a fraction,
/// or not a number; and none of a float type's, which is not narrowed.
#[test]
fn what_a_narrowing_changes() {
    use super::narrowing_changes as changes;
    assert!(!changes(PixelType::U8, &[0.0f32, 255.0, 7.0]));
    assert!(changes(PixelType::U8, &[256.0f32]));
    assert!(changes(PixelType::U8, &[-1.0f32]));
    assert!(changes(PixelType::U16, &[0.5f32]));
    assert!(!changes(PixelType::I16, &[-32_768.0f32, 32_767.0]));
    assert!(changes(PixelType::I16, &[32_768.0f32]));
    assert!(changes(PixelType::I16, &[f32::NAN]));
    assert!(!changes(
        PixelType::U32,
        &[0.0f64, 4_294_967_295.0, 16_777_217.0]
    ));
    assert!(changes(PixelType::U32, &[4_294_967_296.0f64]));
    assert!(!changes(
        PixelType::I32,
        &[-2_147_483_648.0f64, 2_147_483_647.0]
    ));
    assert!(changes(PixelType::I32, &[-2_147_483_649.0f64]));
    assert!(changes(PixelType::I32, &[1.5f64]));
    assert!(!changes(PixelType::F32, &[f32::NAN, 1e30]));
    assert!(!changes(PixelType::F64, &[f64::NAN, 0.1]));
}

/// One 2x1 frame of `st`, its samples `bytes` little-endian, which is what
/// `write_frame_bytes` takes, opened.
fn one_frame(st: fast_tiff_lib::SampleType, bytes: &[u8]) -> Document {
    let opts = fast_tiff_lib::WriterOptions::new(2, 1, st);
    let mut w = fast_tiff_lib::TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    w.write_frame_bytes(bytes).unwrap();
    let file = w.finish().unwrap().into_inner();
    Document::from_bytes(file, PathBuf::from("one.tif"), false).expect("opens")
}

/// Each depth a stack can have, as `describe_image` reports it: in the
/// contract's type that holds every value. 32-bit integers and doubles were
/// all `F32`, whose read rounds past 2^24; 64-bit integers, which the
/// contract has no type for, are `F64`, exact to 2^53; half floats are `F32`,
/// which holds each exactly. (A plugin built before the wide types is told
/// `F32` for those three; see `library::reported_type`.)
#[test]
fn every_depth_is_reported_in_the_type_that_holds_its_values() {
    use fast_tiff_lib::SampleType as S;
    // Two samples, the bits 0 and 1, `bytes` wide, little-endian.
    let le = |v: [u64; 2], bytes: usize| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| match bytes {
                1 => vec![x as u8],
                2 => (x as u16).to_le_bytes().to_vec(),
                4 => (x as u32).to_le_bytes().to_vec(),
                _ => x.to_le_bytes().to_vec(),
            })
            .collect()
    };
    for (st, want) in [
        (S::U8, PixelType::U8),
        (S::I8, PixelType::I16),
        (S::U16, PixelType::U16),
        (S::I16, PixelType::I16),
        (S::F16, PixelType::F32),
        (S::U32, PixelType::U32),
        (S::I32, PixelType::I32),
        (S::F32, PixelType::F32),
        (S::U64, PixelType::F64),
        (S::I64, PixelType::F64),
        (S::F64, PixelType::F64),
    ] {
        let doc = one_frame(st, &le([0, 1], st.bytes()));
        assert_eq!(describe_image(&doc).pixel_type, want, "{st:?}");
    }
}

/// A 64-bit integer stack is `F64`: its native read is its values as
/// doubles, exact to 2^53 and the nearest double past it, signed or not.
#[test]
fn a_64_bit_integer_stack_reads_as_doubles() {
    use fast_tiff_lib::SampleType as S;
    let big = (1u64 << 53) + 1;
    for (st, samples, want) in [
        (S::U64, [big, u64::MAX], [big as f64, u64::MAX as f64]),
        (S::I64, [(-5i64) as u64, big], [-5.0, big as f64]),
    ] {
        let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let doc = one_frame(st, &bytes);
        let mut host = host_of(&doc);
        assert_eq!(host.image().pixel_type, PixelType::F64, "{st:?}");
        let mut buf = NativeBuf::new();
        let got = match host.read_plane_native_buf(Plane::new(0, 0, 0), &mut buf) {
            Ok(PlaneRef::F64(s)) => s.to_vec(),
            other => panic!("{st:?}: {other:?}"),
        };
        assert_eq!(got, want, "{st:?}");
    }
}

/// A stack of 32-bit integers or doubles is reported to a plugin in its own
/// type, and read exactly where the `f32` read rounds — 2^24 + 1, the ends of
/// the signed range, a double's last digits and a `NaN`'s payload: in that
/// type, as stored, bit for bit, and as `f64`. It was `F32`, and a native
/// read gave 16 777 217 as 16 777 216. A host without its own `f64` read
/// would widen the `f32` one.
#[test]
fn a_wide_stack_is_reported_in_its_type_and_read_exactly() {
    let nan = f64::from_bits(0x7ff8_0000_dead_beef);
    let cases = [
        (
            PixelType::I32,
            PlaneData::U32(
                [16_777_217, i32::MIN, i32::MAX, -1]
                    .map(|v| v as u32)
                    .to_vec(),
            ),
            vec![16_777_217.0, f64::from(i32::MIN), f64::from(i32::MAX), -1.0],
        ),
        (
            PixelType::U32,
            PlaneData::U32(vec![u32::MAX, 16_777_217, 0, 1 << 31]),
            vec![f64::from(u32::MAX), 16_777_217.0, 0.0, 2_147_483_648.0],
        ),
        (
            PixelType::F64,
            PlaneData::F64(vec![0.1, -1e300, nan, 16_777_217.5]),
            vec![0.1, -1e300, nan, 16_777_217.5],
        ),
    ];
    for (ty, plane, want) in cases {
        let img = ImageResult {
            width: 2,
            height: 2,
            channels: 1,
            slices: 1,
            frames: 1,
            pixel_type: ty,
            planes: vec![plane],
            channel_colors: Vec::new(),
            metadata: None,
            name: "wide".into(),
        };
        let doc = crate::plugins::to_stack(&img, None, false).expect("opens");
        let mut host = host_of(&doc);
        assert_eq!(host.image().pixel_type, ty, "{ty:?}: its own type");
        let p = Plane::new(0, 0, 0);
        assert_eq!(host.check_plane(p), Ok(4), "{ty:?}");
        let mut buf = NativeBuf::new();
        let native = host.read_plane_native_buf(p, &mut buf).map(bytes_of);
        assert_eq!(
            native,
            Ok(bytes_of(img.planes[0].as_plane_ref())),
            "{ty:?}: not the stored samples"
        );
        let mut exact = Vec::new();
        host.read_plane_f64(p, &mut exact).unwrap();
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&exact), bits(&want), "{ty:?}");
        let mut rounded = Vec::new();
        host.read_plane_f32(p, &mut rounded).unwrap();
        assert!(
            rounded
                .iter()
                .zip(&want)
                .any(|(&r, &w)| !w.is_nan() && f64::from(r) != w),
            "{ty:?}: nothing the f32 read would round"
        );
    }
}

/// The native read's wide lanes on frames of every wide type, reached by
/// reporting the stack's type by hand, as frame 0 of a stack of mixed frames
/// would. A frame stored in the reported type is read as stored, bit for
/// bit; any other is read as `f64` and narrowed by the contract's rule:
/// rounded half away from zero, clamped, `NaN` to the bottom of the range.
/// So an `i32` frame read as `U32` loses its negatives and a `u32` frame
/// read as `I32` stops at `i32::MAX`; read as `F64`, either is exact, and an
/// `f64` frame keeps a `NaN`'s payload.
#[test]
fn the_wide_lanes_of_the_native_read_are_as_stored_or_narrowed_from_f64() {
    let nan = f64::from_bits(0x7ff8_0000_dead_beef);
    let i32s = [16_777_217, i32::MIN, i32::MAX, -1];
    let u32s = [u32::MAX, 16_777_217, 0, 1 << 31];
    let f64s = [0.1, -1e300, nan, 16_777_217.5];
    let bits = |v: [i32; 4]| PlaneData::U32(v.map(|x| x as u32).to_vec());
    let cases = [
        (PixelType::I32, bits(i32s), PixelType::I32, bits(i32s)),
        (
            PixelType::I32,
            bits(i32s),
            PixelType::U32,
            PlaneData::U32(vec![16_777_217, 0, i32::MAX as u32, 0]),
        ),
        (
            PixelType::I32,
            bits(i32s),
            PixelType::F64,
            PlaneData::F64(i32s.map(f64::from).to_vec()),
        ),
        (
            PixelType::U32,
            PlaneData::U32(u32s.to_vec()),
            PixelType::U32,
            PlaneData::U32(u32s.to_vec()),
        ),
        (
            PixelType::U32,
            PlaneData::U32(u32s.to_vec()),
            PixelType::I32,
            bits([i32::MAX, 16_777_217, 0, i32::MAX]),
        ),
        (
            PixelType::U32,
            PlaneData::U32(u32s.to_vec()),
            PixelType::F64,
            PlaneData::F64(u32s.map(f64::from).to_vec()),
        ),
        (
            PixelType::F64,
            PlaneData::F64(f64s.to_vec()),
            PixelType::F64,
            PlaneData::F64(f64s.to_vec()),
        ),
        (
            PixelType::F64,
            PlaneData::F64(f64s.to_vec()),
            PixelType::U32,
            PlaneData::U32(vec![0, 0, 0, 16_777_218]),
        ),
        (
            PixelType::F64,
            PlaneData::F64(f64s.to_vec()),
            PixelType::I32,
            bits([0, i32::MIN, i32::MIN, 16_777_218]),
        ),
        (
            PixelType::U16,
            PlaneData::U16(vec![0, 1, 65535, 40000]),
            PixelType::I32,
            bits([0, 1, 65535, 40000]),
        ),
    ];
    for (stored, plane, reported, want) in cases {
        let img = ImageResult {
            width: 2,
            height: 2,
            channels: 1,
            slices: 1,
            frames: 1,
            pixel_type: stored,
            planes: vec![plane],
            channel_colors: Vec::new(),
            metadata: None,
            name: "wide".into(),
        };
        let doc = crate::plugins::to_stack(&img, None, false).expect("opens");
        let mut host = host_of(&doc);
        host.image.pixel_type = reported;
        let mut buf = NativeBuf::new();
        let got = host
            .read_plane_native_buf(Plane::new(0, 0, 0), &mut buf)
            .map(bytes_of)
            .expect("read");
        assert_eq!(
            got,
            bytes_of(want.as_plane_ref()),
            "{stored:?} read as {reported:?}"
        );
    }
}

// ------------------------------------------------------ reads of part of a plane

/// The boxes a region read is tried on in a `w`x`h` plane: the whole of it,
/// the pixels at two of its corners, a box inside it, its halves, a column,
/// a row, and a small box across its middle — so that, file by file, a strip
/// or tile edge falls inside some of them and on the side of others. Only
/// boxes with a pixel inside the plane, each once.
fn boxes(w: u32, h: u32) -> Vec<(u32, u32, u32, u32)> {
    let mut all = vec![
        (0, 0, w, h),
        (0, 0, 1, 1),
        (w.saturating_sub(1), h.saturating_sub(1), 1, 1),
        (w / 3, h / 3, (w / 3).max(1), (h / 3).max(1)),
        (w / 2, 0, w - w / 2, h),
        (0, h / 2, w, h - h / 2),
        (1, 1, w.saturating_sub(2), h.saturating_sub(2)),
        (w / 4, 0, 1, h),
        (0, h / 4, w, 1),
        (
            (w / 2).saturating_sub(3),
            (h / 2).saturating_sub(3),
            w.min(6),
            h.min(6),
        ),
    ];
    all.retain(|&(x, y, bw, bh)| bw > 0 && bh > 0 && x + bw <= w && y + bh <= h);
    all.dedup();
    all
}

/// The box `(x, y, w, h)` of `whole`, a row-major plane `width` pixels wide
/// of `k` elements a pixel: what a region read of it must give.
fn cut<T: Copy>(whole: &[T], width: u32, k: usize, (x, y, w, h): (u32, u32, u32, u32)) -> Vec<T> {
    let (x, y, w, width) = (x as usize, y as usize, w as usize, width as usize);
    (0..h as usize)
        .flat_map(|r| {
            let at = ((y + r) * width + x) * k;
            whole[at..at + w * k].iter().copied()
        })
        .collect()
}

/// A native read of `region` of `p`, in the lane of the stack's type, as the
/// bytes a plugin pushing it would hand over.
fn native_region(
    host: &mut StackHost,
    p: Plane,
    region: (u32, u32, u32, u32),
) -> Result<Vec<u8>, PluginError> {
    fn lane<T: fasttiff_plugin_api::Lane>(
        host: &mut StackHost,
        p: Plane,
        region: (u32, u32, u32, u32),
    ) -> Result<Vec<u8>, PluginError> {
        let mut v: Vec<T> = Vec::new();
        host.read_region_native_vec(p, region, &mut v)?;
        Ok(bytes_of(T::plane_ref(&v)))
    }
    match host.image().pixel_type {
        PixelType::U8 => lane::<u8>(host, p, region),
        PixelType::U16 | PixelType::I16 => lane::<u16>(host, p, region),
        PixelType::F32 => lane::<f32>(host, p, region),
        PixelType::U32 | PixelType::I32 => lane::<u32>(host, p, region),
        PixelType::F64 => lane::<f64>(host, p, region),
    }
}

/// The bits of `values`, so that a `NaN` read where it should be is equal.
fn bits32(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn bits64(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Every region read of `p` of `host` on [`boxes`], each against the box
/// of the same read of the whole plane, as `f32`, as `f64` and in the
/// stack's type, read at once and a piece row at a time. A plane whose
/// whole read fails may still have boxes that read — a damaged strip
/// outside them is not decoded — but one that reads whole reads every box,
/// to the bit. Returns how many boxes were compared:
/// none for a plane whose every whole read fails, whose boxes are then only
/// read.
fn regions_agree(name: &str, host: &mut StackHost, p: Plane) -> usize {
    let image = host.image();
    let width = image.width;
    let mut compared = 0;
    let mut whole32 = Vec::new();
    let mut whole64 = Vec::new();
    let f32_read = host.read_plane_f32(p, &mut whole32).is_ok();
    let f64_read = host.read_plane_f64(p, &mut whole64).is_ok();
    let native = host
        .read_plane_native_buf(p, &mut NativeBuf::new())
        .map(bytes_of)
        .ok();
    let checked = f32_read || f64_read || native.is_some();
    let (mut got32, mut got64) = (Vec::new(), Vec::new());
    for b in boxes(image.width, image.height) {
        // As a host reads a box, and a strip or a tile row at a time, as it
        // reads a box over more than it decodes at once.
        for at_once in [PIECES_AT_ONCE, 1] {
            host.pieces_at_once = at_once;
            let at = format!("{name} {p:?} {b:?}, {at_once} bytes at once");
            let read32 = host.read_region_f32(p, b, &mut got32);
            if f32_read {
                read32.unwrap_or_else(|e| panic!("{at}: f32 region refused: {e}"));
                assert_eq!(
                    bits32(&got32),
                    bits32(&cut(&whole32, width, 1, b)),
                    "{at} f32"
                );
            }
            let read64 = host.read_region_f64(p, b, &mut got64);
            if f64_read {
                read64.unwrap_or_else(|e| panic!("{at}: f64 region refused: {e}"));
                assert_eq!(
                    bits64(&got64),
                    bits64(&cut(&whole64, width, 1, b)),
                    "{at} f64"
                );
            }
            let region = native_region(host, p, b);
            if let Some(whole) = &native {
                let k = whole.len() / image.plane_len();
                let got = region.unwrap_or_else(|e| panic!("{at}: native region refused: {e}"));
                assert_eq!(got, cut(whole, width, k, b), "{at} native");
            }
        }
        host.pieces_at_once = PIECES_AT_ONCE;
        compared += usize::from(checked);
    }
    compared
}

/// On every file the other plugin-read oracles read — the fixtures (strips
/// and tiles, chunky and planar RGB, LZW, Deflate and PackBits, predictors
/// 2 and 3, both byte orders, every depth), the fuzz seeds and regressions,
/// and the synthetic matrix — a box read of a plane is the box of the
/// plane's own read, as `f32`, as `f64` and in the stack's type, to the
/// bit: the strips or tiles a box decodes are the plane's, the sample read
/// out of them is the plane's channel, and the columns copied out of them
/// are the box's. Every plane of a file is read, up to `PLANES` of them,
/// so the channels after the first of an RGB file are, and the slices and
/// timepoints after the first of a stack.
#[test]
fn a_region_read_is_the_box_of_the_whole_plane_read_on_every_file() {
    /// The most planes of one file read, the channels of a timepoint's
    /// slices before the next timepoint's.
    const PLANES: usize = 24;
    let files = every_file();
    let (mut boxes_read, mut later_channels, mut later_planes) = (0, 0, 0);
    let mut kinds = std::collections::BTreeMap::<&str, usize>::new();
    for (name, bytes) in files {
        let Ok(doc) = Document::from_bytes(bytes, PathBuf::from(&name), false) else {
            continue;
        };
        let info = doc.tiff.frames.first().cloned();
        let mut host = host_of(&doc);
        let image = host.image();
        let mut n = 0;
        let planes = (0..image.frames).flat_map(|t| {
            (0..image.slices).flat_map(move |z| (0..image.channels).map(move |c| (c, z, t)))
        });
        for (c, z, t) in planes.take(PLANES) {
            let read = regions_agree(&name, &mut host, Plane::new(c, z, t));
            n += read;
            if c > 0 {
                later_channels += read;
            }
            if z > 0 || t > 0 {
                later_planes += read;
            }
        }
        boxes_read += n;
        if let Some(info) = info.filter(|_| n > 0) {
            let mut kind = |k| *kinds.entry(k).or_default() += 1;
            if info.tile_size.is_some() {
                kind("tiled");
            } else if info.strip_offsets.len() > 1 {
                kind("strips");
            }
            if info.compression != fast_tiff_lib::Compression::None {
                kind("compressed");
            }
            match info.predictor {
                2 => kind("predictor 2"),
                3 => kind("predictor 3"),
                _ => {}
            }
            if info.samples_per_pixel > 1 {
                kind("several samples");
            }
        }
    }
    // Not vacuous: thousands of boxes compared, of every kind of file, and
    // of the planes after the first, whose sample or strips a read of
    // plane 0 alone never picks. 16 910 boxes, 8 660 of later channels and
    // 11 920 of later slices or timepoints when this was written.
    assert!(boxes_read > 15_000, "only {boxes_read} boxes compared");
    assert!(
        later_channels > 7_500,
        "only {later_channels} boxes of channels after the first compared"
    );
    assert!(
        later_planes > 10_000,
        "only {later_planes} boxes of slices or timepoints after the first compared"
    );
    for (kind, least) in [
        ("tiled", 5),
        ("strips", 50),
        ("compressed", 50),
        ("predictor 2", 20),
        ("predictor 3", 3),
        ("several samples", 50),
    ] {
        assert!(
            kinds.get(kind).is_some_and(|&n| n >= least),
            "too few {kind} files: {kinds:?}"
        );
    }
}

/// `bytes` with every strip or tile of frame 0 but those `keep` names made
/// undecodable: its first two bytes `0xff`, which no Deflate stream starts
/// with.
fn with_pieces_broken(bytes: &[u8], keep: impl Fn(usize) -> bool) -> Vec<u8> {
    let doc = Document::from_bytes(bytes.to_vec(), PathBuf::from("pieces"), false).unwrap();
    let info = &doc.tiff.frames[0];
    let mut broken = bytes.to_vec();
    for (i, &at) in info.strip_offsets.iter().enumerate() {
        if !keep(i) {
            broken[at as usize..at as usize + 2].fill(0xff);
        }
    }
    broken
}

/// A region read decodes the strips or tiles covering its box and no
/// others. The crop it reads through covers exactly those pieces — for a
/// stripped frame the box's strips, full width; for a tiled one its tiles —
/// and with every other piece of the file made undecodable the whole plane
/// no longer reads, while the box reads what it did before, as `f32`, `f64`
/// and in the stack's type.
#[test]
fn a_region_read_decodes_only_the_strips_or_tiles_under_its_box() {
    use fast_tiff_lib::{Compression, SampleType, TiffWriter, WriterOptions};
    // Stripped: Deflate with the predictor, four rows a strip, 20x32.
    let stripped = {
        let opts = WriterOptions::new(20, 32, SampleType::U16)
            .compression(Compression::Deflate)
            .predictor(true)
            .rows_per_strip(4);
        let mut w = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
        let bytes: Vec<u8> = (0..20 * 32 * 2u32)
            .map(|i| (i.wrapping_mul(7) ^ (i >> 5)) as u8)
            .collect();
        w.write_frame_bytes(&bytes).unwrap();
        w.finish().unwrap().into_inner()
    };
    // Tiled: chunky RGB, Deflate with the predictor, 100x70 in 16x16 tiles.
    let tiled = std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../fast-tiff-lib/tests/fixtures/tld_u8_spp3_p1_grid-pred2.tif"),
    )
    .unwrap();
    // The box, the strips or tiles under it (by index), and the columns and
    // rows they hold.
    type Case = (
        &'static str,
        Vec<u8>,
        (u32, u32, u32, u32),
        Vec<usize>,
        (std::ops::Range<u32>, std::ops::Range<u32>),
    );
    let cases: [Case; 2] = [
        // Rows 9..15: strips 2 and 3, rows 8..16.
        (
            "stripped",
            stripped,
            (5, 9, 7, 6),
            vec![2, 3],
            (0..20, 8..16),
        ),
        // Columns 30..35 and rows 20..35: tiles 1 and 2 across, 1 and 2
        // down, in a grid 7 tiles wide.
        (
            "tiled",
            tiled,
            (30, 20, 5, 15),
            vec![8, 9, 15, 16],
            (16..48, 16..48),
        ),
    ];
    for (name, bytes, b @ (x, y, w, h), under, (cols, rows)) in cases {
        let doc = Document::from_bytes(bytes.clone(), PathBuf::from(name), false).unwrap();
        let frame = doc.tiff.frame(0).unwrap();
        let (sub, cov) = frame
            .crop(Crop::Region {
                cols: x..x + w,
                rows: y..y + h,
            })
            .unwrap();
        assert_eq!((cov.cols.clone(), cov.rows.clone()), (cols, rows), "{name}");
        let pieces: Vec<u64> = under
            .iter()
            .map(|&i| frame.info().strip_offsets[i])
            .collect();
        assert_eq!(
            &*sub.info().strip_offsets,
            &pieces[..],
            "{name}: other pieces in the crop"
        );

        let p = Plane::new(0, 0, 0);
        let mut host = host_of(&doc);
        let width = host.image().width;
        let (mut want32, mut want64) = (Vec::new(), Vec::new());
        host.read_plane_f32(p, &mut want32).unwrap();
        host.read_plane_f64(p, &mut want64).unwrap();
        let native = host
            .read_plane_native_buf(p, &mut NativeBuf::new())
            .map(bytes_of)
            .unwrap();

        let broken = with_pieces_broken(&bytes, |i| under.contains(&i));
        let doc = Document::from_bytes(broken, PathBuf::from(name), false).unwrap();
        let mut host = host_of(&doc);
        let mut got32 = Vec::new();
        assert!(
            host.read_plane_f32(p, &mut got32).is_err(),
            "{name}: the broken pieces decoded"
        );
        host.read_region_f32(p, b, &mut got32).unwrap();
        assert_eq!(
            bits32(&got32),
            bits32(&cut(&want32, width, 1, b)),
            "{name} f32"
        );
        let mut got64 = Vec::new();
        host.read_region_f64(p, b, &mut got64).unwrap();
        assert_eq!(
            bits64(&got64),
            bits64(&cut(&want64, width, 1, b)),
            "{name} f64"
        );
        let k = native.len() / host.image().plane_len();
        assert_eq!(
            native_region(&mut host, p, b).unwrap(),
            cut(&native, width, k, b),
            "{name} native"
        );
        // And a box reaching one row past them takes a broken one.
        let past = (x, y, w, cov.rows.end + 1 - y);
        assert!(
            host.read_region_f32(p, past, &mut got32).is_err(),
            "{name}: a box over a broken piece read"
        );
    }
}

/// A planar frame stored uncompressed a strip a plane — what tifffile and
/// this library's writer make of a (C, H, W) array — is read for a box as
/// the box's rows of its own plane: every other byte of the frame's pixels
/// changed, the box reads what it did, the plane does not, and the host
/// holds those rows and no more of the plane.
#[test]
fn a_region_of_a_planar_frame_reads_just_its_rows_of_its_plane() {
    use fast_tiff_lib::{Compression, SampleType, TiffWriter, WriterOptions};
    let (w, h) = (40u32, 32u32);
    let opts = WriterOptions::new(w, h, SampleType::U16)
        .samples_per_pixel(3)
        .planar(true)
        .compression(Compression::None)
        .rows_per_strip(h);
    let mut writer = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    let px: Vec<u8> = (0..w * h * 3 * 2).map(|i| (i * 7 + i / 89) as u8).collect();
    writer.write_frame_bytes(&px).unwrap();
    let bytes = writer.finish().unwrap().into_inner();
    let doc = Document::from_bytes(bytes.clone(), PathBuf::from("planar"), false).unwrap();
    let info = doc.tiff.frames[0].clone();
    assert!(info.is_planar() && info.strip_offsets.len() == 3);
    let (p, b @ (_, y, _, bh)) = (Plane::new(1, 0, 0), (5, 9, 7, 6));
    let mut host = host_of(&doc);
    assert_eq!(host.image().channels, 3);
    let (mut want32, mut want64) = (Vec::new(), Vec::new());
    host.read_plane_f32(p, &mut want32).unwrap();
    host.read_plane_f64(p, &mut want64).unwrap();
    let native = host
        .read_plane_native_buf(p, &mut NativeBuf::new())
        .map(bytes_of)
        .unwrap();

    // Every byte of the three planes but rows 9..15 of plane 1.
    let row = u64::from(w) * 2;
    let keep =
        info.strip_offsets[1] + u64::from(y) * row..info.strip_offsets[1] + u64::from(y + bh) * row;
    let mut changed = bytes.clone();
    for &at in info.strip_offsets.iter() {
        for i in at..at + u64::from(h) * row {
            if !keep.contains(&i) {
                changed[i as usize] ^= 0x5a;
            }
        }
    }
    let doc = Document::from_bytes(changed, PathBuf::from("planar"), false).unwrap();
    let mut host = host_of(&doc);
    let mut got32 = Vec::new();
    host.read_plane_f32(p, &mut got32).unwrap();
    assert_ne!(bits32(&got32), bits32(&want32), "the plane read the same");
    host.read_region_f32(p, b, &mut got32).unwrap();
    assert_eq!(bits32(&got32), bits32(&cut(&want32, w, 1, b)), "f32");
    // The box's rows of its plane, at full width, as f32: what the host
    // holds to copy the box out of.
    assert_eq!(host.pieces.len() * 8, (w * bh * 4) as usize, "held");
    let mut got64 = Vec::new();
    host.read_region_f64(p, b, &mut got64).unwrap();
    assert_eq!(bits64(&got64), bits64(&cut(&want64, w, 1, b)), "f64");
    let k = native.len() / host.image().plane_len();
    assert_eq!(
        native_region(&mut host, p, b).unwrap(),
        cut(&native, w, k, b),
        "native"
    );
}

/// A box over more of its pieces than the host decodes at once is read a
/// strip, a tile row or a group of rows at a time: the host holds about its
/// bound of them — or one piece row, where that is more — and not every
/// covering row at full width, and the box is the same.
#[test]
fn a_tall_region_is_decoded_a_group_of_pieces_at_a_time() {
    use fast_tiff_lib::{Compression, SampleType, TiffWriter, WriterOptions};
    let (w, h) = (64u32, 256u32);
    let file = |compression, rps| {
        let opts = WriterOptions::new(w, h, SampleType::U16)
            .compression(compression)
            .predictor(compression != Compression::None)
            .rows_per_strip(rps);
        let mut writer = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
        let px: Vec<u8> = (0..w * h * 2).map(|i| (i * 13 + i / 97) as u8).collect();
        writer.write_frame_bytes(&px).unwrap();
        writer.finish().unwrap().into_inner()
    };
    let tiled = std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../fast-tiff-lib/tests/fixtures/tld_u8_spp3_p1_grid-pred2.tif"),
    )
    .unwrap();
    // The file, its box — the box of a vertical line — and the rows of one
    // piece row.
    let cases = [
        ("one strip", file(Compression::None, h), (30, 0, 3, h), 1),
        (
            "strips",
            file(Compression::Deflate, 4),
            (30, 1, 3, h - 2),
            4,
        ),
        ("tiles", tiled, (40, 3, 3, 60), 16),
    ];
    let at_once = 1024;
    for (name, bytes, b, piece_rows) in cases {
        let doc = Document::from_bytes(bytes, PathBuf::from(name), false).unwrap();
        let p = Plane::new(0, 0, 0);
        let mut host = host_of(&doc);
        let width = host.image().width;
        let mut whole = Vec::new();
        host.read_plane_f64(p, &mut whole).unwrap();
        let mut got = Vec::new();
        host.read_region_f64(p, b, &mut got).unwrap();
        assert_eq!(bits64(&got), bits64(&cut(&whole, width, 1, b)), "{name}");
        let all_at_once = host.pieces.len() * 8;
        let mut host = host_of(&doc);
        host.pieces_at_once = at_once;
        host.read_region_f64(p, b, &mut got).unwrap();
        assert_eq!(
            bits64(&got),
            bits64(&cut(&whole, width, 1, b)),
            "{name}, a group at a time"
        );
        let held = host.pieces.len() * 8;
        // A tile row's columns are its tiles', not the frame's.
        let row = if name == "tiles" { 16 } else { width as usize } * 8;
        assert!(
            held <= at_once.max(piece_rows * row),
            "{name}: {held} bytes held, at once {all_at_once}"
        );
        assert!(
            held * 4 <= all_at_once,
            "{name}: {held} of {all_at_once} bytes"
        );
    }
}

/// A box with no pixel, or reaching past the plane, is out of range with
/// nothing written, as a plane outside the stack is; a buffer that is not
/// the box's samples long is refused before anything is decoded.
#[test]
fn a_region_outside_the_plane_is_out_of_range() {
    let doc = fixture("tests/fixtures", "tff_u16_spp1_p2_lzw-rps4.tif");
    let mut host = host_of(&doc);
    let image = host.image();
    let (w, h) = (image.width, image.height);
    let p = Plane::new(0, 0, 0);
    for b in [
        (0, 0, 0, 1),
        (0, 0, 1, 0),
        (w, 0, 1, 1),
        (0, h - 1, 1, 2),
        (u32::MAX, 0, 2, 1),
    ] {
        let mut out = vec![7f32; 4];
        let err = host.read_region_f32_into(p, b, &mut out).unwrap_err();
        assert!(matches!(err, PluginError::OutOfRange(_)), "{b:?}: {err}");
        assert_eq!(out, [7.0; 4], "{b:?}: written");
        let err = host.read_region_f32(p, b, &mut Vec::new()).unwrap_err();
        assert!(matches!(err, PluginError::OutOfRange(_)), "{b:?}: {err}");
    }
    let mut short = vec![7f32; 3];
    let err = host
        .read_region_f32_into(p, (0, 0, 2, 2), &mut short)
        .unwrap_err();
    assert!(!matches!(err, PluginError::OutOfRange(_)), "{err}");
    assert_eq!(short, [7.0; 3]);
    let outside = Plane::new(image.channels, 0, 0);
    let err = host
        .read_region_f32(outside, (0, 0, 1, 1), &mut Vec::new())
        .unwrap_err();
    assert!(matches!(err, PluginError::OutOfRange(_)), "{err}");
}
