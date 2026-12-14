//! What OME metadata does to the samples it describes. OME-XML has no pixel
//! type for a half float or a 64-bit integer, so under OME metadata the writer
//! stores those as the type that holds their values, or refuses a value that
//! type cannot hold; half floats it can also keep, and say so
//! ([`OmeHalfFloats`]). Under any other metadata, and none, every sample is
//! stored as it is given.

use crate::common::{half_reference, reads};
use fast_tiff_lib::metadata::ome::{xml_tree, XmlElement};
use fast_tiff_lib::units::{File, FileF64, Stored};
use fast_tiff_lib::{
    ByteOrder, Compression, ErrorKind, MetadataFormat, OmeHalfFloats, Result, SampleFormat,
    SampleType, StackMetaWrite, TiffStack, TiffWriter, WriterOptions,
};
use std::io::Cursor;

fn le<T: Copy, const N: usize>(values: &[T], to: fn(T) -> [u8; N]) -> Vec<u8> {
    values.iter().flat_map(|&v| to(v)).collect()
}

/// `frames` written one at a time, in memory, and the file's bytes.
fn file_of(options: WriterOptions, frames: &[Vec<u8>]) -> Result<Vec<u8>> {
    let mut w = TiffWriter::new(Cursor::new(Vec::new()), options)?;
    for f in frames {
        w.write_frame_bytes(f)?;
    }
    Ok(w.finish()?.into_inner())
}

fn stack_of(options: WriterOptions, frames: &[Vec<u8>]) -> TiffStack {
    TiffStack::from_bytes(file_of(options, frames).unwrap()).unwrap()
}

fn ome(width: u32, height: u32, t: SampleType) -> WriterOptions {
    WriterOptions::new(width, height, t)
        .metadata(StackMetaWrite::new(1, 1))
        .metadata_format(MetadataFormat::Ome)
}

/// Every way the writer can store a frame: codec, predictor, interleaving.
fn storages() -> Vec<(Compression, bool, u16, bool)> {
    let mut all = Vec::new();
    for (compression, predictor) in [
        (Compression::None, false),
        (Compression::None, true),
        (Compression::Lzw, true),
        (Compression::PackBits, false),
        (Compression::Deflate, true),
    ] {
        for (spp, planar) in [(1, false), (4, false), (4, true)] {
            all.push((compression, predictor, spp, planar));
        }
    }
    all
}

#[test]
fn half_floats_with_ome_metadata_are_stored_as_the_f32s_they_are() {
    // All 65536: zeros, subnormals, normals to +-65504, infinities, and NaNs
    // with every payload.
    let all: Vec<u16> = (0..=u16::MAX).collect();
    let frames = [le(&all, u16::to_le_bytes)];
    let wide: Vec<f32> = all.iter().map(|&h| half_reference(h)).collect();
    for (compression, predictor, spp, planar) in storages() {
        let what = format!("{compression:?}, predictor {predictor}, spp {spp}, planar {planar}");
        let options = ome(256, 256 / u32::from(spp), SampleType::F16)
            .samples_per_pixel(spp)
            .planar(planar)
            .compression(compression)
            .predictor(predictor);
        let stack = stack_of(options, &frames);
        let frame = stack.frame(0).unwrap();
        let info = frame.info();
        assert_eq!(
            (info.bits_per_sample, info.sample_format, info.predictor),
            (32, SampleFormat::Float, if predictor { 3 } else { 1 }),
            "{what}"
        );
        let xml = stack.description.as_deref().unwrap();
        assert!(xml.contains(r#" Type="float""#), "{what}: {xml}");
        assert!(!xml.contains("Annotation"), "{what}: {xml}");
        assert_eq!(stack.meta.source_format, MetadataFormat::Ome);

        // The samples to the bit: a NaN keeps its payload, zero its sign.
        assert!(
            reads::stored_frame(&frame, ByteOrder::Little).unwrap() == le(&wide, f32::to_le_bytes),
            "{what}"
        );
        // And the values, through the reads that measure.
        let n = 65536 / usize::from(spp);
        for p in 0..usize::from(spp) {
            let values = reads::plane(&frame, File, p).unwrap();
            let doubles = reads::plane(&frame, FileF64, p).unwrap();
            for i in 0..n {
                let at = if planar || spp == 1 {
                    p * n + i
                } else {
                    i * usize::from(spp) + p
                };
                assert_eq!(values[i].to_bits(), wide[at].to_bits(), "{what}: {at:#06x}");
                if wide[at].is_nan() {
                    assert!(doubles[i].is_nan(), "{what}: {at:#06x}");
                } else {
                    let want = f64::from(wide[at]).to_bits();
                    assert_eq!(doubles[i].to_bits(), want, "{what}: {at:#06x}");
                }
            }
        }
    }
}

/// Integers a double holds: everything to 2^53, and past it those whose low
/// bits are zeros, up to the ends of both types.
const EXACT_I64: [i64; 16] = [
    0,
    1,
    -1,
    255,
    -32768,
    i32::MAX as i64,
    (1 << 53) - 1,
    1 << 53,
    -(1 << 53),
    (1 << 53) + 2,
    -(1 << 53) - 2,
    1 << 62,
    i64::MAX - 1023,
    i64::MIN + 1024,
    i64::MIN,
    7,
];
const EXACT_U64: [u64; 16] = [
    0,
    1,
    65535,
    u32::MAX as u64,
    (1 << 53) - 1,
    1 << 53,
    (1 << 53) + 2,
    (1 << 54) + 4,
    1 << 62,
    i64::MAX as u64 - 1023,
    1 << 63,
    (1 << 63) + 2048,
    u64::MAX - 2047,
    u64::MAX - 4095,
    3 << 61,
    7,
];

#[test]
fn wide_integers_with_ome_metadata_are_stored_as_the_doubles_they_are() {
    // Every value twice over, so four samples a pixel leave a row to predict.
    let signed = le(&[EXACT_I64, EXACT_I64].concat(), i64::to_le_bytes);
    let unsigned = le(&[EXACT_U64, EXACT_U64].concat(), u64::to_le_bytes);
    // Through `i128`, which holds both types and, for these, the double too.
    let of_i64 = EXACT_I64.map(i128::from);
    let of_u64 = EXACT_U64.map(i128::from);
    for (t, data, want) in [
        (SampleType::I64, signed, of_i64),
        (SampleType::U64, unsigned, of_u64),
    ] {
        for (compression, predictor, spp, planar) in storages() {
            let what = format!("{t:?}, {compression:?}, {predictor}, spp {spp}, planar {planar}");
            let options = ome(8 / u32::from(spp), 4, t)
                .samples_per_pixel(spp)
                .planar(planar)
                .compression(compression)
                .predictor(predictor);
            let stack = stack_of(options, std::slice::from_ref(&data));
            let frame = stack.frame(0).unwrap();
            let info = frame.info();
            assert_eq!(info.sample_type().unwrap(), SampleType::F64, "{what}");
            assert_eq!(info.predictor, if predictor { 3 } else { 1 }, "{what}");
            let xml = stack.description.as_deref().unwrap();
            assert!(xml.contains(r#" Type="double""#), "{what}: {xml}");
            let stored = reads::stored_frame(&frame, ByteOrder::Little).unwrap();
            let stored = stored.as_chunks::<8>().0;
            assert_eq!(stored.len(), 32, "{what}");
            for (i, bytes) in stored.iter().enumerate() {
                let got = f64::from_le_bytes(*bytes);
                assert_eq!(got as i128, want[i % 16], "{what}: sample {i}");
                assert_eq!(got.fract(), 0.0);
                // A zero is the positive one.
                assert!(got != 0.0 || got.is_sign_positive());
            }
        }
    }
}

#[test]
fn a_wide_integer_no_double_holds_is_refused_by_name() {
    let odd = (1i64 << 53) + 1;
    let i64s = [
        odd,
        -odd,
        // Rounds up to 2^63, which as an `i64` is clamped back to
        // `i64::MAX`: the cast back agrees, and still the double is not it.
        i64::MAX,
        i64::MIN + 1,
    ];
    let u64s = [odd as u64, u64::MAX, u64::MAX - 1023, (1 << 63) + 1];
    let cases = i64s
        .map(|v| (SampleType::I64, v.to_le_bytes(), v.to_string()))
        .into_iter()
        .chain(u64s.map(|v| (SampleType::U64, v.to_le_bytes(), v.to_string())));
    for (t, bad, name) in cases {
        for compression in [Compression::None, Compression::Deflate] {
            let options = ome(3, 2, t).compression(compression);
            let mut w = TiffWriter::new(Cursor::new(Vec::new()), options).unwrap();
            let good = [1u8, 0, 0, 0, 0, 0, 0, 0].repeat(6);
            let mut with_bad = good.clone();
            with_bad[4 * 8..5 * 8].copy_from_slice(&bad);
            w.write_frame_bytes(&good).unwrap();
            let before = w.get_ref().get_ref().clone();

            // Alone, and second in a batch whose first frame is fine.
            let alone = w.write_frame_bytes(&with_bad).unwrap_err();
            let batch = [&good[..], &with_bad[..], &with_bad[..]];
            let batched = w.write_frames_bytes(&batch).unwrap_err();
            for (e, frame) in [(alone, 1), (batched, 2)] {
                assert_eq!(e.kind(), ErrorKind::InvalidInput, "{e}");
                let said = e.to_string();
                let want = format!("sample 4 of frame {frame} is {name},");
                assert!(said.contains(&want), "{said}");
            }

            // Nothing of a refused call is in the file, so the writer goes on
            // as if it had not been made.
            assert_eq!(w.frames_written(), 1);
            assert_eq!(w.get_ref().get_ref(), &before);
            w.write_frame_bytes(&good).unwrap();
            let stack = TiffStack::from_bytes(w.finish().unwrap().into_inner()).unwrap();
            assert_eq!(stack.frames.len(), 2);
            let got = reads::plane(&stack.frame(1).unwrap(), FileF64, 0).unwrap();
            assert_eq!(&got[..], [1.0; 6]);
        }
    }
}

#[test]
fn other_metadata_and_none_store_every_sample_as_given() {
    let types = [
        SampleType::U8,
        SampleType::I8,
        SampleType::U16,
        SampleType::I16,
        SampleType::F16,
        SampleType::U32,
        SampleType::I32,
        SampleType::F32,
        SampleType::U64,
        SampleType::I64,
        SampleType::F64,
    ];
    for t in types {
        // Bits no conversion keeps: 64-bit integers past 2^53, half NaNs.
        let frame: Vec<u8> = (0..6 * t.bytes()).map(|i| (i * 37 + 129) as u8).collect();
        let plain = WriterOptions::new(3, 2, t);
        let mut options = vec![
            plain.clone(),
            plain.clone().description("said"),
            plain.clone().metadata(StackMetaWrite::new(1, 1)),
            // A dialect with no metadata to write in it says nothing.
            plain.clone().metadata_format(MetadataFormat::Ome),
            plain
                .metadata_format(MetadataFormat::Ome)
                .description("said"),
        ];
        // And so does OME metadata of the types it has a name for.
        if !matches!(t, SampleType::F16 | SampleType::U64 | SampleType::I64) {
            options.push(ome(3, 2, t));
        }
        for (i, o) in options.into_iter().enumerate() {
            let stack = stack_of(o, std::slice::from_ref(&frame));
            let read = stack.frame(0).unwrap();
            assert_eq!(read.info().sample_type().unwrap(), t, "{t:?}, options {i}");
            assert_eq!(
                reads::plane(&read, Stored(ByteOrder::Little), 0).unwrap(),
                frame,
                "{t:?}, options {i}"
            );
        }
    }
}

/// The frames of a 2-channel, 3-slice, 2-time-point stack of every half
/// float there is, each plane starting at another one.
fn half_planes() -> Vec<Vec<u16>> {
    (0..12u16)
        .map(|p| (0..=u16::MAX).map(|h| h.wrapping_add(p * 4099)).collect())
        .collect()
}

#[test]
fn kept_half_floats_are_marked_and_read_back_as_half_floats() {
    let planes = half_planes();
    let frames: Vec<Vec<u8>> = planes.iter().map(|p| le(p, u16::to_le_bytes)).collect();
    for (compression, predictor) in [
        (Compression::None, false),
        (Compression::Deflate, true),
        (Compression::Lzw, false),
    ] {
        let what = format!("{compression:?}, predictor {predictor}");
        let options = WriterOptions::new(512, 128, SampleType::F16)
            .metadata(
                StackMetaWrite::new(2, 3)
                    .pixel_size(0.25, 0.5)
                    .channel("DAPI", [0, 0, 255])
                    .channel("GFP", [0, 255, 0]),
            )
            .metadata_format(MetadataFormat::Ome)
            .ome_half_floats(OmeHalfFloats::KeepF16Marked)
            .compression(compression)
            .predictor(predictor);
        let file = file_of(options.clone(), &frames).unwrap();
        let stack = TiffStack::from_bytes(file.clone()).unwrap();

        // The shape is the XML's; nothing in it is put off by the marker.
        let m = &stack.meta;
        assert_eq!(m.source_format, MetadataFormat::Ome, "{what}");
        assert_eq!((m.channels, m.slices, m.frames), (2, 3, 2), "{what}");
        assert_eq!((m.pixel_width, m.pixel_height), (Some(0.25), Some(0.5)));
        assert!(m.has_explicit_luts, "{what}");

        // The planes are the tags'.
        for (i, plane) in planes.iter().enumerate() {
            let frame = stack.frame(i).unwrap();
            let info = frame.info();
            assert_eq!(info.sample_type().unwrap(), SampleType::F16, "{what}");
            assert_eq!(info.predictor, if predictor { 3 } else { 1 }, "{what}");
            let stored = reads::plane(&frame, Stored(ByteOrder::Little), 0).unwrap();
            assert!(stored == frames[i], "{what}: plane {i}");
            let values = reads::plane(&frame, File, 0).unwrap();
            let doubles = reads::plane(&frame, FileF64, 0).unwrap();
            for ((&h, v), d) in plane.iter().zip(&values[..]).zip(&doubles[..]) {
                let want = half_reference(h);
                assert_eq!(v.to_bits(), want.to_bits(), "{what}: {h:#06x}");
                if want.is_nan() {
                    assert!(d.is_nan(), "{what}: {h:#06x}");
                } else {
                    assert_eq!(d.to_bits(), f64::from(want).to_bits(), "{what}: {h:#06x}");
                }
            }
        }

        // The document says `float`, which is as near as it can, and beside it
        // that the samples are halves.
        let root = xml_tree(stack.description.as_deref().unwrap()).expect("well-formed");
        let image = child(&root, "Image");
        assert_eq!(attribute(child(image, "Pixels"), "Type"), "float");
        let annotation = child(child(&root, "StructuredAnnotations"), "MapAnnotation");
        assert_eq!(
            attribute(child(image, "AnnotationRef"), "ID"),
            attribute(annotation, "ID")
        );
        assert_eq!(
            attribute(annotation, "Namespace"),
            "https://github.com/konung-yaropolk/FastTIFF"
        );
        let said = child(child(annotation, "Value"), "M");
        assert_eq!(
            (attribute(said, "K"), said.text.as_str()),
            ("SampleType", "float16")
        );

        // The pixels and their tags are those of the same file with no
        // metadata at all: everything up to the directory.
        let plain = WriterOptions::new(512, 128, SampleType::F16)
            .compression(compression)
            .predictor(predictor);
        let plain = file_of(plain, &frames).unwrap();
        let pixels = TiffStack::from_bytes(plain.clone()).unwrap().frames[11].clone();
        let end = (pixels.strip_offsets.last().unwrap() + pixels.strip_byte_counts.last().unwrap())
            as usize;
        assert!(file[16..end] == plain[16..end], "{what}");
    }
}

fn child<'a>(of: &'a XmlElement, name: &str) -> &'a XmlElement {
    let mut named = of.children.iter().filter(|c| c.name == name);
    let first = named.next().unwrap_or_else(|| panic!("no {name}: {of:#?}"));
    assert!(named.next().is_none(), "more than one {name}");
    first
}

fn attribute<'a>(of: &'a XmlElement, name: &str) -> &'a str {
    of.attributes
        .iter()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v.as_str())
        .unwrap_or_else(|| panic!("no {name}: {of:#?}"))
}

/// The switch is about half floats under OME metadata and nothing else.
#[test]
fn the_half_float_switch_touches_nothing_else() {
    // Not the files whole: the document has a UUID of its own in each.
    let stored = |o: WriterOptions, frame: &[u8]| {
        let stack = stack_of(o, &[frame.to_vec()]);
        let xml = stack.description.as_deref().unwrap();
        assert!(!xml.contains("Annotation"), "{xml}");
        let read = stack.frame(0).unwrap();
        (
            read.info().sample_type().unwrap(),
            reads::stored_frame(&read, ByteOrder::Little).unwrap(),
        )
    };
    for (t, frame) in [
        (SampleType::U16, vec![7; 8]),
        (SampleType::F32, vec![7; 16]),
        (SampleType::I64, le(&[0, 1, -1, 1 << 60], i64::to_le_bytes)),
    ] {
        let keep = ome(2, 2, t).ome_half_floats(OmeHalfFloats::KeepF16Marked);
        assert_eq!(stored(keep, &frame), stored(ome(2, 2, t), &frame), "{t:?}");
    }
    // Half floats without OME metadata: the same file, to the byte.
    let frame = le(&[0x3c00u16, 0x7e01, 0x8000, 1], u16::to_le_bytes);
    let plain = WriterOptions::new(2, 2, SampleType::F16);
    for o in [
        plain.clone(),
        plain.clone().metadata(StackMetaWrite::new(1, 1)),
        plain.metadata_format(MetadataFormat::Ome),
    ] {
        let keep = o.clone().ome_half_floats(OmeHalfFloats::KeepF16Marked);
        let frames = [frame.clone()];
        assert!(file_of(keep, &frames).unwrap() == file_of(o, &frames).unwrap());
    }
}

/// A batch converts on several threads and is the file the frames make one at
/// a time, as it is for samples that need no converting.
#[test]
fn a_converted_batch_is_the_file_its_frames_make() {
    let halves: Vec<Vec<u8>> = half_planes()
        .iter()
        .map(|p| le(&p[..4096], u16::to_le_bytes))
        .collect();
    let integers: Vec<Vec<u8>> = (0..7i64)
        .map(|f| {
            let values: Vec<i64> = (0..4096).map(|i| (i - 2000) * (f + 1) * 977).collect();
            le(&values, i64::to_le_bytes)
        })
        .collect();
    for (t, frames) in [(SampleType::F16, halves), (SampleType::I64, integers)] {
        for compression in [Compression::None, Compression::Lzw] {
            let options = WriterOptions::new(64, 64, t)
                .metadata_format(MetadataFormat::Ome)
                .metadata(StackMetaWrite::new(1, 1))
                .predictor(true)
                .rows_per_strip(10)
                .compression(compression);
            let mut w = TiffWriter::new(Cursor::new(Vec::new()), options.clone()).unwrap();
            let batch: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
            w.write_frames_bytes(&batch[..1]).unwrap();
            w.write_frames_bytes(&batch[1..]).unwrap();
            w.write_frames_bytes(&[]).unwrap();
            // A description of its own, for the UUID in the other.
            w.set_description("the same").unwrap();
            let mut one = TiffWriter::new(Cursor::new(Vec::new()), options).unwrap();
            for f in &batch {
                one.write_frame_bytes(f).unwrap();
            }
            one.set_description("the same").unwrap();
            let (batched, singly) = (w.finish().unwrap(), one.finish().unwrap());
            assert!(
                batched.into_inner() == singly.into_inner(),
                "{t:?}, {compression:?}"
            );
        }
    }
}

/// How the samples are stored follows the metadata until the first frame is
/// in the file, and then stays.
#[test]
fn the_first_frame_settles_how_samples_are_stored() {
    let writer = |t: SampleType, o: fn(WriterOptions) -> WriterOptions| {
        let options = WriterOptions::new(2, 1, t).metadata_format(MetadataFormat::Ome);
        TiffWriter::new(Cursor::new(Vec::new()), o(options)).unwrap()
    };
    let finished = |w: TiffWriter<Cursor<Vec<u8>>>| {
        let stack = TiffStack::from_bytes(w.finish().unwrap().into_inner()).unwrap();
        let t = stack.frame(0).unwrap().info().sample_type().unwrap();
        let values = reads::plane(&stack.frame(0).unwrap(), FileF64, 0)
            .unwrap()
            .to_vec();
        (t, values, stack.description.unwrap_or_default())
    };
    let given = StackMetaWrite::new(1, 1);
    for (t, wide, frame) in [
        (
            SampleType::F16,
            SampleType::F32,
            le(&[0x3c00u16, 0xc000], u16::to_le_bytes),
        ),
        (
            SampleType::I64,
            SampleType::F64,
            le(&[1i64, -2], i64::to_le_bytes),
        ),
        (
            SampleType::U64,
            SampleType::F64,
            le(&[1u64, 1 << 63], u64::to_le_bytes),
        ),
    ] {
        let second = if t == SampleType::U64 {
            2f64.powi(63)
        } else {
            -2.0
        };

        // OME metadata that comes before the first frame is in time.
        let mut w = writer(t, |o| o);
        w.set_metadata(given.clone()).unwrap();
        w.write_frame_bytes(&frame).unwrap();
        let (stored, values, xml) = finished(w);
        assert_eq!((stored, &values[..]), (wide, &[1.0, second][..]));
        assert!(xml.contains("<OME"), "{xml}");

        // After one it is too late; the writer keeps what it has, and goes on.
        let mut w = writer(t, |o| o.description("said"));
        w.write_frame_bytes(&frame).unwrap();
        let e = w.set_metadata(given.clone()).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidInput);
        let want = format!("in the file as {t:?} samples");
        assert!(e.to_string().contains(&want), "{e}");
        w.write_frame_bytes(&frame).unwrap();
        let (stored, values, text) = finished(w);
        assert_eq!((stored, &values[..]), (t, &[1.0, second][..]));
        assert_eq!(text, "said");

        // Started with some, it can be replaced at any point, by text too.
        let mut w = writer(t, |o| o.metadata(StackMetaWrite::new(1, 1)));
        w.write_frame_bytes(&frame).unwrap();
        w.set_metadata(given.clone().unit("nm").pixel_size(3.0, 3.0))
            .unwrap();
        w.set_description("said").unwrap();
        w.set_metadata(given.clone().unit("nm").pixel_size(3.0, 3.0))
            .unwrap();
        let (stored, values, xml) = finished(w);
        assert_eq!((stored, &values[..]), (wide, &[1.0, second][..]));
        assert!(xml.contains(r#"PhysicalSizeXUnit="nm""#), "{xml}");

        // Replaced by text before a frame, there is no OME metadata to store
        // them for.
        let mut w = writer(t, |o| o.metadata(StackMetaWrite::new(1, 1)));
        w.set_description("said").unwrap();
        w.write_frame_bytes(&frame).unwrap();
        assert_eq!(finished(w).0, t);
    }

    // Half floats that are to be kept are stored one way all along.
    let mut w = writer(SampleType::F16, |o| {
        o.ome_half_floats(OmeHalfFloats::KeepF16Marked)
    });
    w.write_frame_bytes(&[0, 0x3c, 0, 0xc0]).unwrap();
    w.set_metadata(given).unwrap();
    let (stored, values, xml) = finished(w);
    assert_eq!((stored, &values[..]), (SampleType::F16, &[1.0, -2.0][..]));
    assert!(xml.contains("float16"), "{xml}");
}

/// The frame that has to fit in memory is the one the file stores.
#[test]
#[cfg(target_pointer_width = "64")]
fn a_frame_too_large_once_widened_is_too_large() {
    let side = 1 << 31;
    let sink = || Cursor::new(Vec::new());
    let plain = WriterOptions::new(side, side, SampleType::F16);
    let mut w =
        TiffWriter::new(sink(), plain.clone().metadata_format(MetadataFormat::Ome)).unwrap();
    let e = w.set_metadata(StackMetaWrite::new(1, 1)).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::TooLarge, "{e}");
    let e = TiffWriter::new(sink(), ome(side, side, SampleType::F16))
        .map(drop)
        .unwrap_err();
    assert_eq!(e.kind(), ErrorKind::TooLarge, "{e}");
    assert!(e.to_string().contains("4 byte(s)/sample"), "{e}");
    assert!(TiffWriter::new(sink(), plain).is_ok());
    // The caller's bytes are counted in the caller's type.
    let mut w = TiffWriter::new(sink(), ome(3, 2, SampleType::F16)).unwrap();
    let e = w.write_frame_bytes(&[0; 24]).unwrap_err().to_string();
    assert!(e.contains("16-bit) needs exactly 12"), "{e}");
}
