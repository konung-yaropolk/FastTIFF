//! Embedded TIFFs of the types a frame's samples are read natively from, and
//! the note 64-bit integers are owed.

use super::*;
use fast_tiff_lib::{SampleType, TiffWriter, WriterOptions};
use std::io::Cursor;

/// What an import logged.
#[derive(Default)]
struct Notes(Vec<String>);

impl ImportHost for Notes {
    fn progress(&mut self, _: f32) -> bool {
        true
    }
    fn log(&mut self, message: &str) {
        self.0.push(message.to_owned());
    }
}

/// A one-frame TIFF of `st`, `bytes` its samples little-endian, read as an
/// embedded payload: the image, and what it logged.
fn embedded(st: SampleType, w: u32, bytes: &[u8]) -> (ImageResult, Vec<String>) {
    let opts = WriterOptions::new(w, 1, st);
    let mut wr = TiffWriter::new(Cursor::new(Vec::new()), opts).unwrap();
    wr.write_frame_bytes(bytes).unwrap();
    let file = wr.finish().unwrap().into_inner();
    let mut notes = Notes::default();
    let result = read(file, "embedded", &mut notes).unwrap();
    result.image.validate().unwrap();
    (result.image, notes.0)
}

/// Signed 16- and 8-bit samples are read as they are stored, an 8-bit one
/// sign-extended, and carried as their bits in `U16`: the ends of each type
/// and -1, which a sign mistake turns into 255 or 65 535.
#[test]
fn signed_samples_arrive_as_their_bits() {
    let i16s = [i16::MIN, -1, 0, i16::MAX];
    let bytes: Vec<u8> = i16s.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (image, notes) = embedded(SampleType::I16, 4, &bytes);
    assert_eq!(image.pixel_type, PixelType::I16);
    assert_eq!(
        image.planes[0],
        PlaneData::U16(i16s.map(|v| v as u16).to_vec())
    );
    assert!(notes.is_empty(), "{notes:?}");

    let i8s = [i8::MIN, -1, 0, i8::MAX];
    let bytes: Vec<u8> = i8s.iter().map(|&v| v as u8).collect();
    let (image, notes) = embedded(SampleType::I8, 4, &bytes);
    assert_eq!(image.pixel_type, PixelType::I16);
    assert_eq!(
        image.planes[0],
        PlaneData::U16(i8s.map(|v| i16::from(v) as u16).to_vec())
    );
    assert!(notes.is_empty(), "{notes:?}");
}

/// 64-bit integers open as doubles, each the nearest one — 2^53 + 1 is 2^53
/// — and the import says where they stop being exact, as a dataset of them
/// does. Doubles and 32-bit integers, which arrive exactly, say nothing.
#[test]
fn a_64_bit_integer_tiff_opens_as_doubles_and_says_so() {
    let big = (1i64 << 53) + 1;
    let i64s = [big, -5];
    let bytes: Vec<u8> = i64s.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (image, notes) = embedded(SampleType::I64, 2, &bytes);
    assert_eq!(image.pixel_type, PixelType::F64);
    assert_eq!(image.planes[0], PlaneData::F64(vec![2f64.powi(53), -5.0]));
    assert_eq!(notes.len(), 1, "{notes:?}");
    assert!(
        notes[0].starts_with("int64") && notes[0].contains("9007199254740992"),
        "{notes:?}"
    );

    let u64s = [u64::MAX, 7];
    let bytes: Vec<u8> = u64s.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (image, notes) = embedded(SampleType::U64, 2, &bytes);
    assert_eq!(image.planes[0], PlaneData::F64(vec![u64::MAX as f64, 7.0]));
    assert_eq!(notes.len(), 1, "{notes:?}");
    assert!(notes[0].starts_with("uint64"), "{notes:?}");

    for st in [SampleType::F64, SampleType::I32, SampleType::U32] {
        let (_, notes) = embedded(st, 1, &vec![0u8; st.bytes()]);
        assert!(notes.is_empty(), "{st:?}: {notes:?}");
    }
}
