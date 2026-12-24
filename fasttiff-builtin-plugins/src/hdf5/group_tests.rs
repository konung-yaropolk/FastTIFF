//! Frames of different sample types gathered into one stack: the type they
//! are stored in, and what becomes of each sample on the way.

use super::*;
use PixelType::*;

const EVERY_TYPE: [PixelType; 7] = [U8, U16, I16, F32, U32, I32, F64];

/// The values a test plane of `ty` holds: its ends, and what is past `f32`'s
/// integers or a double's seventh digit where it has them.
fn extremes(ty: PixelType) -> Vec<f64> {
    match ty {
        U8 => vec![0.0, 1.0, 255.0],
        U16 => vec![0.0, 40_000.0, 65_535.0],
        I16 => vec![-32_768.0, -1.0, 32_767.0],
        F32 => vec![-0.25, f64::from(f32::MIN_POSITIVE), f64::from(f32::MAX)],
        U32 => vec![0.0, 16_777_217.0, u32::MAX as f64],
        I32 => vec![i32::MIN as f64, -16_777_217.0, i32::MAX as f64],
        F64 => vec![0.1, -1e300, 16_777_217.5],
    }
}

/// A plane's samples as the values they are, `ty` saying what the bits of its
/// lane mean. Every value a plane carries is a double exactly.
fn values_of(plane: PlaneRef<'_>, ty: PixelType) -> Vec<f64> {
    match plane {
        PlaneRef::U8(v) => v.iter().map(|&x| f64::from(x)).collect(),
        PlaneRef::U16(v) if ty == I16 => v.iter().map(|&x| f64::from(x as i16)).collect(),
        PlaneRef::U16(v) => v.iter().map(|&x| f64::from(x)).collect(),
        PlaneRef::F32(v) => v.iter().map(|&x| f64::from(x)).collect(),
        PlaneRef::U32(v) if ty == I32 => v.iter().map(|&x| f64::from(x as i32)).collect(),
        PlaneRef::U32(v) => v.iter().map(|&x| f64::from(x)).collect(),
        PlaneRef::F64(v) => v.to_vec(),
    }
}

/// A one-plane image of `ty` holding `values`, signed ones as their bits.
fn image_of(ty: PixelType, values: &[f64]) -> ImageResult {
    let plane = match ty {
        U8 => PlaneData::U8(values.iter().map(|&v| v as u8).collect()),
        U16 => PlaneData::U16(values.iter().map(|&v| v as u16).collect()),
        I16 => PlaneData::U16(values.iter().map(|&v| v as i16 as u16).collect()),
        F32 => PlaneData::F32(values.iter().map(|&v| v as f32).collect()),
        U32 => PlaneData::U32(values.iter().map(|&v| v as u32).collect()),
        I32 => PlaneData::U32(values.iter().map(|&v| v as i32 as u32).collect()),
        F64 => PlaneData::F64(values.to_vec()),
    };
    ImageResult {
        width: values.len() as u32,
        height: 1,
        channels: 1,
        slices: 1,
        frames: 1,
        pixel_type: ty,
        planes: vec![plane],
        channel_colors: Vec::new(),
        metadata: None,
        name: "frame".into(),
    }
}

/// For every pair of types, the one their frames are stored in holds every
/// value of both, and is the narrowest that does: no sample is rounded, and
/// no frame doubles for nothing. Before the wide lanes every mix but `U8`
/// with one other type was `F32`, which rounds a 32-bit integer past 2^24 and
/// a double past its seventh digit.
#[test]
fn frames_of_two_types_are_stored_in_the_narrowest_that_holds_both() {
    for a in EVERY_TYPE {
        for b in EVERY_TYPE {
            let ty = common_type(&[a, b]);
            assert_eq!(ty, common_type(&[b, a]), "{a:?} with {b:?}");
            assert!(holds(ty, a) && holds(ty, b), "{a:?} with {b:?}: {ty:?}");
            let narrower = EVERY_TYPE
                .into_iter()
                .filter(|&t| t.bytes() < ty.bytes())
                .find(|&t| holds(t, a) && holds(t, b));
            assert_eq!(narrower, None, "{a:?} with {b:?}: {ty:?}");
        }
    }
    for (a, b, want) in [
        (U8, I16, I16),
        (U16, I16, F32),
        (U16, U32, U32),
        (I16, I32, I32),
        (U16, I32, I32),
        (I16, U32, F64),
        (U32, I32, F64),
        (F32, I32, F64),
        (F32, U16, F32),
        (F64, U8, F64),
    ] {
        assert_eq!(common_type(&[a, b]), want, "{a:?} with {b:?}");
    }
}

/// A group's type is chosen from every member's at once, so the order the
/// frames come in does not change it: `U16`, `I16` and `I32` frames are
/// `I32` in every order, where taking them a pair at a time made `F32` of the
/// first two and then `F64` of that and the third, twice the memory for the
/// same values. And of every three types it is the narrowest that holds all
/// of them.
#[test]
fn a_groups_type_does_not_depend_on_the_order_of_its_frames() {
    let mixed = [U16, I16, I32];
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let types = order.map(|i| mixed[i]);
        assert_eq!(common_type(&types), I32, "{types:?}");
    }
    for a in EVERY_TYPE {
        for b in EVERY_TYPE {
            for c in EVERY_TYPE {
                let ty = common_type(&[a, b, c]);
                assert_eq!(ty, common_type(&[c, a, b]), "{a:?}, {b:?}, {c:?}");
                assert_eq!(ty, common_type(&[b, c, a]), "{a:?}, {b:?}, {c:?}");
                assert!(
                    [a, b, c].iter().all(|&t| holds(ty, t)),
                    "{a:?}, {b:?}, {c:?}: {ty:?}"
                );
                let narrower = EVERY_TYPE
                    .into_iter()
                    .filter(|&t| t.bytes() < ty.bytes())
                    .find(|&t| [a, b, c].iter().all(|&s| holds(t, s)));
                assert_eq!(narrower, None, "{a:?}, {b:?}, {c:?}: {ty:?}");
            }
        }
    }
    assert_eq!(common_type(&[I32]), I32);
}

/// A frame promoted into the type a mix of frames is stored in keeps every
/// value, bit for bit where the value is a double's: the ends of every type,
/// 2^24 + 1, a double's last digits.
#[test]
fn a_promoted_frame_keeps_every_value() {
    for from in EVERY_TYPE {
        for to in EVERY_TYPE.into_iter().filter(|&to| holds(to, from)) {
            let values = extremes(from);
            let mut image = image_of(from, &values);
            promote(&mut image, to);
            assert_eq!(image.pixel_type, to, "{from:?} into {to:?}");
            let got = values_of(image.planes[0].as_plane_ref(), to);
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&values), "{from:?} into {to:?}");
            assert!(image.planes[0].as_plane_ref().carries(to), "{to:?}");
        }
    }
}
