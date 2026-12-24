#![cfg(all(feature = "plugin-hdf5", not(target_arch = "wasm32")))]
use fast_tiff_viewer::plugins::Registry;
use fasttiff_plugin_api::{
    Confidence, ImportHost, ImportRequest, Importer, ParamKind, ParamValue, Params, PixelType,
    PlaneData,
};
use std::path::Path;

struct Host;
impl ImportHost for Host {
    fn progress(&mut self, _: f32) -> bool {
        true
    }
    fn log(&mut self, _: &str) {}
}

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

#[test]
fn select_one_dataset_through_the_registry() {
    // Small local fixture with a 512-byte HDF5 user block, a cyclic group link,
    // a coordinate vector, a deflated signed volume, RGB pixels and a two-page TIFF.
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hdf5-selection.h5");
    let mut reg = Registry::new(fasttiff_builtin_plugins::register);
    let head = Registry::read_head(&path);
    let (index, confidence) = reg.importers_for(&path, &head)[0];
    assert_eq!(confidence, Confidence::Certain);
    let plugin = &mut reg.importer_mut(index).unwrap().importer;
    let decls = plugin.dialog(&path).unwrap();
    let [choice] = &decls[..] else {
        panic!("expected dataset picker: {decls:?}")
    };
    let ParamKind::Choice { options, .. } = &choice.kind else {
        panic!("expected choices")
    };
    assert_eq!(options.len(), 4);
    let mut read = |dataset: &str| {
        let i = options.iter().position(|s| s.starts_with(dataset)).unwrap();
        let mut params = Params::new();
        params.set(choice.key.clone(), ParamValue::Choice(i));
        let result = plugin
            .import(
                &ImportRequest {
                    path: path.clone(),
                    params,
                },
                &mut Host,
            )
            .unwrap();
        result.image.validate().unwrap();
        assert!(result.info.unwrap().description.unwrap().contains(dataset));
        result.image
    };
    let volume = read("/images/stack");
    assert_eq!(
        (
            volume.width,
            volume.height,
            volume.slices,
            volume.pixel_type
        ),
        (5, 4, 3, PixelType::I16)
    );
    assert_eq!(
        volume.planes[0],
        PlaneData::U16((-20i16..0).map(|v| v as u16).collect())
    );
    assert_eq!(volume.planes[2], PlaneData::U16((20..40).collect()));
    let rgb = read("/images/color");
    assert_eq!((rgb.width, rgb.height, rgb.channels), (3, 2, 3));
    assert_eq!(rgb.planes[1], PlaneData::U8(vec![1, 4, 7, 10, 13, 16]));
    let xy = read("/images/xy");
    assert_eq!((xy.width, xy.height), (3, 2));
    assert_eq!(xy.planes[0], PlaneData::U8(vec![0, 2, 4, 1, 3, 5]));
    let tif = read("/images/bytes");
    assert_eq!((tif.width, tif.height, tif.planes.len()), (3, 2, 2));
    assert_eq!(tif.planes[1], PlaneData::U16((6..12).collect()));
    assert!(plugin
        .import(
            &ImportRequest {
                path,
                params: Params::new()
            },
            &mut Host
        )
        .is_err());
}

#[test]
fn matching_images_become_frames_in_dataset_path_order() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hdf5-groups.h5");
    let mut reg = Registry::new(fasttiff_builtin_plugins::register);
    let (index, _) = reg.importers_for(&path, &Registry::read_head(&path))[0];
    let plugin = &mut reg.importer_mut(index).unwrap().importer;
    let decls = plugin.dialog(&path).unwrap();
    let ParamKind::Choice { options, .. } = &decls[0].kind else {
        panic!("expected dataset picker")
    };
    assert_eq!(
        &options[..2],
        ["All 30x30 images (5 frames)", "All 80x80 images (3 frames)"]
    );
    assert_eq!(options.len(), 2 + 11);
    assert!(options[2..].iter().all(|label| label.starts_with('/')));
    let mut read = |index| {
        let mut params = Params::new();
        params.set(&decls[0].key, ParamValue::Choice(index));
        plugin
            .import(
                &ImportRequest {
                    path: path.clone(),
                    params,
                },
                &mut Host,
            )
            .unwrap()
    };
    let result = read(0);
    let image = result.image;
    image.validate().unwrap();
    assert_eq!(
        (
            image.width,
            image.height,
            image.frames,
            image.slices,
            image.channels
        ),
        (30, 30, 5, 1, 1)
    );
    for (frame, expected) in image.planes.iter().zip([255., -32768., 65535., 4., 5.]) {
        assert_eq!(frame, &PlaneData::F32(vec![expected; 900]));
    }
    assert!(result
        .info
        .unwrap()
        .description
        .unwrap()
        .contains("/small/1\n/small/2.tif\n/small/3"));
    let image = read(1).image;
    image.validate().unwrap();
    assert_eq!(
        (image.width, image.height, image.frames, image.pixel_type),
        (80, 80, 3, PixelType::U16)
    );
    assert_eq!(image.planes[2], PlaneData::U16(vec![2; 6400]));
    let single = read(2).image;
    assert_eq!((single.width, single.height, single.frames), (80, 80, 1));
}

/// 32- and 64-bit datasets keep their values: 32-bit integers in their own
/// types, doubles bit for bit (`-0.0`, the infinities and a `NaN`'s payload
/// included), and 64-bit integers as the nearest double, exact to 2^53. So
/// do embedded TIFFs of them, and a group gathering them, whose one type
/// holding every frame's values is `F64`.
///
/// `tests/fixtures/hdf5-wide.h5` is seven small datasets written by h5py
/// 3.16 from numpy arrays of these values: `/wide/{f64,i32,u32,i64,u64}`,
/// 3 x 4 each, and `/tiff/i32.tif` and `/tiff/f64.tif`, the first six values
/// of the `i32` and `f64` ones as a TIFF from tifffile (`metadata=None`),
/// 3 x 2 and 2 x 3, stored as bytes.
#[test]
fn wide_datasets_keep_their_values() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hdf5-wide.h5");
    let mut reg = Registry::new(fasttiff_builtin_plugins::register);
    let (index, _) = reg.importers_for(&path, &Registry::read_head(&path))[0];
    let plugin = &mut reg.importer_mut(index).unwrap().importer;
    let decls = plugin.dialog(&path).unwrap();
    let ParamKind::Choice { options, .. } = &decls[0].kind else {
        panic!("expected dataset picker")
    };
    assert_eq!(options[0], "All 4x3 images (5 frames)", "{options:?}");
    let mut read = |label: &str| {
        let i = options
            .iter()
            .position(|s| s.starts_with(label))
            .unwrap_or_else(|| panic!("{label} is not offered: {options:?}"));
        let mut params = Params::new();
        params.set(&decls[0].key, ParamValue::Choice(i));
        let mut notes = Notes::default();
        let image = plugin
            .import(
                &ImportRequest {
                    path: path.clone(),
                    params,
                },
                &mut notes,
            )
            .unwrap()
            .image;
        image.validate().unwrap();
        (image, notes.0)
    };
    // What a 64-bit integer dataset is owed, as the NIfTI importer says it:
    // where its doubles stop being exact.
    let widened = |notes: &[String], name: &str| {
        notes.len() == 1 && notes[0].starts_with(name) && notes[0].contains("9007199254740992")
    };
    let nan = f64::from_bits(0x7ff8_0000_0000_beef);
    let f64s = [
        0.1,
        -0.0,
        1e300,
        16_777_217.5,
        -1e-300,
        f64::INFINITY,
        f64::NEG_INFINITY,
        2f64.powi(53) + 2.0,
        1.0,
        2.0,
        3.0,
        nan,
    ];
    let i32s: [i32; 12] = [
        i32::MIN,
        -1,
        0,
        16_777_217,
        i32::MAX,
        5,
        -16_777_217,
        7,
        8,
        9,
        10,
        11,
    ];
    let u32s: [u32; 12] = [
        0,
        16_777_217,
        3_000_000_001,
        u32::MAX,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
    ];
    let i64s: [i64; 12] = [
        -(1 << 53),
        1 << 53,
        (1 << 53) + 1,
        i64::MAX,
        i64::MIN,
        -1,
        0,
        1,
        2,
        3,
        4,
        5,
    ];
    let u64s: [u64; 12] = [
        0,
        1 << 53,
        (1 << 53) + 1,
        u64::MAX,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
    ];
    // Doubles compared by their bits, so `-0.0` and the `NaN` payload count.
    let bits = |plane: &PlaneData| match plane {
        PlaneData::F64(v) => v.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        other => panic!("expected the f64 lane, got {:?}", other.pixel_type()),
    };
    let doubles = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();

    let (f64_image, notes) = read("/wide/f64");
    assert!(notes.is_empty(), "doubles arrive exactly: {notes:?}");
    assert_eq!(f64_image.pixel_type, PixelType::F64);
    assert_eq!(bits(&f64_image.planes[0]), doubles(&f64s));

    let (i32_image, notes) = read("/wide/i32");
    assert!(notes.is_empty(), "{notes:?}");
    assert_eq!(i32_image.pixel_type, PixelType::I32);
    let i32_bits: Vec<u32> = i32s.iter().map(|&v| v as u32).collect();
    assert_eq!(i32_image.planes[0], PlaneData::U32(i32_bits.clone()));

    let (u32_image, notes) = read("/wide/u32");
    assert!(notes.is_empty(), "{notes:?}");
    assert_eq!(u32_image.pixel_type, PixelType::U32);
    assert_eq!(u32_image.planes[0], PlaneData::U32(u32s.to_vec()));

    // The nearest doubles: 2^53 + 1 is 2^53, the ends of each type their
    // powers of two.
    let (i64_image, notes) = read("/wide/i64");
    assert!(widened(&notes, "int64"), "{notes:?}");
    assert_eq!(i64_image.pixel_type, PixelType::F64);
    let i64s_f64: Vec<f64> = i64s.iter().map(|&v| v as f64).collect();
    assert_eq!(i64_image.planes[0], PlaneData::F64(i64s_f64.clone()));
    assert_eq!(
        &bits(&i64_image.planes[0])[1..4],
        &doubles(&[2f64.powi(53), 2f64.powi(53), 2f64.powi(63)])
    );
    let (u64_image, notes) = read("/wide/u64");
    assert!(widened(&notes, "uint64"), "{notes:?}");
    assert_eq!(u64_image.pixel_type, PixelType::F64);
    let u64s_f64: Vec<f64> = u64s.iter().map(|&v| v as f64).collect();
    assert_eq!(u64_image.planes[0], PlaneData::F64(u64s_f64.clone()));

    let (tif, notes) = read("/tiff/i32.tif");
    assert!(notes.is_empty(), "{notes:?}");
    assert_eq!(
        (tif.width, tif.height, tif.pixel_type),
        (3, 2, PixelType::I32)
    );
    assert_eq!(tif.planes[0], PlaneData::U32(i32_bits[..6].to_vec()));
    let (tif, notes) = read("/tiff/f64.tif");
    assert!(notes.is_empty(), "{notes:?}");
    assert_eq!(
        (tif.width, tif.height, tif.pixel_type),
        (2, 3, PixelType::F64)
    );
    assert_eq!(bits(&tif.planes[0]), doubles(&f64s[..6]));

    // The five as frames of one stack, in path order, each value as the
    // double it is.
    let (stack, notes) = read("All 4x3 images");
    assert_eq!((stack.frames, stack.pixel_type), (5, PixelType::F64));
    // Each 64-bit integer member's note, once.
    assert_eq!(notes.len(), 2, "{notes:?}");
    assert!(
        widened(&notes[..1], "int64") && widened(&notes[1..], "uint64"),
        "{notes:?}"
    );
    let as_f64 = |v: &[f64]| doubles(v);
    let i32s_f64: Vec<f64> = i32s.iter().map(|&v| f64::from(v)).collect();
    let u32s_f64: Vec<f64> = u32s.iter().map(|&v| f64::from(v)).collect();
    for (frame, want) in stack.planes.iter().zip([
        as_f64(&f64s),
        as_f64(&i32s_f64),
        as_f64(&i64s_f64),
        as_f64(&u32s_f64),
        as_f64(&u64s_f64),
    ]) {
        assert_eq!(bits(frame), want);
    }
}
