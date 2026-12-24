//! The pieces the four tools share: the plane index, the sample width, and the
//! checkbox that decides where a result goes.

use super::*;
// Named here, not taken from `super`, which imports them only with the
// checkbox: the store's tests build without it.
use fasttiff_plugin_api::{ImageSpec, Outcome, StreamTarget};

#[cfg(feature = "_shared-deliver")]
use fasttiff_plugin_api::{ImageResult, ParamValue, Params};

// The plane order these tools rely on — channel fastest, then Z, then T — is
// pinned where it can actually be got wrong: in `tests/it/plugins.rs`, against a
// real stack whose every plane carries its own `(c, z, t)`. There is no
// formula here to unit-test, because none of the tools computes an index.
// Each chooses which `(z, t)` pairs to walk and hands them to `push_planes`
// already in order, so the order is the loop nesting and the integration
// tests are what hold it.

// ------------------------------------------------------------- sample width

/// A tool here changes which planes there are, not what a sample means, so the
/// width it was handed is the width it gives back — a stabilised 16-bit
/// recording is a 16-bit recording, which a non-rigid run, the default, used
/// to widen to float.
#[test]
fn the_sample_width_survives() {
    for (src, want) in [
        (PixelType::U8, Store::U8),
        (PixelType::U16, Store::U16),
        (PixelType::I16, Store::I16),
        (PixelType::F32, Store::F32),
        (PixelType::U32, Store::U32),
        (PixelType::I32, Store::I32),
        (PixelType::F64, Store::F64),
    ] {
        assert_eq!(Store::of(src), want);
        assert_eq!(want.pixel_type(), src);
    }
}

/// The wide widths store through the same narrowing, in their own lanes: a
/// 32-bit signed sample as its bits in `U32`, clamped at the ends of its
/// range and `NaN` at the bottom, and a double as the `f32` it was given.
/// What `f32` rounded before the store saw it stays rounded — 2^24 + 1 is
/// already 2^24 as an `f32` — which is why a tool keeping 32-bit samples
/// exact moves them rather than computing them.
#[test]
fn the_wide_widths_store_in_their_own_lanes() {
    let v = vec![-3e9, -2.5, 2.5, 3e9, f32::NAN, 16_777_217.0];
    match Store::I32.plane(v.clone()) {
        PlaneData::U32(back) => {
            let signed: Vec<i32> = back.iter().map(|&x| x as i32).collect();
            assert_eq!(
                signed,
                vec![i32::MIN, -3, 3, i32::MAX, i32::MIN, 16_777_216]
            );
        }
        other => panic!("{:?}", other.pixel_type()),
    }
    match Store::U32.plane(v.clone()) {
        PlaneData::U32(back) => assert_eq!(back, vec![0, 0, 3, 3_000_000_000, 0, 16_777_216]),
        other => panic!("{:?}", other.pixel_type()),
    }
    match Store::F64.plane(vec![0.1, -0.0]) {
        PlaneData::F64(back) => assert_eq!(
            back.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            vec![f64::from(0.1f32).to_bits(), (-0.0f64).to_bits()]
        ),
        other => panic!("{:?}", other.pixel_type()),
    }
    // And the kept buffer lends the same samples.
    let mut kept = Stored::default();
    for store in [Store::U32, Store::I32, Store::F64] {
        let lent = format!("{:?}", store.encode(&v, &mut kept));
        let owned = format!("{:?}", store.plane(v.clone()).as_plane_ref());
        assert_eq!(lent, owned, "{store:?}");
    }
}

/// Every value of a width round-trips through `f32` exactly.
///
/// The whole justification for reading as float and storing back narrow:
/// `f32` has a 24-bit mantissa, so every `u16` and every `i16` is exactly
/// representable and nothing is lost on the way through.
#[test]
fn every_integer_sample_round_trips_exactly() {
    let bytes: Vec<u8> = (0..=u8::MAX).collect();
    let as_f32: Vec<f32> = bytes.iter().map(|&v| v as f32).collect();
    match Store::U8.plane(as_f32) {
        PlaneData::U8(back) => assert_eq!(back, bytes),
        other => panic!("{:?}", other.pixel_type()),
    }

    let words: Vec<u16> = (0..=u16::MAX).collect();
    let as_f32: Vec<f32> = words.iter().map(|&v| v as f32).collect();
    match Store::U16.plane(as_f32) {
        PlaneData::U16(back) => assert_eq!(back, words),
        other => panic!("{:?}", other.pixel_type()),
    }

    // Signed samples travel as the same sixteen bits in the `U16` lane.
    let signed: Vec<i16> = (i16::MIN..=i16::MAX).collect();
    let as_f32: Vec<f32> = signed.iter().map(|&v| v as f32).collect();
    match Store::I16.plane(as_f32) {
        PlaneData::U16(back) => {
            let round: Vec<i16> = back.iter().map(|&v| v as i16).collect();
            assert_eq!(round, signed);
        }
        other => panic!("{:?}", other.pixel_type()),
    }
}

/// A sample that could not have come from the source is clamped, not wrapped:
/// `as u16` on a negative float is 0, but a large one saturating reads as a
/// bright speck, a picture that looks like data.
#[test]
fn an_out_of_range_sample_is_clamped() {
    match Store::U8.plane(vec![-5.0, 300.0, 7.0]) {
        PlaneData::U8(v) => assert_eq!(v, vec![0, 255, 7]),
        other => panic!("{:?}", other.pixel_type()),
    }
    match Store::U16.plane(vec![-5.0, 70000.0, 1234.0]) {
        PlaneData::U16(v) => assert_eq!(v, vec![0, 65535, 1234]),
        other => panic!("{:?}", other.pixel_type()),
    }
    match Store::I16.plane(vec![-40000.0, 40000.0]) {
        PlaneData::U16(v) => {
            let s: Vec<i16> = v.iter().map(|&x| x as i16).collect();
            assert_eq!(s, vec![i16::MIN, i16::MAX]);
        }
        other => panic!("{:?}", other.pixel_type()),
    }
}

/// A computed sample — an interpolated one from a non-rigid registration, a
/// deconvolved one — is rounded to the nearest whole one, half away from
/// zero, not truncated: truncating would darken every such frame by half a
/// sample on average, which is a bias, not noise.
#[test]
fn a_computed_sample_is_rounded_to_the_nearest() {
    match Store::U16.plane(vec![41.6, 41.4, 0.5, 1.5, 2.49]) {
        PlaneData::U16(v) => assert_eq!(v, vec![42, 41, 1, 2, 2]),
        other => panic!("{:?}", other.pixel_type()),
    }
    match Store::I16.plane(vec![-3.4, -3.6, -0.5]) {
        PlaneData::U16(v) => {
            let signed: Vec<i16> = v.iter().map(|&x| x as i16).collect();
            assert_eq!(signed, vec![-3, -4, -1]);
        }
        other => panic!("{:?}", other.pixel_type()),
    }
}

/// `NaN` lands at the bottom of the range rather than wherever a cast puts it.
///
/// `as u16` on a `NaN` is 0, which for a signed stack is the *middle* of the
/// range — mid-grey, which reads as data rather than as nothing.
#[test]
fn a_nan_sample_lands_at_the_bottom_of_the_range() {
    match Store::I16.plane(vec![f32::NAN]) {
        PlaneData::U16(v) => assert_eq!(v[0] as i16, i16::MIN),
        other => panic!("{:?}", other.pixel_type()),
    }
    match Store::U8.plane(vec![f32::NAN]) {
        PlaneData::U8(v) => assert_eq!(v[0], 0),
        other => panic!("{:?}", other.pixel_type()),
    }
}

/// The range each width inverts about, and the one that has none.
#[test]
fn only_float_has_no_range_of_its_own() {
    assert_eq!(Store::U8.range(), Some((0.0, 255.0)));
    assert_eq!(Store::U16.range(), Some((0.0, 65535.0)));
    assert_eq!(Store::I16.range(), Some((-32768.0, 32767.0)));
    assert_eq!(Store::U32.range(), Some((0.0, u32::MAX as f32)));
    assert_eq!(Store::I32.range(), Some((i32::MIN as f32, i32::MAX as f32)));
    for float in [Store::F32, Store::F64] {
        assert_eq!(
            float.range(),
            None,
            "a float stack's range has to be measured, not assumed"
        );
    }
}

/// A tool computing in `f32` keeps the source's width where `f32` holds every
/// value of it, and stores 32-bit integers and doubles, which its read has
/// rounded, as `F32`; a tool moving samples keeps every type.
#[test]
fn a_computed_result_is_stored_in_a_type_that_holds_what_was_computed() {
    use PixelType::*;
    for (source, computed) in [
        (U8, U8),
        (U16, U16),
        (I16, I16),
        (F32, F32),
        (U32, F32),
        (I32, F32),
        (F64, F32),
    ] {
        assert_eq!(
            Store::for_compute(source).pixel_type(),
            computed,
            "{source:?}"
        );
        assert_eq!(Store::of(source).pixel_type(), source, "{source:?}");
    }
}

// ----------------------------------------------------------- where it goes
//
// The checkbox is compiled for the plugins that offer it (`_shared-deliver`),
// and so are its tests.

/// The checkbox decides, and its default is the answer that cannot lose
/// anything.
#[cfg(feature = "_shared-deliver")]
#[test]
fn the_default_opens_a_window_rather_than_replacing_one() {
    let image = ImageResult {
        width: 1,
        height: 1,
        channels: 1,
        slices: 1,
        frames: 1,
        pixel_type: PixelType::U8,
        planes: vec![PlaneData::U8(vec![1])],
        channel_colors: Vec::new(),
        metadata: None,
        name: "x".into(),
    };

    // An untouched dialog.
    let decls = vec![in_new_window()];
    let params = Params::defaults(&decls);
    assert!(
        matches!(deliver(image.clone(), &params), Outcome::NewDocument(_)),
        "the default must not replace the open image"
    );

    // And an empty one: a tool whose dialog never reached the host must still
    // not destroy anything.
    assert!(matches!(
        deliver(image.clone(), &Params::new()),
        Outcome::NewDocument(_)
    ));

    let mut off = Params::new();
    off.set(NEW_WINDOW, ParamValue::Bool(false));
    assert!(matches!(deliver(image, &off), Outcome::ReplaceDocument(_)));
}

/// The checkbox's key is the one `deliver` reads.
///
/// Spelled in two places — the declaration and the read — and a drift between
/// them would silently always take the default, which is a checkbox that does
/// nothing.
#[cfg(feature = "_shared-deliver")]
#[test]
fn the_checkbox_key_matches_what_is_read() {
    assert_eq!(in_new_window().key, NEW_WINDOW);
}

/// A streamed result goes where a returned one would.
#[cfg(feature = "_shared-deliver")]
#[test]
fn a_streamed_result_goes_where_the_box_says() {
    assert_eq!(target(&Params::new()), StreamTarget::NewDocument);
    let mut off = Params::new();
    off.set(NEW_WINDOW, ParamValue::Bool(false));
    assert_eq!(target(&off), StreamTarget::ReplaceDocument);
}

/// The reused buffer stores a plane exactly as a fresh one does — rounding,
/// clamping, NaN and the signed lane included — however many planes it has
/// held before.
#[test]
fn encoding_into_a_kept_buffer_matches_storing_a_fresh_plane() {
    let v = vec![
        -40000.0,
        -1.6,
        -0.4,
        0.5,
        1.5,
        254.6,
        300.0,
        70000.0,
        f32::NAN,
    ];
    let mut kept = Stored::default();
    for store in [Store::U8, Store::U16, Store::I16, Store::F32] {
        for _ in 0..2 {
            let fresh = store.plane(v.clone());
            let encoded = store.encode(&v, &mut kept);
            assert_eq!(
                format!("{:?}", encoded),
                format!("{:?}", fresh.as_plane_ref()),
                "{store:?}"
            );
        }
    }
}

// ----------------------------------------------- planes kept as they are

/// A host of two 2x2 planes of a stated type, whose native read writes plane
/// `t`'s samples `[t - 3, 0.4, 300, -70000]` stored as the type, and which
/// counts what it was asked for.
struct Native {
    ty: PixelType,
    native_reads: usize,
    f32_reads: usize,
    view: fasttiff_plugin_api::ViewParams,
    info: fasttiff_plugin_api::StackInfo,
}

impl Native {
    fn new(ty: PixelType) -> Self {
        use fasttiff_plugin_api::{ViewParams, VolumeMode, VolumeView};
        Native {
            ty,
            native_reads: 0,
            f32_reads: 0,
            view: ViewParams {
                frame_index: 0,
                volume_view: false,
                channels: Vec::new(),
                luts: Vec::new(),
                volume: VolumeView {
                    mode: VolumeMode::Mip,
                    density: 1.0,
                    iso: 0.5,
                    eye: [0.0; 3],
                    forward: [0.0, 0.0, 1.0],
                    up: [0.0, 1.0, 0.0],
                    right: [1.0, 0.0, 0.0],
                },
            },
            info: Default::default(),
        }
    }

    fn values(t: usize) -> [f32; 4] {
        [t as f32 - 3.0, 0.4, 300.0, -70000.0]
    }
}

impl HostContext for Native {
    fn image(&self) -> fasttiff_plugin_api::ImageInfo {
        fasttiff_plugin_api::ImageInfo {
            width: 2,
            height: 2,
            channels: 1,
            slices: 1,
            frames: 2,
            samples_per_pixel: 1,
            pixel_type: self.ty,
        }
    }
    fn view(&self) -> &fasttiff_plugin_api::ViewParams {
        &self.view
    }
    fn stack_info(&self) -> &fasttiff_plugin_api::StackInfo {
        &self.info
    }
    fn read_plane_u16_into(&mut self, _p: Plane, _o: &mut [u16]) -> Result<(), PluginError> {
        Err(PluginError::failed("not read here"))
    }
    fn read_plane_f32_into(&mut self, p: Plane, out: &mut [f32]) -> Result<(), PluginError> {
        self.f32_reads += 1;
        out.copy_from_slice(&Native::values(p.t));
        Ok(())
    }
    fn read_plane_native(
        &mut self,
        p: Plane,
        mut out: fasttiff_plugin_api::NativeMut<'_>,
    ) -> Result<(), PluginError> {
        self.native_reads += 1;
        out.fits(&self.image(), p)?;
        out.narrow_from(self.ty, &Native::values(p.t))
    }
    fn progress(&mut self, _f: f32) -> bool {
        true
    }
    fn log(&mut self, _m: &str) {}
}

/// A plane pushed as it was read goes into the result as the host wrote it,
/// in the stack's type — a signed one as its bits, negatives intact — with
/// no `f32` read on the way: that is what a tool that keeps planes as they
/// are reads with.
#[test]
fn a_plane_pushed_as_read_is_the_hosts_in_its_own_type() {
    for ty in [
        PixelType::U8,
        PixelType::U16,
        PixelType::I16,
        PixelType::F32,
    ] {
        let mut host = Native::new(ty);
        let store = Store::of(ty);
        let spec = ImageSpec {
            width: 2,
            height: 2,
            channels: 1,
            slices: 1,
            frames: 2,
            pixel_type: store.pixel_type(),
            channel_colors: Vec::new(),
            metadata: None,
            name: "kept".into(),
        };
        let mut out = ImageStream::begin(&mut host, spec).unwrap();
        let mut buf = NativeBuf::new();
        for t in 0..2 {
            store
                .push_native(&mut host, Plane::new(0, 0, t), &mut buf, &mut out)
                .unwrap();
        }
        let Outcome::NewDocument(image) = out.finish(StreamTarget::NewDocument).unwrap() else {
            panic!("a new document");
        };
        for (t, plane) in image.planes.iter().enumerate() {
            let want = store.plane(Native::values(t).to_vec());
            assert_eq!(plane, &want, "{ty:?} t{t}");
        }
        if ty == PixelType::I16 {
            match &image.planes[0] {
                PlaneData::U16(v) => assert_eq!(v[0] as i16, -3),
                other => panic!("{:?}", other.pixel_type()),
            }
        }
        assert_eq!((host.native_reads, host.f32_reads), (2, 0), "{ty:?}");
    }
}

/// A store that is not the stack's type cannot take its planes unchanged,
/// and is refused before anything is read.
#[test]
fn a_store_of_another_type_is_refused_before_reading() {
    let mut host = Native::new(PixelType::I16);
    let spec = ImageSpec {
        width: 2,
        height: 2,
        channels: 1,
        slices: 1,
        frames: 2,
        pixel_type: PixelType::U16,
        channel_colors: Vec::new(),
        metadata: None,
        name: "kept".into(),
    };
    let mut out = ImageStream::begin(&mut host, spec).unwrap();
    let r = Store::U16.push_native(
        &mut host,
        Plane::new(0, 0, 0),
        &mut NativeBuf::new(),
        &mut out,
    );
    assert!(matches!(r, Err(PluginError::Failed(_))), "{r:?}");
    assert_eq!((host.native_reads, host.f32_reads, out.pushed()), (0, 0, 0));
}
