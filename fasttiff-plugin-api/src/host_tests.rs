//! The `Vec` forms of the plane reads, over a host that only has the slice
//! reads.
//!
//! What they promise is narrow, and each part is what keeps a plugin's buffer
//! the host's destination rather than something staged and copied: the
//! buffer is sized to the plane, resized only when it is not that already,
//! and handed to the host as it is — not cleared, not swapped for another.

use super::*;
use crate::{PixelType, VolumeMode, VolumeView};

/// One read as the host saw it: which plane, where the slice was, how long,
/// and what its first sample held before the host wrote over it.
#[derive(Debug, PartialEq)]
struct Seen {
    plane: Plane,
    at: usize,
    len: usize,
    first: u32,
}

/// A 3x2 host with two channels and two slices, whose every sample of plane
/// (c, z, t) is `100c + 10z + t`, and which keeps a record of every read.
struct Recording {
    view: ViewParams,
    info: StackInfo,
    seen: Vec<Seen>,
    /// The plane size `image()` states, 3x2 unless a test says otherwise.
    width: u32,
    height: u32,
    /// A plane this host can tell is unreadable before reading it.
    unreadable: Option<Plane>,
    /// The type `image()` states, F32 unless a test says otherwise.
    pixel_type: PixelType,
    /// Added to every `f32` sample, so a test can give the values a sign
    /// and a fraction.
    offset: f32,
    /// Added to every `f64` sample, so a test can give them values `f32`
    /// cannot hold.
    offset64: f64,
}

impl Recording {
    fn new() -> Self {
        Recording {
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
            info: StackInfo::default(),
            seen: Vec::new(),
            width: 3,
            height: 2,
            unreadable: None,
            pixel_type: PixelType::F32,
            offset: 0.0,
            offset64: 0.0,
        }
    }

    /// The slice read every host provides, checked as the contract checks
    /// it, and recorded.
    fn read<T: Copy>(
        &mut self,
        p: Plane,
        out: &mut [T],
        first: impl Fn(T) -> u32,
        value: impl Fn(u32) -> T,
    ) -> Result<(), PluginError> {
        let image = self.image();
        if !image.contains(p.c, p.z, p.t) {
            return Err(PluginError::OutOfRange(format!("{p:?}")));
        }
        if out.len() != image.plane_len() {
            return Err(PluginError::failed("not one plane long"));
        }
        self.seen.push(Seen {
            plane: p,
            at: out.as_ptr() as usize,
            len: out.len(),
            first: first(out[0]),
        });
        out.fill(value((100 * p.c + 10 * p.z + p.t) as u32));
        Ok(())
    }
}

impl HostContext for Recording {
    fn image(&self) -> ImageInfo {
        ImageInfo {
            width: self.width,
            height: self.height,
            channels: 2,
            slices: 2,
            frames: 3,
            samples_per_pixel: 1,
            pixel_type: self.pixel_type,
        }
    }
    fn view(&self) -> &ViewParams {
        &self.view
    }
    fn stack_info(&self) -> &StackInfo {
        &self.info
    }
    fn read_plane_u16_into(&mut self, p: Plane, out: &mut [u16]) -> Result<(), PluginError> {
        self.read(p, out, u32::from, |v| v as u16)
    }
    fn read_plane_f32_into(&mut self, p: Plane, out: &mut [f32]) -> Result<(), PluginError> {
        let offset = self.offset;
        self.read(p, out, f32::to_bits, |v| v as f32 + offset)
    }
    fn read_plane_f64_into(&mut self, p: Plane, out: &mut [f64]) -> Result<(), PluginError> {
        let offset = self.offset64;
        self.read(p, out, |v| v as u32, |v| f64::from(v) + offset)
    }
    fn check_plane(&self, p: Plane) -> Result<usize, PluginError> {
        if self.unreadable == Some(p) {
            return Err(PluginError::failed("the file cannot hold this plane"));
        }
        Ok(self.image().plane_len())
    }
    fn progress(&mut self, _f: f32) -> bool {
        true
    }
    fn log(&mut self, _m: &str) {}
}

/// A dirty sample, so a buffer that reaches the host cleared shows it.
const DIRTY: f32 = -7.5;

/// An empty buffer is sized to the plane, and from then on it is the very
/// buffer the host writes into, never cleared first: a plugin reading plane
/// after plane allocates and zeroes once per run.
#[test]
fn a_vec_read_sizes_the_buffer_once_and_hands_it_over_as_it_is() {
    let mut host = Recording::new();
    let mut buf: Vec<f32> = Vec::new();
    host.read_plane_f32(Plane::new(1, 0, 2), &mut buf).unwrap();
    assert_eq!(buf, vec![102.0; 6]);

    buf.fill(DIRTY);
    let at = buf.as_ptr() as usize;
    host.read_plane_f32(Plane::new(0, 1, 1), &mut buf).unwrap();
    assert_eq!(buf, vec![11.0; 6]);
    assert_eq!(
        host.seen[1],
        Seen {
            plane: Plane::new(0, 1, 1),
            at,
            len: 6,
            first: DIRTY.to_bits(),
        },
        "the second read must go into the same buffer, as it was"
    );

    // And the same for the display read.
    let mut shown: Vec<u16> = vec![0xabab; 6];
    let at = shown.as_ptr() as usize;
    host.read_plane_u16(Plane::new(1, 1, 0), &mut shown)
        .unwrap();
    assert_eq!(shown, vec![110; 6]);
    assert_eq!((host.seen[2].at, host.seen[2].first), (at, 0xabab));
}

/// A buffer of the wrong length is resized to the plane in either direction,
/// so the slice read beneath never sees one that is not a plane.
#[test]
fn a_vec_of_the_wrong_length_is_resized_to_the_plane() {
    let mut host = Recording::new();
    let mut long = vec![DIRTY; 100];
    host.read_plane_f32(Plane::new(0, 0, 0), &mut long).unwrap();
    assert_eq!(long, vec![0.0; 6]);

    // A shorter one keeps what it held and grows: the read writes all of it.
    let mut short = vec![DIRTY; 2];
    host.read_plane_f32(Plane::new(1, 1, 2), &mut short)
        .unwrap();
    assert_eq!(short, vec![112.0; 6]);
    assert_eq!(host.seen[1].first, DIRTY.to_bits());
    assert!(host.seen.iter().all(|s| s.len == 6));
}

/// A refusal from the host comes back as it was given.
#[test]
fn a_vec_read_of_a_plane_the_host_lacks_is_its_refusal() {
    let mut host = Recording::new();
    let mut buf = Vec::new();
    assert!(matches!(
        host.read_plane_f32(Plane::new(2, 0, 0), &mut buf),
        Err(PluginError::OutOfRange(_))
    ));
}

/// A timepoint arrives in `xyczt` order — channels fastest — and the buffers
/// of one call are those of the next, so a plugin walking every timepoint
/// allocates them once.
#[test]
fn a_timepoint_is_read_in_order_into_the_buffers_it_was_given() {
    let mut host = Recording::new();
    let mut planes: Vec<Vec<f32>> = Vec::new();
    host.read_timepoint_f32(1, &mut planes).unwrap();
    let firsts: Vec<f32> = planes.iter().map(|p| p[0]).collect();
    assert_eq!(firsts, vec![1.0, 101.0, 11.0, 111.0]);

    let at: Vec<usize> = planes.iter().map(|p| p.as_ptr() as usize).collect();
    host.read_timepoint_f32(2, &mut planes).unwrap();
    let again: Vec<usize> = planes.iter().map(|p| p.as_ptr() as usize).collect();
    assert_eq!(
        again, at,
        "the second timepoint must reuse the first's buffers"
    );
    let firsts: Vec<f32> = planes.iter().map(|p| p[0]).collect();
    assert_eq!(firsts, vec![2.0, 102.0, 12.0, 112.0]);

    // Too many buffers is trimmed to the timepoint's planes.
    planes.resize(9, Vec::new());
    host.read_timepoint_f32(0, &mut planes).unwrap();
    assert_eq!(planes.len(), 4);
}

/// A plane the host can tell is unreadable is refused before the buffer is
/// grown for it: a damaged file's header can claim any size, and a plugin
/// should not allocate and zero that much only to be told no.
#[test]
fn a_plane_the_host_refuses_is_not_allocated_for() {
    let mut host = Recording::new();
    host.unreadable = Some(Plane::new(1, 0, 2));
    let mut buf: Vec<f32> = Vec::new();
    assert!(matches!(
        host.read_plane_f32(Plane::new(1, 0, 2), &mut buf),
        Err(PluginError::Failed(_))
    ));
    let mut shown: Vec<u16> = Vec::new();
    assert!(host
        .read_plane_u16(Plane::new(1, 0, 2), &mut shown)
        .is_err());
    assert_eq!((buf.capacity(), shown.capacity()), (0, 0));
    assert!(host.seen.is_empty(), "the read went ahead: {:?}", host.seen);

    // A buffer that is a plane long already is not asked about: the read
    // itself is what refuses, and nothing is allocated either way.
    let mut ready = vec![DIRTY; 6];
    host.read_plane_f32(Plane::new(0, 0, 0), &mut ready)
        .unwrap();
    assert_eq!(host.seen.len(), 1);
}

/// A plane no allocation can hold — a size the host could not check — is an
/// `Err`, where growing the buffer infallibly would end the process.
#[test]
fn a_plane_too_large_to_allocate_is_an_error() {
    let mut host = Recording::new();
    (host.width, host.height) = (u32::MAX, u32::MAX);
    let mut buf: Vec<f32> = vec![DIRTY; 2];
    let r = host.read_plane_f32(Plane::new(0, 0, 0), &mut buf);
    assert!(matches!(r, Err(PluginError::Failed(_))), "{r:?}");
    assert_eq!(buf, vec![DIRTY; 2], "a refused buffer was changed");
    let mut shown: Vec<u16> = Vec::new();
    assert!(host
        .read_plane_u16(Plane::new(0, 0, 0), &mut shown)
        .is_err());
    assert!(host.seen.is_empty());
}

// --------------------------------------------------------- native-type reads

/// Buffers of every lane, `n` long, and the one `ty` travels in.
struct Lanes {
    a: Vec<u8>,
    b: Vec<u16>,
    c: Vec<f32>,
    d: Vec<u32>,
    e: Vec<f64>,
}

impl Lanes {
    fn new(n: usize) -> Self {
        Lanes {
            a: vec![0; n],
            b: vec![0; n],
            c: vec![0.0; n],
            d: vec![0; n],
            e: vec![0.0; n],
        }
    }

    fn of(&mut self, ty: PixelType) -> NativeMut<'_> {
        match ty {
            PixelType::U8 => NativeMut::U8(&mut self.a),
            PixelType::U16 | PixelType::I16 => NativeMut::U16(&mut self.b),
            PixelType::F32 => NativeMut::F32(&mut self.c),
            PixelType::U32 | PixelType::I32 => NativeMut::U32(&mut self.d),
            PixelType::F64 => NativeMut::F64(&mut self.e),
        }
    }
}

/// Every type, in the order they are declared.
const TYPES: [PixelType; 7] = [
    PixelType::U8,
    PixelType::U16,
    PixelType::I16,
    PixelType::F32,
    PixelType::U32,
    PixelType::I32,
    PixelType::F64,
];

/// What [`NativeMut::narrow_from`] makes of `values` as `ty`, in a buffer of
/// the lane `ty` travels in, for comparing.
fn narrowed(ty: PixelType, values: &[f32]) -> String {
    let mut lanes = Lanes::new(values.len());
    let mut out = lanes.of(ty);
    out.narrow_from(ty, values).unwrap();
    format!("{:?}", out.as_plane_ref())
}

/// What [`NativeMut::narrow_from_f64`] makes of `values` as `ty`.
fn narrowed64(ty: PixelType, values: &[f64]) -> String {
    let mut lanes = Lanes::new(values.len());
    let mut out = lanes.of(ty);
    out.narrow_from_f64(ty, values).unwrap();
    format!("{:?}", out.as_plane_ref())
}

/// The one narrowing: to the nearest whole sample, half away from zero,
/// clamped into the type's range, `NaN` to the bottom of it, a signed sample
/// as its bits, float as it is. The built-in plugins store what they compute
/// through it as well (`Store` in their `shared` module), so a value comes
/// back the same whoever stores it.
#[test]
fn narrowing_rounds_clamps_and_sends_nan_to_the_bottom() {
    let v = [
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
    assert_eq!(
        narrowed(PixelType::U8, &v),
        format!("{:?}", PlaneRef::U8(&[0, 0, 0, 1, 2, 255, 255, 255, 0]))
    );
    assert_eq!(
        narrowed(PixelType::U16, &v),
        format!("{:?}", PlaneRef::U16(&[0, 0, 0, 1, 2, 255, 300, 65535, 0]))
    );
    let signed: Vec<u16> = [-32768i16, -2, 0, 1, 2, 255, 300, 32767, -32768]
        .iter()
        .map(|&s| s as u16)
        .collect();
    assert_eq!(
        narrowed(PixelType::I16, &v),
        format!("{:?}", PlaneRef::U16(&signed))
    );
    let mut f = vec![0f32; v.len()];
    NativeMut::F32(&mut f)
        .narrow_from(PixelType::F32, &v)
        .unwrap();
    let bits = |s: &[f32]| s.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&f), bits(&v), "float is stored as it is");
}

/// Narrowing into the wrong lane, or from the wrong number of values, is
/// refused with nothing written.
#[test]
fn narrowing_into_a_buffer_that_does_not_fit_writes_nothing() {
    let mut u = vec![0xababu16; 3];
    assert!(NativeMut::U16(&mut u)
        .narrow_from(PixelType::U8, &[1.0; 3])
        .is_err());
    assert!(NativeMut::U16(&mut u)
        .narrow_from(PixelType::I16, &[1.0; 2])
        .is_err());
    assert_eq!(u, vec![0xabab; 3]);
}

/// Every type has one lane, both 16-bit integer types share theirs, and both
/// 32-bit integer types theirs.
#[test]
fn each_type_travels_in_one_lane() {
    let (mut a, mut b, mut c, mut d, mut e) =
        ([0u8; 1], [0u16; 1], [0f32; 1], [0u32; 1], [0f64; 1]);
    let lanes = [
        NativeMut::U8(&mut a),
        NativeMut::U16(&mut b),
        NativeMut::F32(&mut c),
        NativeMut::U32(&mut d),
        NativeMut::F64(&mut e),
    ];
    let held: Vec<Vec<PixelType>> = lanes
        .iter()
        .map(|l| TYPES.into_iter().filter(|&t| l.holds(t)).collect())
        .collect();
    assert_eq!(
        held,
        vec![
            vec![PixelType::U8],
            vec![PixelType::U16, PixelType::I16],
            vec![PixelType::F32],
            vec![PixelType::U32, PixelType::I32],
            vec![PixelType::F64],
        ]
    );
    // And a result's plane is checked against its declaration the same way.
    for l in &lanes {
        let p = l.as_plane_ref();
        let carried: Vec<PixelType> = TYPES.into_iter().filter(|&t| p.carries(t)).collect();
        assert_eq!(
            carried,
            TYPES
                .into_iter()
                .filter(|&t| l.holds(t))
                .collect::<Vec<_>>()
        );
    }
    let bytes: Vec<usize> = TYPES.iter().map(|t| t.bytes()).collect();
    assert_eq!(bytes, vec![1, 2, 2, 4, 4, 4, 8]);
}

/// The 32-bit integer types narrow exactly at the ends of their range, where
/// `f32` cannot even name them: `i32::MAX` and `u32::MAX` are not `f32`s.
/// Past the ends a value is clamped, a fraction rounds half away from zero,
/// and `NaN` goes to the bottom of the range: `i32::MIN` for `I32`, which is
/// a signed stack's darkest value, as it is for the narrower types.
#[test]
fn narrowing_a_double_is_exact_for_32_bit_integers() {
    let v = [
        i32::MIN as f64,
        i32::MIN as f64 - 1.0,
        i32::MAX as f64,
        i32::MAX as f64 + 1.0,
        u32::MAX as f64,
        u32::MAX as f64 + 0.4,
        u32::MAX as f64 + 1.0,
        16_777_217.0,
        -16_777_217.0,
        -2.5,
        2.5,
        -0.4,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    let signed: Vec<u32> = [
        i32::MIN,
        i32::MIN,
        i32::MAX,
        i32::MAX,
        i32::MAX,
        i32::MAX,
        i32::MAX,
        16_777_217,
        -16_777_217,
        -3,
        3,
        0,
        i32::MIN,
        i32::MAX,
        i32::MIN,
    ]
    .iter()
    .map(|&s| s as u32)
    .collect();
    assert_eq!(
        narrowed64(PixelType::I32, &v),
        format!("{:?}", PlaneRef::U32(&signed))
    );
    let unsigned = [
        0,
        0,
        i32::MAX as u32,
        1 << 31,
        u32::MAX,
        u32::MAX,
        u32::MAX,
        16_777_217,
        0,
        0,
        3,
        0,
        0,
        u32::MAX,
        0,
    ];
    assert_eq!(
        narrowed64(PixelType::U32, &v),
        format!("{:?}", PlaneRef::U32(&unsigned))
    );
    // A double is stored as it is, its NaN's payload with it.
    let payload = f64::from_bits(0x7ff8_0000_dead_beef);
    let mut e = [0.0f64; 3];
    NativeMut::F64(&mut e)
        .narrow_from_f64(PixelType::F64, &[0.1, -0.0, payload])
        .unwrap();
    assert_eq!(
        e.map(f64::to_bits),
        [0.1f64.to_bits(), (-0.0f64).to_bits(), payload.to_bits()]
    );
    // And into `F32` it is the nearest `f32`.
    assert_eq!(
        narrowed64(PixelType::F32, &[16_777_217.0, 0.1]),
        format!("{:?}", PlaneRef::F32(&[16_777_216.0, 0.1]))
    );
}

/// The two narrowings are one rule: an `f32` value stored through either
/// comes out the same, in every lane. The `f32` one widens into the wide
/// lanes, which is exact, so even a value past `f32`'s exact integers
/// narrows to what the double narrowing makes of it.
#[test]
fn narrowing_a_float_and_its_double_agree() {
    let mut xs = vec![
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        f32::MIN,
        -0.0,
        16_777_216.0,
        4_294_967_296.0,
        -2_147_483_648.0,
        2_147_483_648.0,
    ];
    for k in -70000i32..=70000 {
        xs.extend([k as f32 * 0.5, k as f32 * 61_357.25]);
    }
    let wide: Vec<f64> = xs.iter().map(|&x| f64::from(x)).collect();
    for ty in TYPES {
        assert_eq!(narrowed(ty, &xs), narrowed64(ty, &wide), "{ty:?}");
    }
}

/// Narrowing a double into the wrong lane, or from the wrong number of
/// values, is refused with nothing written, as narrowing a float is.
#[test]
fn narrowing_a_double_into_a_buffer_that_does_not_fit_writes_nothing() {
    let mut u = vec![0xabab_ababu32; 3];
    assert!(NativeMut::U32(&mut u)
        .narrow_from_f64(PixelType::F64, &[1.0; 3])
        .is_err());
    assert!(NativeMut::U32(&mut u)
        .narrow_from_f64(PixelType::I32, &[1.0; 2])
        .is_err());
    assert!(NativeMut::U32(&mut u)
        .narrow_from(PixelType::U16, &[1.0; 3])
        .is_err());
    assert_eq!(u, vec![0xabab_abab; 3]);
}

/// A host that provides only the slice reads gets a native read for free:
/// the plane read in the file's units and narrowed to the stack's type, which
/// for samples of that type is exact, and for these — fractions, negatives,
/// past the range — is the narrowing above. The 8- and 16-bit types and
/// `F32` come from the `f32` read.
#[test]
fn a_native_read_by_default_is_the_f32_read_narrowed() {
    let p = Plane::new(1, 0, 2);
    for (ty, offset) in [
        (PixelType::U8, 0.0),
        (PixelType::U8, 300.0),
        (PixelType::U16, 0.4),
        (PixelType::U16, 70000.0),
        (PixelType::I16, -1000.5),
        (PixelType::I16, -40000.0),
        (PixelType::F32, -0.25),
    ] {
        let mut host = Recording::new();
        (host.pixel_type, host.offset) = (ty, offset);
        let mut buf = NativeBuf::new();
        let got = format!("{:?}", host.read_plane_native_buf(p, &mut buf).unwrap());
        assert_eq!(got, narrowed(ty, &[102.0 + offset; 6]), "{ty:?} {offset}");
        assert_eq!(host.seen.len(), 1, "{ty:?}: one f32 read");
    }
}

/// [`NativeBuf`] keeps one buffer per lane: the second plane goes into the
/// first's memory, handed over as it is, and the plane lent back is that
/// buffer, in the lane of the stack's type.
#[test]
fn a_native_buffer_is_sized_once_and_reused() {
    let mut host = Recording::new();
    host.pixel_type = PixelType::I16;
    host.offset = -50.0;
    let mut buf = NativeBuf::new();
    let first = match host.read_plane_native_buf(Plane::new(0, 0, 0), &mut buf) {
        Ok(PlaneRef::U16(s)) => {
            assert_eq!(s, &[(-50i16) as u16; 6]);
            s.as_ptr() as usize
        }
        other => panic!("an I16 plane travels in U16: {other:?}"),
    };
    let second = match host.read_plane_native_buf(Plane::new(1, 1, 2), &mut buf) {
        Ok(PlaneRef::U16(s)) => {
            assert_eq!(s, &[62u16; 6]);
            s.as_ptr() as usize
        }
        other => panic!("{other:?}"),
    };
    assert_eq!(first, second, "the second plane went into a new buffer");
}

/// A buffer in another lane than the stack's type, or of another length than
/// a plane, is refused before the host reads anything, with nothing written.
#[test]
fn a_native_buffer_that_is_not_the_plane_is_refused_with_nothing_written() {
    let mut host = Recording::new();
    host.pixel_type = PixelType::U16;
    let p = Plane::new(0, 0, 0);
    let mut f = vec![DIRTY; 6];
    let r = host.read_plane_native(p, NativeMut::F32(&mut f));
    assert!(matches!(r, Err(PluginError::Failed(_))), "{r:?}");
    assert_eq!(f, vec![DIRTY; 6]);
    for len in [0, 5, 7] {
        let mut u = vec![0xababu16; len];
        let r = host.read_plane_native(p, NativeMut::U16(&mut u));
        assert!(matches!(r, Err(PluginError::Failed(_))), "{len}: {r:?}");
        assert!(u.iter().all(|&v| v == 0xabab));
    }
    assert!(host.seen.is_empty(), "the host was asked: {:?}", host.seen);

    // And a plane the stack lacks is the host's refusal, as it was given.
    let mut u = vec![0u16; 6];
    assert!(matches!(
        host.read_plane_native(Plane::new(2, 0, 0), NativeMut::U16(&mut u)),
        Err(PluginError::OutOfRange(_))
    ));
}

/// The narrowing is `x.clamp(lo, hi).round()`, `NaN` to the bottom, written
/// without `f32::round` (see `whole`). Checked here where the two could part:
/// either side of every half and every whole number in and just past each
/// type's range, signed zeros, the infinities, the smallest and largest
/// values. A run over all 2^32 `f32`s found them equal everywhere.
#[test]
fn narrowing_is_clamp_then_round_at_every_boundary() {
    fn reference(x: f32, lo: f32, hi: f32) -> i32 {
        let w = if x.is_nan() {
            lo
        } else {
            x.clamp(lo, hi).round()
        };
        w as i32
    }
    let up = |x: f32| {
        f32::from_bits(if x >= 0.0 {
            x.to_bits() + 1
        } else {
            x.to_bits() - 1
        })
    };
    let down = |x: f32| {
        f32::from_bits(if x > 0.0 {
            x.to_bits() - 1
        } else {
            x.to_bits() + 1
        })
    };
    let mut xs = vec![
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        0.49999997,
        -0.49999997,
    ];
    for k in -33000i32..=66000 {
        for x in [k as f32, k as f32 + 0.5] {
            xs.extend([x, up(x), down(x)]);
        }
    }
    for (ty, lo, hi) in [
        (PixelType::U8, 0.0f32, 255.0f32),
        (PixelType::U16, 0.0, 65535.0),
        (PixelType::I16, -32768.0, 32767.0),
    ] {
        let (mut a, mut b) = (vec![0u8; xs.len()], vec![0u16; xs.len()]);
        let got: Vec<i32> = if ty == PixelType::U8 {
            NativeMut::U8(&mut a).narrow_from(ty, &xs).unwrap();
            a.iter().map(|&v| v as i32).collect()
        } else {
            NativeMut::U16(&mut b).narrow_from(ty, &xs).unwrap();
            b.iter()
                .map(|&v| {
                    if ty == PixelType::I16 {
                        v as i16 as i32
                    } else {
                        v as i32
                    }
                })
                .collect()
        };
        for (x, g) in xs.iter().zip(got) {
            assert_eq!(
                g,
                reference(*x, lo, hi),
                "{ty:?}: {x:?} ({:#x})",
                x.to_bits()
            );
        }
    }
}

// ------------------------------------------------------------- wide reads

/// [`Recording`] with only the reads every host must provide, so what a
/// provided read does is the trait's own.
struct SliceReadsOnly(Recording);

impl HostContext for SliceReadsOnly {
    fn image(&self) -> ImageInfo {
        self.0.image()
    }
    fn view(&self) -> &ViewParams {
        self.0.view()
    }
    fn stack_info(&self) -> &StackInfo {
        self.0.stack_info()
    }
    fn read_plane_u16_into(&mut self, p: Plane, out: &mut [u16]) -> Result<(), PluginError> {
        self.0.read_plane_u16_into(p, out)
    }
    fn read_plane_f32_into(&mut self, p: Plane, out: &mut [f32]) -> Result<(), PluginError> {
        self.0.read_plane_f32_into(p, out)
    }
    fn progress(&mut self, f: f32) -> bool {
        self.0.progress(f)
    }
    fn log(&mut self, m: &str) {
        self.0.log(m)
    }
}

/// The provided `f64` read is the `f32` read widened, and says so: a value
/// past `f32`'s exact integers arrives as `f32` rounded it, no better. A
/// host holding wider samples overrides it.
#[test]
fn an_f64_read_by_default_is_the_f32_read_widened() {
    let mut host = SliceReadsOnly(Recording::new());
    host.0.offset = 16_777_115.0;
    let mut buf: Vec<f64> = Vec::new();
    host.read_plane_f64(Plane::new(1, 0, 2), &mut buf).unwrap();
    // 102 + 16_777_115 is 16_777_217, which `f32` holds as 16_777_216.
    assert_eq!(buf, vec![16_777_216.0; 6]);
    assert_eq!(host.0.seen.len(), 1, "one f32 read");

    // A slice that is not a plane is refused before anything is read.
    let mut short = vec![-1.0f64; 5];
    let r = host.read_plane_f64_into(Plane::new(0, 0, 0), &mut short);
    assert!(matches!(r, Err(PluginError::Failed(_))), "{r:?}");
    assert_eq!(short, vec![-1.0; 5]);
    assert_eq!(host.0.seen.len(), 1);
}

/// The provided native read fills the wide lanes from the `f64` read, so on a
/// host whose `f64` read is exact a 32-bit sample arrives exactly — where the
/// `f32` read narrowed would round 16_777_217 to 16_777_216 — and a signed
/// one as its bits in `U32`.
#[test]
fn a_wide_native_read_by_default_is_the_f64_read_narrowed() {
    let p = Plane::new(1, 0, 2);
    for (ty, offset, want) in [
        (
            PixelType::U32,
            16_777_115.0,
            PlaneRef::U32(&[16_777_217; 6]),
        ),
        (
            PixelType::I32,
            -16_777_319.0,
            PlaneRef::U32(&[(-16_777_217i32) as u32; 6]),
        ),
        (
            PixelType::I32,
            -2_147_483_750.0,
            PlaneRef::U32(&[i32::MIN as u32; 6]),
        ),
        (
            PixelType::U32,
            4_294_967_193.0,
            PlaneRef::U32(&[u32::MAX; 6]),
        ),
        (PixelType::F64, 0.1, PlaneRef::F64(&[102.1; 6])),
    ] {
        let mut host = Recording::new();
        (host.pixel_type, host.offset64) = (ty, offset);
        let mut buf = NativeBuf::new();
        let got = host.read_plane_native_buf(p, &mut buf).unwrap();
        assert_eq!(format!("{got:?}"), format!("{want:?}"), "{ty:?}");
        assert_eq!(host.seen.len(), 1, "{ty:?}: one read");
    }
}

/// [`NativeBuf`]'s wide lanes are kept like the others: the second plane goes
/// into the first's memory.
#[test]
fn a_wide_native_buffer_is_sized_once_and_reused() {
    for ty in [PixelType::I32, PixelType::F64] {
        let mut host = Recording::new();
        host.pixel_type = ty;
        let mut buf = NativeBuf::new();
        let at = |r: Result<PlaneRef<'_>, PluginError>| match r.unwrap() {
            PlaneRef::U32(s) => s.as_ptr() as usize,
            PlaneRef::F64(s) => s.as_ptr() as usize,
            other => panic!("{ty:?} travels in a wide lane: {other:?}"),
        };
        let first = at(host.read_plane_native_buf(Plane::new(0, 0, 0), &mut buf));
        let second = at(host.read_plane_native_buf(Plane::new(1, 1, 2), &mut buf));
        assert_eq!(
            first, second,
            "{ty:?}: the second plane went into a new buffer"
        );
    }
}

/// A plane the host refuses in `check_plane` is not allocated for by the
/// `f64` read either.
#[test]
fn an_f64_read_of_a_plane_the_host_refuses_is_not_allocated_for() {
    let mut host = Recording::new();
    host.unreadable = Some(Plane::new(1, 0, 2));
    let mut buf: Vec<f64> = Vec::new();
    assert!(matches!(
        host.read_plane_f64(Plane::new(1, 0, 2), &mut buf),
        Err(PluginError::Failed(_))
    ));
    assert_eq!(buf.capacity(), 0);
    assert!(host.seen.is_empty(), "the read went ahead: {:?}", host.seen);
}

/// The provided `check_plane` refuses a plane `image()` alone shows is not
/// in the stack, and answers any other with the plane's length, leaving
/// whether the file holds it to the read. Answering `Ok` for every plane, as
/// it did, told a plugin across the C table that a plane outside the stack
/// was there to read.
#[test]
fn the_provided_plane_check_refuses_a_plane_outside_the_stack() {
    let host = SliceReadsOnly(Recording::new());
    assert_eq!(host.check_plane(Plane::new(1, 1, 2)), Ok(6));
    for p in [
        Plane::new(2, 0, 0),
        Plane::new(0, 2, 0),
        Plane::new(0, 0, 3),
    ] {
        assert!(
            matches!(host.check_plane(p), Err(PluginError::OutOfRange(_))),
            "{p:?}"
        );
    }
}

// ---------------------------------------------------------- typed reads

/// [`HostContextExt::read_plane_native_vec`] reads a plane into a `Vec` of
/// the stack's lane, each type into its own: the values the lent read gives,
/// in a buffer sized once and reused for the next plane.
#[test]
fn a_typed_native_read_fills_a_vec_of_the_lane_and_reuses_it() {
    fn read<T: Lane + std::fmt::Debug>(ty: PixelType, offset: f64) -> Vec<T> {
        let mut host = Recording::new();
        (host.pixel_type, host.offset, host.offset64) = (ty, offset as f32, offset);
        let mut buf: Vec<T> = Vec::new();
        host.read_plane_native_vec(Plane::new(1, 0, 2), &mut buf)
            .unwrap();
        let at = buf.as_ptr();
        let first = buf.clone();
        host.read_plane_native_vec(Plane::new(0, 1, 0), &mut buf)
            .unwrap();
        assert_eq!(buf.as_ptr(), at, "{ty:?}: the second plane went elsewhere");
        assert_eq!(host.seen.len(), 2, "{ty:?}: one read a plane");
        first
    }
    assert_eq!(read::<u8>(PixelType::U8, 0.0), vec![102u8; 6]);
    assert_eq!(read::<u16>(PixelType::U16, 0.0), vec![102u16; 6]);
    assert_eq!(
        read::<u16>(PixelType::I16, -150.0),
        vec![(-48i16) as u16; 6],
        "an I16 plane travels in u16 as its bits"
    );
    assert_eq!(read::<f32>(PixelType::F32, 0.25), vec![102.25f32; 6]);
    assert_eq!(
        read::<u32>(PixelType::U32, 16_777_115.0),
        vec![16_777_217u32; 6]
    );
    assert_eq!(
        read::<u32>(PixelType::I32, -16_777_319.0),
        vec![(-16_777_217i32) as u32; 6]
    );
    assert_eq!(read::<f64>(PixelType::F64, 0.1), vec![102.1f64; 6]);
}

/// A `Vec` of another lane than the stack's type is refused before it is
/// grown, and before the host reads anything.
#[test]
fn a_typed_native_read_into_another_lane_is_refused_before_it_grows() {
    let mut host = Recording::new();
    host.pixel_type = PixelType::U16;
    let mut f: Vec<f32> = Vec::new();
    let r = host.read_plane_native_vec(Plane::new(0, 0, 0), &mut f);
    assert!(matches!(r, Err(PluginError::Failed(_))), "{r:?}");
    assert_eq!(f.capacity(), 0, "the buffer was grown for a refused read");
    let mut u: Vec<u32> = Vec::new();
    assert!(host
        .read_plane_native_vec(Plane::new(0, 0, 0), &mut u)
        .is_err());
    assert!(host.seen.is_empty(), "the host was asked: {:?}", host.seen);

    // And a plane the host can tell is unreadable is refused before it is
    // allocated for, as the other `Vec` reads refuse it.
    host.unreadable = Some(Plane::new(1, 0, 2));
    let mut u: Vec<u16> = Vec::new();
    assert!(host
        .read_plane_native_vec(Plane::new(1, 0, 2), &mut u)
        .is_err());
    assert_eq!(u.capacity(), 0);
}

// ------------------------------------------------------- reads of part of a plane

/// A 5x4 host of one plane per (c, z, t) — two channels — of the stated
/// type, whose sample at `(x, y)` of channel `c` is `100c + 10y + x`, with
/// only the reads every host must provide, and a count of whole-plane
/// reads: so the provided region reads are the trait's own.
struct Ramp {
    base: Recording,
    reads: usize,
}

impl Ramp {
    fn new(pixel_type: PixelType) -> Self {
        let mut base = Recording::new();
        (base.width, base.height, base.pixel_type) = (5, 4, pixel_type);
        Ramp { base, reads: 0 }
    }

    fn sample(p: Plane, i: usize) -> u32 {
        (100 * p.c + 10 * (i / 5) + i % 5) as u32
    }
}

impl HostContext for Ramp {
    fn image(&self) -> ImageInfo {
        ImageInfo {
            channels: 2,
            slices: 1,
            frames: 1,
            ..self.base.image()
        }
    }
    fn view(&self) -> &ViewParams {
        self.base.view()
    }
    fn stack_info(&self) -> &StackInfo {
        self.base.stack_info()
    }
    fn read_plane_u16_into(&mut self, p: Plane, out: &mut [u16]) -> Result<(), PluginError> {
        fits_len(&self.image(), p, out.len())?;
        self.reads += 1;
        for (i, o) in out.iter_mut().enumerate() {
            *o = Ramp::sample(p, i) as u16;
        }
        Ok(())
    }
    fn read_plane_f32_into(&mut self, p: Plane, out: &mut [f32]) -> Result<(), PluginError> {
        if !self.image().contains(p.c, p.z, p.t) {
            return Err(PluginError::OutOfRange(format!("{p:?}")));
        }
        fits_len(&self.image(), p, out.len())?;
        self.reads += 1;
        for (i, o) in out.iter_mut().enumerate() {
            *o = Ramp::sample(p, i) as f32 + 0.5;
        }
        Ok(())
    }
    fn check_plane(&self, p: Plane) -> Result<usize, PluginError> {
        self.base.check_plane(p)
    }
    fn progress(&mut self, _f: f32) -> bool {
        true
    }
    fn log(&mut self, _m: &str) {}
}

/// A box's samples by the ramp's rule, in reading order.
fn ramp_box(p: Plane, (x, y, w, h): (u32, u32, u32, u32)) -> Vec<u32> {
    (y..y + h)
        .flat_map(|r| (x..x + w).map(move |c| (100 * p.c) as u32 + 10 * r + c))
        .collect()
}

/// The provided region reads are the box of the plane read, row by row, as
/// `f32`, as `f64` and in the stack's type; and the `Vec` forms size the
/// buffer to the box.
#[test]
fn a_region_read_by_default_is_the_box_of_the_plane_read() {
    let p = Plane::new(1, 0, 0);
    let b = (1, 2, 3, 2);
    let want = ramp_box(p, b);
    let mut host = Ramp::new(PixelType::U16);

    let mut values = Vec::new();
    host.read_region_f32(p, b, &mut values).unwrap();
    let as_f32: Vec<f32> = want.iter().map(|&v| v as f32 + 0.5).collect();
    assert_eq!(values, as_f32);
    let mut wide = Vec::new();
    host.read_region_f64(p, b, &mut wide).unwrap();
    assert_eq!(
        wide,
        as_f32.iter().map(|&v| f64::from(v)).collect::<Vec<_>>()
    );
    // The stack's type: a U16 stack's samples, narrowed from the f32 read.
    let mut native: Vec<u16> = Vec::new();
    host.read_region_native_vec(p, b, &mut native).unwrap();
    // Half away from zero, the contract's rounding.
    let rounded: Vec<u16> = as_f32.iter().map(|&v| v.round() as u16).collect();
    assert_eq!(native, rounded);
    assert_eq!(host.reads, 3, "one plane read a region read");

    // A whole-plane box is the plane.
    let mut all = Vec::new();
    host.read_region_f32(p, (0, 0, 5, 4), &mut all).unwrap();
    let mut plane = Vec::new();
    host.read_plane_f32(p, &mut plane).unwrap();
    assert_eq!(all, plane);
}

/// A box with no pixel, or reaching past the plane, and a plane outside the
/// stack, are out of range before anything is read or grown; a slice that
/// is not the box's length, or a native buffer in another lane, is refused
/// with nothing written.
#[test]
fn a_region_outside_the_plane_is_refused_before_anything_is_read() {
    let mut host = Ramp::new(PixelType::F32);
    let p = Plane::new(0, 0, 0);
    for b in [
        (0, 0, 0, 1),
        (0, 0, 1, 0),
        (5, 0, 1, 1),
        (4, 0, 2, 1),
        (0, 3, 1, 2),
        (u32::MAX, 0, 2, 1),
        (0, u32::MAX, 1, 2),
    ] {
        let mut out = Vec::<f32>::new();
        let r = host.read_region_f32(p, b, &mut out);
        assert!(matches!(r, Err(PluginError::OutOfRange(_))), "{b:?}: {r:?}");
        assert_eq!(out.capacity(), 0, "{b:?}: grown for a box that is not one");
        let mut out = vec![DIRTY; 2];
        let r = host.read_region_f32_into(p, b, &mut out);
        assert!(matches!(r, Err(PluginError::OutOfRange(_))), "{b:?}: {r:?}");
        assert_eq!(out, [DIRTY; 2]);
    }
    let r = host.read_region_f64(Plane::new(2, 0, 0), (0, 0, 1, 1), &mut Vec::new());
    assert!(matches!(r, Err(PluginError::OutOfRange(_))), "{r:?}");

    let mut short = vec![DIRTY; 3];
    let r = host.read_region_f32_into(p, (0, 0, 2, 2), &mut short);
    assert!(matches!(r, Err(PluginError::Failed(_))), "{r:?}");
    assert_eq!(short, [DIRTY; 3]);
    let mut lane: Vec<u16> = Vec::new();
    let r = host.read_region_native_vec(p, (0, 0, 2, 2), &mut lane);
    assert!(matches!(r, Err(PluginError::Failed(_))), "{r:?}");
    assert_eq!(lane.capacity(), 0, "grown in a lane the stack is not in");
    assert_eq!(host.reads, 0, "a plane was read for a refused region");
}

/// A plane the host says it cannot read is refused before a `Vec` is grown
/// for a box of it.
#[test]
fn a_vec_region_read_asks_the_host_before_it_grows() {
    let mut host = Ramp::new(PixelType::F32);
    let p = Plane::new(1, 0, 0);
    host.base.unreadable = Some(p);
    let mut out = Vec::<f32>::new();
    let r = host.read_region_f32(p, (0, 0, 2, 2), &mut out);
    assert!(matches!(r, Err(PluginError::Failed(_))), "{r:?}");
    assert_eq!(out.capacity(), 0);
    assert_eq!(host.reads, 0);
}

/// What a box's samples are, and which boxes have none.
#[test]
fn a_region_is_counted_in_the_plane_it_is_inside() {
    let image = Ramp::new(PixelType::F32).image();
    assert_eq!(image.region_len((0, 0, 5, 4)), Some(20));
    assert_eq!(image.region_len((4, 3, 1, 1)), Some(1));
    assert_eq!(image.region_len((1, 1, 3, 2)), Some(6));
    for b in [
        (0, 0, 0, 4),
        (0, 0, 5, 0),
        (1, 0, 5, 4),
        (0, 1, 5, 4),
        (u32::MAX, 0, 1, 1),
    ] {
        assert_eq!(image.region_len(b), None, "{b:?}");
    }
}

/// The one check of a box and the buffer for it, as every region read
/// makes it: the box's samples when the buffer is that long; out of range
/// for a box outside the plane or a plane outside the stack; refused for a
/// buffer of another length. And a box cut out of a plane held whole is the
/// box a region read gives, refused with nothing written when the plane or
/// the buffer is not the length it says.
#[test]
fn a_box_is_checked_and_cut_out_of_a_whole_plane_as_a_region_read_does() {
    let mut host = Ramp::new(PixelType::F32);
    let image = host.image();
    let (p, b) = (Plane::new(1, 0, 0), (1, 1, 3, 2));
    assert_eq!(image.fits_region(p, b, 6), Ok(6));
    for (p, b) in [
        (p, (1, 0, 5, 4)),
        (p, (0, 0, 0, 1)),
        (Plane::new(2, 0, 0), b),
    ] {
        let err = image.fits_region(p, b, 6).unwrap_err();
        assert!(
            matches!(err, PluginError::OutOfRange(_)),
            "{p:?} {b:?}: {err}"
        );
    }
    let err = image.fits_region(p, b, 5).unwrap_err();
    assert!(matches!(err, PluginError::Failed(_)), "{err}");

    let mut whole = Vec::new();
    host.read_plane_f32(p, &mut whole).unwrap();
    let mut out = vec![0f32; 6];
    image.copy_region(&whole, b, &mut out).unwrap();
    let want: Vec<f32> = ramp_box(p, b).iter().map(|&v| v as f32 + 0.5).collect();
    assert_eq!(out, want);
    let mut short = vec![7f32; 5];
    assert!(image.copy_region(&whole, b, &mut short).is_err());
    assert_eq!(short, [7.0; 5]);
    let mut out = vec![7f32; 6];
    assert!(image.copy_region(&whole[1..], b, &mut out).is_err());
    assert!(image
        .copy_region(&whole, (3, 0, 3, 1), &mut out[..3])
        .is_err());
    assert_eq!(out, [7.0; 6]);
}
