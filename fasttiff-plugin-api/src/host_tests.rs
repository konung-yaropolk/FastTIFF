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
    fn plane_len(&self, p: Plane) -> Result<usize, PluginError> {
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

/// What [`NativeMut::narrow_from`] makes of `values` as `ty`, in a buffer of
/// the lane `ty` travels in, for comparing.
fn narrowed(ty: PixelType, values: &[f32]) -> String {
    let n = values.len();
    let (mut a, mut b, mut c) = (vec![0u8; n], vec![0u16; n], vec![0f32; n]);
    let mut out = match ty {
        PixelType::U8 => NativeMut::U8(&mut a),
        PixelType::U16 | PixelType::I16 => NativeMut::U16(&mut b),
        PixelType::F32 => NativeMut::F32(&mut c),
    };
    out.narrow_from(ty, values).unwrap();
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

/// Every type has one lane, and both 16-bit types share theirs.
#[test]
fn each_type_travels_in_one_lane() {
    let (mut a, mut b, mut c) = ([0u8; 1], [0u16; 1], [0f32; 1]);
    let lanes = [
        NativeMut::U8(&mut a),
        NativeMut::U16(&mut b),
        NativeMut::F32(&mut c),
    ];
    let types = [
        PixelType::U8,
        PixelType::U16,
        PixelType::I16,
        PixelType::F32,
    ];
    let held: Vec<Vec<PixelType>> = lanes
        .iter()
        .map(|l| types.into_iter().filter(|&t| l.holds(t)).collect())
        .collect();
    assert_eq!(
        held,
        vec![
            vec![PixelType::U8],
            vec![PixelType::U16, PixelType::I16],
            vec![PixelType::F32],
        ]
    );
}

/// A host that provides only the `f32` read gets a native read for free: the
/// plane read as `f32` and narrowed to the stack's type, which for samples of
/// that type is exact, and for these — fractions, negatives, past the range —
/// is the narrowing above.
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
