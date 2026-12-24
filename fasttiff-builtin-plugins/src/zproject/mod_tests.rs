use super::*;
use fasttiff_plugin_api::{StackInfo, ViewParams, VolumeMode, VolumeView};

/// Pixels per test plane: two whole blocks and a ragged third, so every
/// fold crosses block boundaries and ends on a short block.
const N_PX: usize = 2 * BLOCK + 17;

/// A hash of plane `k` and pixel `i`.
fn mix(k: usize, i: usize) -> u32 {
    let mut x = (k as u32).wrapping_mul(0x85eb_ca6b) ^ (i as u32).wrapping_mul(0x9e37_79b9);
    x ^= x >> 13;
    x = x.wrapping_mul(0xc2b2_ae35);
    x ^ (x >> 16)
}

/// A deterministic plane: a hash of the plane and pixel, through `value`.
fn plane(k: usize, value: impl Fn(u32) -> f32) -> Vec<f32> {
    (0..N_PX).map(|i| value(mix(k, i))).collect()
}

/// Feed `planes` to `acc` in groups of `group`, as `run` does.
fn feed<G: Gather>(acc: &mut G, planes: &[Vec<G::Sample>], group: usize) {
    for g in planes.chunks(group) {
        acc.add(g);
    }
}

/// Every sample's bits, to compare planes exactly (NaN included).
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The `f32` plane a projection gave, as its bits.
fn f32_bits(plane: PlaneData) -> Vec<u32> {
    match plane {
        PlaneData::F32(v) => bits(&v),
        other => panic!("expected an f32 plane, got {:?}", other.pixel_type()),
    }
}

/// The sums of a 16-bit stack are the ones adding each sample straight into
/// `f64` gives, whatever the group's length: runs of 256 planes closed in
/// the middle of a group (3, 5, 7 do not divide 256) and at its end (4, 8),
/// in a stack of 600 planes, one of exactly one run and one shorter than a
/// run, which never closes one.
#[test]
fn integer_sums_equal_plain_f64_sums_for_any_group() {
    // Planes near the top of the range: an `f32` running sum of these would
    // have rounded long before the end.
    let all: Vec<Vec<f32>> = (0..600)
        .map(|k| plane(k, |x| (60_000 + x % 5_536) as f32))
        .collect();
    for depth in [600, 256, 200] {
        let planes = &all[..depth];
        let mut want = vec![0f64; N_PX];
        for p in planes {
            for (s, &v) in want.iter_mut().zip(p) {
                *s += f64::from(v);
            }
        }
        let exact: Vec<u32> = want.iter().map(|&s| (s as f32).to_bits()).collect();
        let mean: Vec<u32> = want
            .iter()
            .map(|&s| ((s / depth as f64) as f32).to_bits())
            .collect();
        for group in [1, 2, 3, 4, 5, 7, 8] {
            for (method, want) in [(Method::Sum, &exact), (Method::Mean, &mean)] {
                let mut acc = Summed::<f32>::new(method, N_PX, PixelType::U16);
                feed(&mut acc, planes, group);
                let got = acc.finish(depth);
                assert_eq!(
                    &f32_bits(got),
                    want,
                    "{method:?} of {depth} in groups of {group}"
                );
            }
        }
    }
}

/// Integer sums keep no `f64` total until a run closes, so a stack no
/// deeper than one run never makes one.
#[test]
fn the_total_waits_for_the_first_run_to_close() {
    let planes: Vec<Vec<f32>> = (0..257)
        .map(|k| plane(k, |x| (x % 65_536) as f32))
        .collect();
    let mut sums = Sums::new(N_PX, PixelType::U16);
    assert!(sums.total.is_empty(), "no total before any plane");
    sums.add(&planes[..255]);
    assert!(sums.total.is_empty(), "no total within the first run");
    sums.add(&planes[255..]);
    assert_eq!(sums.total.len(), N_PX, "the first run closed at 256");
}

/// A float stack adds every sample into `f64`, in order, with no runs.
#[test]
fn float_sums_add_each_sample_in_f64() {
    let planes: Vec<Vec<f32>> = (0..300)
        .map(|k| plane(k, |x| x as f32 / 7_919.0 - 250_000.0))
        .collect();
    let mut want = vec![0f64; N_PX];
    for p in &planes {
        for (s, &v) in want.iter_mut().zip(p) {
            *s += f64::from(v);
        }
    }
    let want: Vec<u32> = want.iter().map(|&s| (s as f32).to_bits()).collect();
    let sums = Sums::new(N_PX, PixelType::F32);
    assert_eq!((sums.run_len, sums.run.len()), (1, 0), "no runs for floats");
    for group in [1, 3, 8] {
        let mut acc = Summed::<f32>::new(Method::Sum, N_PX, PixelType::F32);
        feed(&mut acc, &planes, group);
        assert_eq!(
            f32_bits(acc.finish(planes.len())),
            want,
            "groups of {group}"
        );
    }
}

/// 32-bit integers and doubles are read as `f64` and added in it: the sums
/// are exact where an `f32` read would have rounded every sample past 2^24
/// first. Mean is `F64`, the total divided once; Sum of integers is the
/// exact total rounded once to `f32`, and of doubles the total itself.
#[test]
fn wide_sums_add_exact_values_in_f64() {
    // Near the top of `i32` and of `u32`, odd, so that `f32` would round
    // every one of them, and the totals pass both types' ends.
    let ints: Vec<Vec<f64>> = (0..300)
        .map(|k| {
            (0..N_PX)
                .map(|i| f64::from(i32::MAX - 2 * ((k * 7 + i) % 1000) as i32))
                .collect()
        })
        .collect();
    let doubles: Vec<Vec<f64>> = (0..300)
        .map(|k| (0..N_PX).map(|i| 0.1 * (k * 3 + i) as f64 + 1e9).collect())
        .collect();
    for (source, planes) in [
        (PixelType::I32, &ints),
        (PixelType::U32, &ints),
        (PixelType::F64, &doubles),
    ] {
        let sums = Sums::new(N_PX, source);
        assert_eq!(
            (sums.run_len, sums.run.len()),
            (1, 0),
            "{source:?}: no runs"
        );
        let mut want = vec![0f64; N_PX];
        for p in planes.iter() {
            for (s, &v) in want.iter_mut().zip(p) {
                *s += v;
            }
        }
        let d = planes.len() as f64;
        for group in [1, 3, 8] {
            let mut sum = Summed::<f64>::new(Method::Sum, N_PX, source);
            let mut mean = Summed::<f64>::new(Method::Mean, N_PX, source);
            feed(&mut sum, planes, group);
            feed(&mut mean, planes, group);
            let mean_want: Vec<f64> = want.iter().map(|&s| s / d).collect();
            assert_eq!(
                mean.finish(planes.len()),
                PlaneData::F64(mean_want),
                "{source:?} Mean in groups of {group}"
            );
            let sum_want = if source == PixelType::F64 {
                PlaneData::F64(want.clone())
            } else {
                PlaneData::F32(want.iter().map(|&s| s as f32).collect())
            };
            assert_eq!(
                sum.finish(planes.len()),
                sum_want,
                "{source:?} Sum in groups of {group}"
            );
        }
    }
}

/// A run holds as many planes as stay exact in `f32` at the type's largest
/// magnitude, and a signed 16-bit stack is given an unsigned one's.
#[test]
fn runs_are_as_long_as_f32_stays_exact() {
    for (ty, largest, len) in [
        (PixelType::U8, 255u32, 65_793usize),
        (PixelType::U16, 65_535, 256),
        (PixelType::I16, 65_535, 256),
    ] {
        let sums = Sums::new(4, ty);
        assert_eq!((sums.run_len, sums.run.len()), (len, 4), "{ty:?}");
        // The longest run whose sum stays within 2^24, where every integer
        // is still an `f32`.
        assert!(len as u64 * u64::from(largest) <= 1 << 24);
        assert!((len as u64 + 1) * u64::from(largest) > 1 << 24);
    }
}

/// Max and Min give, in any group, what one plane at a time gave — NaN and
/// the infinities included, which `f32::max` and `min` pass over.
#[test]
fn extremes_do_not_depend_on_the_group() {
    let planes: Vec<Vec<f32>> = (0..23)
        .map(|k| {
            plane(k, |x| match x % 31 {
                3 => f32::NAN,
                11 => f32::INFINITY,
                17 => f32::NEG_INFINITY,
                _ => (x % 2_000_000) as f32 / 1000.0 - 1000.0,
            })
        })
        .collect();
    for method in [Method::Max, Method::Min] {
        let mut want = Extremes::<F32>::new(method, N_PX);
        for p in &planes {
            want.add(std::slice::from_ref(p));
        }
        let want = f32_bits(want.finish(planes.len()));
        for group in [2, 5, 8] {
            let mut acc = Extremes::<F32>::new(method, N_PX);
            feed(&mut acc, &planes, group);
            assert_eq!(
                f32_bits(acc.finish(planes.len())),
                want,
                "{method:?} in groups of {group}"
            );
        }
    }
}

/// Each lane is compared as the type it carries: a signed type's bits as
/// the signed numbers they are, where the unsigned order of the same bits
/// would take every negative sample for a very large one, and the 32-bit
/// types past 2^24, where `f32` could not tell neighbours apart. The result
/// is in the lane it came in.
#[test]
fn extremes_compare_each_type_as_itself() {
    // Values of every type, as `i64`s: each type's ends, values either side
    // of zero and of 2^24, so neighbours that `f32` would merge, and of the
    // point where a signed and an unsigned reading of the bits part.
    let values = |k: usize, lo: i64, hi: i64| -> Vec<i64> {
        (0..N_PX)
            .map(|i| {
                let x = i64::from(mix(k, i));
                match (i + k) % 7 {
                    0 => lo,
                    1 => hi,
                    2 => 16_777_216 + (x & 1),
                    3 => -1 - (x & 1),
                    _ => lo + (x % (hi - lo + 1)),
                }
                .clamp(lo, hi)
            })
            .collect()
    };
    fn check<K: Ordered>(lo: i64, hi: i64, planes: &[Vec<i64>], lane: impl Fn(i64) -> K::Lane)
    where
        K::Lane: std::fmt::Debug + PartialEq,
    {
        let lanes: Vec<Vec<K::Lane>> = planes
            .iter()
            .map(|p| p.iter().map(|&v| lane(v)).collect())
            .collect();
        for method in [Method::Max, Method::Min] {
            let want: Vec<K::Lane> = (0..N_PX)
                .map(|i| {
                    let column = planes.iter().map(|p| p[i]);
                    lane(match method {
                        Method::Max => column.max().unwrap(),
                        _ => column.min().unwrap(),
                    })
                })
                .collect();
            for group in [1, 3] {
                let mut acc = Extremes::<K>::new(method, N_PX);
                feed(&mut acc, &lanes, group);
                assert_eq!(
                    acc.finish(lanes.len()),
                    K::Lane::plane(want.clone()),
                    "{method:?} of {lo}..={hi} in groups of {group}"
                );
            }
        }
    }
    let planes = |lo, hi| (0..9).map(|k| values(k, lo, hi)).collect::<Vec<_>>();
    check::<U8>(0, 255, &planes(0, 255), |v| v as u8);
    check::<U16>(0, 65_535, &planes(0, 65_535), |v| v as u16);
    check::<I16>(-32_768, 32_767, &planes(-32_768, 32_767), |v| {
        v as i16 as u16
    });
    let (lo, hi) = (i64::from(i32::MIN), i64::from(i32::MAX));
    check::<I32>(lo, hi, &planes(lo, hi), |v| v as i32 as u32);
    let hi = i64::from(u32::MAX);
    check::<U32>(0, hi, &planes(0, hi), |v| v as u32);
}

/// A plane of up to `CACHED_PLANE` bytes is added alone, since it and its
/// accumulator stay in the cache. Past that, groups take at most
/// `GROUP_BYTES` of planes, at most eight and at most the depth, and a plane
/// bigger than that is read alone. `f32` planes are grouped from 2048 x 1024
/// up, 16-bit ones from 2048 x 2048 up, and `f64` ones from 1024 x 1024.
#[test]
fn group_length_is_bounded() {
    let f32 = |n_px: usize| n_px * 4;
    assert_eq!(group_len(f32(32), 1000), 1);
    assert_eq!(group_len(f32(1024 * 1024), 400), 1);
    assert_eq!(group_len(f32(1448 * 1448), 400), 1);
    assert_eq!(group_len(f32(2048 * 1024), 400), 1);
    assert_eq!(group_len(f32(2048 * 1024 + 1), 400), 7);
    assert_eq!(group_len(f32(2048 * 1536), 200), 5);
    assert_eq!(group_len(f32(2048 * 1536), 3), 3);
    assert_eq!(group_len(f32(2048 * 2048), 200), 4);
    assert_eq!(group_len(f32(2048 * 2048 * 3 / 2), 200), 2);
    assert_eq!(group_len(f32(4096 * 4096), 200), 1);
    assert_eq!(group_len(2048 * 2048 * 2, 200), 1);
    assert_eq!(group_len(2048 * 2048 * 2 + 2, 200), 7);
    assert_eq!(group_len(1024 * 1024 * 8, 200), 1);
    assert_eq!(group_len(2048 * 2048 * 8, 200), 2);
    assert_eq!(group_len(usize::MAX, 200), 1);
    assert_eq!(group_len(0, 0), 1);
}

/// How many bytes of a plane each projection reads: the stack's own sample
/// for Max and Min, an `f32` or, for the 32-bit integers and doubles, an
/// `f64` for Sum and Mean.
#[test]
fn a_plane_is_read_as_wide_as_the_projection_needs() {
    let projection = |method| Projection {
        axis: Axis::T,
        method,
        first: 0,
        last: 1,
        channels: 1,
        out_slices: 1,
        t: 0,
    };
    use PixelType::*;
    for (source, extreme, summed) in [
        (U8, 1, 4),
        (U16, 2, 4),
        (I16, 2, 4),
        (F32, 4, 4),
        (U32, 4, 8),
        (I32, 4, 8),
        (F64, 8, 8),
    ] {
        for (method, want) in [
            (Method::Max, extreme),
            (Method::Min, extreme),
            (Method::Sum, summed),
            (Method::Mean, summed),
        ] {
            assert_eq!(
                projection(method).sample_bytes(source),
                want,
                "{method:?} of {source:?}"
            );
        }
    }
}

/// The result's type: the source's for Max and Min; for Mean `F64` where
/// `f32` would round the source's values and `F32` elsewhere; for Sum `F64`
/// of doubles and `F32` of everything else.
#[test]
fn each_method_gives_its_result_type() {
    use PixelType::*;
    for (source, mean, sum) in [
        (U8, F32, F32),
        (U16, F32, F32),
        (I16, F32, F32),
        (F32, F32, F32),
        (U32, F64, F32),
        (I32, F64, F32),
        (F64, F64, F64),
    ] {
        assert_eq!(Method::Max.result_type(source), source);
        assert_eq!(Method::Min.result_type(source), source);
        assert_eq!(Method::Mean.result_type(source), mean, "Mean of {source:?}");
        assert_eq!(Method::Sum.result_type(source), sum, "Sum of {source:?}");
    }
}

/// A one-channel time series of the planes it is made from, which is all a
/// projection reads.
struct Series {
    info: ImageInfo,
    view: ViewParams,
    stack: StackInfo,
    planes: Vec<Vec<f32>>,
}

impl Series {
    fn new(pixel_type: PixelType, planes: Vec<Vec<f32>>) -> Self {
        Series {
            info: ImageInfo {
                width: N_PX as u32,
                height: 1,
                channels: 1,
                slices: 1,
                frames: planes.len(),
                samples_per_pixel: 1,
                pixel_type,
            },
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
            stack: StackInfo::default(),
            planes,
        }
    }
}

impl HostContext for Series {
    fn image(&self) -> ImageInfo {
        self.info
    }
    fn view(&self) -> &ViewParams {
        &self.view
    }
    fn stack_info(&self) -> &StackInfo {
        &self.stack
    }
    fn read_plane_u16_into(&mut self, p: Plane, _out: &mut [u16]) -> Result<(), PluginError> {
        Err(PluginError::failed(format!("{p:?} read for display")))
    }
    fn read_plane_f32_into(&mut self, p: Plane, out: &mut [f32]) -> Result<(), PluginError> {
        assert_eq!(
            (p.c, p.z),
            (0, 0),
            "a time series has one channel and slice"
        );
        out.copy_from_slice(&self.planes[p.t]);
        Ok(())
    }
    fn progress(&mut self, _fraction: f32) -> bool {
        true
    }
    fn log(&mut self, _message: &str) {}
}

/// The reading loop gives what one plane at a time gives for any group
/// length, the short group at the end included: 13 planes, and 9 of them
/// from the third on, in groups of 2 to 8, which leave a short last group
/// except where they divide the depth. A last group that added the stale
/// buffers left from the group before would change the Sum. The Sum is also
/// what adding each plane into `f64` gives.
#[test]
fn the_reading_loop_adds_each_plane_once_in_any_group() {
    let planes: Vec<Vec<f32>> = (0..13).map(|k| plane(k, |x| (x % 65_536) as f32)).collect();
    let mut host = Series::new(PixelType::U16, planes.clone());
    for (first, last) in [(0, 12), (2, 10)] {
        let mut sum = vec![0f64; N_PX];
        for p in &planes[first..=last] {
            for (s, &v) in sum.iter_mut().zip(p) {
                *s += f64::from(v);
            }
        }
        let sum: Vec<u32> = sum.iter().map(|&s| (s as f32).to_bits()).collect();
        for method in Method::ALL {
            let projection = Projection {
                axis: Axis::T,
                method,
                first,
                last,
                channels: 1,
                out_slices: 1,
                t: 0,
            };
            let project = |host: &mut Series, group| {
                let planes = projection
                    .project(host, PixelType::U16, group)
                    .unwrap()
                    .unwrap();
                let [plane] = &planes[..] else {
                    panic!("one plane")
                };
                plane.clone()
            };
            let one_at_a_time = project(&mut host, 1);
            if method == Method::Sum {
                assert_eq!(
                    f32_bits(one_at_a_time.clone()),
                    sum,
                    "Sum of {first}..={last}"
                );
            }
            for group in 2..=8 {
                assert_eq!(
                    project(&mut host, group),
                    one_at_a_time,
                    "{method:?} of {first}..={last} in groups of {group}"
                );
            }
        }
    }
}
