use super::*;
use fasttiff_plugin_api::{StackInfo, ViewParams, VolumeMode, VolumeView};

/// Pixels per test plane: two whole blocks and a ragged third, so every
/// fold crosses block boundaries and ends on a short block.
const N_PX: usize = 2 * BLOCK + 17;

/// A deterministic plane: a hash of the plane and pixel, through `value`.
fn plane(k: usize, value: impl Fn(u32) -> f32) -> Vec<f32> {
    (0..N_PX)
        .map(|i| {
            let mut x = (k as u32).wrapping_mul(0x85eb_ca6b) ^ (i as u32).wrapping_mul(0x9e37_79b9);
            x ^= x >> 13;
            x = x.wrapping_mul(0xc2b2_ae35);
            value(x ^ (x >> 16))
        })
        .collect()
}

/// Feed `planes` to `acc` in groups of `group`, as `run` does.
fn feed(acc: &mut Running, planes: &[Vec<f32>], group: usize) {
    for g in planes.chunks(group) {
        acc.add(g);
    }
}

/// Every sample's bits, to compare planes exactly (NaN included).
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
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
                let mut acc = Running::new(method, N_PX, PixelType::U16);
                feed(&mut acc, planes, group);
                let got = acc.finish(depth);
                assert_eq!(
                    &bits(&got),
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
    let Running::Sum(mut sums) = Running::new(Method::Sum, N_PX, PixelType::U16) else {
        panic!("Sum keeps sums")
    };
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
    let acc = Running::new(Method::Sum, N_PX, PixelType::F32);
    let Running::Sum(sums) = &acc else {
        panic!("Sum keeps sums")
    };
    assert_eq!((sums.run_len, sums.run.len()), (1, 0), "no runs for floats");
    for group in [1, 3, 8] {
        let mut acc = Running::new(Method::Sum, N_PX, PixelType::F32);
        feed(&mut acc, &planes, group);
        assert_eq!(bits(&acc.finish(planes.len())), want, "groups of {group}");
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
        let Running::Mean(sums) = Running::new(Method::Mean, 4, ty) else {
            panic!("Mean keeps sums")
        };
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
        let mut want = Running::new(method, N_PX, PixelType::F32);
        for p in &planes {
            want.add(std::slice::from_ref(p));
        }
        let want = bits(&want.finish(planes.len()));
        for group in [2, 5, 8] {
            let mut acc = Running::new(method, N_PX, PixelType::F32);
            feed(&mut acc, &planes, group);
            assert_eq!(
                bits(&acc.finish(planes.len())),
                want,
                "{method:?} in groups of {group}"
            );
        }
    }
}

/// A plane of up to `CACHED_PLANE` is added alone, since it and its
/// accumulator stay in the cache. Past that, groups take at most
/// `GROUP_BYTES` of planes, at most eight and at most the depth, and a plane
/// bigger than that is read alone.
#[test]
fn group_length_is_bounded() {
    assert_eq!(group_len(32, 1000), 1);
    assert_eq!(group_len(1024 * 1024, 400), 1);
    assert_eq!(group_len(1448 * 1448, 400), 1);
    assert_eq!(group_len(2048 * 1024, 400), 1);
    assert_eq!(group_len(2048 * 1024 + 1, 400), 7);
    assert_eq!(group_len(2048 * 1536, 200), 5);
    assert_eq!(group_len(2048 * 1536, 3), 3);
    assert_eq!(group_len(2048 * 2048, 200), 4);
    assert_eq!(group_len(2048 * 2048 * 3 / 2, 200), 2);
    assert_eq!(group_len(4096 * 4096, 200), 1);
    assert_eq!(group_len(usize::MAX, 200), 1);
    assert_eq!(group_len(0, 0), 1);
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
                let planes = projection.planes(host, group).unwrap().unwrap();
                let [PlaneData::F32(plane)] = &planes[..] else {
                    panic!("one f32 plane")
                };
                bits(plane)
            };
            let one_at_a_time = project(&mut host, 1);
            if method == Method::Sum {
                assert_eq!(one_at_a_time, sum, "Sum of {first}..={last}");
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
