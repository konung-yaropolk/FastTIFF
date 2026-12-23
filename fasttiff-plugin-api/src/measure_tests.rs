//! Region statistics against sums worked out independently: in integers where
//! the answer is exact, and by the definitions ImageJ documents elsewhere.
//! Agreement with ImageJ's own Measure output is in `tests/it/imagej.rs`.

use super::*;
use crate::meta::Spacing;
use crate::selection::Roi;

fn whole(width: u32, height: u32) -> RowSpans {
    Roi::rect(0, 0, width, height)
        .expect("a rectangle")
        .spans(width, height)
}

fn stats_of<T: Sample>(plane: &[T], spans: &RowSpans) -> RegionStats<T> {
    let mut s = RegionStats::new();
    s.add_plane(plane, spans);
    s
}

/// The spec's case: 32-bit samples near 2^31. Every one is a whole number an
/// `f64` holds exactly, and so is their sum, so the mean is the sum divided
/// once — exact to the last bit. Through `f32` each sample is first rounded to
/// a multiple of 256, up to 128 off, and the mean with it.
#[test]
fn a_u32_region_near_2_31_has_the_exact_mean() {
    let (w, h) = (64u32, 64u32);
    // 2^31 + 120 to 2^31 + 127: every one rounds down to 2^31 in f32.
    let plane: Vec<u32> = (0..w * h).map(|i| (1u32 << 31) + 120 + (i % 8)).collect();
    let spans = Roi::rect(3, 5, 40, 50).expect("a rectangle").spans(w, h);
    let s = stats_of(&plane, &spans);

    let exact: u128 = spans.indices().map(|i| plane[i] as u128).sum();
    let n = spans.pixel_count() as u128;
    assert_eq!(s.raw_sum(), exact as f64);
    assert_eq!(s.raw_sum() as u128, exact, "the sum is held exactly");
    let mean = s.summary(&Calibration::default()).mean;
    assert_eq!(mean, exact as f64 / n as f64);
    // The integer part is right, and so is the fraction to f64's precision.
    assert_eq!(mean.trunc() as u128, exact / n);

    let through_f32: f64 = spans.indices().map(|i| plane[i] as f32 as f64).sum::<f64>() / n as f64;
    let off = (through_f32 - mean).abs();
    assert!(
        off > 100.0 && off <= 128.0,
        "the f32 path is off by {off}, not by up to 128 as the test means to show"
    );
}

/// The same samples' spread. In `f64`, `n * sum(x^2) - sum(x)^2` is two
/// numbers near 2^78 whose difference is near 2^22, and cancels to noise; here
/// it is exact before it is divided.
#[test]
fn a_u32_region_near_2_31_has_the_exact_spread() {
    let plane: Vec<u32> = (0..4096).map(|i| (1u32 << 31) + 120 + (i % 8)).collect();
    let s = stats_of(&plane, &whole(64, 64)).summary(&Calibration::default());
    // Eight values 120..=127, 512 of each: deviations from 123.5 of
    // +-0.5, +-1.5, +-2.5, +-3.5, whose squares sum to 512 * 42.
    let want = (512.0 * 42.0 / 4095.0f64).sqrt();
    assert!((s.std_dev - want).abs() < 1e-12, "{} for {want}", s.std_dev);
}

/// Sums past 2^53, where adding in `f64` starts dropping bits, are still
/// exact: a region of four billion equal samples has their value as its mean
/// and no spread at all.
#[test]
fn a_sum_past_2_53_is_exact() {
    let part = stats_of(&[u32::MAX; 1024], &whole(32, 32));
    let mut s = RegionStats::new();
    for _ in 0..(1 << 22) {
        s.merge(&part);
    }
    let n = s.count() as u128;
    assert_eq!(n, 1 << 32);
    assert_eq!(s.raw_sum(), (n * u32::MAX as u128) as f64);
    let m = s.summary(&Calibration::default());
    assert_eq!(m.mean, u32::MAX as f64);
    assert_eq!(m.std_dev, 0.0);
}

/// ImageJ's `ImageStatistics.calculateStdDev`: the sample standard deviation,
/// n - 1 in the denominator.
#[test]
fn the_standard_deviation_is_the_sample_one() {
    let plane: Vec<u8> = vec![2, 4, 4, 4, 5, 5, 7, 9];
    let s = stats_of(&plane, &whole(8, 1)).summary(&Calibration::default());
    // Mean 5; squared deviations sum to 32; 32 / 7.
    assert_eq!(s.mean, 5.0);
    assert!((s.std_dev - (32.0f64 / 7.0).sqrt()).abs() < 1e-12);
    assert_eq!((s.min, s.max), (2.0, 9.0));
}

#[test]
fn one_sample_has_no_spread_and_none_has_no_mean() {
    let one = stats_of(&[42u16], &whole(1, 1)).summary(&Calibration::default());
    assert_eq!((one.count, one.mean, one.std_dev), (1, 42.0, 0.0));

    let none = RegionStats::<u16>::new().summary(&Calibration::default());
    assert_eq!(none.count, 0);
    assert_eq!((none.area, none.raw_int_den), (0.0, 0.0));
    for v in [
        none.mean,
        none.std_dev,
        none.min,
        none.max,
        none.x,
        none.y,
        none.int_den,
    ] {
        assert!(v.is_nan());
    }
}

/// Every measurement by hand, on a 4x3 image with a 0.5 x 2 micron pixel and
/// a value calibration of -10 + 3r.
#[test]
fn a_summary_is_calibrated() {
    #[rustfmt::skip]
    let plane: Vec<i16> = vec![
        1, 2, 3, 4,
        5, 6, 7, 8,
        9, 10, 11, 12,
    ];
    // Columns 1 and 2 of rows 1 and 2: 6, 7, 10, 11.
    let spans = Roi::rect(1, 1, 2, 2).expect("a rectangle").spans(4, 3);
    let cal = Calibration {
        offset: -10.0,
        scale: 3.0,
        pixel_width: 0.5,
        pixel_height: 2.0,
        unit: "micron".into(),
    };
    let s = stats_of(&plane, &spans).summary(&cal);
    assert_eq!(s.count, 4);
    assert_eq!(s.area, 4.0 * 0.5 * 2.0);
    assert_eq!(s.mean, -10.0 + 3.0 * 8.5);
    assert_eq!((s.min, s.max), (-10.0 + 18.0, -10.0 + 33.0));
    // The raw deviations are -2.5, -1.5, 1.5, 2.5: squares sum to 17.
    assert!((s.std_dev - 3.0 * (17.0f64 / 3.0).sqrt()).abs() < 1e-12);
    // Centres at x 1.5 and 2.5, y 1.5 and 2.5, scaled by the pixel size.
    assert_eq!((s.x, s.y), (2.0 * 0.5, 2.0 * 2.0));
    assert_eq!(s.int_den, s.area * s.mean);
    assert_eq!(s.raw_int_den, 34.0);
}

/// A calibration that turns values over turns the smallest into the largest.
#[test]
fn a_negative_scale_swaps_min_and_max() {
    let cal = Calibration {
        scale: -2.0,
        ..Calibration::default()
    };
    let s = stats_of(&[1u8, 5, 3], &whole(3, 1)).summary(&cal);
    assert_eq!((s.min, s.max), (-10.0, -2.0));
    assert_eq!(s.mean, -6.0);
    assert!(s.std_dev > 0.0);
}

/// NaN and the infinities are not measured, and leave the centroid alone too.
#[test]
fn float_samples_that_are_not_numbers_are_left_out() {
    let plane = [1.0f32, f32::NAN, 3.0, f32::INFINITY, 5.0, f32::NEG_INFINITY];
    let s = stats_of(&plane, &whole(6, 1));
    assert_eq!(s.count(), 3);
    assert_eq!((s.min(), s.max()), (Some(1.0), Some(5.0)));
    let m = s.summary(&Calibration::default());
    assert_eq!((m.area, m.mean), (3.0, 3.0));
    // Columns 0, 2 and 4: centres 0.5, 2.5, 4.5.
    assert_eq!(m.x, 2.5);

    let all_nan = stats_of(&[f64::NAN; 4], &whole(2, 2));
    assert_eq!(all_nan.count(), 0);
    assert!(all_nan.summary(&Calibration::default()).mean.is_nan());
}

/// Minimum and maximum come back in the samples' own type, exactly — a u64
/// past 2^53 is not rounded through `f64` on its way.
#[test]
fn min_and_max_keep_the_sample_type() {
    let big = [u64::MAX, u64::MAX - 1, (1 << 53) + 1];
    let s = stats_of(&big, &whole(3, 1));
    assert_eq!((s.min(), s.max()), (Some((1 << 53) + 1), Some(u64::MAX)));

    let signed = [-128i8, 127, 0, -1];
    let s = stats_of(&signed, &whole(4, 1));
    assert_eq!((s.min(), s.max()), (Some(-128), Some(127)));
    assert_eq!(s.raw_sum(), -2.0);

    let s = stats_of(&[i64::MIN, i64::MAX], &whole(2, 1));
    assert_eq!(
        s.raw_sum(),
        -1.0,
        "the 64-bit sum is exact before it is rounded"
    );
}

/// Every type sums the same values to the same statistics.
#[test]
fn every_sample_type_agrees() {
    let values: Vec<u8> = (0..100).map(|i| (i * 37 % 101) as u8).collect();
    let spans = Roi::ellipse(0, 0, 10, 10)
        .expect("an ellipse")
        .spans(10, 10);
    let cal = Calibration::default();
    let expect = stats_of(&values, &spans).summary(&cal);
    macro_rules! check {
        ($($t:ty),*) => {$(
            let plane: Vec<$t> = values.iter().map(|&v| v as $t).collect();
            let got = stats_of(&plane, &spans).summary(&cal);
            assert_eq!(got, expect, stringify!($t));
        )*};
    }
    check!(i8, u16, i16, u32, i32, u64, i64, f32, f64);
}

/// The samples of a box of `plane` (`w` wide), row-major.
fn cut<T: Copy>(plane: &[T], w: u32, (bx, by, bw, bh): (u32, u32, u32, u32)) -> Vec<T> {
    let mut boxed = Vec::new();
    for y in by..by + bh {
        let row = (y * w + bx) as usize;
        boxed.extend_from_slice(&plane[row..row + bw as usize]);
    }
    boxed
}

/// A region read hands over only a box around the region; the statistics
/// from it are the statistics from the whole plane — from the spans' tight
/// box, and from the region's own clipped box, which for a polyline or a thin
/// ellipse is larger.
#[test]
fn a_box_read_measures_the_same_as_the_plane() {
    let (w, h) = (50u32, 40u32);
    let plane: Vec<u16> = (0..w * h).map(|i| (i * 7919 % 65_521) as u16).collect();
    let regions = [
        // No pixel centre beside the vertex at (6, 2) is inside.
        Roi::polygon(vec![(2, 1), (6, 2), (3, 4)]).expect("a polygon"),
        Roi::polyline(vec![(0, 5), (30, 12), (20, 30)], 3).expect("a polyline"),
        Roi::ellipse(0, 0, 2, 40).expect("an ellipse"),
    ];
    for roi in regions {
        let spans = roi.spans(w, h);
        let whole = stats_of(&plane, &spans);
        let tight = spans.bounds().expect("covers something");
        let clipped = roi.bounds().clip(w, h).expect("on the image");
        assert_ne!(tight, clipped, "{roi:?}: the two boxes differ in this test");
        for b in [tight, clipped] {
            let mut from_box = RegionStats::new();
            from_box.add_box(&cut(&plane, w, b), b, &spans);
            assert_eq!(from_box, whole, "{roi:?} from {b:?}");
        }
    }
}

/// A box that leaves part of the region out cannot be measured as the region.
#[test]
fn a_box_missing_part_of_the_region_is_refused() {
    let (w, h) = (20u32, 20u32);
    let plane = vec![1u8; (w * h) as usize];
    let spans = Roi::rect(4, 4, 6, 6).expect("a rectangle").spans(w, h);
    let short = (4, 4, 6, 5);
    let r = std::panic::catch_unwind(|| {
        RegionStats::new().add_box(&cut(&plane, w, short), short, &spans)
    });
    assert!(r.is_err());
    let r =
        std::panic::catch_unwind(|| RegionStats::new().add_box(&[1u8; 35], (4, 4, 6, 6), &spans));
    assert!(r.is_err(), "35 samples for a 6x6 box");
}

/// Parts merged in order give what one pass gives: exactly, for integers.
#[test]
fn merging_parts_gives_the_whole() {
    let (w, h) = (30u32, 20u32);
    let plane: Vec<i32> = (0..w * h).map(|i| (i as i32 - 300) * 1_000_003).collect();
    let spans = Roi::ellipse(1, 1, 28, 18).expect("an ellipse").spans(w, h);
    let one = stats_of(&plane, &spans);
    let mut parts = RegionStats::new();
    for s in spans.spans() {
        let mut part = RegionStats::new();
        let at = (s.y * w + s.x0) as usize;
        part.add_span(&plane[at..at + s.len() as usize], s.x0, s.y);
        parts.merge(&part);
    }
    assert_eq!(parts, one);
}

/// What the module docs say of 64-bit integers, held to: their sums and
/// means are exact, but their squares are summed in `f64`, so a spread far
/// below their size is lost. When this starts failing because the spread came
/// out right, the docs (and the README) can say so.
#[test]
fn a_64_bit_spread_far_below_the_samples_cancels() {
    let plane: Vec<i64> = (0..1000).map(|i| (1i64 << 62) + (i & 1)).collect();
    let s = stats_of(&plane, &whole(1000, 1)).summary(&Calibration::default());
    assert_eq!(s.std_dev, 0.0, "the true value is about 0.50025");
    // The same differences on small samples are kept.
    let small: Vec<i64> = (0..1000).map(|i| i & 1).collect();
    let sd = stats_of(&small, &whole(1000, 1))
        .summary(&Calibration::default())
        .std_dev;
    assert!((sd - (250.0f64 / 999.0).sqrt()).abs() < 1e-15, "{sd}");
}

#[test]
fn a_plane_of_the_wrong_size_is_refused() {
    let spans = whole(4, 4);
    let r = std::panic::catch_unwind(|| stats_of(&[0u8; 15], &spans));
    assert!(r.is_err());
}

// -------------------------------------------------------------- calibration

#[test]
fn a_stacks_calibration_is_read_from_its_info() {
    let info = StackInfo {
        unit: Some("micron".into()),
        spacing: Spacing {
            x: Some(0.25),
            y: None,
            z: Some(2.0),
        },
        calibration: Some((-32768.0, 1.0)),
        ..StackInfo::default()
    };
    let cal = Calibration::of(&info);
    assert_eq!(
        cal,
        Calibration {
            offset: -32768.0,
            scale: 1.0,
            // Stated along x only: taken for y too.
            pixel_width: 0.25,
            pixel_height: 0.25,
            unit: "micron".into(),
        }
    );
    assert_eq!(cal.value(40000.0), 7232.0);
}

#[test]
fn a_calibration_that_cannot_be_real_is_ignored() {
    let info = StackInfo {
        unit: Some("micron".into()),
        spacing: Spacing {
            x: Some(0.0),
            y: Some(f64::NAN),
            z: None,
        },
        calibration: Some((5.0, 0.0)),
        ..StackInfo::default()
    };
    // No pixel size, so the unit names nothing either.
    assert_eq!(Calibration::of(&info), Calibration::default());
}

// ------------------------------------------------------------------- tables

#[test]
fn measurements_carry_imagej_headings_and_units() {
    let cal = Calibration {
        unit: "micron".into(),
        ..Calibration::default()
    };
    let headings: Vec<&str> = Measurement::DEFAULT.iter().map(|m| m.heading()).collect();
    assert_eq!(
        headings,
        [
            "Area",
            "Mean",
            "StdDev",
            "Min",
            "Max",
            "X",
            "Y",
            "IntDen",
            "RawIntDen"
        ]
    );
    assert_eq!(Measurement::Area.unit(&cal), "micron^2");
    assert_eq!(Measurement::X.unit(&cal), "micron");
    assert_eq!(Measurement::Mean.unit(&cal), "");
    assert_eq!(Measurement::Area.unit(&Calibration::default()), "");
}

#[test]
fn a_measurement_table_has_a_column_per_measurement() {
    let cal = Calibration::default();
    let a = stats_of(&[1u8, 2, 3, 4], &whole(2, 2)).summary(&cal);
    let b = stats_of(&[10u8, 20], &whole(2, 1)).summary(&cal);
    let set = [Measurement::Area, Measurement::Mean, Measurement::RawIntDen];
    let t = Table::of_measurements("Results", &set, &cal, &[a, b]);
    assert_eq!(t.title, "Results");
    assert_eq!(t.rows(), 2);
    assert_eq!(
        t.columns
            .iter()
            .map(|c| c.name.as_str())
            .collect::<Vec<_>>(),
        ["Area", "Mean", "RawIntDen"]
    );
    assert_eq!(t.columns[1].data, ColumnData::F64(vec![2.5, 15.0]));
    assert_eq!(t.columns[2].data, ColumnData::F64(vec![10.0, 30.0]));
    assert!(t.validate().is_ok());
}
