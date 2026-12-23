//! Selections and measurements against ImageJ 1.54p.
//!
//! `tests/imagej/Goldens.java` built each selection in ImageJ and wrote the
//! pixels it covers (`masks.txt`), then ran *Analyze › Measure* on it over an
//! 8-bit, a 16-bit and a 32-bit image (`measure-*.csv`). The images are made
//! from formulas, repeated here, so neither side needs a TIFF reader. CI reads
//! the goldens and never runs ImageJ; see the Java file to write them again.

use fasttiff_plugin_api::{
    Calibration, Measurement, RegionStats, Roi, RowSpans, Sample, Span, Summary,
};

const MASKS: &str = include_str!("../imagej/masks.txt");

/// The cases where the contract knowingly covers other pixels than ImageJ,
/// each with the pixels it covers that ImageJ's mask does not: a polyline
/// with a vertex repeated, which ImageJ draws without the end cap or the
/// bevel at that vertex, and the contract as the same line without the
/// repeat.
const DIFFERS: [(&str, &[(u32, u32)]); 3] = [
    // The end cap at (26, 35).
    ("repeat_at_end", &[(26, 34)]),
    // The bevel outside the bend at (24, 8).
    ("repeat_in_the_middle", &[(24, 6), (24, 7)]),
    // The start cap at (30, 30).
    ("repeat_at_the_start", &[(29, 29)]),
];

fn differs(name: &str) -> bool {
    DIFFERS.iter().any(|(n, _)| *n == name)
}

struct Case {
    name: String,
    roi: Roi,
    spans: Vec<Span>,
}

/// The cases of `masks.txt`, each as the contract builds it from the same
/// vertices, with the spans ImageJ found.
fn cases() -> (u32, u32, Vec<Case>) {
    let (mut width, mut height) = (0, 0);
    let mut cases: Vec<Case> = Vec::new();
    for line in MASKS.lines().filter(|l| !l.starts_with('#')) {
        let words: Vec<&str> = line.split(' ').collect();
        match words[0] {
            "image" => {
                width = words[1].parse().expect("a width");
                height = words[2].parse().expect("a height");
            }
            "case" => {
                let vertices: Vec<(i32, i32)> = words[4..]
                    .iter()
                    .map(|v| {
                        let (x, y) = v.split_once(',').expect("x,y");
                        (x.parse().expect("x"), y.parse().expect("y"))
                    })
                    .collect();
                let line_width: u32 = words[3].parse().expect("a line width");
                let roi = match words[2] {
                    "polygon" => Roi::polygon(vertices),
                    "polyline" => Roi::polyline(vertices, line_width),
                    "points" => Roi::points(vertices),
                    "ellipse" => {
                        let ((x0, y0), (x1, y1)) = (vertices[0], vertices[1]);
                        Roi::ellipse(x0, y0, (x1 - x0) as u32, (y1 - y0) as u32)
                    }
                    kind => panic!("no shape {kind}"),
                }
                .expect("a region");
                cases.push(Case {
                    name: words[1].to_string(),
                    roi,
                    spans: Vec::new(),
                });
            }
            "span" => {
                let n: Vec<u32> = words[1..4].iter().map(|w| w.parse().expect("n")).collect();
                let case = cases.last_mut().expect("a span inside a case");
                case.spans.push(Span {
                    y: n[0],
                    x0: n[1],
                    x1: n[2],
                });
            }
            "end" => {}
            other => panic!("unexpected line {other:?}"),
        }
    }
    (width, height, cases)
}

/// Every shape covers the pixels ImageJ's mask of it does: polygons as its
/// `PolygonFiller` fills them, wide and narrow polylines as *Line to Area*
/// strokes them, points as single pixels, ellipses as its `OvalRoi`.
#[test]
fn every_shape_covers_the_pixels_imagej_does() {
    let (width, height, cases) = cases();
    assert_eq!(cases.len(), 23 + DIFFERS.len());
    let mut wrong = Vec::new();
    for case in cases.iter().filter(|c| !differs(&c.name)) {
        let got = RowSpans::new(&case.roi, width, height);
        if got.spans() != case.spans.as_slice() {
            wrong.push(format!(
                "{}: ImageJ {:?}\n  here {:?}",
                case.name,
                case.spans,
                got.spans()
            ));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The pixels of `spans`, row-major.
fn pixels(spans: &[Span]) -> Vec<(u32, u32)> {
    spans
        .iter()
        .flat_map(|s| (s.x0..s.x1).map(move |x| (x, s.y)))
        .collect()
}

/// Where a polyline repeats a vertex, the contract drops the repeat and
/// ImageJ loses the end cap or the bevel there: ImageJ's mask is the
/// contract's less exactly the pixels `DIFFERS` lists, and nothing else
/// differs. Pinned, so either side changing is seen, and the docs saying so
/// stay true.
#[test]
fn a_repeated_vertex_is_where_the_contract_and_imagej_differ() {
    let (width, height, cases) = cases();
    for (name, extra) in DIFFERS {
        let case = cases.iter().find(|c| c.name == name).expect("a case");
        let v = case.roi.vertices();
        assert!(
            v.windows(2).all(|w| w[0] != w[1]),
            "{name}: the contract keeps no repeat"
        );
        let here = pixels(RowSpans::new(&case.roi, width, height).spans());
        let imagej = pixels(&case.spans);
        assert!(
            imagej.iter().all(|p| here.contains(p)),
            "{name}: ImageJ covers a pixel the contract does not"
        );
        let more: Vec<(u32, u32)> = here.into_iter().filter(|p| !imagej.contains(p)).collect();
        assert_eq!(more, extra, "{name}");
    }
}

/// The 8-bit image `Goldens.java` measures.
fn u8_image(w: u32, h: u32) -> Vec<u8> {
    let mut v = Vec::new();
    for y in 0..h {
        for x in 0..w {
            v.push(((x * 7 + y * 13 + (x * y) % 11) % 256) as u8);
        }
    }
    v
}

fn u16_image(w: u32, h: u32) -> Vec<u16> {
    let mut v = Vec::new();
    for y in 0..h {
        for x in 0..w {
            v.push(((x * 1031 + y * 7919 + x * y * 37) % 65536) as u16);
        }
    }
    v
}

fn f32_image(w: u32, h: u32) -> Vec<f32> {
    let mut v = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let (xf, yf) = (x as f64, y as f64);
            v.push(((xf * 37.0 - yf * 53.0 + (x * y) as f64 * 0.25) / 7.0) as f32);
        }
    }
    v[(20 * w + 20) as usize] = f32::NAN;
    v[(20 * w + 21) as usize] = f32::INFINITY;
    v
}

/// Measures every case of `cases` the CSV names on `plane`, and compares each
/// value with ImageJ's: to 1e-9 of its size, which is far tighter than any
/// pixel more or less would move it and looser than the last bits in which
/// ImageJ's sums (it multiplies a mean back by a count for *RawIntDen*, and
/// rounds calibrated values to `float`) and these differ.
///
/// `calibrated_raw` says ImageJ reported *RawIntDen* as the sum of calibrated
/// values, which it does for a 16-bit image with a value calibration (and not
/// for an 8-bit one: its `ShortStatistics` keeps the calibrated mean where its
/// other statistics keep the raw one). The contract's is the sum of the raw
/// samples on every image, so ImageJ's is turned back into that to compare.
fn compare<T: Sample>(csv: &str, plane: &[T], cal: &Calibration, calibrated_raw: bool) {
    let (width, height, cases) = cases();
    let mut lines = csv.lines();
    let headings: Vec<&str> = lines.next().expect("a header").split(',').collect();
    assert_eq!(headings[0], "Case");
    // ImageJ's own headings, in its order, are the contract's.
    let ours: Vec<&str> = Measurement::DEFAULT.iter().map(|m| m.heading()).collect();
    assert_eq!(&headings[1..], ours.as_slice());
    let mut measured = 0;
    for line in lines {
        let fields: Vec<&str> = line.split(',').collect();
        let case = cases
            .iter()
            .find(|c| c.name == fields[0])
            .expect("a case of masks.txt");
        let spans = RowSpans::new(&case.roi, width, height);
        let mut stats = RegionStats::new();
        stats.add_plane(plane, &spans);
        let s: Summary = stats.summary(cal);
        for (m, text) in Measurement::DEFAULT.iter().zip(&fields[1..]) {
            let mut imagej: f64 = text.parse().expect("a number");
            if calibrated_raw && *m == Measurement::RawIntDen {
                imagej = (imagej - s.count as f64 * cal.offset) / cal.scale;
            }
            let here = s.get(*m);
            assert!(
                (here - imagej).abs() <= 1e-9 * imagej.abs().max(1.0),
                "{}: {} is {here} here, {imagej} in ImageJ",
                case.name,
                m.heading()
            );
        }
        measured += 1;
    }
    // Every case but the points, which ImageJ measures one to a row, and
    // those covering other pixels than ImageJ's.
    assert_eq!(measured, cases.len() - 1 - DIFFERS.len());
}

#[test]
fn u8_measurements_match_imagej() {
    let (w, h, _) = cases();
    let cal = Calibration {
        pixel_width: 0.5,
        pixel_height: 0.25,
        unit: "micron".into(),
        ..Calibration::default()
    };
    compare(
        include_str!("../imagej/measure-u8.csv"),
        &u8_image(w, h),
        &cal,
        false,
    );
}

/// With a value calibration, -100 + 0.5 r, as an ImageJ straight-line
/// calibration of a 16-bit image.
#[test]
fn u16_measurements_match_imagej() {
    let (w, h, _) = cases();
    let cal = Calibration {
        offset: -100.0,
        scale: 0.5,
        pixel_width: 0.5,
        pixel_height: 0.25,
        unit: "micron".into(),
    };
    compare(
        include_str!("../imagej/measure-u16.csv"),
        &u16_image(w, h),
        &cal,
        true,
    );
}

/// With a NaN and an infinity in the image, which ImageJ leaves out of every
/// value, the area and the centroid included.
#[test]
fn f32_measurements_match_imagej() {
    let (w, h, _) = cases();
    let cal = Calibration {
        pixel_width: 2.0,
        pixel_height: 3.0,
        unit: "um".into(),
        ..Calibration::default()
    };
    compare(
        include_str!("../imagej/measure-f32.csv"),
        &f32_image(w, h),
        &cal,
        false,
    );
}
