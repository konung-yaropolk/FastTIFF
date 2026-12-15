//! The viewer's decode on fast-tiff-lib's [`Frame`], checked against the
//! decode it replaced, sample for sample.
//!
//! That decode — `decode_channel`, `decode_jobs_borrowed` and its owned, row,
//! region and stepped siblings in `prefetch.rs`, and the auto-contrast scans in
//! `channels.rs`, as they were at 3492148 — ran here beside the new one until
//! the library's old readers, which it called, went in item 25e. What stays of
//! it is [`DIGESTS`]: per file (every fixture, fuzz seed and fuzz regression,
//! and a synthetic matrix of depths, sample counts, interleavings, strip
//! layouts and codecs), a digest of what it gave for every job list a view can
//! send — each texture format, one plane or a batch of an RGB frame's planes in
//! any order, several IFDs at once, a plane past the last — whole and cropped
//! to rows, to a region and to sampled strips: equal samples in the same
//! texture format, the same coverage, and an error where it failed. The new
//! decode is held to those, through [`decode_jobs`] into fresh buffers and
//! again into buffers left dirty, of every type and the wrong length, by
//! earlier reads, which must agree. [`CONTRASTS`] does the same for the
//! auto-contrast scans: the plane chosen and the range.
//!
//! [`BORROWS`] holds which answers the new decode hands over as the file's own
//! bytes, taken when every one the old decode borrowed was checked to be among
//! them: a copy where there was a borrow is a regression of its own, which the
//! samples alone would not show.
//!
//! Two differences were by design, and the digests hold the answer derived
//! from the old one rather than the old one:
//!
//! - An 8-bit channel of a frame of several samples not shown as RGB (a
//!   grey-and-alpha frame, say) was the whole frame's bytes, every sample of
//!   every pixel, uploaded into a texture one sample per pixel — the first
//!   third of the picture, three times over, for a three-sample frame. Every
//!   other depth showed the first sample, and so does 8-bit now: the old
//!   answer's first sample of each pixel.
//! - A plane past the last is an error, as it already was for the planes of
//!   an RGB frame read together; a channel read on its own was clamped to the
//!   last plane, and so showed another channel's pixels as its own.
//!
//! A third came later. A float channel of an RGB frame was the frame's first
//! plane, whatever its own, while no RGB frame was shown as floats; since
//! the components of floats and of 32- and 64-bit integers are float
//! channels, it is its own plane, read as the file's values, and a plane past
//! the last is an error. Those cases ([`float_plane_case`]) are digested
//! apart, in [`FLOAT_PLANES`], whose answers are the library's `File` read of
//! the plane. [`DIGESTS`] and [`BORROWS`] hold every other case, as the old
//! decode gave them with those left out.
//!
//! The case lists must not change: a digest is only as good as the code it
//! was taken from.

use crate::prefetch::{decode_jobs, ChannelBufs, ChannelJob, Decoded, ReadScratch, Samples};
use fast_tiff_lib::{
    Compression, Coverage, Crop, SampleType, TiffStack, TiffWriter, WriterOptions,
};
use scivis_render::ChannelKind;
use std::path::{Path, PathBuf};

// ------------------------------------------------------------------ files

fn lib_dir(sub: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../fast-tiff-lib")
        .join(sub)
}

/// Every file in `dir` that opens, by name.
fn files_in(dir: &Path) -> Vec<(String, TiffStack)> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "tif" || x == "tiff"))
        .collect();
    paths.sort();
    paths
        .into_iter()
        .filter_map(|p| {
            let name = format!(
                "{}/{}",
                dir.file_name()?.to_string_lossy(),
                p.file_name()?.to_string_lossy()
            );
            let stack = TiffStack::from_bytes(std::fs::read(&p).ok()?).ok()?;
            Some((name, stack))
        })
        .collect()
}

/// A two-frame stack written by this crate's writer.
fn written(
    st: SampleType,
    spp: u16,
    planar: bool,
    compression: Compression,
    predictor: bool,
    rows_per_strip: u32,
) -> TiffStack {
    let (w, h) = (13u32, 10u32);
    let opts = WriterOptions::new(w, h, st)
        .samples_per_pixel(spp)
        .planar(planar)
        .compression(compression)
        .predictor(predictor)
        .rows_per_strip(rows_per_strip);
    let mut wr = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    let n = (w * h) as usize * spp as usize * st.bytes();
    for f in 0..2u8 {
        // Every byte varies, so a sample read from the wrong place, the
        // wrong plane or in the wrong order shows.
        let bytes: Vec<u8> = (0..n)
            .map(|i| (i as u8).wrapping_mul(37).wrapping_add(f * 101) ^ (i >> 8) as u8)
            .map(|b| if st == SampleType::F32 { b & 0x3f } else { b })
            .collect();
        wr.write_frame_bytes(&bytes).unwrap();
    }
    TiffStack::from_bytes(wr.finish().unwrap().into_inner()).unwrap()
}

/// The synthetic matrix: depths and signs, one sample or several (chunky and
/// planar), one strip or several, uncompressed, LZW, and LZW with the
/// predictor.
fn synthetic() -> Vec<(String, TiffStack)> {
    let mut out = Vec::new();
    let types = [
        SampleType::U8,
        SampleType::U16,
        SampleType::I16,
        SampleType::U32,
        SampleType::F32,
    ];
    let layouts: [(u16, bool); 5] = [(1, false), (2, false), (3, false), (3, true), (4, true)];
    let codecs = [
        (Compression::None, false),
        (Compression::Lzw, false),
        (Compression::Lzw, true),
    ];
    for st in types {
        for (spp, planar) in layouts {
            for (compression, predictor) in codecs {
                for rps in [10, 3] {
                    let name = format!(
                        "synthetic/{st:?} spp{spp}{} {compression:?}{} rps{rps}",
                        if planar { " planar" } else { "" },
                        if predictor { "+pred" } else { "" }
                    );
                    out.push((name, written(st, spp, planar, compression, predictor, rps)));
                }
            }
        }
    }
    out
}

fn every_file() -> Vec<(String, TiffStack)> {
    let mut all = files_in(&lib_dir("tests/fixtures"));
    all.extend(files_in(&lib_dir("tests/fuzz-regressions")));
    all.extend(files_in(&lib_dir("fuzz/seeds")));
    all.extend(synthetic());
    all
}

// ------------------------------------------------------------------ cases

fn job(
    tiff: &TiffStack,
    channel: usize,
    ifd: usize,
    plane: usize,
    kind: ChannelKind,
    rgb: bool,
) -> ChannelJob {
    let (width, height) = tiff.frames.first().map_or((0, 0), |f| (f.width, f.height));
    ChannelJob {
        channel,
        ifd_idx: ifd,
        plane,
        kind,
        rgb,
        width,
        height,
    }
}

/// Every job list a view could send for `tiff`, and a few it could not
/// (a plane past the last, an IFD past the end), in a fixed order.
fn job_lists(tiff: &TiffStack) -> Vec<Vec<ChannelJob>> {
    use ChannelKind::{Float, Int16, Int8};
    let mut lists = Vec::new();
    // The first two IFDs: a stack's frames share a layout, and the job lists
    // over several IFDs below reach the second.
    let ifds = tiff.frames.len().min(2);
    for ifd in 0..ifds {
        let spp = (tiff.frames[ifd].samples_per_pixel as usize).max(1);
        for kind in [Int8, Int16, Float] {
            for rgb in [false, true] {
                for plane in 0..=spp.min(4) {
                    lists.push(vec![job(tiff, plane, ifd, plane, kind, rgb)]);
                }
            }
        }
        for kind in [Int8, Int16] {
            let all: Vec<usize> = (0..spp.min(6)).collect();
            let mut sets: Vec<Vec<usize>> = vec![all.clone()];
            if spp >= 3 {
                sets.push(vec![0, 2]);
                sets.push(vec![2, 1]);
                sets.push(vec![1, 2]);
            }
            if spp >= 2 {
                sets.push(vec![1, 0]);
                sets.push(vec![spp - 1, 0]);
            }
            sets.push(vec![0, spp]);
            for set in sets {
                lists.push(
                    set.iter()
                        .map(|&p| job(tiff, p, ifd, p, kind, true))
                        .collect(),
                );
                // The same planes on other display channels.
                lists.push(
                    set.iter()
                        .map(|&p| job(tiff, 7 - p.min(7), ifd, p, kind, true))
                        .collect(),
                );
            }
        }
    }
    // Several IFDs, one channel each, as a multi-channel stack sends them.
    if tiff.frames.len() >= 2 {
        for kind in [Int8, Int16, Float] {
            lists.push(vec![
                job(tiff, 0, 0, 0, kind, false),
                job(tiff, 1, 1, 0, kind, false),
            ]);
        }
        lists.push(vec![
            job(tiff, 0, 1, 0, Int16, false),
            job(tiff, 1, 0, 0, Float, false),
            job(tiff, 2, 0, 0, Int8, false),
        ]);
    }
    lists.push(vec![job(tiff, 0, tiff.frames.len(), 0, Int16, false)]);
    lists
}

/// The crops a view asks for: none, a band of rows, a region, and strips
/// sampled at two steps.
fn crops(tiff: &TiffStack) -> Vec<Option<Crop>> {
    let (w, h) = tiff.frames.first().map_or((1, 1), |f| (f.width, f.height));
    vec![
        None,
        Some(Crop::Rows(h / 3..(h / 3 + 2).min(h))),
        Some(Crop::Region {
            cols: w / 4..(w / 2 + 1).min(w),
            rows: 1.min(h)..h.saturating_sub(1).max(1),
        }),
        Some(Crop::Sampled {
            rows: 0..h,
            step: 2,
        }),
        Some(Crop::Sampled {
            rows: 1.min(h)..h,
            step: 3,
        }),
    ]
}

// ------------------------------------------------------------- comparison

/// One channel's samples, as bytes, with their texture format.
#[derive(Clone, PartialEq, Debug)]
enum Got {
    U8(Vec<u8>),
    U16(Vec<u16>),
    F32(Vec<u32>),
}

impl Got {
    fn of(s: Samples<'_>) -> Self {
        match s {
            Samples::U8(v) => Got::U8(v.to_vec()),
            Samples::U16(v) => Got::U16(v.to_vec()),
            Samples::F32(v) => Got::F32(v.iter().map(|x| x.to_bits()).collect()),
        }
    }

    fn bytes(&self) -> (u8, &[u8]) {
        match self {
            Got::U8(v) => (1, v),
            Got::U16(v) => (2, bytemuck::cast_slice(v)),
            Got::F32(v) => (4, bytemuck::cast_slice(v)),
        }
    }
}

/// What a decode came to: an error, or each job's samples, whether each was
/// borrowed from the file, and the coverage numbers a caller indexes against.
#[derive(Debug)]
enum Outcome {
    Failed,
    Read {
        planes: Vec<Got>,
        borrowed: Vec<bool>,
        cover: Vec<u32>,
    },
}

impl Outcome {
    /// Everything but the borrows, which [`BORROWS`] holds.
    fn same(&self, other: &Outcome) -> bool {
        match (self, other) {
            (Outcome::Failed, Outcome::Failed) => true,
            (
                Outcome::Read { planes, cover, .. },
                Outcome::Read {
                    planes: p2,
                    cover: c2,
                    ..
                },
            ) => planes == p2 && cover == c2,
            _ => false,
        }
    }

    fn digest(&self, h: &mut Fnv) {
        match self {
            Outcome::Failed => h.byte(0),
            Outcome::Read { planes, cover, .. } => {
                h.byte(1);
                for &c in cover {
                    h.bytes(&c.to_le_bytes());
                }
                for p in planes {
                    let (tag, bytes) = p.bytes();
                    h.byte(tag);
                    h.bytes(&(bytes.len() as u64).to_le_bytes());
                    h.bytes(bytes);
                }
            }
        }
    }
}

impl Outcome {
    /// Which answers are the file's own bytes, rather than a copy.
    fn digest_borrows(&self, h: &mut Fnv) {
        match self {
            Outcome::Failed => h.byte(0),
            Outcome::Read { borrowed, .. } => {
                h.byte(1);
                for &b in borrowed {
                    h.byte(b as u8);
                }
            }
        }
    }
}

/// 64-bit FNV-1a.
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
    fn byte(&mut self, b: u8) {
        self.0 = (self.0 ^ b as u64).wrapping_mul(0x0100_0000_01b3);
    }
    fn bytes(&mut self, bs: &[u8]) {
        for &b in bs {
            self.byte(b);
        }
    }
}

fn rows_cover(r: &std::ops::Range<u32>) -> Vec<u32> {
    vec![r.start, r.end]
}

/// The decode of `jobs` into `bufs`, with `scratch`, cropped as `crop` says,
/// in the old decode's terms.
fn new_decode(
    tiff: &TiffStack,
    jobs: &[ChannelJob],
    crop: &Option<Crop>,
    bufs: &mut ChannelBufs,
    scratch: &mut ReadScratch,
) -> Outcome {
    let Ok(planes) = decode_jobs(tiff, jobs, crop.as_ref(), bufs, scratch) else {
        return Outcome::Failed;
    };
    let cover = match (crop, &planes.coverage) {
        (None, None) => Vec::new(),
        (Some(Crop::Rows(_)), Some(c)) => rows_cover(&c.rows),
        (Some(Crop::Region { .. }), Some(c)) => {
            vec![c.cols.start, c.cols.end, c.rows.start, c.rows.end]
        }
        (
            Some(Crop::Sampled { .. }),
            Some(Coverage {
                first_row,
                rows_per_piece,
                pieces,
                step,
                ..
            }),
        ) => vec![*first_row, *rows_per_piece, *pieces, *step, planes.height],
        (crop, cover) => panic!("a {crop:?} read came back covering {cover:?}"),
    };
    Outcome::Read {
        planes: planes.views(bufs).map(Got::of).collect(),
        borrowed: (0..jobs.len()).map(|i| planes.is_file(i)).collect(),
        cover,
    }
}

/// Fill every channel's buffer with junk of some type and length: what an
/// earlier read of another file, another layout or another crop leaves.
fn dirty(bufs: &mut ChannelBufs, seed: usize) {
    for c in 0..8 {
        let n = 17 + (seed * 7 + c * 13) % 300;
        let junk = match (seed + c) % 3 {
            0 => Decoded::U8(vec![0xA5; n]),
            1 => Decoded::U16(vec![0xA5A5; n]),
            _ => Decoded::F32(vec![f32::from_bits(0x7fc0_dead); n]),
        };
        bufs.put(c, junk);
    }
}

/// Per file, what the old decode gave for every case: see the module docs.
/// Printed by `FASTTIFF_PRINT_DIGESTS=1 cargo test -p fast-tiff-viewer
/// decode_oracle -- --nocapture`.
///
/// The `tff_f16_*` and `tff_f64_*` rows came later, at B1, from B1's tree.
/// The doubles' rows are what the tree before B1 gave too; the half floats'
/// differ from it only where that tree's library refused them — the float
/// texture of each, which reads the file's values, and any read of the
/// 16-bit floating-point-predictor file.
///
/// Taken again when the cases [`FLOAT_PLANES`] holds were split from the
/// rest: from the tree before that (6cd81aa), by its decode, with those left
/// out, so each row pins the answers that tree gave.
const DIGESTS: &[(&str, u64)] = &[
    ("fixtures/ij_u16_spp1_p6_hyperstack.tif", 0xb9d75feecd7d103f),
    ("fixtures/pil_u16_spp1_p1_lzw.tif", 0xf186115ae318d2c7),
    ("fixtures/pil_u8_spp1_p1_lzw.tif", 0x7c3cf3748362c47f),
    ("fixtures/pil_u8_spp1_p1_pb.tif", 0x7c3cf3748362c47f),
    ("fixtures/pil_u8_spp3_p1_zip.tif", 0xb1666e4c1fd1d025),
    ("fixtures/pil_u8_spp4_p1_cmyk-lzw.tif", 0x3e1e599160b06c11),
    ("fixtures/tff_f16_spp1_p2_none-be.tif", 0x1cb21c3cd108d489),
    ("fixtures/tff_f16_spp1_p2_none-le.tif", 0x94a83102618138f1),
    ("fixtures/tff_f16_spp1_p2_zip-pred3.tif", 0x94a83102618138f1),
    (
        "fixtures/tff_f32_spp1_p1_tiled-zip-pred3.tif",
        0xd555fad7063b25d8,
    ),
    ("fixtures/tff_f32_spp1_p2_lzw-pred3.tif", 0x2cf5aad4e11b265a),
    ("fixtures/tff_f32_spp1_p2_none-le.tif", 0x2cf5aad4e11b265a),
    (
        "fixtures/tff_f32_spp1_p2_zip-pred3-be.tif",
        0x1cddbc86bbbad780,
    ),
    ("fixtures/tff_f32_spp1_p2_zip-pred3.tif", 0x2cf5aad4e11b265a),
    ("fixtures/tff_f64_spp1_p2_none-le.tif", 0x977896ff93bb0049),
    (
        "fixtures/tff_f64_spp1_p2_zip-pred3-be.tif",
        0xfc2459fc30ffc003,
    ),
    ("fixtures/tff_i16_spp1_p2_lzw-pred2.tif", 0x26ab238a5a37d744),
    ("fixtures/tff_i16_spp1_p2_none-be.tif", 0x039d882002f60478),
    ("fixtures/tff_i16_spp1_p2_none-le.tif", 0x26ab238a5a37d744),
    ("fixtures/tff_i32_spp1_p2_none-le.tif", 0x8d9c9e4280a822e7),
    ("fixtures/tff_i8_spp1_p2_none-le.tif", 0x57570b6c663dc83d),
    ("fixtures/tff_u16_spp1_p1_tiled.tif", 0xd19cb1a40a57bfb7),
    (
        "fixtures/tff_u16_spp1_p2_lzw-pred2-be.tif",
        0xcbc21c7046d4656f,
    ),
    (
        "fixtures/tff_u16_spp1_p2_lzw-pred2-rps4.tif",
        0x815b0ea9d21a5fb3,
    ),
    ("fixtures/tff_u16_spp1_p2_lzw-rps4.tif", 0x815b0ea9d21a5fb3),
    ("fixtures/tff_u16_spp1_p2_none-be.tif", 0xcbc21c7046d4656f),
    ("fixtures/tff_u16_spp1_p2_none-le.tif", 0xb9d75feecd7d103f),
    ("fixtures/tff_u16_spp1_p2_pb-rps4.tif", 0x815b0ea9d21a5fb3),
    ("fixtures/tff_u16_spp1_p2_zip-pred2.tif", 0xb9d75feecd7d103f),
    ("fixtures/tff_u16_spp1_p2_zip-rps4.tif", 0x815b0ea9d21a5fb3),
    ("fixtures/tff_u16_spp3_p2_zip-pred2.tif", 0x5b37667755773aa5),
    (
        "fixtures/tff_u16_spp4_p1_cmyk-zip-pred2.tif",
        0x441d7283e39acd37,
    ),
    ("fixtures/tff_u16_spp4_p1_cmyk.tif", 0x441d7283e39acd37),
    ("fixtures/tff_u32_spp1_p2_none-le.tif", 0x47d8ce63d089cdb3),
    ("fixtures/tff_u32_spp1_p2_zip-pred2.tif", 0x47d8ce63d089cdb3),
    ("fixtures/tff_u8_spp1_p2_none-le.tif", 0x2379ab8fe93e3eb8),
    ("fixtures/tff_u8_spp1_p2_zip-pred2.tif", 0x2379ab8fe93e3eb8),
    (
        "fixtures/tff_u8_spp3_p1_tiled-lzw-pred2.tif",
        0xc11cd7fbc3c83e3b,
    ),
    ("fixtures/tff_u8_spp3_p2_lzw-pred2.tif", 0x2e3ce444dddb3b23),
    ("fixtures/tff_u8_spp3_p2_none.tif", 0x2e3ce444dddb3b23),
    ("fixtures/tff_u8_spp4_p1_cmyk-lzw.tif", 0x3e1e599160b06c11),
    ("fixtures/tff_u8_spp4_p1_cmyk.tif", 0x3e1e599160b06c11),
    (
        "fixtures/tff_u8_spp4_p2_cmyk-planar.tif",
        0x044dbdf4658ad1ed,
    ),
    ("fixtures/tld_u16_spp1_p1_grid-lzw.tif", 0x3a2afd4ce47b0918),
    ("fixtures/tld_u16_spp1_p1_grid.tif", 0x3a2afd4ce47b0918),
    (
        "fixtures/tld_u8_spp3_p1_grid-planar.tif",
        0x2c0f66315416bffb,
    ),
    ("fixtures/tld_u8_spp3_p1_grid-pred2.tif", 0x625fba09b69c6b09),
    (
        "fuzz-regressions/overflow-crop-rows-height-u32max.tif",
        0x1fc05eb337858375,
    ),
    (
        "fuzz-regressions/overflow-strip-band-h4g-rps2g.tif",
        0x1fc05eb337858375,
    ),
    (
        "fuzz-regressions/overflow-tiled-crop-h4g-tile2g.tif",
        0x1fc05eb337858375,
    ),
    (
        "fuzz-regressions/overflow-w2g-h2g-spp4.tif",
        0xac86b72e566c2177,
    ),
    ("fuzz-regressions/slow-tall-tile.tif", 0x16f023ed2523a873),
    ("fuzz-regressions/slow-tile-grid.tif", 0x1f844a4a4e0bd84d),
    ("seeds/bigtiff.tif", 0xb7ba2d63d73cb5e7),
    ("seeds/cmyk16_lzw.tif", 0x0f1d3c0b8bc5e239),
    ("seeds/cmyk_chunky.tif", 0xc7782ab4af0b65f5),
    ("seeds/cmyk_planar.tif", 0x0fa98c98f9a6e441),
    ("seeds/float32.tif", 0x3af30baf9b8214ab),
    ("seeds/float32_zlib_pred.tif", 0x3af30baf9b8214ab),
    ("seeds/gray16.tif", 0xb7ba2d63d73cb5e7),
    ("seeds/gray16_be.tif", 0xe7ef19d413e12837),
    ("seeds/gray16_lzw.tif", 0xb7ba2d63d73cb5e7),
    ("seeds/gray16_packbits.tif", 0xb7ba2d63d73cb5e7),
    ("seeds/gray16_strips.tif", 0xf50b4bb11a6a2912),
    ("seeds/gray16_zlib.tif", 0xb7ba2d63d73cb5e7),
    ("seeds/gray16_zlib_pred.tif", 0xb7ba2d63d73cb5e7),
    ("seeds/gray8.tif", 0xd783e27888214ee5),
    ("seeds/imagej_hyperstack.tif", 0x4d3b4af241a53c6b),
    ("seeds/imagej_lut.tif", 0xb7ba2d63d73cb5e7),
    ("seeds/ome.tif", 0x4d3b4af241a53c6b),
    ("seeds/palette4.tif", 0x4c8dcb9f8467e163),
    ("seeds/palette8.tif", 0xd783e27888214ee5),
    ("seeds/regression-oom-huge-width.tif", 0x1fc05eb337858375),
    ("seeds/rgb_chunky.tif", 0xc01744777a2d4ae0),
    ("seeds/rgb_planar.tif", 0xc01744777a2d4ae0),
    ("seeds/stack3.tif", 0x638e2a2731aa40f0),
    ("seeds/tiled16.tif", 0x0143ff4822653c6a),
    ("seeds/tiled16_lzw.tif", 0x0143ff4822653c6a),
    ("seeds/tiled_planar.tif", 0x698730c7284bc455),
    ("seeds/tiled_rgb_pred.tif", 0x6e037d0d9d38a3a5),
    ("synthetic/U8 spp1 None rps10", 0x14962befd4b54b6f),
    ("synthetic/U8 spp1 None rps3", 0x6b0e977c5bf55f29),
    ("synthetic/U8 spp1 Lzw rps10", 0x14962befd4b54b6f),
    ("synthetic/U8 spp1 Lzw rps3", 0x6b0e977c5bf55f29),
    ("synthetic/U8 spp1 Lzw+pred rps10", 0x14962befd4b54b6f),
    ("synthetic/U8 spp1 Lzw+pred rps3", 0x6b0e977c5bf55f29),
    ("synthetic/U8 spp2 None rps10", 0x18485ddeae9b2ea1),
    ("synthetic/U8 spp2 None rps3", 0xfeabbe5b78954265),
    ("synthetic/U8 spp2 Lzw rps10", 0x18485ddeae9b2ea1),
    ("synthetic/U8 spp2 Lzw rps3", 0xfeabbe5b78954265),
    ("synthetic/U8 spp2 Lzw+pred rps10", 0x18485ddeae9b2ea1),
    ("synthetic/U8 spp2 Lzw+pred rps3", 0xfeabbe5b78954265),
    ("synthetic/U8 spp3 None rps10", 0x82e7394e6f169ea7),
    ("synthetic/U8 spp3 None rps3", 0x0f2c9c4906b25271),
    ("synthetic/U8 spp3 Lzw rps10", 0x82e7394e6f169ea7),
    ("synthetic/U8 spp3 Lzw rps3", 0x0f2c9c4906b25271),
    ("synthetic/U8 spp3 Lzw+pred rps10", 0x82e7394e6f169ea7),
    ("synthetic/U8 spp3 Lzw+pred rps3", 0x0f2c9c4906b25271),
    ("synthetic/U8 spp3 planar None rps10", 0x7f251e4ed7f951d3),
    ("synthetic/U8 spp3 planar None rps3", 0x2584666059ac4cb9),
    ("synthetic/U8 spp3 planar Lzw rps10", 0x7f251e4ed7f951d3),
    ("synthetic/U8 spp3 planar Lzw rps3", 0x2584666059ac4cb9),
    (
        "synthetic/U8 spp3 planar Lzw+pred rps10",
        0x7f251e4ed7f951d3,
    ),
    ("synthetic/U8 spp3 planar Lzw+pred rps3", 0x2584666059ac4cb9),
    ("synthetic/U8 spp4 planar None rps10", 0x12b1b9b99132b686),
    ("synthetic/U8 spp4 planar None rps3", 0x694c4814de784ae5),
    ("synthetic/U8 spp4 planar Lzw rps10", 0x12b1b9b99132b686),
    ("synthetic/U8 spp4 planar Lzw rps3", 0x694c4814de784ae5),
    (
        "synthetic/U8 spp4 planar Lzw+pred rps10",
        0x12b1b9b99132b686,
    ),
    ("synthetic/U8 spp4 planar Lzw+pred rps3", 0x694c4814de784ae5),
    ("synthetic/U16 spp1 None rps10", 0x995e405f059f8bba),
    ("synthetic/U16 spp1 None rps3", 0xa299abe32357caa4),
    ("synthetic/U16 spp1 Lzw rps10", 0x995e405f059f8bba),
    ("synthetic/U16 spp1 Lzw rps3", 0xa299abe32357caa4),
    ("synthetic/U16 spp1 Lzw+pred rps10", 0x995e405f059f8bba),
    ("synthetic/U16 spp1 Lzw+pred rps3", 0xa299abe32357caa4),
    ("synthetic/U16 spp2 None rps10", 0x1537e2c7e970e400),
    ("synthetic/U16 spp2 None rps3", 0x78ad9254d416de27),
    ("synthetic/U16 spp2 Lzw rps10", 0x1537e2c7e970e400),
    ("synthetic/U16 spp2 Lzw rps3", 0x78ad9254d416de27),
    ("synthetic/U16 spp2 Lzw+pred rps10", 0x1537e2c7e970e400),
    ("synthetic/U16 spp2 Lzw+pred rps3", 0x78ad9254d416de27),
    ("synthetic/U16 spp3 None rps10", 0x03369ef20b6ae4fe),
    ("synthetic/U16 spp3 None rps3", 0x12acf8e5c7ee6b59),
    ("synthetic/U16 spp3 Lzw rps10", 0x03369ef20b6ae4fe),
    ("synthetic/U16 spp3 Lzw rps3", 0x12acf8e5c7ee6b59),
    ("synthetic/U16 spp3 Lzw+pred rps10", 0x03369ef20b6ae4fe),
    ("synthetic/U16 spp3 Lzw+pred rps3", 0x12acf8e5c7ee6b59),
    ("synthetic/U16 spp3 planar None rps10", 0xd39ed7a8e01b7072),
    ("synthetic/U16 spp3 planar None rps3", 0x4aaf5627cd86b314),
    ("synthetic/U16 spp3 planar Lzw rps10", 0xd39ed7a8e01b7072),
    ("synthetic/U16 spp3 planar Lzw rps3", 0x4aaf5627cd86b314),
    (
        "synthetic/U16 spp3 planar Lzw+pred rps10",
        0xd39ed7a8e01b7072,
    ),
    (
        "synthetic/U16 spp3 planar Lzw+pred rps3",
        0x4aaf5627cd86b314,
    ),
    ("synthetic/U16 spp4 planar None rps10", 0x0b2c04a92c243b2b),
    ("synthetic/U16 spp4 planar None rps3", 0x047eb55baa298b27),
    ("synthetic/U16 spp4 planar Lzw rps10", 0x0b2c04a92c243b2b),
    ("synthetic/U16 spp4 planar Lzw rps3", 0x047eb55baa298b27),
    (
        "synthetic/U16 spp4 planar Lzw+pred rps10",
        0x0b2c04a92c243b2b,
    ),
    (
        "synthetic/U16 spp4 planar Lzw+pred rps3",
        0x047eb55baa298b27,
    ),
    ("synthetic/I16 spp1 None rps10", 0xb7584608158f83f5),
    ("synthetic/I16 spp1 None rps3", 0x235784a81d909076),
    ("synthetic/I16 spp1 Lzw rps10", 0xb7584608158f83f5),
    ("synthetic/I16 spp1 Lzw rps3", 0x235784a81d909076),
    ("synthetic/I16 spp1 Lzw+pred rps10", 0xb7584608158f83f5),
    ("synthetic/I16 spp1 Lzw+pred rps3", 0x235784a81d909076),
    ("synthetic/I16 spp2 None rps10", 0x7380ea05e853bd98),
    ("synthetic/I16 spp2 None rps3", 0xfa89940facbe8a39),
    ("synthetic/I16 spp2 Lzw rps10", 0x7380ea05e853bd98),
    ("synthetic/I16 spp2 Lzw rps3", 0xfa89940facbe8a39),
    ("synthetic/I16 spp2 Lzw+pred rps10", 0x7380ea05e853bd98),
    ("synthetic/I16 spp2 Lzw+pred rps3", 0xfa89940facbe8a39),
    ("synthetic/I16 spp3 None rps10", 0x539098ef0f163eeb),
    ("synthetic/I16 spp3 None rps3", 0xa85d64f24fcea59b),
    ("synthetic/I16 spp3 Lzw rps10", 0x539098ef0f163eeb),
    ("synthetic/I16 spp3 Lzw rps3", 0xa85d64f24fcea59b),
    ("synthetic/I16 spp3 Lzw+pred rps10", 0x539098ef0f163eeb),
    ("synthetic/I16 spp3 Lzw+pred rps3", 0xa85d64f24fcea59b),
    ("synthetic/I16 spp3 planar None rps10", 0x44c125c7c12e382d),
    ("synthetic/I16 spp3 planar None rps3", 0xfbeb2995fadb8f66),
    ("synthetic/I16 spp3 planar Lzw rps10", 0x44c125c7c12e382d),
    ("synthetic/I16 spp3 planar Lzw rps3", 0xfbeb2995fadb8f66),
    (
        "synthetic/I16 spp3 planar Lzw+pred rps10",
        0x44c125c7c12e382d,
    ),
    (
        "synthetic/I16 spp3 planar Lzw+pred rps3",
        0xfbeb2995fadb8f66,
    ),
    ("synthetic/I16 spp4 planar None rps10", 0x92a4e0ab86c80126),
    ("synthetic/I16 spp4 planar None rps3", 0x450b348342ea2071),
    ("synthetic/I16 spp4 planar Lzw rps10", 0x92a4e0ab86c80126),
    ("synthetic/I16 spp4 planar Lzw rps3", 0x450b348342ea2071),
    (
        "synthetic/I16 spp4 planar Lzw+pred rps10",
        0x92a4e0ab86c80126,
    ),
    (
        "synthetic/I16 spp4 planar Lzw+pred rps3",
        0x450b348342ea2071,
    ),
    ("synthetic/U32 spp1 None rps10", 0xa76e4d736f4759a0),
    ("synthetic/U32 spp1 None rps3", 0x6901a33fc813aee3),
    ("synthetic/U32 spp1 Lzw rps10", 0xa76e4d736f4759a0),
    ("synthetic/U32 spp1 Lzw rps3", 0x6901a33fc813aee3),
    ("synthetic/U32 spp1 Lzw+pred rps10", 0xa76e4d736f4759a0),
    ("synthetic/U32 spp1 Lzw+pred rps3", 0x6901a33fc813aee3),
    ("synthetic/U32 spp2 None rps10", 0x0f653849a9d4b634),
    ("synthetic/U32 spp2 None rps3", 0x3f0ad5f9ebbb062d),
    ("synthetic/U32 spp2 Lzw rps10", 0x0f653849a9d4b634),
    ("synthetic/U32 spp2 Lzw rps3", 0x3f0ad5f9ebbb062d),
    ("synthetic/U32 spp2 Lzw+pred rps10", 0x0f653849a9d4b634),
    ("synthetic/U32 spp2 Lzw+pred rps3", 0x3f0ad5f9ebbb062d),
    ("synthetic/U32 spp3 None rps10", 0x37489612d5abedac),
    ("synthetic/U32 spp3 None rps3", 0x8f0b12c34ca76019),
    ("synthetic/U32 spp3 Lzw rps10", 0x37489612d5abedac),
    ("synthetic/U32 spp3 Lzw rps3", 0x8f0b12c34ca76019),
    ("synthetic/U32 spp3 Lzw+pred rps10", 0x37489612d5abedac),
    ("synthetic/U32 spp3 Lzw+pred rps3", 0x8f0b12c34ca76019),
    ("synthetic/U32 spp3 planar None rps10", 0x56af9171c36a9788),
    ("synthetic/U32 spp3 planar None rps3", 0x9a69b68da1a31b67),
    ("synthetic/U32 spp3 planar Lzw rps10", 0x56af9171c36a9788),
    ("synthetic/U32 spp3 planar Lzw rps3", 0x9a69b68da1a31b67),
    (
        "synthetic/U32 spp3 planar Lzw+pred rps10",
        0x56af9171c36a9788,
    ),
    (
        "synthetic/U32 spp3 planar Lzw+pred rps3",
        0x9a69b68da1a31b67,
    ),
    ("synthetic/U32 spp4 planar None rps10", 0xd8c70c9544195eec),
    ("synthetic/U32 spp4 planar None rps3", 0xf8ac6155d3baf96a),
    ("synthetic/U32 spp4 planar Lzw rps10", 0xd8c70c9544195eec),
    ("synthetic/U32 spp4 planar Lzw rps3", 0xf8ac6155d3baf96a),
    (
        "synthetic/U32 spp4 planar Lzw+pred rps10",
        0xd8c70c9544195eec,
    ),
    (
        "synthetic/U32 spp4 planar Lzw+pred rps3",
        0xf8ac6155d3baf96a,
    ),
    ("synthetic/F32 spp1 None rps10", 0x2b5a55090defc413),
    ("synthetic/F32 spp1 None rps3", 0x6b65258d0bb34439),
    ("synthetic/F32 spp1 Lzw rps10", 0x2b5a55090defc413),
    ("synthetic/F32 spp1 Lzw rps3", 0x6b65258d0bb34439),
    ("synthetic/F32 spp1 Lzw+pred rps10", 0x2b5a55090defc413),
    ("synthetic/F32 spp1 Lzw+pred rps3", 0x6b65258d0bb34439),
    ("synthetic/F32 spp2 None rps10", 0x2e14d581ec5ace55),
    ("synthetic/F32 spp2 None rps3", 0xd4a4936a0ceb81fb),
    ("synthetic/F32 spp2 Lzw rps10", 0x2e14d581ec5ace55),
    ("synthetic/F32 spp2 Lzw rps3", 0xd4a4936a0ceb81fb),
    ("synthetic/F32 spp2 Lzw+pred rps10", 0x2e14d581ec5ace55),
    ("synthetic/F32 spp2 Lzw+pred rps3", 0xd4a4936a0ceb81fb),
    ("synthetic/F32 spp3 None rps10", 0xba7a085e501e612b),
    ("synthetic/F32 spp3 None rps3", 0x5e76249f3a302a44),
    ("synthetic/F32 spp3 Lzw rps10", 0xba7a085e501e612b),
    ("synthetic/F32 spp3 Lzw rps3", 0x5e76249f3a302a44),
    ("synthetic/F32 spp3 Lzw+pred rps10", 0xba7a085e501e612b),
    ("synthetic/F32 spp3 Lzw+pred rps3", 0x5e76249f3a302a44),
    ("synthetic/F32 spp3 planar None rps10", 0x59dd89dc66962787),
    ("synthetic/F32 spp3 planar None rps3", 0x99b8381003fb752c),
    ("synthetic/F32 spp3 planar Lzw rps10", 0x59dd89dc66962787),
    ("synthetic/F32 spp3 planar Lzw rps3", 0x99b8381003fb752c),
    (
        "synthetic/F32 spp3 planar Lzw+pred rps10",
        0x59dd89dc66962787,
    ),
    (
        "synthetic/F32 spp3 planar Lzw+pred rps3",
        0x99b8381003fb752c,
    ),
    ("synthetic/F32 spp4 planar None rps10", 0x964628aabd85e066),
    ("synthetic/F32 spp4 planar None rps3", 0x1bf6d137a454e58d),
    ("synthetic/F32 spp4 planar Lzw rps10", 0x964628aabd85e066),
    ("synthetic/F32 spp4 planar Lzw rps3", 0x1bf6d137a454e58d),
    (
        "synthetic/F32 spp4 planar Lzw+pred rps10",
        0x964628aabd85e066,
    ),
    (
        "synthetic/F32 spp4 planar Lzw+pred rps3",
        0x1bf6d137a454e58d,
    ),
];

/// Whether `jobs` is a float channel of an RGB frame on a plane but the
/// first: the case whose answer changed when the components of an RGB frame
/// became float channels of their own planes (see the module docs), digested
/// apart from the rest.
fn float_plane_case(jobs: &[ChannelJob]) -> bool {
    matches!(jobs, [job] if job.kind == ChannelKind::Float && job.rgb && job.plane >= 1)
}

/// What [`check_file`] found of one file.
struct Digested {
    /// The answers of every case but [`float_plane_case`]'s: [`DIGESTS`].
    answers: u64,
    /// Which of those are the file's own bytes: [`BORROWS`].
    borrows: u64,
    /// The answers of [`float_plane_case`]'s cases, and which are the file's
    /// own bytes: [`FLOAT_PLANES`].
    float_planes: u64,
    cases: usize,
}

/// Every case of one file: the decode into fresh buffers, and into `warm`, a
/// set left dirty by the cases before, which must agree.
fn check_file(name: &str, tiff: &TiffStack, warm: &mut (ChannelBufs, ReadScratch)) -> Digested {
    let mut h = Fnv::new();
    let mut b = Fnv::new();
    let mut f = Fnv::new();
    let mut cases = 0;
    for (l, jobs) in job_lists(tiff).iter().enumerate() {
        for crop in crops(tiff) {
            let fresh = new_decode(
                tiff,
                jobs,
                &crop,
                &mut ChannelBufs::default(),
                &mut ReadScratch::default(),
            );
            dirty(&mut warm.0, l * 5 + cases);
            let again = new_decode(tiff, jobs, &crop, &mut warm.0, &mut warm.1);
            if !fresh.same(&again) {
                let jobs: Vec<_> = jobs
                    .iter()
                    .map(|j| (j.channel, j.ifd_idx, j.plane, j.kind, j.rgb))
                    .collect();
                panic!(
                    "{name}: list {l} {jobs:?}, crop {crop:?}, into dirty buffers\n \
                     fresh {fresh:?}\n dirty {again:?}"
                );
            }
            if float_plane_case(jobs) {
                fresh.digest(&mut f);
                fresh.digest_borrows(&mut f);
            } else {
                fresh.digest(&mut h);
                fresh.digest_borrows(&mut b);
            }
            cases += 1;
        }
    }
    Digested {
        answers: h.0,
        borrows: b.0,
        float_planes: f.0,
        cases,
    }
}

/// `name`'s entry in `table`, if it has one.
fn stored(table: &[(&str, u64)], name: &str) -> Option<u64> {
    table.iter().find(|(n, _)| *n == name).map(|&(_, d)| d)
}

/// What `FASTTIFF_PRINT_DIGESTS` prints: `rows` as the source of a `const`
/// named `name`.
fn print_table(name: &str, rows: impl Iterator<Item = (String, u64)>) {
    let rows: Vec<String> = rows
        .map(|(file, digest)| format!("    ({file:?}, {digest:#018x}),"))
        .collect();
    println!("const {name}: &[(&str, u64)] = &[\n{}\n];", rows.join("\n"));
}

/// Every stored entry of `table` was checked, not only those of the files
/// that opened: these are the oracle, and a file that stopped opening (which
/// `files_in` passes over) must not quietly take its answer out of the
/// comparison.
fn all_checked(table: &[(&str, u64)], checked: &[String], what: &str) {
    let unchecked: Vec<&str> = table
        .iter()
        .map(|&(name, _)| name)
        .filter(|name| !checked.iter().any(|n| n == name))
        .collect();
    assert!(
        unchecked.is_empty(),
        "stored {what} no file was checked against (missing, or no longer opening): \
         {unchecked:?}"
    );
}

#[test]
fn the_viewer_decode_equals_the_one_it_replaced() {
    let files = every_file();
    assert!(
        files.len() > 100,
        "only {} files: the fixtures are missing",
        files.len()
    );
    // Split across threads: a debug build's LZW makes the run seconds long
    // on one. Each keeps one warm, dirty set for all its files, as a view
    // keeps one for every frame.
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(8));
    let chunk = files.len().div_ceil(threads);
    let results: Vec<(String, Digested)> = std::thread::scope(|s| {
        let handles: Vec<_> = files
            .chunks(chunk)
            .map(|part| {
                s.spawn(move || {
                    let mut warm = (ChannelBufs::default(), ReadScratch::default());
                    part.iter()
                        .map(|(name, tiff)| (name.clone(), check_file(name, tiff, &mut warm)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    });
    if std::env::var_os("FASTTIFF_PRINT_DIGESTS").is_some() {
        let table =
            |pick: fn(&Digested) -> u64| results.iter().map(move |r| (r.0.clone(), pick(&r.1)));
        print_table("DIGESTS", table(|d| d.answers));
        print_table("BORROWS", table(|d| d.borrows));
        print_table("FLOAT_PLANES", table(|d| d.float_planes));
    }
    for (name, d) in &results {
        assert_eq!(
            stored(DIGESTS, name),
            Some(d.answers),
            "{name}: not what the old decode gave"
        );
        assert_eq!(
            stored(BORROWS, name),
            Some(d.borrows),
            "{name}: the file's own bytes are not handed over where they were"
        );
        assert_eq!(
            stored(FLOAT_PLANES, name),
            Some(d.float_planes),
            "{name}: a float channel of an RGB frame is not its own plane's values"
        );
    }
    let names: Vec<String> = results.iter().map(|r| r.0.clone()).collect();
    all_checked(DIGESTS, &names, "answers");
    all_checked(BORROWS, &names, "borrows");
    all_checked(FLOAT_PLANES, &names, "float planes");
    let cases: usize = results.iter().map(|r| r.1.cases).sum();
    assert!(cases > 80_000, "only {cases} cases");
}

/// The auto-contrast scans an open runs on each file, for every channel
/// stride: the same plane chosen and the same range. A file of floats or of
/// 32- or 64-bit integers is scanned by the float scan alone, which is all an
/// open runs on it; a file of 8- or 16-bit integers by the integer scan, and
/// by the float scan, which finds nothing in it.
#[test]
fn the_contrast_scans_equal_the_ones_they_replaced() {
    let mut results = Vec::new();
    for (name, tiff) in every_file() {
        let mut h = Fnv::new();
        let n = tiff.frames.len();
        let float = tiff
            .frames
            .first()
            .is_some_and(crate::channels::is_float_kind);
        for step in 1..=3usize {
            for channel in 0..step.min(n) {
                if !float {
                    let new = crate::channels::channel_minmax(&tiff, channel, step);
                    h.bytes(format!("{new:?}").as_bytes());
                }
                let new = crate::channels::channel_float_minmax(&tiff, channel, step);
                h.bytes(format!("{new:?}").as_bytes());
            }
        }
        results.push((name, h.0));
    }
    if std::env::var_os("FASTTIFF_PRINT_DIGESTS").is_some() {
        print_table("CONTRASTS", results.iter().cloned());
    }
    for (name, digest) in &results {
        assert_eq!(
            stored(CONTRASTS, name),
            Some(*digest),
            "{name}: not the contrast the old scans found"
        );
    }
    let names: Vec<String> = results.iter().map(|r| r.0.clone()).collect();
    all_checked(CONTRASTS, &names, "contrasts");
}

/// Per file, which of the new decode's answers were the file's own bytes,
/// case by case, taken where every one the old decode borrowed was checked
/// to be among them: see the module docs. Printed with [`DIGESTS`]. The
/// half-float and double rows came at B1, as [`DIGESTS`]' did, and every row
/// was taken again as [`DIGESTS`]' were, from the same tree, with the same
/// cases left out.
const BORROWS: &[(&str, u64)] = &[
    ("fixtures/ij_u16_spp1_p6_hyperstack.tif", 0x404a32e8637430db),
    ("fixtures/pil_u16_spp1_p1_lzw.tif", 0x8a0cfdf29e83436f),
    ("fixtures/pil_u8_spp1_p1_lzw.tif", 0xc70591acc4d9f902),
    ("fixtures/pil_u8_spp1_p1_pb.tif", 0xc70591acc4d9f902),
    ("fixtures/pil_u8_spp3_p1_zip.tif", 0x62b046fe55815f9e),
    ("fixtures/pil_u8_spp4_p1_cmyk-lzw.tif", 0x17a1dcfd83e05c97),
    ("fixtures/tff_f16_spp1_p2_none-be.tif", 0xb6d1b37d15a757d6),
    ("fixtures/tff_f16_spp1_p2_none-le.tif", 0x404a32e8637430db),
    ("fixtures/tff_f16_spp1_p2_zip-pred3.tif", 0x62c9b8bec98941ad),
    (
        "fixtures/tff_f32_spp1_p1_tiled-zip-pred3.tif",
        0x8b297540d6b7ae07,
    ),
    ("fixtures/tff_f32_spp1_p2_lzw-pred3.tif", 0x62c9b8bec98941ad),
    ("fixtures/tff_f32_spp1_p2_none-le.tif", 0x1c08cb2383d842ed),
    (
        "fixtures/tff_f32_spp1_p2_zip-pred3-be.tif",
        0x62c9b8bec98941ad,
    ),
    ("fixtures/tff_f32_spp1_p2_zip-pred3.tif", 0x62c9b8bec98941ad),
    ("fixtures/tff_f64_spp1_p2_none-le.tif", 0xb6d1b37d15a757d6),
    (
        "fixtures/tff_f64_spp1_p2_zip-pred3-be.tif",
        0x62c9b8bec98941ad,
    ),
    ("fixtures/tff_i16_spp1_p2_lzw-pred2.tif", 0x62c9b8bec98941ad),
    ("fixtures/tff_i16_spp1_p2_none-be.tif", 0xb6d1b37d15a757d6),
    ("fixtures/tff_i16_spp1_p2_none-le.tif", 0xb6d1b37d15a757d6),
    ("fixtures/tff_i32_spp1_p2_none-le.tif", 0xb6d1b37d15a757d6),
    ("fixtures/tff_i8_spp1_p2_none-le.tif", 0xee275e2467a7c3b6),
    ("fixtures/tff_u16_spp1_p1_tiled.tif", 0x8b297540d6b7ae07),
    (
        "fixtures/tff_u16_spp1_p2_lzw-pred2-be.tif",
        0x62c9b8bec98941ad,
    ),
    (
        "fixtures/tff_u16_spp1_p2_lzw-pred2-rps4.tif",
        0x62c9b8bec98941ad,
    ),
    ("fixtures/tff_u16_spp1_p2_lzw-rps4.tif", 0x62c9b8bec98941ad),
    ("fixtures/tff_u16_spp1_p2_none-be.tif", 0xb6d1b37d15a757d6),
    ("fixtures/tff_u16_spp1_p2_none-le.tif", 0x404a32e8637430db),
    ("fixtures/tff_u16_spp1_p2_pb-rps4.tif", 0x62c9b8bec98941ad),
    ("fixtures/tff_u16_spp1_p2_zip-pred2.tif", 0x62c9b8bec98941ad),
    ("fixtures/tff_u16_spp1_p2_zip-rps4.tif", 0x62c9b8bec98941ad),
    ("fixtures/tff_u16_spp3_p2_zip-pred2.tif", 0x3c27f83b5951ad25),
    (
        "fixtures/tff_u16_spp4_p1_cmyk-zip-pred2.tif",
        0x8be270a16d6f34b7,
    ),
    ("fixtures/tff_u16_spp4_p1_cmyk.tif", 0x8be270a16d6f34b7),
    ("fixtures/tff_u32_spp1_p2_none-le.tif", 0xb6d1b37d15a757d6),
    ("fixtures/tff_u32_spp1_p2_zip-pred2.tif", 0x62c9b8bec98941ad),
    ("fixtures/tff_u8_spp1_p2_none-le.tif", 0xee275e2467a7c3b6),
    ("fixtures/tff_u8_spp1_p2_zip-pred2.tif", 0xcdcf32b64b469dad),
    (
        "fixtures/tff_u8_spp3_p1_tiled-lzw-pred2.tif",
        0x38c8c8e863c7d226,
    ),
    ("fixtures/tff_u8_spp3_p2_lzw-pred2.tif", 0xad86e7c43d19ffcd),
    ("fixtures/tff_u8_spp3_p2_none.tif", 0xad86e7c43d19ffcd),
    ("fixtures/tff_u8_spp4_p1_cmyk-lzw.tif", 0x17a1dcfd83e05c97),
    ("fixtures/tff_u8_spp4_p1_cmyk.tif", 0x17a1dcfd83e05c97),
    (
        "fixtures/tff_u8_spp4_p2_cmyk-planar.tif",
        0x9045015edffed7dd,
    ),
    ("fixtures/tld_u16_spp1_p1_grid-lzw.tif", 0x8b297540d6b7ae07),
    ("fixtures/tld_u16_spp1_p1_grid.tif", 0x8b297540d6b7ae07),
    (
        "fixtures/tld_u8_spp3_p1_grid-planar.tif",
        0x38c8c8e863c7d226,
    ),
    ("fixtures/tld_u8_spp3_p1_grid-pred2.tif", 0x38c8c8e863c7d226),
    (
        "fuzz-regressions/overflow-crop-rows-height-u32max.tif",
        0x1fc05eb337858375,
    ),
    (
        "fuzz-regressions/overflow-strip-band-h4g-rps2g.tif",
        0x1fc05eb337858375,
    ),
    (
        "fuzz-regressions/overflow-tiled-crop-h4g-tile2g.tif",
        0x1fc05eb337858375,
    ),
    (
        "fuzz-regressions/overflow-w2g-h2g-spp4.tif",
        0xac86b72e566c2177,
    ),
    ("fuzz-regressions/slow-tall-tile.tif", 0x6bc053b6720f3c96),
    ("fuzz-regressions/slow-tile-grid.tif", 0x1f844a4a4e0bd84d),
    ("seeds/bigtiff.tif", 0x15c2e838bd75ccd0),
    ("seeds/cmyk16_lzw.tif", 0x8be270a16d6f34b7),
    ("seeds/cmyk_chunky.tif", 0x17a1dcfd83e05c97),
    ("seeds/cmyk_planar.tif", 0x17a1dcfd83e05c97),
    ("seeds/float32.tif", 0x715c13d9d6fbacde),
    ("seeds/float32_zlib_pred.tif", 0x8a0cfdf29e83436f),
    ("seeds/gray16.tif", 0x15c2e838bd75ccd0),
    ("seeds/gray16_be.tif", 0xf9be67f377f2528b),
    ("seeds/gray16_lzw.tif", 0x8a0cfdf29e83436f),
    ("seeds/gray16_packbits.tif", 0x8a0cfdf29e83436f),
    ("seeds/gray16_strips.tif", 0xc47fa3df9c6117dc),
    ("seeds/gray16_zlib.tif", 0x8a0cfdf29e83436f),
    ("seeds/gray16_zlib_pred.tif", 0x8a0cfdf29e83436f),
    ("seeds/gray8.tif", 0xf68cfb82889b7137),
    ("seeds/imagej_hyperstack.tif", 0x404a32e8637430db),
    ("seeds/imagej_lut.tif", 0x15c2e838bd75ccd0),
    ("seeds/ome.tif", 0x404a32e8637430db),
    ("seeds/palette4.tif", 0xd48b0bc2bcfac5ff),
    ("seeds/palette8.tif", 0xf68cfb82889b7137),
    ("seeds/regression-oom-huge-width.tif", 0x1fc05eb337858375),
    ("seeds/rgb_chunky.tif", 0x62b046fe55815f9e),
    ("seeds/rgb_planar.tif", 0x2e0b74ddffb8582b),
    ("seeds/stack3.tif", 0x25f0562570dd8c11),
    ("seeds/tiled16.tif", 0x8b297540d6b7ae07),
    ("seeds/tiled16_lzw.tif", 0x8b297540d6b7ae07),
    ("seeds/tiled_planar.tif", 0x38c8c8e863c7d226),
    ("seeds/tiled_rgb_pred.tif", 0x38c8c8e863c7d226),
    ("synthetic/U8 spp1 None rps10", 0xee275e2467a7c3b6),
    ("synthetic/U8 spp1 None rps3", 0x529103ec019ba2ce),
    ("synthetic/U8 spp1 Lzw rps10", 0xcdcf32b64b469dad),
    ("synthetic/U8 spp1 Lzw rps3", 0xcdcf32b64b469dad),
    ("synthetic/U8 spp1 Lzw+pred rps10", 0xcdcf32b64b469dad),
    ("synthetic/U8 spp1 Lzw+pred rps3", 0xcdcf32b64b469dad),
    ("synthetic/U8 spp2 None rps10", 0xbfe1a315e9b4d3a9),
    ("synthetic/U8 spp2 None rps3", 0xbfe1a315e9b4d3a9),
    ("synthetic/U8 spp2 Lzw rps10", 0xbfe1a315e9b4d3a9),
    ("synthetic/U8 spp2 Lzw rps3", 0xbfe1a315e9b4d3a9),
    ("synthetic/U8 spp2 Lzw+pred rps10", 0xbfe1a315e9b4d3a9),
    ("synthetic/U8 spp2 Lzw+pred rps3", 0xbfe1a315e9b4d3a9),
    ("synthetic/U8 spp3 None rps10", 0xad86e7c43d19ffcd),
    ("synthetic/U8 spp3 None rps3", 0xad86e7c43d19ffcd),
    ("synthetic/U8 spp3 Lzw rps10", 0xad86e7c43d19ffcd),
    ("synthetic/U8 spp3 Lzw rps3", 0xad86e7c43d19ffcd),
    ("synthetic/U8 spp3 Lzw+pred rps10", 0xad86e7c43d19ffcd),
    ("synthetic/U8 spp3 Lzw+pred rps3", 0xad86e7c43d19ffcd),
    ("synthetic/U8 spp3 planar None rps10", 0x37e2ee23eb4bfc6e),
    ("synthetic/U8 spp3 planar None rps3", 0x7e4da46aa131c5a6),
    ("synthetic/U8 spp3 planar Lzw rps10", 0xad86e7c43d19ffcd),
    ("synthetic/U8 spp3 planar Lzw rps3", 0xad86e7c43d19ffcd),
    (
        "synthetic/U8 spp3 planar Lzw+pred rps10",
        0xad86e7c43d19ffcd,
    ),
    ("synthetic/U8 spp3 planar Lzw+pred rps3", 0xad86e7c43d19ffcd),
    ("synthetic/U8 spp4 planar None rps10", 0x325a2670c0cb52fe),
    ("synthetic/U8 spp4 planar None rps3", 0xf0ffd4484a4a022e),
    ("synthetic/U8 spp4 planar Lzw rps10", 0xa76e5738ec763851),
    ("synthetic/U8 spp4 planar Lzw rps3", 0xa76e5738ec763851),
    (
        "synthetic/U8 spp4 planar Lzw+pred rps10",
        0xa76e5738ec763851,
    ),
    ("synthetic/U8 spp4 planar Lzw+pred rps3", 0xa76e5738ec763851),
    ("synthetic/U16 spp1 None rps10", 0x404a32e8637430db),
    ("synthetic/U16 spp1 None rps3", 0xf6585a61cec750bb),
    ("synthetic/U16 spp1 Lzw rps10", 0x62c9b8bec98941ad),
    ("synthetic/U16 spp1 Lzw rps3", 0x62c9b8bec98941ad),
    ("synthetic/U16 spp1 Lzw+pred rps10", 0x62c9b8bec98941ad),
    ("synthetic/U16 spp1 Lzw+pred rps3", 0x62c9b8bec98941ad),
    ("synthetic/U16 spp2 None rps10", 0xc941db29fc4bb42d),
    ("synthetic/U16 spp2 None rps3", 0xc941db29fc4bb42d),
    ("synthetic/U16 spp2 Lzw rps10", 0xc941db29fc4bb42d),
    ("synthetic/U16 spp2 Lzw rps3", 0xc941db29fc4bb42d),
    ("synthetic/U16 spp2 Lzw+pred rps10", 0xc941db29fc4bb42d),
    ("synthetic/U16 spp2 Lzw+pred rps3", 0xc941db29fc4bb42d),
    ("synthetic/U16 spp3 None rps10", 0x3c27f83b5951ad25),
    ("synthetic/U16 spp3 None rps3", 0x3c27f83b5951ad25),
    ("synthetic/U16 spp3 Lzw rps10", 0x3c27f83b5951ad25),
    ("synthetic/U16 spp3 Lzw rps3", 0x3c27f83b5951ad25),
    ("synthetic/U16 spp3 Lzw+pred rps10", 0x3c27f83b5951ad25),
    ("synthetic/U16 spp3 Lzw+pred rps3", 0x3c27f83b5951ad25),
    ("synthetic/U16 spp3 planar None rps10", 0xd227586f325d16b7),
    ("synthetic/U16 spp3 planar None rps3", 0x9de75a4763a04307),
    ("synthetic/U16 spp3 planar Lzw rps10", 0x3c27f83b5951ad25),
    ("synthetic/U16 spp3 planar Lzw rps3", 0x3c27f83b5951ad25),
    (
        "synthetic/U16 spp3 planar Lzw+pred rps10",
        0x3c27f83b5951ad25,
    ),
    (
        "synthetic/U16 spp3 planar Lzw+pred rps3",
        0x3c27f83b5951ad25,
    ),
    ("synthetic/U16 spp4 planar None rps10", 0x561313f420bfe521),
    ("synthetic/U16 spp4 planar None rps3", 0x1957d5b7c033a909),
    ("synthetic/U16 spp4 planar Lzw rps10", 0x44c6317001d9ff09),
    ("synthetic/U16 spp4 planar Lzw rps3", 0x44c6317001d9ff09),
    (
        "synthetic/U16 spp4 planar Lzw+pred rps10",
        0x44c6317001d9ff09,
    ),
    (
        "synthetic/U16 spp4 planar Lzw+pred rps3",
        0x44c6317001d9ff09,
    ),
    ("synthetic/I16 spp1 None rps10", 0xb6d1b37d15a757d6),
    ("synthetic/I16 spp1 None rps3", 0xc7c8832e790cafc6),
    ("synthetic/I16 spp1 Lzw rps10", 0x62c9b8bec98941ad),
    ("synthetic/I16 spp1 Lzw rps3", 0x62c9b8bec98941ad),
    ("synthetic/I16 spp1 Lzw+pred rps10", 0x62c9b8bec98941ad),
    ("synthetic/I16 spp1 Lzw+pred rps3", 0x62c9b8bec98941ad),
    ("synthetic/I16 spp2 None rps10", 0xc941db29fc4bb42d),
    ("synthetic/I16 spp2 None rps3", 0xc941db29fc4bb42d),
    ("synthetic/I16 spp2 Lzw rps10", 0xc941db29fc4bb42d),
    ("synthetic/I16 spp2 Lzw rps3", 0xc941db29fc4bb42d),
    ("synthetic/I16 spp2 Lzw+pred rps10", 0xc941db29fc4bb42d),
    ("synthetic/I16 spp2 Lzw+pred rps3", 0xc941db29fc4bb42d),
    ("synthetic/I16 spp3 None rps10", 0x3c27f83b5951ad25),
    ("synthetic/I16 spp3 None rps3", 0x3c27f83b5951ad25),
    ("synthetic/I16 spp3 Lzw rps10", 0x3c27f83b5951ad25),
    ("synthetic/I16 spp3 Lzw rps3", 0x3c27f83b5951ad25),
    ("synthetic/I16 spp3 Lzw+pred rps10", 0x3c27f83b5951ad25),
    ("synthetic/I16 spp3 Lzw+pred rps3", 0x3c27f83b5951ad25),
    ("synthetic/I16 spp3 planar None rps10", 0xf04fa6b26b7b249e),
    ("synthetic/I16 spp3 planar None rps3", 0x8895397a613189ee),
    ("synthetic/I16 spp3 planar Lzw rps10", 0x3c27f83b5951ad25),
    ("synthetic/I16 spp3 planar Lzw rps3", 0x3c27f83b5951ad25),
    (
        "synthetic/I16 spp3 planar Lzw+pred rps10",
        0x3c27f83b5951ad25,
    ),
    (
        "synthetic/I16 spp3 planar Lzw+pred rps3",
        0x3c27f83b5951ad25,
    ),
    ("synthetic/I16 spp4 planar None rps10", 0x67e06f5e273fa6fe),
    ("synthetic/I16 spp4 planar None rps3", 0xf4349951f9b7506e),
    ("synthetic/I16 spp4 planar Lzw rps10", 0x44c6317001d9ff09),
    ("synthetic/I16 spp4 planar Lzw rps3", 0x44c6317001d9ff09),
    (
        "synthetic/I16 spp4 planar Lzw+pred rps10",
        0x44c6317001d9ff09,
    ),
    (
        "synthetic/I16 spp4 planar Lzw+pred rps3",
        0x44c6317001d9ff09,
    ),
    ("synthetic/U32 spp1 None rps10", 0xb6d1b37d15a757d6),
    ("synthetic/U32 spp1 None rps3", 0xc7c8832e790cafc6),
    ("synthetic/U32 spp1 Lzw rps10", 0x62c9b8bec98941ad),
    ("synthetic/U32 spp1 Lzw rps3", 0x62c9b8bec98941ad),
    ("synthetic/U32 spp1 Lzw+pred rps10", 0x62c9b8bec98941ad),
    ("synthetic/U32 spp1 Lzw+pred rps3", 0x62c9b8bec98941ad),
    ("synthetic/U32 spp2 None rps10", 0xc941db29fc4bb42d),
    ("synthetic/U32 spp2 None rps3", 0xc941db29fc4bb42d),
    ("synthetic/U32 spp2 Lzw rps10", 0xc941db29fc4bb42d),
    ("synthetic/U32 spp2 Lzw rps3", 0xc941db29fc4bb42d),
    ("synthetic/U32 spp2 Lzw+pred rps10", 0xc941db29fc4bb42d),
    ("synthetic/U32 spp2 Lzw+pred rps3", 0xc941db29fc4bb42d),
    ("synthetic/U32 spp3 None rps10", 0x3c27f83b5951ad25),
    ("synthetic/U32 spp3 None rps3", 0x3c27f83b5951ad25),
    ("synthetic/U32 spp3 Lzw rps10", 0x3c27f83b5951ad25),
    ("synthetic/U32 spp3 Lzw rps3", 0x3c27f83b5951ad25),
    ("synthetic/U32 spp3 Lzw+pred rps10", 0x3c27f83b5951ad25),
    ("synthetic/U32 spp3 Lzw+pred rps3", 0x3c27f83b5951ad25),
    ("synthetic/U32 spp3 planar None rps10", 0xf04fa6b26b7b249e),
    ("synthetic/U32 spp3 planar None rps3", 0x8895397a613189ee),
    ("synthetic/U32 spp3 planar Lzw rps10", 0x3c27f83b5951ad25),
    ("synthetic/U32 spp3 planar Lzw rps3", 0x3c27f83b5951ad25),
    (
        "synthetic/U32 spp3 planar Lzw+pred rps10",
        0x3c27f83b5951ad25,
    ),
    (
        "synthetic/U32 spp3 planar Lzw+pred rps3",
        0x3c27f83b5951ad25,
    ),
    ("synthetic/U32 spp4 planar None rps10", 0x67e06f5e273fa6fe),
    ("synthetic/U32 spp4 planar None rps3", 0xf4349951f9b7506e),
    ("synthetic/U32 spp4 planar Lzw rps10", 0x44c6317001d9ff09),
    ("synthetic/U32 spp4 planar Lzw rps3", 0x44c6317001d9ff09),
    (
        "synthetic/U32 spp4 planar Lzw+pred rps10",
        0x44c6317001d9ff09,
    ),
    (
        "synthetic/U32 spp4 planar Lzw+pred rps3",
        0x44c6317001d9ff09,
    ),
    ("synthetic/F32 spp1 None rps10", 0x1c08cb2383d842ed),
    ("synthetic/F32 spp1 None rps3", 0xb2efdbcc3da648cd),
    ("synthetic/F32 spp1 Lzw rps10", 0x62c9b8bec98941ad),
    ("synthetic/F32 spp1 Lzw rps3", 0x62c9b8bec98941ad),
    ("synthetic/F32 spp1 Lzw+pred rps10", 0x62c9b8bec98941ad),
    ("synthetic/F32 spp1 Lzw+pred rps3", 0x62c9b8bec98941ad),
    ("synthetic/F32 spp2 None rps10", 0xc941db29fc4bb42d),
    ("synthetic/F32 spp2 None rps3", 0xc941db29fc4bb42d),
    ("synthetic/F32 spp2 Lzw rps10", 0xc941db29fc4bb42d),
    ("synthetic/F32 spp2 Lzw rps3", 0xc941db29fc4bb42d),
    ("synthetic/F32 spp2 Lzw+pred rps10", 0xc941db29fc4bb42d),
    ("synthetic/F32 spp2 Lzw+pred rps3", 0xc941db29fc4bb42d),
    ("synthetic/F32 spp3 None rps10", 0x3c27f83b5951ad25),
    ("synthetic/F32 spp3 None rps3", 0x3c27f83b5951ad25),
    ("synthetic/F32 spp3 Lzw rps10", 0x3c27f83b5951ad25),
    ("synthetic/F32 spp3 Lzw rps3", 0x3c27f83b5951ad25),
    ("synthetic/F32 spp3 Lzw+pred rps10", 0x3c27f83b5951ad25),
    ("synthetic/F32 spp3 Lzw+pred rps3", 0x3c27f83b5951ad25),
    ("synthetic/F32 spp3 planar None rps10", 0x3664d02c00b75861),
    ("synthetic/F32 spp3 planar None rps3", 0x5d0e1cdfa57634c1),
    ("synthetic/F32 spp3 planar Lzw rps10", 0x3c27f83b5951ad25),
    ("synthetic/F32 spp3 planar Lzw rps3", 0x3c27f83b5951ad25),
    (
        "synthetic/F32 spp3 planar Lzw+pred rps10",
        0x3c27f83b5951ad25,
    ),
    (
        "synthetic/F32 spp3 planar Lzw+pred rps3",
        0x3c27f83b5951ad25,
    ),
    ("synthetic/F32 spp4 planar None rps10", 0x2e3cc479543b51c7),
    ("synthetic/F32 spp4 planar None rps3", 0x92648e4682cf2b4f),
    ("synthetic/F32 spp4 planar Lzw rps10", 0x44c6317001d9ff09),
    ("synthetic/F32 spp4 planar Lzw rps3", 0x44c6317001d9ff09),
    (
        "synthetic/F32 spp4 planar Lzw+pred rps10",
        0x44c6317001d9ff09,
    ),
    (
        "synthetic/F32 spp4 planar Lzw+pred rps3",
        0x44c6317001d9ff09,
    ),
];

/// Per file, what the new decode gave for the cases [`float_plane_case`]
/// names, a float channel of an RGB frame on a plane but the first, and
/// which of those answers were the file's own bytes: the library's `File`
/// read of the channel's own plane, and an error for a plane past the last.
/// Printed with [`DIGESTS`].
const FLOAT_PLANES: &[(&str, u64)] = &[
    ("fixtures/ij_u16_spp1_p6_hyperstack.tif", 0xee85fafd354b0935),
    ("fixtures/pil_u16_spp1_p1_lzw.tif", 0x69d307cc20f6ef8d),
    ("fixtures/pil_u8_spp1_p1_lzw.tif", 0x69d307cc20f6ef8d),
    ("fixtures/pil_u8_spp1_p1_pb.tif", 0x69d307cc20f6ef8d),
    ("fixtures/pil_u8_spp3_p1_zip.tif", 0x4e694232e9ac96c5),
    ("fixtures/pil_u8_spp4_p1_cmyk-lzw.tif", 0x1fe0d5e85e61ef09),
    ("fixtures/tff_f16_spp1_p2_none-be.tif", 0xee85fafd354b0935),
    ("fixtures/tff_f16_spp1_p2_none-le.tif", 0xee85fafd354b0935),
    ("fixtures/tff_f16_spp1_p2_zip-pred3.tif", 0xee85fafd354b0935),
    (
        "fixtures/tff_f32_spp1_p1_tiled-zip-pred3.tif",
        0x69d307cc20f6ef8d,
    ),
    ("fixtures/tff_f32_spp1_p2_lzw-pred3.tif", 0xee85fafd354b0935),
    ("fixtures/tff_f32_spp1_p2_none-le.tif", 0xee85fafd354b0935),
    (
        "fixtures/tff_f32_spp1_p2_zip-pred3-be.tif",
        0xee85fafd354b0935,
    ),
    ("fixtures/tff_f32_spp1_p2_zip-pred3.tif", 0xee85fafd354b0935),
    ("fixtures/tff_f64_spp1_p2_none-le.tif", 0xee85fafd354b0935),
    (
        "fixtures/tff_f64_spp1_p2_zip-pred3-be.tif",
        0xee85fafd354b0935,
    ),
    ("fixtures/tff_i16_spp1_p2_lzw-pred2.tif", 0xee85fafd354b0935),
    ("fixtures/tff_i16_spp1_p2_none-be.tif", 0xee85fafd354b0935),
    ("fixtures/tff_i16_spp1_p2_none-le.tif", 0xee85fafd354b0935),
    ("fixtures/tff_i32_spp1_p2_none-le.tif", 0xee85fafd354b0935),
    ("fixtures/tff_i8_spp1_p2_none-le.tif", 0xee85fafd354b0935),
    ("fixtures/tff_u16_spp1_p1_tiled.tif", 0x69d307cc20f6ef8d),
    (
        "fixtures/tff_u16_spp1_p2_lzw-pred2-be.tif",
        0xee85fafd354b0935,
    ),
    (
        "fixtures/tff_u16_spp1_p2_lzw-pred2-rps4.tif",
        0xee85fafd354b0935,
    ),
    ("fixtures/tff_u16_spp1_p2_lzw-rps4.tif", 0xee85fafd354b0935),
    ("fixtures/tff_u16_spp1_p2_none-be.tif", 0xee85fafd354b0935),
    ("fixtures/tff_u16_spp1_p2_none-le.tif", 0xee85fafd354b0935),
    ("fixtures/tff_u16_spp1_p2_pb-rps4.tif", 0xee85fafd354b0935),
    ("fixtures/tff_u16_spp1_p2_zip-pred2.tif", 0xee85fafd354b0935),
    ("fixtures/tff_u16_spp1_p2_zip-rps4.tif", 0xee85fafd354b0935),
    ("fixtures/tff_u16_spp3_p2_zip-pred2.tif", 0x181ad8e93c58210e),
    (
        "fixtures/tff_u16_spp4_p1_cmyk-zip-pred2.tif",
        0xd96026db3d238ab2,
    ),
    ("fixtures/tff_u16_spp4_p1_cmyk.tif", 0xd96026db3d238ab2),
    ("fixtures/tff_u32_spp1_p2_none-le.tif", 0xee85fafd354b0935),
    ("fixtures/tff_u32_spp1_p2_zip-pred2.tif", 0xee85fafd354b0935),
    ("fixtures/tff_u8_spp1_p2_none-le.tif", 0xee85fafd354b0935),
    ("fixtures/tff_u8_spp1_p2_zip-pred2.tif", 0xee85fafd354b0935),
    (
        "fixtures/tff_u8_spp3_p1_tiled-lzw-pred2.tif",
        0x79df6bbad4d0e522,
    ),
    ("fixtures/tff_u8_spp3_p2_lzw-pred2.tif", 0x91ce0385d9efa544),
    ("fixtures/tff_u8_spp3_p2_none.tif", 0x91ce0385d9efa544),
    ("fixtures/tff_u8_spp4_p1_cmyk-lzw.tif", 0x1fe0d5e85e61ef09),
    ("fixtures/tff_u8_spp4_p1_cmyk.tif", 0x1fe0d5e85e61ef09),
    (
        "fixtures/tff_u8_spp4_p2_cmyk-planar.tif",
        0x83e0a3cb22dc8795,
    ),
    ("fixtures/tld_u16_spp1_p1_grid-lzw.tif", 0x69d307cc20f6ef8d),
    ("fixtures/tld_u16_spp1_p1_grid.tif", 0x69d307cc20f6ef8d),
    (
        "fixtures/tld_u8_spp3_p1_grid-planar.tif",
        0x6ba1e351316d8163,
    ),
    ("fixtures/tld_u8_spp3_p1_grid-pred2.tif", 0x556faf1338d13dfd),
    (
        "fuzz-regressions/overflow-crop-rows-height-u32max.tif",
        0x69d307cc20f6ef8d,
    ),
    (
        "fuzz-regressions/overflow-strip-band-h4g-rps2g.tif",
        0x69d307cc20f6ef8d,
    ),
    (
        "fuzz-regressions/overflow-tiled-crop-h4g-tile2g.tif",
        0x69d307cc20f6ef8d,
    ),
    (
        "fuzz-regressions/overflow-w2g-h2g-spp4.tif",
        0x40d69e0cf0f65c45,
    ),
    ("fuzz-regressions/slow-tall-tile.tif", 0xb62e382c8948aedf),
    ("fuzz-regressions/slow-tile-grid.tif", 0x042a3110292eaa1d),
    ("seeds/bigtiff.tif", 0x69d307cc20f6ef8d),
    ("seeds/cmyk16_lzw.tif", 0x86365caf27c76f61),
    ("seeds/cmyk_chunky.tif", 0x66cae773a9e99748),
    ("seeds/cmyk_planar.tif", 0x97c2ff11d0955bad),
    ("seeds/float32.tif", 0x69d307cc20f6ef8d),
    ("seeds/float32_zlib_pred.tif", 0x69d307cc20f6ef8d),
    ("seeds/gray16.tif", 0x69d307cc20f6ef8d),
    ("seeds/gray16_be.tif", 0x69d307cc20f6ef8d),
    ("seeds/gray16_lzw.tif", 0x69d307cc20f6ef8d),
    ("seeds/gray16_packbits.tif", 0x69d307cc20f6ef8d),
    ("seeds/gray16_strips.tif", 0x69d307cc20f6ef8d),
    ("seeds/gray16_zlib.tif", 0x69d307cc20f6ef8d),
    ("seeds/gray16_zlib_pred.tif", 0x69d307cc20f6ef8d),
    ("seeds/gray8.tif", 0x69d307cc20f6ef8d),
    ("seeds/imagej_hyperstack.tif", 0xee85fafd354b0935),
    ("seeds/imagej_lut.tif", 0x69d307cc20f6ef8d),
    ("seeds/ome.tif", 0xee85fafd354b0935),
    ("seeds/palette4.tif", 0x69d307cc20f6ef8d),
    ("seeds/palette8.tif", 0x69d307cc20f6ef8d),
    ("seeds/regression-oom-huge-width.tif", 0x69d307cc20f6ef8d),
    ("seeds/rgb_chunky.tif", 0x89cd973f46148796),
    ("seeds/rgb_planar.tif", 0x89cd973f46148796),
    ("seeds/stack3.tif", 0xfc72940885f2f8fa),
    ("seeds/tiled16.tif", 0x69d307cc20f6ef8d),
    ("seeds/tiled16_lzw.tif", 0x69d307cc20f6ef8d),
    ("seeds/tiled_planar.tif", 0x6ad39279c7024a95),
    ("seeds/tiled_rgb_pred.tif", 0x22b2832232267b2c),
    ("synthetic/U8 spp1 None rps10", 0xee85fafd354b0935),
    ("synthetic/U8 spp1 None rps3", 0xee85fafd354b0935),
    ("synthetic/U8 spp1 Lzw rps10", 0xee85fafd354b0935),
    ("synthetic/U8 spp1 Lzw rps3", 0xee85fafd354b0935),
    ("synthetic/U8 spp1 Lzw+pred rps10", 0xee85fafd354b0935),
    ("synthetic/U8 spp1 Lzw+pred rps3", 0xee85fafd354b0935),
    ("synthetic/U8 spp2 None rps10", 0x475923c9d160d2ee),
    ("synthetic/U8 spp2 None rps3", 0xbf967d1ba32f8ddc),
    ("synthetic/U8 spp2 Lzw rps10", 0x475923c9d160d2ee),
    ("synthetic/U8 spp2 Lzw rps3", 0xbf967d1ba32f8ddc),
    ("synthetic/U8 spp2 Lzw+pred rps10", 0x475923c9d160d2ee),
    ("synthetic/U8 spp2 Lzw+pred rps3", 0xbf967d1ba32f8ddc),
    ("synthetic/U8 spp3 None rps10", 0x68d7d074ecd23e44),
    ("synthetic/U8 spp3 None rps3", 0xbceccab9a6052fc5),
    ("synthetic/U8 spp3 Lzw rps10", 0x68d7d074ecd23e44),
    ("synthetic/U8 spp3 Lzw rps3", 0xbceccab9a6052fc5),
    ("synthetic/U8 spp3 Lzw+pred rps10", 0x68d7d074ecd23e44),
    ("synthetic/U8 spp3 Lzw+pred rps3", 0xbceccab9a6052fc5),
    ("synthetic/U8 spp3 planar None rps10", 0x76ccedfb0f84aca5),
    ("synthetic/U8 spp3 planar None rps3", 0x0040f7f40468af36),
    ("synthetic/U8 spp3 planar Lzw rps10", 0x76ccedfb0f84aca5),
    ("synthetic/U8 spp3 planar Lzw rps3", 0x0040f7f40468af36),
    (
        "synthetic/U8 spp3 planar Lzw+pred rps10",
        0x76ccedfb0f84aca5,
    ),
    ("synthetic/U8 spp3 planar Lzw+pred rps3", 0x0040f7f40468af36),
    ("synthetic/U8 spp4 planar None rps10", 0x9809a3a3d0d35aa4),
    ("synthetic/U8 spp4 planar None rps3", 0xadade0326bf42407),
    ("synthetic/U8 spp4 planar Lzw rps10", 0x9809a3a3d0d35aa4),
    ("synthetic/U8 spp4 planar Lzw rps3", 0xadade0326bf42407),
    (
        "synthetic/U8 spp4 planar Lzw+pred rps10",
        0x9809a3a3d0d35aa4,
    ),
    ("synthetic/U8 spp4 planar Lzw+pred rps3", 0xadade0326bf42407),
    ("synthetic/U16 spp1 None rps10", 0xee85fafd354b0935),
    ("synthetic/U16 spp1 None rps3", 0xee85fafd354b0935),
    ("synthetic/U16 spp1 Lzw rps10", 0xee85fafd354b0935),
    ("synthetic/U16 spp1 Lzw rps3", 0xee85fafd354b0935),
    ("synthetic/U16 spp1 Lzw+pred rps10", 0xee85fafd354b0935),
    ("synthetic/U16 spp1 Lzw+pred rps3", 0xee85fafd354b0935),
    ("synthetic/U16 spp2 None rps10", 0x3cac1c21d9c5d16c),
    ("synthetic/U16 spp2 None rps3", 0xba303d243fc7d1d3),
    ("synthetic/U16 spp2 Lzw rps10", 0x3cac1c21d9c5d16c),
    ("synthetic/U16 spp2 Lzw rps3", 0xba303d243fc7d1d3),
    ("synthetic/U16 spp2 Lzw+pred rps10", 0x3cac1c21d9c5d16c),
    ("synthetic/U16 spp2 Lzw+pred rps3", 0xba303d243fc7d1d3),
    ("synthetic/U16 spp3 None rps10", 0xb558287216e0ab59),
    ("synthetic/U16 spp3 None rps3", 0x096088ffd3ff2ccc),
    ("synthetic/U16 spp3 Lzw rps10", 0xb558287216e0ab59),
    ("synthetic/U16 spp3 Lzw rps3", 0x096088ffd3ff2ccc),
    ("synthetic/U16 spp3 Lzw+pred rps10", 0xb558287216e0ab59),
    ("synthetic/U16 spp3 Lzw+pred rps3", 0x096088ffd3ff2ccc),
    ("synthetic/U16 spp3 planar None rps10", 0x5150e246b9be163d),
    ("synthetic/U16 spp3 planar None rps3", 0x2338b5481400dcbe),
    ("synthetic/U16 spp3 planar Lzw rps10", 0x5150e246b9be163d),
    ("synthetic/U16 spp3 planar Lzw rps3", 0x2338b5481400dcbe),
    (
        "synthetic/U16 spp3 planar Lzw+pred rps10",
        0x5150e246b9be163d,
    ),
    (
        "synthetic/U16 spp3 planar Lzw+pred rps3",
        0x2338b5481400dcbe,
    ),
    ("synthetic/U16 spp4 planar None rps10", 0x9b3e722e2730541f),
    ("synthetic/U16 spp4 planar None rps3", 0xe98df93c3eebdcf1),
    ("synthetic/U16 spp4 planar Lzw rps10", 0x9b3e722e2730541f),
    ("synthetic/U16 spp4 planar Lzw rps3", 0xe98df93c3eebdcf1),
    (
        "synthetic/U16 spp4 planar Lzw+pred rps10",
        0x9b3e722e2730541f,
    ),
    (
        "synthetic/U16 spp4 planar Lzw+pred rps3",
        0xe98df93c3eebdcf1,
    ),
    ("synthetic/I16 spp1 None rps10", 0xee85fafd354b0935),
    ("synthetic/I16 spp1 None rps3", 0xee85fafd354b0935),
    ("synthetic/I16 spp1 Lzw rps10", 0xee85fafd354b0935),
    ("synthetic/I16 spp1 Lzw rps3", 0xee85fafd354b0935),
    ("synthetic/I16 spp1 Lzw+pred rps10", 0xee85fafd354b0935),
    ("synthetic/I16 spp1 Lzw+pred rps3", 0xee85fafd354b0935),
    ("synthetic/I16 spp2 None rps10", 0x64da17d0b8866d16),
    ("synthetic/I16 spp2 None rps3", 0x1d3d6460367d37f4),
    ("synthetic/I16 spp2 Lzw rps10", 0x64da17d0b8866d16),
    ("synthetic/I16 spp2 Lzw rps3", 0x1d3d6460367d37f4),
    ("synthetic/I16 spp2 Lzw+pred rps10", 0x64da17d0b8866d16),
    ("synthetic/I16 spp2 Lzw+pred rps3", 0x1d3d6460367d37f4),
    ("synthetic/I16 spp3 None rps10", 0x76d8cacb73b72b11),
    ("synthetic/I16 spp3 None rps3", 0x563afc978963f964),
    ("synthetic/I16 spp3 Lzw rps10", 0x76d8cacb73b72b11),
    ("synthetic/I16 spp3 Lzw rps3", 0x563afc978963f964),
    ("synthetic/I16 spp3 Lzw+pred rps10", 0x76d8cacb73b72b11),
    ("synthetic/I16 spp3 Lzw+pred rps3", 0x563afc978963f964),
    ("synthetic/I16 spp3 planar None rps10", 0x914860a7ac7d44a3),
    ("synthetic/I16 spp3 planar None rps3", 0x9b83b95ae8952f29),
    ("synthetic/I16 spp3 planar Lzw rps10", 0x914860a7ac7d44a3),
    ("synthetic/I16 spp3 planar Lzw rps3", 0x9b83b95ae8952f29),
    (
        "synthetic/I16 spp3 planar Lzw+pred rps10",
        0x914860a7ac7d44a3,
    ),
    (
        "synthetic/I16 spp3 planar Lzw+pred rps3",
        0x9b83b95ae8952f29,
    ),
    ("synthetic/I16 spp4 planar None rps10", 0x38c310a09fb0364f),
    ("synthetic/I16 spp4 planar None rps3", 0xa29ab894e1ef8d2e),
    ("synthetic/I16 spp4 planar Lzw rps10", 0x38c310a09fb0364f),
    ("synthetic/I16 spp4 planar Lzw rps3", 0xa29ab894e1ef8d2e),
    (
        "synthetic/I16 spp4 planar Lzw+pred rps10",
        0x38c310a09fb0364f,
    ),
    (
        "synthetic/I16 spp4 planar Lzw+pred rps3",
        0xa29ab894e1ef8d2e,
    ),
    ("synthetic/U32 spp1 None rps10", 0xee85fafd354b0935),
    ("synthetic/U32 spp1 None rps3", 0xee85fafd354b0935),
    ("synthetic/U32 spp1 Lzw rps10", 0xee85fafd354b0935),
    ("synthetic/U32 spp1 Lzw rps3", 0xee85fafd354b0935),
    ("synthetic/U32 spp1 Lzw+pred rps10", 0xee85fafd354b0935),
    ("synthetic/U32 spp1 Lzw+pred rps3", 0xee85fafd354b0935),
    ("synthetic/U32 spp2 None rps10", 0x088a76a3998b2d07),
    ("synthetic/U32 spp2 None rps3", 0x695ea4d1afbe6fa2),
    ("synthetic/U32 spp2 Lzw rps10", 0x088a76a3998b2d07),
    ("synthetic/U32 spp2 Lzw rps3", 0x695ea4d1afbe6fa2),
    ("synthetic/U32 spp2 Lzw+pred rps10", 0x088a76a3998b2d07),
    ("synthetic/U32 spp2 Lzw+pred rps3", 0x695ea4d1afbe6fa2),
    ("synthetic/U32 spp3 None rps10", 0xecd77505f922b42d),
    ("synthetic/U32 spp3 None rps3", 0x23fd01201755878a),
    ("synthetic/U32 spp3 Lzw rps10", 0xecd77505f922b42d),
    ("synthetic/U32 spp3 Lzw rps3", 0x23fd01201755878a),
    ("synthetic/U32 spp3 Lzw+pred rps10", 0xecd77505f922b42d),
    ("synthetic/U32 spp3 Lzw+pred rps3", 0x23fd01201755878a),
    ("synthetic/U32 spp3 planar None rps10", 0x5de3bafdf4ac5712),
    ("synthetic/U32 spp3 planar None rps3", 0x8e48067189aee2bc),
    ("synthetic/U32 spp3 planar Lzw rps10", 0x5de3bafdf4ac5712),
    ("synthetic/U32 spp3 planar Lzw rps3", 0x8e48067189aee2bc),
    (
        "synthetic/U32 spp3 planar Lzw+pred rps10",
        0x5de3bafdf4ac5712,
    ),
    (
        "synthetic/U32 spp3 planar Lzw+pred rps3",
        0x8e48067189aee2bc,
    ),
    ("synthetic/U32 spp4 planar None rps10", 0x0da5a468777e2448),
    ("synthetic/U32 spp4 planar None rps3", 0x20469cb64e9e10d3),
    ("synthetic/U32 spp4 planar Lzw rps10", 0x0da5a468777e2448),
    ("synthetic/U32 spp4 planar Lzw rps3", 0x20469cb64e9e10d3),
    (
        "synthetic/U32 spp4 planar Lzw+pred rps10",
        0x0da5a468777e2448,
    ),
    (
        "synthetic/U32 spp4 planar Lzw+pred rps3",
        0x20469cb64e9e10d3,
    ),
    ("synthetic/F32 spp1 None rps10", 0xee85fafd354b0935),
    ("synthetic/F32 spp1 None rps3", 0xee85fafd354b0935),
    ("synthetic/F32 spp1 Lzw rps10", 0xee85fafd354b0935),
    ("synthetic/F32 spp1 Lzw rps3", 0xee85fafd354b0935),
    ("synthetic/F32 spp1 Lzw+pred rps10", 0xee85fafd354b0935),
    ("synthetic/F32 spp1 Lzw+pred rps3", 0xee85fafd354b0935),
    ("synthetic/F32 spp2 None rps10", 0x62586e3b39f78dfd),
    ("synthetic/F32 spp2 None rps3", 0x3c6dd5d9de9ab575),
    ("synthetic/F32 spp2 Lzw rps10", 0x62586e3b39f78dfd),
    ("synthetic/F32 spp2 Lzw rps3", 0x3c6dd5d9de9ab575),
    ("synthetic/F32 spp2 Lzw+pred rps10", 0x62586e3b39f78dfd),
    ("synthetic/F32 spp2 Lzw+pred rps3", 0x3c6dd5d9de9ab575),
    ("synthetic/F32 spp3 None rps10", 0xc7d1f6286e921865),
    ("synthetic/F32 spp3 None rps3", 0x75a939261e5554bd),
    ("synthetic/F32 spp3 Lzw rps10", 0xc7d1f6286e921865),
    ("synthetic/F32 spp3 Lzw rps3", 0x75a939261e5554bd),
    ("synthetic/F32 spp3 Lzw+pred rps10", 0xc7d1f6286e921865),
    ("synthetic/F32 spp3 Lzw+pred rps3", 0x75a939261e5554bd),
    ("synthetic/F32 spp3 planar None rps10", 0xc6a13f3f2012da4d),
    ("synthetic/F32 spp3 planar None rps3", 0x9032ce500e72ac4d),
    ("synthetic/F32 spp3 planar Lzw rps10", 0x19d8f004a025b4e5),
    ("synthetic/F32 spp3 planar Lzw rps3", 0x9d954386c444b255),
    (
        "synthetic/F32 spp3 planar Lzw+pred rps10",
        0x19d8f004a025b4e5,
    ),
    (
        "synthetic/F32 spp3 planar Lzw+pred rps3",
        0x9d954386c444b255,
    ),
    ("synthetic/F32 spp4 planar None rps10", 0x2c4dd5b2c20e6fbd),
    ("synthetic/F32 spp4 planar None rps3", 0x40675dd2daaac7c1),
    ("synthetic/F32 spp4 planar Lzw rps10", 0x4ca197fa207b8305),
    ("synthetic/F32 spp4 planar Lzw rps3", 0xba5d7a2fd5db3f09),
    (
        "synthetic/F32 spp4 planar Lzw+pred rps10",
        0x4ca197fa207b8305,
    ),
    (
        "synthetic/F32 spp4 planar Lzw+pred rps3",
        0xba5d7a2fd5db3f09,
    ),
];

/// Per file, what the auto-contrast scans found for every channel stride,
/// taken where they were checked against the old scans. Printed with
/// [`DIGESTS`]. The half-float and double rows came at B1, as [`DIGESTS`]'
/// did; the tree before gave the same but for the predictor-3 file, which it
/// could not decompress.
///
/// Taken again when 32- and 64-bit integers and half floats became float
/// channels, and each file was scanned only by the scans an open runs on it
/// (see the test): from the tree before that (6cd81aa), by its scans, the
/// integer scan's window without the map it was read through, which is fixed
/// for the 8- and 16-bit integers it is now run on. Two kinds of row then moved, and
/// the answers were compared case by case to see that nothing else did. The
/// float scan now finds the half floats' range, where it found none. And it
/// measures the one plane a channel shows: a frame of several samples not
/// shown as RGB had the range of all of them, and has its first sample's.
const CONTRASTS: &[(&str, u64)] = &[
    ("fixtures/ij_u16_spp1_p6_hyperstack.tif", 0x9fa24b3e8d246eff),
    ("fixtures/pil_u16_spp1_p1_lzw.tif", 0xa47fc549c0860431),
    ("fixtures/pil_u8_spp1_p1_lzw.tif", 0xeeb7fe900d74bdaf),
    ("fixtures/pil_u8_spp1_p1_pb.tif", 0xeeb7fe900d74bdaf),
    ("fixtures/pil_u8_spp3_p1_zip.tif", 0x29c44a00170b1464),
    ("fixtures/pil_u8_spp4_p1_cmyk-lzw.tif", 0x0462e689eb693557),
    ("fixtures/tff_f16_spp1_p2_none-be.tif", 0x161ddf6cb62b7655),
    ("fixtures/tff_f16_spp1_p2_none-le.tif", 0x161ddf6cb62b7655),
    ("fixtures/tff_f16_spp1_p2_zip-pred3.tif", 0x161ddf6cb62b7655),
    (
        "fixtures/tff_f32_spp1_p1_tiled-zip-pred3.tif",
        0xc1def7c7b21b5fd1,
    ),
    ("fixtures/tff_f32_spp1_p2_lzw-pred3.tif", 0xff37a31e60b42fe1),
    ("fixtures/tff_f32_spp1_p2_none-le.tif", 0xff37a31e60b42fe1),
    (
        "fixtures/tff_f32_spp1_p2_zip-pred3-be.tif",
        0xff37a31e60b42fe1,
    ),
    ("fixtures/tff_f32_spp1_p2_zip-pred3.tif", 0xff37a31e60b42fe1),
    ("fixtures/tff_f64_spp1_p2_none-le.tif", 0x6edcd95709ef3994),
    (
        "fixtures/tff_f64_spp1_p2_zip-pred3-be.tif",
        0x6edcd95709ef3994,
    ),
    ("fixtures/tff_i16_spp1_p2_lzw-pred2.tif", 0x4873e091f088afe4),
    ("fixtures/tff_i16_spp1_p2_none-be.tif", 0x4873e091f088afe4),
    ("fixtures/tff_i16_spp1_p2_none-le.tif", 0x4873e091f088afe4),
    ("fixtures/tff_i32_spp1_p2_none-le.tif", 0xc51149b4e38fe2fc),
    ("fixtures/tff_i8_spp1_p2_none-le.tif", 0x75c327e4c5779d31),
    ("fixtures/tff_u16_spp1_p1_tiled.tif", 0xa47fc549c0860431),
    (
        "fixtures/tff_u16_spp1_p2_lzw-pred2-be.tif",
        0x68bd444e630d2233,
    ),
    (
        "fixtures/tff_u16_spp1_p2_lzw-pred2-rps4.tif",
        0x68bd444e630d2233,
    ),
    ("fixtures/tff_u16_spp1_p2_lzw-rps4.tif", 0x68bd444e630d2233),
    ("fixtures/tff_u16_spp1_p2_none-be.tif", 0x68bd444e630d2233),
    ("fixtures/tff_u16_spp1_p2_none-le.tif", 0x68bd444e630d2233),
    ("fixtures/tff_u16_spp1_p2_pb-rps4.tif", 0x68bd444e630d2233),
    ("fixtures/tff_u16_spp1_p2_zip-pred2.tif", 0x68bd444e630d2233),
    ("fixtures/tff_u16_spp1_p2_zip-rps4.tif", 0x68bd444e630d2233),
    ("fixtures/tff_u16_spp3_p2_zip-pred2.tif", 0xd0ba84205c470c31),
    (
        "fixtures/tff_u16_spp4_p1_cmyk-zip-pred2.tif",
        0x24be282dc2fa9d7c,
    ),
    ("fixtures/tff_u16_spp4_p1_cmyk.tif", 0x24be282dc2fa9d7c),
    ("fixtures/tff_u32_spp1_p2_none-le.tif", 0xbfc7f6dead30b020),
    ("fixtures/tff_u32_spp1_p2_zip-pred2.tif", 0xbfc7f6dead30b020),
    ("fixtures/tff_u8_spp1_p2_none-le.tif", 0x06e2598170ff239f),
    ("fixtures/tff_u8_spp1_p2_zip-pred2.tif", 0x06e2598170ff239f),
    (
        "fixtures/tff_u8_spp3_p1_tiled-lzw-pred2.tif",
        0x29c44a00170b1464,
    ),
    ("fixtures/tff_u8_spp3_p2_lzw-pred2.tif", 0x2168cc6eb823eb86),
    ("fixtures/tff_u8_spp3_p2_none.tif", 0x2168cc6eb823eb86),
    ("fixtures/tff_u8_spp4_p1_cmyk-lzw.tif", 0x0462e689eb693557),
    ("fixtures/tff_u8_spp4_p1_cmyk.tif", 0x0462e689eb693557),
    (
        "fixtures/tff_u8_spp4_p2_cmyk-planar.tif",
        0x06e2598170ff239f,
    ),
    ("fixtures/tld_u16_spp1_p1_grid-lzw.tif", 0x8b6d3e6476f3c7cf),
    ("fixtures/tld_u16_spp1_p1_grid.tif", 0x8b6d3e6476f3c7cf),
    (
        "fixtures/tld_u8_spp3_p1_grid-planar.tif",
        0x29c44a00170b1464,
    ),
    ("fixtures/tld_u8_spp3_p1_grid-pred2.tif", 0x29c44a00170b1464),
    (
        "fuzz-regressions/overflow-crop-rows-height-u32max.tif",
        0x518eb9fdc970c243,
    ),
    (
        "fuzz-regressions/overflow-strip-band-h4g-rps2g.tif",
        0x2cdd6f10297936ad,
    ),
    (
        "fuzz-regressions/overflow-tiled-crop-h4g-tile2g.tif",
        0x2cdd6f10297936ad,
    ),
    (
        "fuzz-regressions/overflow-w2g-h2g-spp4.tif",
        0x2cdd6f10297936ad,
    ),
    ("fuzz-regressions/slow-tall-tile.tif", 0x2cdd6f10297936ad),
    ("fuzz-regressions/slow-tile-grid.tif", 0x2cdd6f10297936ad),
    ("seeds/bigtiff.tif", 0x2f48a08561486e6a),
    ("seeds/cmyk16_lzw.tif", 0x357c27235bd0de39),
    ("seeds/cmyk_chunky.tif", 0xe2021d27cb137dd2),
    ("seeds/cmyk_planar.tif", 0xdd6bf40269e6a37f),
    ("seeds/float32.tif", 0x1dd3a01ecdc6c61d),
    ("seeds/float32_zlib_pred.tif", 0x1dd3a01ecdc6c61d),
    ("seeds/gray16.tif", 0x2f48a08561486e6a),
    ("seeds/gray16_be.tif", 0x2f48a08561486e6a),
    ("seeds/gray16_lzw.tif", 0x2f48a08561486e6a),
    ("seeds/gray16_packbits.tif", 0x2f48a08561486e6a),
    ("seeds/gray16_strips.tif", 0x2f48a08561486e6a),
    ("seeds/gray16_zlib.tif", 0x2f48a08561486e6a),
    ("seeds/gray16_zlib_pred.tif", 0x2f48a08561486e6a),
    ("seeds/gray8.tif", 0x693b672418d9875c),
    ("seeds/imagej_hyperstack.tif", 0x51c833bbc9141290),
    ("seeds/imagej_lut.tif", 0x2f48a08561486e6a),
    ("seeds/ome.tif", 0x51c833bbc9141290),
    ("seeds/palette4.tif", 0x2cdd6f10297936ad),
    ("seeds/palette8.tif", 0x693b672418d9875c),
    ("seeds/regression-oom-huge-width.tif", 0x518eb9fdc970c243),
    ("seeds/rgb_chunky.tif", 0x245becd92a643003),
    ("seeds/rgb_planar.tif", 0x245becd92a643003),
    ("seeds/stack3.tif", 0x06804e85b8e97bc8),
    ("seeds/tiled16.tif", 0x6d8d5bdfc0f747bc),
    ("seeds/tiled16_lzw.tif", 0x6d8d5bdfc0f747bc),
    ("seeds/tiled_planar.tif", 0x29c44a00170b1464),
    ("seeds/tiled_rgb_pred.tif", 0x29c44a00170b1464),
    ("synthetic/U8 spp1 None rps10", 0xf31479c46cad0eb2),
    ("synthetic/U8 spp1 None rps3", 0xf31479c46cad0eb2),
    ("synthetic/U8 spp1 Lzw rps10", 0xf31479c46cad0eb2),
    ("synthetic/U8 spp1 Lzw rps3", 0xf31479c46cad0eb2),
    ("synthetic/U8 spp1 Lzw+pred rps10", 0xf31479c46cad0eb2),
    ("synthetic/U8 spp1 Lzw+pred rps3", 0xf31479c46cad0eb2),
    ("synthetic/U8 spp2 None rps10", 0xd47dcba56e190213),
    ("synthetic/U8 spp2 None rps3", 0xd47dcba56e190213),
    ("synthetic/U8 spp2 Lzw rps10", 0xd47dcba56e190213),
    ("synthetic/U8 spp2 Lzw rps3", 0xd47dcba56e190213),
    ("synthetic/U8 spp2 Lzw+pred rps10", 0xd47dcba56e190213),
    ("synthetic/U8 spp2 Lzw+pred rps3", 0xd47dcba56e190213),
    ("synthetic/U8 spp3 None rps10", 0xd47dcba56e190213),
    ("synthetic/U8 spp3 None rps3", 0xd47dcba56e190213),
    ("synthetic/U8 spp3 Lzw rps10", 0xd47dcba56e190213),
    ("synthetic/U8 spp3 Lzw rps3", 0xd47dcba56e190213),
    ("synthetic/U8 spp3 Lzw+pred rps10", 0xd47dcba56e190213),
    ("synthetic/U8 spp3 Lzw+pred rps3", 0xd47dcba56e190213),
    ("synthetic/U8 spp3 planar None rps10", 0xf31479c46cad0eb2),
    ("synthetic/U8 spp3 planar None rps3", 0xf31479c46cad0eb2),
    ("synthetic/U8 spp3 planar Lzw rps10", 0xf31479c46cad0eb2),
    ("synthetic/U8 spp3 planar Lzw rps3", 0xf31479c46cad0eb2),
    (
        "synthetic/U8 spp3 planar Lzw+pred rps10",
        0xf31479c46cad0eb2,
    ),
    ("synthetic/U8 spp3 planar Lzw+pred rps3", 0xf31479c46cad0eb2),
    ("synthetic/U8 spp4 planar None rps10", 0xf31479c46cad0eb2),
    ("synthetic/U8 spp4 planar None rps3", 0xf31479c46cad0eb2),
    ("synthetic/U8 spp4 planar Lzw rps10", 0xf31479c46cad0eb2),
    ("synthetic/U8 spp4 planar Lzw rps3", 0xf31479c46cad0eb2),
    (
        "synthetic/U8 spp4 planar Lzw+pred rps10",
        0xf31479c46cad0eb2,
    ),
    ("synthetic/U8 spp4 planar Lzw+pred rps3", 0xf31479c46cad0eb2),
    ("synthetic/U16 spp1 None rps10", 0x5a93101a3914f57d),
    ("synthetic/U16 spp1 None rps3", 0x5a93101a3914f57d),
    ("synthetic/U16 spp1 Lzw rps10", 0x5a93101a3914f57d),
    ("synthetic/U16 spp1 Lzw rps3", 0x5a93101a3914f57d),
    ("synthetic/U16 spp1 Lzw+pred rps10", 0x5a93101a3914f57d),
    ("synthetic/U16 spp1 Lzw+pred rps3", 0x5a93101a3914f57d),
    ("synthetic/U16 spp2 None rps10", 0x11009b4588869866),
    ("synthetic/U16 spp2 None rps3", 0x11009b4588869866),
    ("synthetic/U16 spp2 Lzw rps10", 0x11009b4588869866),
    ("synthetic/U16 spp2 Lzw rps3", 0x11009b4588869866),
    ("synthetic/U16 spp2 Lzw+pred rps10", 0x11009b4588869866),
    ("synthetic/U16 spp2 Lzw+pred rps3", 0x11009b4588869866),
    ("synthetic/U16 spp3 None rps10", 0x8f48af64b143fc16),
    ("synthetic/U16 spp3 None rps3", 0x8f48af64b143fc16),
    ("synthetic/U16 spp3 Lzw rps10", 0x8f48af64b143fc16),
    ("synthetic/U16 spp3 Lzw rps3", 0x8f48af64b143fc16),
    ("synthetic/U16 spp3 Lzw+pred rps10", 0x8f48af64b143fc16),
    ("synthetic/U16 spp3 Lzw+pred rps3", 0x8f48af64b143fc16),
    ("synthetic/U16 spp3 planar None rps10", 0x5a93101a3914f57d),
    ("synthetic/U16 spp3 planar None rps3", 0x5a93101a3914f57d),
    ("synthetic/U16 spp3 planar Lzw rps10", 0x5a93101a3914f57d),
    ("synthetic/U16 spp3 planar Lzw rps3", 0x5a93101a3914f57d),
    (
        "synthetic/U16 spp3 planar Lzw+pred rps10",
        0x5a93101a3914f57d,
    ),
    (
        "synthetic/U16 spp3 planar Lzw+pred rps3",
        0x5a93101a3914f57d,
    ),
    ("synthetic/U16 spp4 planar None rps10", 0x5a93101a3914f57d),
    ("synthetic/U16 spp4 planar None rps3", 0x5a93101a3914f57d),
    ("synthetic/U16 spp4 planar Lzw rps10", 0x5a93101a3914f57d),
    ("synthetic/U16 spp4 planar Lzw rps3", 0x5a93101a3914f57d),
    (
        "synthetic/U16 spp4 planar Lzw+pred rps10",
        0x5a93101a3914f57d,
    ),
    (
        "synthetic/U16 spp4 planar Lzw+pred rps3",
        0x5a93101a3914f57d,
    ),
    ("synthetic/I16 spp1 None rps10", 0x073ac64e16205bc5),
    ("synthetic/I16 spp1 None rps3", 0x073ac64e16205bc5),
    ("synthetic/I16 spp1 Lzw rps10", 0x073ac64e16205bc5),
    ("synthetic/I16 spp1 Lzw rps3", 0x073ac64e16205bc5),
    ("synthetic/I16 spp1 Lzw+pred rps10", 0x073ac64e16205bc5),
    ("synthetic/I16 spp1 Lzw+pred rps3", 0x073ac64e16205bc5),
    ("synthetic/I16 spp2 None rps10", 0xb775a4ffcf03c4cd),
    ("synthetic/I16 spp2 None rps3", 0xb775a4ffcf03c4cd),
    ("synthetic/I16 spp2 Lzw rps10", 0xb775a4ffcf03c4cd),
    ("synthetic/I16 spp2 Lzw rps3", 0xb775a4ffcf03c4cd),
    ("synthetic/I16 spp2 Lzw+pred rps10", 0xb775a4ffcf03c4cd),
    ("synthetic/I16 spp2 Lzw+pred rps3", 0xb775a4ffcf03c4cd),
    ("synthetic/I16 spp3 None rps10", 0x57728d53bed3c451),
    ("synthetic/I16 spp3 None rps3", 0x57728d53bed3c451),
    ("synthetic/I16 spp3 Lzw rps10", 0x57728d53bed3c451),
    ("synthetic/I16 spp3 Lzw rps3", 0x57728d53bed3c451),
    ("synthetic/I16 spp3 Lzw+pred rps10", 0x57728d53bed3c451),
    ("synthetic/I16 spp3 Lzw+pred rps3", 0x57728d53bed3c451),
    ("synthetic/I16 spp3 planar None rps10", 0x073ac64e16205bc5),
    ("synthetic/I16 spp3 planar None rps3", 0x073ac64e16205bc5),
    ("synthetic/I16 spp3 planar Lzw rps10", 0x073ac64e16205bc5),
    ("synthetic/I16 spp3 planar Lzw rps3", 0x073ac64e16205bc5),
    (
        "synthetic/I16 spp3 planar Lzw+pred rps10",
        0x073ac64e16205bc5,
    ),
    (
        "synthetic/I16 spp3 planar Lzw+pred rps3",
        0x073ac64e16205bc5,
    ),
    ("synthetic/I16 spp4 planar None rps10", 0x073ac64e16205bc5),
    ("synthetic/I16 spp4 planar None rps3", 0x073ac64e16205bc5),
    ("synthetic/I16 spp4 planar Lzw rps10", 0x073ac64e16205bc5),
    ("synthetic/I16 spp4 planar Lzw rps3", 0x073ac64e16205bc5),
    (
        "synthetic/I16 spp4 planar Lzw+pred rps10",
        0x073ac64e16205bc5,
    ),
    (
        "synthetic/I16 spp4 planar Lzw+pred rps3",
        0x073ac64e16205bc5,
    ),
    ("synthetic/U32 spp1 None rps10", 0x6b68b6ccd3421521),
    ("synthetic/U32 spp1 None rps3", 0x6b68b6ccd3421521),
    ("synthetic/U32 spp1 Lzw rps10", 0x6b68b6ccd3421521),
    ("synthetic/U32 spp1 Lzw rps3", 0x6b68b6ccd3421521),
    ("synthetic/U32 spp1 Lzw+pred rps10", 0x6b68b6ccd3421521),
    ("synthetic/U32 spp1 Lzw+pred rps3", 0x6b68b6ccd3421521),
    ("synthetic/U32 spp2 None rps10", 0x9aea9e93166e1e90),
    ("synthetic/U32 spp2 None rps3", 0x9aea9e93166e1e90),
    ("synthetic/U32 spp2 Lzw rps10", 0x9aea9e93166e1e90),
    ("synthetic/U32 spp2 Lzw rps3", 0x9aea9e93166e1e90),
    ("synthetic/U32 spp2 Lzw+pred rps10", 0x9aea9e93166e1e90),
    ("synthetic/U32 spp2 Lzw+pred rps3", 0x9aea9e93166e1e90),
    ("synthetic/U32 spp3 None rps10", 0x6596e7276eda67cd),
    ("synthetic/U32 spp3 None rps3", 0x6596e7276eda67cd),
    ("synthetic/U32 spp3 Lzw rps10", 0x6596e7276eda67cd),
    ("synthetic/U32 spp3 Lzw rps3", 0x6596e7276eda67cd),
    ("synthetic/U32 spp3 Lzw+pred rps10", 0x6596e7276eda67cd),
    ("synthetic/U32 spp3 Lzw+pred rps3", 0x6596e7276eda67cd),
    ("synthetic/U32 spp3 planar None rps10", 0x6b68b6ccd3421521),
    ("synthetic/U32 spp3 planar None rps3", 0x6b68b6ccd3421521),
    ("synthetic/U32 spp3 planar Lzw rps10", 0x6b68b6ccd3421521),
    ("synthetic/U32 spp3 planar Lzw rps3", 0x6b68b6ccd3421521),
    (
        "synthetic/U32 spp3 planar Lzw+pred rps10",
        0x6b68b6ccd3421521,
    ),
    (
        "synthetic/U32 spp3 planar Lzw+pred rps3",
        0x6b68b6ccd3421521,
    ),
    ("synthetic/U32 spp4 planar None rps10", 0x6b68b6ccd3421521),
    ("synthetic/U32 spp4 planar None rps3", 0x6b68b6ccd3421521),
    ("synthetic/U32 spp4 planar Lzw rps10", 0x6b68b6ccd3421521),
    ("synthetic/U32 spp4 planar Lzw rps3", 0x6b68b6ccd3421521),
    (
        "synthetic/U32 spp4 planar Lzw+pred rps10",
        0x6b68b6ccd3421521,
    ),
    (
        "synthetic/U32 spp4 planar Lzw+pred rps3",
        0x6b68b6ccd3421521,
    ),
    ("synthetic/F32 spp1 None rps10", 0x5cf912768f5bfc64),
    ("synthetic/F32 spp1 None rps3", 0x5cf912768f5bfc64),
    ("synthetic/F32 spp1 Lzw rps10", 0x5cf912768f5bfc64),
    ("synthetic/F32 spp1 Lzw rps3", 0x5cf912768f5bfc64),
    ("synthetic/F32 spp1 Lzw+pred rps10", 0x5cf912768f5bfc64),
    ("synthetic/F32 spp1 Lzw+pred rps3", 0x5cf912768f5bfc64),
    ("synthetic/F32 spp2 None rps10", 0x05e5d88bc1cfb805),
    ("synthetic/F32 spp2 None rps3", 0x05e5d88bc1cfb805),
    ("synthetic/F32 spp2 Lzw rps10", 0x05e5d88bc1cfb805),
    ("synthetic/F32 spp2 Lzw rps3", 0x05e5d88bc1cfb805),
    ("synthetic/F32 spp2 Lzw+pred rps10", 0x05e5d88bc1cfb805),
    ("synthetic/F32 spp2 Lzw+pred rps3", 0x05e5d88bc1cfb805),
    ("synthetic/F32 spp3 None rps10", 0x152617c441980cf2),
    ("synthetic/F32 spp3 None rps3", 0x152617c441980cf2),
    ("synthetic/F32 spp3 Lzw rps10", 0x152617c441980cf2),
    ("synthetic/F32 spp3 Lzw rps3", 0x152617c441980cf2),
    ("synthetic/F32 spp3 Lzw+pred rps10", 0x152617c441980cf2),
    ("synthetic/F32 spp3 Lzw+pred rps3", 0x152617c441980cf2),
    ("synthetic/F32 spp3 planar None rps10", 0x5cf912768f5bfc64),
    ("synthetic/F32 spp3 planar None rps3", 0x5cf912768f5bfc64),
    ("synthetic/F32 spp3 planar Lzw rps10", 0x5cf912768f5bfc64),
    ("synthetic/F32 spp3 planar Lzw rps3", 0x5cf912768f5bfc64),
    (
        "synthetic/F32 spp3 planar Lzw+pred rps10",
        0x5cf912768f5bfc64,
    ),
    (
        "synthetic/F32 spp3 planar Lzw+pred rps3",
        0x5cf912768f5bfc64,
    ),
    ("synthetic/F32 spp4 planar None rps10", 0x5cf912768f5bfc64),
    ("synthetic/F32 spp4 planar None rps3", 0x5cf912768f5bfc64),
    ("synthetic/F32 spp4 planar Lzw rps10", 0x5cf912768f5bfc64),
    ("synthetic/F32 spp4 planar Lzw rps3", 0x5cf912768f5bfc64),
    (
        "synthetic/F32 spp4 planar Lzw+pred rps10",
        0x5cf912768f5bfc64,
    ),
    (
        "synthetic/F32 spp4 planar Lzw+pred rps3",
        0x5cf912768f5bfc64,
    ),
];
