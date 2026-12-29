//! The background volume builder, and the stacks it has to serve.
//!
//! The worker shares the window's own stack rather than opening the file again,
//! which matters most for a stack that has no file: an imported OIR or a
//! plugin's result is held in memory, and its `path` is only the name it is
//! shown under. A worker that re-opened by path failed on every one of them,
//! and 3D for imported data was built on the interface thread — or, before
//! that was noticed, sat on "Loading 3D…" for ever.

use super::*;

/// Wait for `f`, up to five seconds: the worker has to be scheduled and build
/// the volume first, so there is nothing to assert synchronously.
#[cfg(feature = "threads")]
fn within_seconds(what: &str, mut f: impl FnMut() -> bool) {
    let start = std::time::Instant::now();
    while start.elapsed() < std::time::Duration::from_secs(5) {
        if f() {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    panic!("{what} did not happen within five seconds");
}

/// A stack held only in memory — the imported case — gets its volume built in
/// the background and answered under the request's key.
#[cfg(feature = "threads")]
#[test]
fn a_stack_held_in_memory_is_built_in_the_background() {
    let stack = Arc::new(TiffStack::from_bytes(tiny_tiff()).expect("parse"));
    let builder = VolumeBuilder::new(stack, &kept()).expect("the thread should spawn");
    assert!(builder.request(7, plan()));
    let mut answer = None;
    within_seconds("the builder should answer", || {
        answer = builder.take_matching((7, 0, Level::Full));
        answer.is_some()
    });
    // Another key gets nothing: the reply was taken, and it was not theirs.
    assert!(builder.take_matching((7, 0, Level::Full)).is_none());
    assert!(builder.take_matching((8, 0, Level::Full)).is_none());
}

// ------------------------------------------------------------- cancelling

/// A build told to stop after its first plane stops there: it reports
/// `Cancelled`, not a volume, and reads none of the other 63 planes.
///
/// The token says "go on" exactly once and the build asks it before every
/// plane it reads, so exactly one plane was decoded. A build that never asked,
/// or asked only once at the start, would come back with a volume.
#[test]
fn a_cancelled_build_stops_at_the_next_plane() {
    const DEPTH: u32 = 64;
    let tiff = u16_stack(8, 8, DEPTH, |f, i| (f * 64 + i) as u16);
    let plan = u16_plan(DEPTH as usize);

    let (token, asked) = crate::worker::CancelToken::after(1);
    assert_eq!(
        build_volume(&tiff, &plan, &token).map(|_| ()),
        Err(Cancelled)
    );
    let asked = asked.load(std::sync::atomic::Ordering::Relaxed);
    assert!(asked >= 2, "asked again after the one plane it was allowed");
    // One slice at a time, it stops at the very next one.
    #[cfg(not(feature = "threads"))]
    assert_eq!(asked, 2);

    // Never cancelled, the same build completes.
    let built = build_volume(&tiff, &plan, &CancelToken::never()).expect("not cancelled");
    assert_eq!(built.expect("built").packed.layout.dims, (8, 8, DEPTH));
}

/// The mip chain is a pass over the whole volume, so a build cancelled after
/// its last plane does not go on to build one.
#[test]
fn a_build_cancelled_after_its_planes_skips_the_mip_chain() {
    const DEPTH: u32 = 4;
    let tiff = u16_stack(4, 4, DEPTH, |f, i| (f + i) as u16);
    let (token, asked) = crate::worker::CancelToken::after(DEPTH as usize);
    let got = build_volume(&tiff, &u16_plan(DEPTH as usize), &token);
    assert_eq!(got.map(|_| ()), Err(Cancelled));
    assert_eq!(
        asked.load(std::sync::atomic::Ordering::Relaxed),
        DEPTH as usize + 1,
        "once per plane, and once before the mip chain"
    );
}

/// Requests for different keys in a row: the newest is answered, and nothing
/// for the older ones is left to take.
///
/// Whether an older one was replaced before it started or stopped part-way is
/// up to the scheduler here, so this proves only which answer wins. The
/// stopping is forced where it can be: the worker's tests overtake a job they
/// hold part-way, and `a_cancelled_build_stops_at_the_next_plane` cancels a
/// build at a known plane.
#[cfg(feature = "threads")]
#[test]
fn the_newest_of_several_requests_is_the_one_answered() {
    let stack = Arc::new(u16_stack(64, 64, 64, |f, i| (f * 7 + i) as u16));
    let builder = VolumeBuilder::new(stack, &kept()).expect("the thread should spawn");
    for generation in 1..=3 {
        assert!(builder.request(generation, u16_plan(64)));
    }
    let mut answer = None;
    within_seconds("the newest build", || {
        answer = builder.take_matching((3, 0, Level::Full));
        answer.is_some()
    });
    assert!(matches!(answer, Some(Ok(_))), "and it built");
    assert!(builder.take_matching((1, 0, Level::Full)).is_none());
    assert!(builder.take_matching((2, 0, Level::Full)).is_none());
}

/// Dropping the builder — closing the file — with a build asked for lets go
/// of the stack (the file's mapping, for a mapped file): its thread exits and
/// keeps nothing.
///
/// This build is over long before the bound, cancelled or not, so the test
/// says nothing about *when* the stack goes. That a dropped worker stops its job at
/// the next check is forced in the worker's tests
/// (`dropping_a_worker_mid_job_lets_go_of_what_it_holds`), and that a build
/// checks at every plane in `a_cancelled_build_stops_at_the_next_plane`.
#[cfg(feature = "threads")]
#[test]
fn a_dropped_builder_lets_go_of_its_stack() {
    let stack = Arc::new(u16_stack(256, 256, 128, |f, i| (f + i) as u16));
    let weak = Arc::downgrade(&stack);
    let builder = VolumeBuilder::new(stack, &kept()).expect("the thread should spawn");
    assert!(builder.request(1, u16_plan(128)));
    drop(builder);
    within_seconds("the dropped builder letting go of its stack", || {
        weak.upgrade().is_none()
    });
}

fn plan() -> VolumePlan {
    VolumePlan {
        units: vec![SampleUnits::RAW8],
        rgb: false,
        channels: 1,
        slices: 1,
        frames: 1,
        time: 0,
        format: scivis_render::pack::TexelFormat::Unorm8,
        strides: (1, 1, 1),
        level: Level::Full,
        planes: None,
    }
}

/// Kept volumes of a budget of their own, for a builder to keep its full
/// volumes in.
#[cfg(feature = "threads")]
fn kept() -> VolumeCache {
    VolumeCache::new(&fast_tiff_lib::budget::MemoryBudget::default())
}

/// The smallest stack `TiffStack::open` will accept.
#[cfg(feature = "threads")]
fn tiny_tiff() -> Vec<u8> {
    use fast_tiff_lib::{SampleType, TiffWriter, WriterOptions};
    let mut w = TiffWriter::new(
        std::io::Cursor::new(Vec::new()),
        WriterOptions::new(2, 2, SampleType::U8),
    )
    .expect("writer");
    w.write_frame_bytes(&[0u8; 4]).expect("frame");
    w.finish().expect("finish").into_inner()
}

// ------------------------------------------------------------- in steps

/// A document of `channels` channels by `slices` by `frames` of `w` x `h`
/// samples of `ty`, every sample a different value of the type (negative
/// ones for a signed type, and NaN and the infinities among a float's), as
/// a frontend opens it.
fn document_of(
    ty: fast_tiff_lib::SampleType,
    (w, h): (u32, u32),
    (channels, slices, frames): (u32, u32, u32),
) -> crate::Document {
    use fast_tiff_lib::{SampleType, StackMetaWrite, TiffWriter, WriterOptions};
    let opts = WriterOptions::new(w, h, ty)
        .metadata(StackMetaWrite::new(channels as usize, slices as usize));
    let mut wr = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).expect("writer");
    for p in 0..channels * slices * frames {
        let hash = |i: u32| {
            let mut x = p.wrapping_mul(7919) ^ i.wrapping_mul(2_654_435_761) ^ 0x9E37_79B9;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let bytes: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let r = hash(i);
                match ty {
                    SampleType::U8 => vec![r as u8],
                    SampleType::U16 => (r as u16).to_ne_bytes().to_vec(),
                    SampleType::I16 => (r as i16).to_ne_bytes().to_vec(),
                    _ => match r % 37 {
                        0 => f32::NAN,
                        1 => f32::INFINITY,
                        2 => f32::NEG_INFINITY,
                        _ => (r >> 8) as f32 / 4096.0 - 1000.0,
                    }
                    .to_ne_bytes()
                    .to_vec(),
                }
            })
            .collect();
        wr.write_frame_bytes(&bytes).expect("frame");
    }
    let bytes = wr.finish().expect("finish").into_inner();
    crate::Document::from_bytes(bytes, "stack.tif".into(), false).expect("opens")
}

/// The plan the view makes of `doc`'s timepoint `time` on a device that
/// stores `caps`, in `budget` bytes.
fn plan_of(
    doc: &crate::Document,
    caps: scivis_render::VolumeCaps,
    budget: usize,
    time: usize,
) -> VolumePlan {
    let view = crate::VolumeSettings::default();
    let inputs = crate::VolumeInputs::default();
    let reduction = crate::sync::plan_reduction(doc, caps, budget, &view, &inputs);
    crate::sync::plan_volume(
        doc,
        caps,
        time,
        reduction.strides,
        crate::volume::Level::Full,
    )
}

/// Step `build` with `units` until it is no longer working, finishing it
/// with [`StepBudget::All`] after `then_all` steps if that is given. The
/// volume, how many steps it took, and the IFDs each step read.
fn stepped(
    tiff: &TiffStack,
    mut build: VolumeBuild,
    units: u32,
    then_all: Option<usize>,
) -> (BuiltVolume, usize, Vec<u64>) {
    let mut reads = Vec::new();
    loop {
        let before = build.stats().ifd_reads;
        let budget = match then_all {
            Some(n) if reads.len() >= n => StepBudget::All,
            _ => StepBudget::Units(units),
        };
        let step = build
            .step(tiff, &CancelToken::never(), budget)
            .expect("not cancelled");
        match step {
            Step::Working => reads.push(build.stats().ifd_reads - before),
            Step::Ready(built) => {
                reads.push(built.stats.ifd_reads - before);
                return (built, reads.len(), reads);
            }
            Step::Failed(why) => panic!("failed: {why}"),
        }
        assert!(reads.len() < 100_000, "never finished");
    }
}

/// Every byte of every level of every texture, and the bits of every brick
/// maximum, the same.
fn assert_same_bits(a: &PackedVolume, b: &PackedVolume, what: &str) {
    assert_eq!(a.layout, b.layout, "{what}: layout");
    for (t, (la, lb)) in a.levels.iter().zip(&b.levels).enumerate() {
        assert_eq!(la.len(), lb.len(), "{what}: levels of texture {t}");
        for (level, (da, db)) in la.iter().zip(lb).enumerate() {
            if let Some(i) = da.iter().zip(db).position(|(x, y)| x != y) {
                panic!("{what}: texture {t}, level {level} differs first at byte {i}");
            }
        }
    }
    let bits =
        |b: &BrickMaxima| -> Vec<u32> { b.max.iter().flatten().map(|m| m.to_bits()).collect() };
    assert_eq!(a.bricks.dims, b.bricks.dims, "{what}: brick grid");
    assert_eq!(bits(&a.bricks), bits(&b.bricks), "{what}: brick maxima");
}

/// A build stepped a unit at a time, a few units at a time, or some steps
/// and then the rest in one go, builds the volume the whole build does, to
/// the bit, and reads and decodes as much: for 8- and 16-bit, signed 16-bit
/// and float stacks, two channels, at full size and reduced, unorm and half
/// and full float texels, through the frame axis and through Z at a
/// timepoint of a 4D stack. A step of one unit reads one plane of every
/// channel, or builds a slab of the mip chain and reads nothing.
#[test]
fn a_build_in_steps_is_the_whole_build_to_the_bit() {
    use fast_tiff_lib::SampleType;
    let full = scivis_render::VolumeCaps {
        max_3d_size: 2048,
        unorm16: true,
        float32: true,
        half_floats: false,
    };
    let halves = scivis_render::VolumeCaps {
        max_3d_size: 2048,
        unorm16: false,
        float32: false,
        half_floats: false,
    };
    for ty in [
        SampleType::U8,
        SampleType::U16,
        SampleType::I16,
        SampleType::F32,
    ] {
        // Through the frame axis, and through Z at the second timepoint.
        for (shape, time) in [((2, 1, 37), 0), ((2, 19, 2), 1)] {
            let doc = document_of(ty, (37, 21), shape);
            for caps in [full, halves] {
                let whole_plan = plan_of(&doc, caps, usize::MAX, time);
                assert_eq!(whole_plan.strides, (1, 1, 1));
                let whole = build_volume(&doc.tiff, &whole_plan, &CancelToken::never())
                    .expect("not cancelled")
                    .expect("built");
                let bytes = whole.packed.layout.total_bytes();
                let reduced_plan = plan_of(&doc, caps, bytes / 5, time);
                assert_ne!(reduced_plan.strides, (1, 1, 1));
                for plan in [whole_plan, reduced_plan] {
                    let what = format!("{ty:?} {shape:?} at {time}, {caps:?}, {:?}", plan.strides);
                    let want = build_volume(&doc.tiff, &plan, &CancelToken::never())
                        .expect("not cancelled")
                        .expect("built");
                    let depth = if shape.1 > 1 { shape.1 } else { shape.2 };
                    for (units, then_all) in [(1, None), (3, None), (1, Some(5)), (1, Some(60))] {
                        let what = format!("{what}, {units} a step, then all after {then_all:?}");
                        let build = VolumeBuild::new(&doc.tiff, &plan).expect("a volume");
                        let (got, steps, reads) = stepped(&doc.tiff, build, units, then_all);
                        assert_same_bits(&got.packed, &want.packed, &what);
                        let counts =
                            |s: &BuildStats| (s.ifd_reads, s.bytes_decoded, s.bytes_borrowed);
                        assert_eq!(counts(&got.stats), counts(&want.stats), "{what}");
                        assert_eq!(got.stats.ifd_reads, 2 * depth as u64, "{what}");
                        if units == 1 && then_all.is_none() {
                            // Every plane a step of its own, every slab of
                            // the mip chain too.
                            assert!(reads.iter().all(|&r| r == 0 || r == 2), "{what}: {reads:?}");
                            assert_eq!(
                                reads.iter().filter(|&&r| r == 2).count(),
                                depth as usize,
                                "{what}"
                            );
                            assert!(steps > depth as usize, "{what}: the mip chain took steps");
                        }
                    }
                }
            }
        }
    }
}

/// A source plane costs a unit per [`UNIT_SAMPLES`] samples, every
/// channel's: a step of `n` units reads as many planes as fit in `n`, and
/// one at least, however large. A plane of three channels of 512 x 512
/// samples is three units: a step of seven units reads two of them, one of
/// two units reads one.
#[test]
fn a_step_reads_the_planes_its_units_pay_for_and_one_at_least() {
    use fast_tiff_lib::SampleType;
    let doc = document_of(SampleType::U8, (512, 512), (3, 1, 6));
    let caps = scivis_render::VolumeCaps {
        max_3d_size: 2048,
        unorm16: true,
        float32: true,
        half_floats: false,
    };
    let plan = plan_of(&doc, caps, usize::MAX, 0);
    let build = VolumeBuild::new(&doc.tiff, &plan).expect("a volume");
    assert_eq!(build.shape.read_cost, 3);
    for (units, per_step) in [(7, 6), (2, 3), (1, 3), (9, 9)] {
        let build = VolumeBuild::new(&doc.tiff, &plan).expect("a volume");
        let (_, _, reads) = stepped(&doc.tiff, build, units, None);
        let planes: Vec<u64> = reads.iter().copied().filter(|&r| r > 0).collect();
        assert!(
            planes.iter().all(|&r| r <= per_step),
            "{units} units: {reads:?}"
        );
        assert_eq!(planes[0], per_step, "{units} units: {reads:?}");
        assert_eq!(planes.iter().sum::<u64>(), 18, "every plane read once");
    }
}

/// The mip chain is paid for by what it reads, as the planes are: a slice of
/// level 1 of a 1024 x 1024 volume reads two slices of level 0, 2 Mi
/// components, which is two units, so a step of two units builds one such
/// slice and not two. Counted a unit a slab whatever it read, a step of
/// sixteen units, the browser's, built sixteen of them, twice the work it
/// was given.
#[test]
fn a_step_pays_for_the_mip_chain_by_what_it_reads() {
    let tiff = u16_stack(1024, 1024, 8, |f, i| (f * 31 + i) as u16);
    let plan = u16_plan(8);
    let build = VolumeBuild::new(&tiff, &plan).expect("a volume");
    assert_eq!(build.shape.read_cost, 4);
    assert_eq!(build.shape.layout.level_dims(1), (512, 512, 4));
    let (built, steps, reads) = stepped(&tiff, build, 2, None);
    // A plane a step (four units, more than two, but one at least), then a
    // level-1 slice a step, then levels 2 and 3, a unit each, together.
    assert_eq!(&reads[..8], &[1; 8], "{reads:?}");
    assert_eq!(steps, 8 + 4 + 1, "{reads:?}");
    let whole = build_volume(&tiff, &plan, &CancelToken::never())
        .expect("not cancelled")
        .expect("built");
    assert_same_bits(&built.packed, &whole.packed, "two units a step");
}

/// A stack with no volume in it is refused with the reason, and a build
/// whose plane does not decode fails with the decoder's, and stays failed.
#[test]
fn a_build_that_cannot_be_done_says_why() {
    let tiff = u16_stack(4, 4, 1, |_, i| i as u16);
    let one_deep = VolumePlan {
        frames: 1,
        ..u16_plan(1)
    };
    let why = VolumeBuild::new(&tiff, &one_deep).err().expect("refused");
    assert!(why.contains("two planes"), "{why}");

    // Plane 2 garbled, a step at a time: the first two steps read, the
    // third fails, and so does every one after.
    use fast_tiff_lib::{Compression, SampleType, TiffWriter, WriterOptions};
    let opts = WriterOptions::new(8, 8, SampleType::U16).compression(Compression::Lzw);
    let mut wr = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).expect("writer");
    for f in 0..4u16 {
        wr.write_frame_u16(&[f * 100 + 7; 64]).expect("frame");
    }
    let mut bytes = wr.finish().expect("finish").into_inner();
    let clean = TiffStack::from_bytes(bytes.clone()).expect("parse");
    let f = &clean.frames[2];
    for s in 0..f.strip_offsets.len() {
        let at = f.strip_offsets[s] as usize;
        bytes[at..at + f.strip_byte_counts[s] as usize].fill(0xFF);
    }
    let tiff = TiffStack::from_bytes(bytes).expect("parse");
    let mut build = VolumeBuild::new(&tiff, &u16_plan(4)).expect("a volume");
    let mut step = || {
        build
            .step(&tiff, &CancelToken::never(), StepBudget::Units(1))
            .expect("not cancelled")
    };
    assert!(matches!(step(), Step::Working));
    assert!(matches!(step(), Step::Working));
    let Step::Failed(why) = step() else {
        panic!("plane 2 does not decode")
    };
    assert!(why.contains("LZW"), "{why}");
    assert!(matches!(step(), Step::Failed(_)), "and stays failed");
    assert!(matches!(
        build_volume(&tiff, &u16_plan(4), &CancelToken::never()),
        Ok(Err(_))
    ));
}

// ------------------------------------------------------------- making it fit

/// An in-memory stack of `frames` planes of `w` x `h` 16-bit samples, sample
/// `i` of frame `f` holding `value(f, i)`.
fn u16_stack(w: u32, h: u32, frames: u32, value: impl Fn(u32, u32) -> u16) -> TiffStack {
    use fast_tiff_lib::{SampleType, TiffWriter, WriterOptions};
    let mut wr = TiffWriter::new(
        std::io::Cursor::new(Vec::new()),
        WriterOptions::new(w, h, SampleType::U16),
    )
    .expect("writer");
    for f in 0..frames {
        let bytes: Vec<u8> = (0..w * h).flat_map(|i| value(f, i).to_ne_bytes()).collect();
        wr.write_frame_bytes(&bytes).expect("frame");
    }
    let bytes = wr.finish().expect("finish").into_inner();
    TiffStack::from_bytes(bytes).expect("parse")
}

/// A plan for a 16-bit stack of `frames` planes, at full size.
fn u16_plan(frames: usize) -> VolumePlan {
    VolumePlan {
        units: vec![SampleUnits::display(fast_tiff_lib::DisplayMap::Identity)],
        frames,
        format: scivis_render::pack::TexelFormat::Unorm16,
        ..plan()
    }
}

/// Every level-0 voxel of channel 0, in texture units.
fn level0(p: &PackedVolume) -> Vec<f32> {
    let f = p.layout.format;
    let texel = p.layout.texel_bytes(0);
    p.levels[0][0]
        .chunks_exact(texel)
        .map(|t| f.decode(t))
        .collect()
}

#[test]
fn the_crashing_stack_is_reduced_in_plane_and_keeps_its_depth() {
    // 4096 x 4096 x 69, two 16-bit channels, 0.124 um pixels and 2.5 um
    // slices: the in-plane axes are 20x finer and give way first.
    let s = choose_strides(
        (4096, 4096, 69),
        2,
        scivis_render::pack::TexelFormat::Unorm16,
        768 << 20,
        [0.124, 0.124, 2.5],
        2048,
        u32::MAX,
    )
    .strides;
    assert_eq!(s.2, 1, "depth is the coarse axis: kept whole");
    assert_eq!(s.0, s.1);
    let voxels = 4096u32.div_ceil(s.0) as f64 * 4096u32.div_ceil(s.1) as f64 * 69.0;
    let bytes = voxels * pack::bytes_per_voxel(2, scivis_render::pack::TexelFormat::Unorm16);
    assert!(bytes <= (768u64 << 20) as f64, "{bytes} over budget");
}

#[test]
fn the_finest_axis_is_reduced_first() {
    // Fine in z (0.1 against 1): z gives way until its voxels catch up.
    let s = choose_strides(
        (256, 256, 256),
        1,
        scivis_render::pack::TexelFormat::Unorm8,
        8 << 20,
        [1.0, 1.0, 0.1],
        2048,
        u32::MAX,
    )
    .strides;
    assert!(s.2 > 1 && s.0 == 1 && s.1 == 1, "{s:?}");
    // Equal voxels: the axis with the most of them goes first.
    let s = choose_strides(
        (100, 100, 2000),
        1,
        scivis_render::pack::TexelFormat::Unorm8,
        12 << 20,
        [1.0; 3],
        4096,
        u32::MAX,
    )
    .strides;
    assert!(s.2 > 1 && s.0 == 1, "{s:?}");
}

#[test]
fn no_axis_keeps_more_than_the_detail_cap_or_the_texture_limit() {
    let fmt = scivis_render::pack::TexelFormat::Unorm8;
    let s = choose_strides((8000, 100, 10), 1, fmt, usize::MAX, [1.0; 3], 16384, 2048);
    assert_eq!(s.strides, (4, 1, 1));
    let s = choose_strides(
        (8000, 100, 10),
        1,
        fmt,
        usize::MAX,
        [1.0; 3],
        1000,
        u32::MAX,
    );
    assert_eq!(s.strides, (8, 1, 1));
    // A budget too small for anything still ends, at one voxel.
    let s = choose_strides((50, 40, 30), 1, fmt, 0, [1.0; 3], 4096, u32::MAX);
    assert_eq!((s.strides, s.dims), ((50, 40, 30), (1, 1, 1)));
}

/// At full size every sample arrives exactly.
#[test]
fn a_volume_that_fits_is_packed_sample_for_sample() {
    let tiff = u16_stack(5, 3, 4, |f, i| (f * 1000 + i * 37) as u16);
    let p = build_volume(&tiff, &u16_plan(4), &CancelToken::never())
        .expect("not cancelled")
        .expect("built")
        .packed;
    assert_eq!(p.layout.dims, (5, 3, 4));
    let got: Vec<u16> = p.levels[0][0]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_ne_bytes([c[0], c[1]]))
        .collect();
    let want: Vec<u16> = (0..4)
        .flat_map(|f| (0..15).map(move |i| (f * 1000 + i * 37) as u16))
        .collect();
    assert_eq!(got, want);
    assert_eq!(p.levels[0].len() as u32, p.layout.levels, "mips built");
    assert_eq!(p.bricks.max.len(), 1, "brick maxima built");
}

/// Reduced, each voxel is the mean of the box of source voxels behind it,
/// the boxes at the far edges clipped to what is there.
#[test]
fn a_reduced_volume_averages_each_box() {
    let (w, h, d) = (7u32, 5u32, 5u32);
    let value = |f: u32, i: u32| ((f * 3001 + i * 401) % 60_000) as u16;
    let tiff = u16_stack(w, h, d, value);
    // Small enough a budget to force a reduction on every axis.
    let budget = 40;
    let format = u16_plan(d as usize).format;
    let reduction = choose_strides((w, h, d), 1, format, budget, [1.0; 3], 256, u32::MAX);
    let (sx, sy, sz) = reduction.strides;
    assert!(sx > 1 || sy > 1 || sz > 1, "the test must reduce something");
    let plan = VolumePlan {
        strides: reduction.strides,
        ..u16_plan(d as usize)
    };
    let p = build_volume(&tiff, &plan, &CancelToken::never())
        .expect("not cancelled")
        .expect("built")
        .packed;
    let (ow, oh, od) = p.layout.dims;
    assert_eq!(
        (ow, oh, od),
        (w.div_ceil(sx), h.div_ceil(sy), d.div_ceil(sz))
    );
    assert_eq!(p.layout.dims, reduction.dims, "the volume planned");
    let got = level0(&p);
    for oz in 0..od {
        for oy in 0..oh {
            for ox in 0..ow {
                let mut sum = 0.0f64;
                let mut n = 0.0f64;
                for z in oz * sz..((oz + 1) * sz).min(d) {
                    for y in oy * sy..((oy + 1) * sy).min(h) {
                        for x in ox * sx..((ox + 1) * sx).min(w) {
                            sum += value(z, y * w + x) as f64 / 65535.0;
                            n += 1.0;
                        }
                    }
                }
                let want = (sum / n) as f32;
                let at = ((oz * oh + oy) * ow + ox) as usize;
                assert!(
                    (got[at] - want).abs() <= 1.0 / 65535.0,
                    "voxel ({ox}, {oy}, {oz}): {} vs {want}",
                    got[at]
                );
            }
        }
    }
}

/// Run `f` on a [`SliceOut`] over `slab`, the slab of z-slice 0 of
/// `layout`'s one texture, with a row and brick maxima of its own.
fn into_slab(layout: &VolumeLayout, slab: &mut [u8], f: impl FnOnce(&mut SliceOut)) {
    let mut row = Vec::new();
    let mut bricks = BrickMaxima::empty(layout.dims, layout.channels);
    let mut slabs = [slab];
    f(&mut SliceOut {
        layout,
        slabs: &mut slabs,
        z: 0,
        row: &mut row,
        bricks: &mut bricks,
        limits: &[],
    });
}

/// A stack masked with NaN (ImageJ's "NaN background") keeps its edges: a
/// NaN is left out of a box's average instead of turning all of it NaN.
#[test]
fn a_nan_is_left_out_of_an_average() {
    let format = TexelFormat::Float32;
    let layout = VolumeLayout::new((2, 1, 1), 1, format);
    // Two slices of 4 x 2, into 2 x 1 x 1: the left box has three numbers
    // among its NaNs, the right one nothing but NaN.
    let nan = f32::NAN;
    let mut boxes = SliceBoxes::new(1, (4, 2), (2, 2), (2, 1));
    boxes.add(0, Samples::F32(&[1.0, nan, nan, nan, 3.0, 5.0, nan, nan]));
    boxes.add(0, Samples::F32(&[nan, nan, nan, nan, nan, nan, nan, nan]));
    let mut slab = vec![0u8; layout.slice_bytes(0)];
    into_slab(&layout, &mut slab, |out| boxes.write(out, 2, &[(1.0, 0.0)]));
    let got: Vec<f32> = slab
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| format.decode(b))
        .collect();
    assert_eq!(got[0], 3.0, "(1 + 3 + 5) / 3");
    assert!(got[1].is_nan(), "a box of nothing but NaN stays NaN");

    // Infinities (the log of a zero, a ratio over one) are left out of an
    // average too, and a box of nothing else keeps the one it saw.
    let (inf, ninf) = (f32::INFINITY, f32::NEG_INFINITY);
    let layout = VolumeLayout::new((3, 1, 1), 1, format);
    let mut boxes = SliceBoxes::new(1, (6, 1), (2, 1), (3, 1));
    boxes.add(0, Samples::F32(&[2.0, ninf, inf, ninf, ninf, nan]));
    let mut slab = vec![0u8; layout.slice_bytes(0)];
    into_slab(&layout, &mut slab, |out| boxes.write(out, 1, &[(1.0, 0.0)]));
    let got: Vec<f32> = slab
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| format.decode(b))
        .collect();
    assert_eq!(
        got,
        vec![2.0, inf, ninf],
        "a finite mean, then +inf over -inf"
    );

    // Integer channels are counted as before: every voxel of the box.
    let layout = VolumeLayout::new((1, 1, 1), 1, TexelFormat::Unorm16);
    let mut boxes = SliceBoxes::new(1, (2, 1), (2, 1), (1, 1));
    boxes.add(0, Samples::U16(&[0, 65535]));
    let mut slab = vec![0u8; layout.slice_bytes(0)];
    let identity16 = SampleUnits::display(fast_tiff_lib::DisplayMap::Identity);
    into_slab(&layout, &mut slab, |out| {
        boxes.write(out, 1, &[identity16.volume_affine()])
    });
    assert_eq!(TexelFormat::Unorm16.decode(&slab), 32768.0 / 65535.0);
}

/// A worker's box sums are reused from one output slice to the next, so a
/// cleared one must forget all of the slice before: its sums, how many finite
/// samples each held, and which infinities it saw. Otherwise a box of nothing
/// but NaN comes out as the infinity an earlier slice saw there, or as zero
/// over the earlier count, and a finite box averages in the earlier sums.
#[test]
fn cleared_box_sums_forget_the_slice_before() {
    let decode = |format: TexelFormat, slab: &[u8]| -> Vec<f32> {
        slab.chunks_exact(format.bytes())
            .map(|b| format.decode(b))
            .collect()
    };
    let format = TexelFormat::Float32;
    let layout = VolumeLayout::new((3, 1, 1), 1, format);
    let (inf, ninf, nan) = (f32::INFINITY, f32::NEG_INFINITY, f32::NAN);
    let mut boxes = SliceBoxes::new(1, (6, 1), (2, 1), (3, 1));
    let mut slab = vec![0u8; layout.slice_bytes(0)];
    let mut slice = |boxes: &mut SliceBoxes, samples: &[f32]| {
        boxes.clear();
        boxes.add(0, Samples::F32(samples));
        into_slab(&layout, &mut slab, |out| boxes.write(out, 1, &[(1.0, 0.0)]));
        decode(format, &slab)
    };
    assert_eq!(
        slice(&mut boxes, &[inf, inf, ninf, ninf, 4.0, 4.0]),
        vec![inf, ninf, 4.0]
    );
    let got = slice(&mut boxes, &[nan; 6]);
    assert!(
        got.iter().all(|v| v.is_nan()),
        "nothing but NaN, after infinities and numbers: {got:?}"
    );
    assert_eq!(
        slice(&mut boxes, &[1.0; 6]),
        vec![1.0; 3],
        "the sums before are gone"
    );

    // An integer channel's sums, counted by the box.
    let format = TexelFormat::Unorm16;
    let layout = VolumeLayout::new((1, 1, 1), 1, format);
    let identity16 = SampleUnits::display(fast_tiff_lib::DisplayMap::Identity);
    let mut boxes = SliceBoxes::new(1, (2, 1), (2, 1), (1, 1));
    let mut slab = vec![0u8; layout.slice_bytes(0)];
    for (samples, want) in [([65535u16, 65535], 1.0), ([0, 0], 0.0)] {
        boxes.clear();
        boxes.add(0, Samples::U16(&samples));
        into_slab(&layout, &mut slab, |out| {
            boxes.write(out, 1, &[identity16.volume_affine()])
        });
        assert_eq!(decode(format, &slab), vec![want], "{samples:?}");
    }
}

/// A float volume is stored as half floats on wgpu, which hold nothing past
/// 65504. Normalized over the channel's span first, a stack of photon counts
/// in the hundreds of thousands stays finite and keeps its order, and the
/// window goes through the same map; stored raw, all of it was infinity, which
/// rendered white whatever the window.
#[test]
fn a_float_volume_past_the_half_float_range_stays_finite() {
    let format = TexelFormat::Float16;
    let layout = VolumeLayout::new((4, 1, 1), 1, format);
    let span = crate::units::Window::new(0.0, 400_000.0);
    let units = SampleUnits::float(span);
    let values = vec![0.0f32, 100_000.0, 250_000.0, 400_000.0];
    let mut slab = vec![0u8; layout.slice_bytes(0)];
    into_slab(&layout, &mut slab, |out| {
        encode_slice(out, 0, Samples::F32(&values), units.volume_affine())
    });
    let got: Vec<f32> = slab
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| format.decode(b))
        .collect();
    assert!(got.iter().all(|v| v.is_finite()), "{got:?}");
    assert!(got.windows(2).all(|w| w[0] < w[1]), "order kept: {got:?}");
    for (v, g) in values.iter().zip(&got) {
        assert!((g - v / 400_000.0).abs() < 1e-3, "{v} stored as {g}");
    }
    // The window lands on the voxels' scale: 100k..250k selects the middle two.
    let (lo, hi) = units.to_unorm(crate::units::Window::new(100_000.0, 250_000.0));
    assert!(
        (lo - got[1]).abs() < 1e-3 && (hi - got[2]).abs() < 1e-3,
        "{lo}..{hi} vs {got:?}"
    );
}

/// The cause of a reduction is the tightest limit: the budget if a stride had
/// to grow for it, else the texture limit where it asks more of an axis than
/// the screen does, else the screen. Only the first two are worth a word.
#[test]
fn a_reduction_says_which_limit_made_it() {
    use ReductionCause::{Budget, Screen, TextureLimit};
    let fmt = TexelFormat::Unorm8;
    let plan = |dims, budget, max_dim, cap| {
        let r = choose_strides(dims, 1, fmt, budget, [1.0; 3], max_dim, cap);
        (r.cause, r.strides, r.dims)
    };
    let all = usize::MAX;
    assert_eq!(
        plan((100, 100, 10), all, 2048, 2048),
        (ReductionCause::None, (1, 1, 1), (100, 100, 10))
    );
    // Twice the screen is all there is any use for.
    assert_eq!(
        plan((8000, 100, 10), all, 16384, 2048),
        (Screen, (4, 1, 1), (2000, 100, 10))
    );
    // The textures hold less than that.
    assert_eq!(
        plan((8000, 100, 10), all, 1000, 2048),
        (TextureLimit, (8, 1, 1), (1000, 100, 10))
    );
    // A texture limit no tighter than the screen costs nothing it could show.
    assert_eq!(
        plan((4096, 100, 10), all, 2048, 2048),
        (Screen, (2, 1, 1), (2048, 100, 10))
    );
    // A budget that grew a stride is the cause, whatever else there was.
    let (cause, strides, _) = plan((8000, 100, 10), 100_000, 1000, 2048);
    assert_eq!(cause, Budget);
    assert!(
        strides.0 > 8 || strides.1 > 1 || strides.2 > 1,
        "{strides:?}"
    );
    assert_eq!(plan((100, 100, 10), 50_000, 2048, 2048).0, Budget);

    assert!(Budget.worth_a_notice() && TextureLimit.worth_a_notice());
    assert!(!Screen.worth_a_notice() && !ReductionCause::None.worth_a_notice());
}

/// What a build counts: an IFD read per IFD behind each source plane, an RGB
/// frame's channels being planes of one IFD, read together; the bytes of
/// samples it decoded, none for a plane the file holds as its texture wants it
/// (an uncompressed one in the host's byte order); and the bytes of those
/// planes, which are borrowed where they lie instead. A reduced build reads
/// every source plane all the same.
#[test]
fn a_build_counts_the_ifds_it_reads_and_the_bytes_it_decodes() {
    use crate::{Document, PhysicalPx};
    use fast_tiff_lib::{Compression, SampleType, StackMetaWrite, TiffWriter, WriterOptions};
    let (w, h, depth) = (16u32, 8u32, 5u64);
    let caps = scivis_render::VolumeCaps {
        max_3d_size: 2048,
        unorm16: true,
        float32: true,
        half_floats: false,
    };
    let stats_of = |opts: WriterOptions, frames: u64, frame_bytes: usize, budget: usize| {
        let mut writer = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
        for f in 0..frames {
            writer
                .write_frame_bytes(&vec![f as u8 + 1; frame_bytes])
                .unwrap();
        }
        let bytes = writer.finish().unwrap().into_inner();
        let doc = Document::from_bytes(bytes, "stack.tif".into(), false).unwrap();
        let built =
            crate::testing::build_volume(&doc, caps, budget, 0, PhysicalPx::UNKNOWN, u64::MAX)
                .expect("built");
        let stats = built.stats;
        let counts = (stats.ifd_reads, stats.bytes_decoded, stats.bytes_borrowed);
        (stats, counts, built.packed.layout.dims)
    };
    let plane = (w * h) as usize;
    let two_channels =
        || WriterOptions::new(w, h, SampleType::U16).metadata(StackMetaWrite::new(2, 1));
    // Every 16-bit plane of both channels, in bytes.
    let all = 2 * depth * plane as u64 * 2;

    // Two channels of 16 bits, uncompressed: two IFDs a plane, all borrowed.
    let (stats, counts, dims) = stats_of(two_channels(), 2 * depth, plane * 2, usize::MAX);
    assert_eq!(dims, (w, h, depth as u32));
    assert_eq!(counts, (2 * depth, 0, all));
    assert_eq!(
        stats.phases.is_some(),
        cfg!(not(target_arch = "wasm32")),
        "timed where there is a clock, and only there"
    );

    // Reduced, it still borrows every source plane.
    let (_, counts, dims) = stats_of(two_channels(), 2 * depth, plane * 2, 400);
    assert!(dims != (w, h, depth as u32), "reduced: {dims:?}");
    assert_eq!(counts, (2 * depth, 0, all));

    // The same, LZW: every plane decoded, none borrowed.
    let lzw = two_channels().compression(Compression::Lzw);
    let (_, counts, _) = stats_of(lzw, 2 * depth, plane * 2, usize::MAX);
    assert_eq!(counts, (2 * depth, all, 0));

    // Reduced, it still reads and decodes every source plane.
    let lzw = two_channels().compression(Compression::Lzw);
    let (_, counts, dims) = stats_of(lzw, 2 * depth, plane * 2, 400);
    assert!(dims != (w, h, depth as u32), "reduced: {dims:?}");
    assert_eq!(counts, (2 * depth, all, 0));

    // Chunky RGB: three channels from one IFD a plane, each decoded out of
    // the interleaving.
    let rgb = WriterOptions::new(w, h, SampleType::U8).samples_per_pixel(3);
    let (_, counts, _) = stats_of(rgb, depth, plane * 3, usize::MAX);
    assert_eq!(counts, (depth, depth * 3 * plane as u64, 0));
}

/// A full build of a compressed stack reads the planes the 2D view kept in
/// the plane cache from there, decoding only the rest, and packs the volume
/// it packs reading every plane, to the bit. It keeps nothing there, and
/// leaves what is there as it was.
#[test]
fn a_build_reads_the_planes_the_view_kept_and_keeps_none() {
    use crate::planecache::PlaneKey;
    use crate::prefetch::{build_jobs, decode_jobs};
    use fast_tiff_lib::{Compression, SampleType, StackMetaWrite, TiffWriter, WriterOptions};
    let (w, h, depth) = (16u32, 8u32, 6usize);
    let caps = scivis_render::VolumeCaps {
        max_3d_size: 2048,
        unorm16: true,
        float32: true,
        half_floats: false,
    };
    let opts = WriterOptions::new(w, h, SampleType::U16)
        .metadata(StackMetaWrite::new(2, 1))
        .compression(Compression::Lzw);
    let mut writer = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    for p in 0..2 * depth as u32 {
        let plane: Vec<u16> = (0..w * h).map(|i| (p * 1000 + i * 7) as u16).collect();
        writer.write_frame_u16(&plane).unwrap();
    }
    let bytes = writer.finish().unwrap().into_inner();
    let doc = crate::Document::from_bytes(bytes, "stack.tif".into(), false).unwrap();

    // Frames 1 and 4 shown and left: both channels of each kept.
    let cache = &doc.services.planes;
    let layout = doc.display.revision().layout;
    for t in [1, 4] {
        let jobs = build_jobs(&doc, t, &[true; MAX_CHANNELS]);
        let (mut bufs, mut scratch) = (ChannelBufs::default(), ReadScratch::default());
        decode_jobs(&doc.tiff, &jobs, None, &mut bufs, &mut scratch).expect("decoded");
        for job in &jobs {
            let back = cache.keep(PlaneKey::of(layout, job), bufs.take(job.channel));
            assert!(back.is_none(), "room for it");
        }
    }
    let held = (cache.len(), cache.stats().kept);
    let kept = 4 * (w * h) as u64 * 2;

    let read = plan_of(&doc, caps, usize::MAX, 0);
    let mut from_the_file = read.clone();
    from_the_file.planes = None;
    let build = |plan: &VolumePlan| {
        build_volume(&doc.tiff, plan, &CancelToken::never())
            .expect("not cancelled")
            .expect("built")
    };
    let want = build(&from_the_file);
    let got = build(&read);
    assert_same_bits(&got.packed, &want.packed, "kept planes");
    let all = want.stats.bytes_decoded;
    assert_eq!(want.stats.bytes_kept, 0);
    assert_eq!(got.stats.bytes_kept, kept);
    assert_eq!(got.stats.bytes_decoded, all - kept);
    assert_eq!(got.stats.ifd_reads, want.stats.ifd_reads - 4);
    assert_eq!((cache.len(), cache.stats().kept), held, "nothing kept");
}

#[test]
fn the_detail_cap_follows_the_screen_with_a_floor() {
    use crate::screen::PhysicalPx;
    assert_eq!(
        detail_cap(PhysicalPx::UNKNOWN),
        u32::MAX,
        "unknown screen: no cap"
    );
    assert_eq!(detail_cap(PhysicalPx::new(1920.0, 1080.0)), 3840);
    assert_eq!(
        detail_cap(PhysicalPx::new(1080.0, 1920.0)),
        3840,
        "the longer side"
    );
    assert_eq!(detail_cap(PhysicalPx::new(800.0, 600.0)), 2048);
}

#[test]
fn thin_volumes_count_every_mip_level_without_rounding_up_the_budget() {
    let dims = (64, 64, 2);
    let fmt = TexelFormat::Unorm8;
    let exact = VolumeLayout::new(dims, 3, fmt).total_bytes();
    let strides = |budget| choose_strides(dims, 3, fmt, budget, [1.0; 3], 2048, u32::MAX).strides;
    assert_eq!(strides(exact), (1, 1, 1));
    assert_ne!(strides(exact - 1), (1, 1, 1));
    assert_eq!(ram_limit(Some(512 << 20)), 256 << 20);
    #[cfg(target_pointer_width = "32")]
    assert_eq!(ram_limit(Some(u64::MAX)), 1 << 30);
}

// ------------------------------------------------------- the packing, exactly

/// An in-memory stack of `frames` x `channels` planes (channel fastest) of
/// `w` x `h` samples of `ty`, sample `i` of channel `c` of frame `f` holding
/// `value(f, c, i)`, which for an integer type is a whole number in range.
fn stack_of(
    ty: fast_tiff_lib::SampleType,
    (w, h): (u32, u32),
    frames: u32,
    channels: u32,
    value: &dyn Fn(u32, u32, u32) -> f32,
) -> TiffStack {
    use fast_tiff_lib::{SampleType, TiffWriter, WriterOptions};
    let mut wr = TiffWriter::new(
        std::io::Cursor::new(Vec::new()),
        WriterOptions::new(w, h, ty),
    )
    .expect("writer");
    for f in 0..frames {
        for c in 0..channels {
            let bytes: Vec<u8> = (0..w * h)
                .flat_map(|i| {
                    let v = value(f, c, i);
                    match ty {
                        SampleType::U8 => vec![v as u8],
                        SampleType::U16 => (v as u16).to_ne_bytes().to_vec(),
                        _ => v.to_ne_bytes().to_vec(),
                    }
                })
                .collect();
            wr.write_frame_bytes(&bytes).expect("frame");
        }
    }
    TiffStack::from_bytes(wr.finish().expect("finish").into_inner()).expect("parse")
}

/// Level 0 of every texture as the build made it before its loops were made
/// generic over the texel format, a value and an encode per voxel: the oracle
/// the build is held to, bit for bit. `value` gives each source sample as the
/// build reads it (an integer's value, as a float), `float` says whether the
/// samples are floats, whose boxes leave out NaN and the infinities.
#[allow(clippy::too_many_arguments)]
fn reference_level0(
    layout: &VolumeLayout,
    (w, h, depth): (u32, u32, u32),
    (sx, sy, sz): (u32, u32, u32),
    float: bool,
    affines: &[(f32, f32)],
    value: &dyn Fn(u32, u32, u32) -> f32,
) -> Vec<Vec<u8>> {
    let mut levels: Vec<Vec<u8>> = (0..layout.textures.len())
        .map(|t| vec![0u8; layout.level_bytes(t, 0)])
        .collect();
    let (ow, oh, od) = layout.dims;
    let fb = layout.format.bytes();
    let direct = (sx, sy, sz) == (1, 1, 1);
    for (c, &(scale, offset)) in affines.iter().enumerate() {
        let (t, k) = layout.place(c);
        let texel = layout.texel_bytes(t);
        for oz in 0..od {
            for oy in 0..oh {
                for ox in 0..ow {
                    let v = if direct {
                        value(oz, c as u32, oy * w + ox) * scale + offset
                    } else {
                        let (mut sum, mut n, mut seen) = (0.0f32, 0u32, 0u8);
                        let (z_to, y_to, x_to) = (
                            ((oz + 1) * sz).min(depth),
                            ((oy + 1) * sy).min(h),
                            ((ox + 1) * sx).min(w),
                        );
                        for z in oz * sz..z_to {
                            for y in oy * sy..y_to {
                                for x in ox * sx..x_to {
                                    let v = value(z, c as u32, y * w + x);
                                    if !float || v.is_finite() {
                                        sum += v;
                                        n += 1;
                                    } else if v == f32::INFINITY {
                                        seen |= 1;
                                    } else if v == f32::NEG_INFINITY {
                                        seen |= 2;
                                    }
                                }
                            }
                        }
                        let mean = if !float {
                            let count = (x_to - ox * sx) * (y_to - oy * sy) * (z_to - oz * sz);
                            sum / count as f32
                        } else if n > 0 {
                            sum / n as f32
                        } else if seen & 1 != 0 {
                            f32::INFINITY
                        } else if seen & 2 != 0 {
                            f32::NEG_INFINITY
                        } else {
                            f32::NAN
                        };
                        mean * scale + offset
                    };
                    let i = (oz as usize * oh as usize + oy as usize) * ow as usize + ox as usize;
                    let at = i * texel + k * fb;
                    layout.format.encode(v, &mut levels[t][at..at + fb]);
                }
            }
        }
    }
    levels
}

/// A build packs, bit for bit, what it packed voxel by voxel, at full size
/// and reduced along every axis and none, for 8-bit, 16-bit and float
/// stacks in every texel format, one to six channels, odd sizes, and float
/// samples with NaN, the infinities and boxes of nothing but NaN. Its brick
/// maxima, folded as the slices are written, are the ones the finished
/// volume's level 0 has, and its mip chain the one `finish` builds.
///
/// Deep enough for the output to span several layers of bricks (three at
/// z-stride 1, two at 2), and wide and, unreduced, tall enough for several
/// along x and y, so that each stored row lands in the brick of its output
/// slice and row, not of its source plane or of the first layer.
#[test]
fn a_build_packs_exactly_what_it_packed_voxel_by_voxel() {
    use fast_tiff_lib::SampleType;
    let (w, h, depth) = (37u32, 21u32, 37u32);
    let hash = |f: u32, c: u32, i: u32| {
        let mut x = f.wrapping_mul(7919) ^ c.wrapping_mul(104_729) ^ i.wrapping_mul(2_654_435_761);
        x ^= 0x9E37_79B9;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x
    };
    let int8 = move |f, c, i| (hash(f, c, i) % 256) as f32;
    let int16 = move |f, c, i| (hash(f, c, i) % 65536) as f32;
    // A float channel's samples, mostly in 0..1000 with NaN and the
    // infinities mixed in; channel 1 is NaN through the left half of every
    // plane, so its boxes there hold nothing else.
    let float = move |f, c, i: u32| {
        let r = hash(f, c, i);
        if c == 1 && i % w < w / 2 {
            return f32::NAN;
        }
        match r % 41 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => -0.0,
            _ => (r >> 8) as f32 / (1 << 14) as f32,
        }
    };
    let formats = [
        TexelFormat::Unorm8,
        TexelFormat::Unorm16,
        TexelFormat::Float16,
        TexelFormat::Float32,
    ];
    // Every run length the box sums are compiled for (1 to 4), and one past.
    let strides = [
        (1, 1, 1),
        (2, 2, 1),
        (3, 2, 2),
        (1, 3, 1),
        (2, 1, 4),
        (4, 1, 3),
        (5, 2, 1),
    ];
    let span = crate::units::Window::new(-10.0, 1000.0);
    type Value = Box<dyn Fn(u32, u32, u32) -> f32>;
    let kinds: [(SampleType, SampleUnits, bool, Value); 3] = [
        (SampleType::U8, SampleUnits::RAW8, false, Box::new(int8)),
        (
            SampleType::U16,
            SampleUnits::display(fast_tiff_lib::DisplayMap::Identity),
            false,
            Box::new(int16),
        ),
        (
            SampleType::F32,
            SampleUnits::float(span),
            true,
            Box::new(float),
        ),
    ];
    for (ty, units, is_float, value) in &kinds {
        for channels in [1u32, 3, 6] {
            let tiff = stack_of(*ty, (w, h), depth, channels, value.as_ref());
            for format in formats {
                for strides in strides {
                    let plan = VolumePlan {
                        units: vec![*units; channels as usize],
                        channels: channels as usize,
                        frames: depth as usize,
                        format,
                        strides,
                        ..plan()
                    };
                    let what = format!("{ty:?} as {format:?}, {channels} channels, {strides:?}");
                    let p = build_volume(&tiff, &plan, &CancelToken::never())
                        .expect("not cancelled")
                        .expect("built")
                        .packed;
                    let affines: Vec<(f32, f32)> =
                        plan.units.iter().map(|u| u.volume_affine()).collect();
                    let want = reference_level0(
                        &p.layout,
                        (w, h, depth),
                        strides,
                        *is_float,
                        &affines,
                        value.as_ref(),
                    );
                    for (t, want) in want.iter().enumerate() {
                        let got = &p.levels[t][0];
                        if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
                            panic!("{what}: texture {t} differs first at byte {i}");
                        }
                    }
                    let mut again = p.clone();
                    again.finish();
                    assert_eq!(again.bricks, p.bricks, "{what}: brick maxima");
                    let bits = |b: &BrickMaxima| -> Vec<u32> {
                        b.max.iter().flatten().map(|m| m.to_bits()).collect()
                    };
                    assert_eq!(bits(&again.bricks), bits(&p.bricks), "{what}: maxima bits");
                    assert_eq!(again.levels, p.levels, "{what}: mip chain");
                }
            }
        }
    }
}

// ------------------------------------------------------------- previews

/// The plan of the preview the view shows of `doc`'s timepoint `time`, on a
/// device that stores `caps`, in a generation of `budget` bytes, whatever
/// the stack's size; `None` when a preview would be no smaller.
fn preview_of(
    doc: &crate::Document,
    caps: scivis_render::VolumeCaps,
    budget: usize,
    time: usize,
) -> Option<VolumePlan> {
    let view = crate::VolumeSettings::default();
    let inputs = crate::VolumeInputs {
        preview_from: 0,
        ..Default::default()
    };
    let (_, strides) = crate::sync::plan_levels(doc, caps, budget, &view, &inputs);
    Some(crate::sync::plan_volume(
        doc,
        caps,
        time,
        strides?,
        Level::Preview,
    ))
}

/// A device that stores every kind at its own width.
const WIDE: scivis_render::VolumeCaps = scivis_render::VolumeCaps {
    max_3d_size: 2048,
    unorm16: true,
    float32: true,
    half_floats: false,
};

/// A preview reads one plane of every channel in each eight along the
/// depth, the middle one of the eight, and nothing else: of 37 planes of
/// two channels, ten IFDs, where the full volume reads 74. Each of its
/// slices is the full volume's slice of that plane, to the bit, through
/// the frame axis and through Z at a timepoint of a 4D stack, stepped or
/// built in one go.
#[test]
fn a_preview_reads_one_plane_in_eight_and_is_those_planes_to_the_bit() {
    use fast_tiff_lib::SampleType;
    for ty in [SampleType::U8, SampleType::U16, SampleType::I16] {
        for (shape, time) in [((2, 1, 37), 0), ((2, 37, 2), 1)] {
            let what = format!("{ty:?} {shape:?} at {time}");
            let doc = document_of(ty, (37, 21), shape);
            let plan = preview_of(&doc, WIDE, usize::MAX, time).expect("a preview");
            assert_eq!(plan.strides, (1, 1, PREVIEW_DEPTH_STEP), "{what}");
            let preview = build_volume(&doc.tiff, &plan, &CancelToken::never())
                .expect("not cancelled")
                .expect("built");
            let depth = 37u32;
            let slices = depth.div_ceil(PREVIEW_DEPTH_STEP);
            assert_eq!(preview.packed.layout.dims, (37, 21, slices), "{what}");
            assert_eq!(preview.stats.ifd_reads, 2 * slices as u64, "{what}");
            assert!(preview.stats.ifd_reads <= 2 * depth.div_ceil(8) as u64);
            let build = VolumeBuild::new(&doc.tiff, &plan).expect("a volume");
            let (by_steps, _, _) = stepped(&doc.tiff, build, 1, None);
            assert_same_bits(&by_steps.packed, &preview.packed, &what);

            let whole_plan = plan_of(&doc, WIDE, usize::MAX, time);
            let whole = build_volume(&doc.tiff, &whole_plan, &CancelToken::never())
                .expect("not cancelled")
                .expect("built");
            assert_eq!(whole.stats.ifd_reads, 2 * depth as u64);
            let layout = &preview.packed.layout;
            for oz in 0..slices {
                let from = oz * PREVIEW_DEPTH_STEP;
                let to = (from + PREVIEW_DEPTH_STEP).min(depth);
                let middle = from + (to - from - 1) / 2;
                for t in 0..layout.textures.len() {
                    let n = layout.slice_bytes(t);
                    let got = &preview.packed.levels[t][0][oz as usize * n..][..n];
                    let want = &whole.packed.levels[t][0][middle as usize * n..][..n];
                    assert!(got == want, "{what}: slice {oz} is not plane {middle}");
                }
            }
        }
    }
}

/// A preview is planned a whole multiple of eight planes deep a slice, and
/// in x and y to fit 32 MiB, or an eighth of the budget where that is less:
/// of a 2048 x 2048 x 256 16-bit stack, at most 32 MiB in a budget of 768,
/// and 8 MiB in one of 64. None for a stack too shallow to give it two
/// slices, or whose full volume is no larger than it would be.
#[test]
fn a_preview_is_coarse_in_depth_and_small() {
    use scivis_render::pack::TexelFormat;
    let format = TexelFormat::Unorm16;
    let bytes = |dims| VolumeLayout::new(dims, 1, format).total_bytes();
    let dims = (2048, 2048, 256);
    for (budget, most) in [(768usize << 20, 32usize << 20), (64 << 20, 8 << 20)] {
        let full = choose_strides(dims, 1, format, budget, [1.0; 3], 2048, 4096);
        let (sx, sy, sz) = preview_strides(dims, 1, format, budget, [1.0; 3], (2048, 4096), &full)
            .expect("a preview");
        assert_eq!(sz % PREVIEW_DEPTH_STEP, 0, "{budget}");
        let out = (
            2048u32.div_ceil(sx),
            2048u32.div_ceil(sy),
            256u32.div_ceil(sz),
        );
        assert!(bytes(out) <= most, "{budget}: {out:?}");
        assert!(
            out.2 >= 2 && out.0 > 64,
            "{budget}: {out:?} shows the stack"
        );
    }
    // Planned beside its preview's room, the full volume of this stack, and
    // of a 1024 x 1024 x 512 one, is the volume planned to the whole budget
    // of 768 MiB: the room costs detail only where the budget is tight.
    for dims in [(2048, 2048, 256), (1024, 1024, 512)] {
        let budget = 768 << 20;
        let whole = choose_strides(dims, 1, format, budget, [1.0; 3], 2048, 4096);
        let room = budget - preview_room(budget);
        let beside = choose_strides(dims, 1, format, room, [1.0; 3], 2048, 4096);
        assert_eq!(beside, whole, "{dims:?}");
    }
    // Too shallow for two slices of eight.
    let full = choose_strides((64, 64, 8), 1, format, 1 << 30, [1.0; 3], 2048, 4096);
    assert_eq!(
        preview_strides(
            (64, 64, 8),
            1,
            format,
            1 << 30,
            [1.0; 3],
            (2048, 4096),
            &full
        ),
        None
    );
    // A full volume already as small as the preview would be.
    let tiny = choose_strides((64, 64, 64), 1, format, 1 << 30, [1.0; 3], 2048, 4096);
    let coarse = VolumeReduction {
        dims: (64, 64, 8),
        ..tiny
    };
    assert_eq!(
        preview_strides(
            (64, 64, 64),
            1,
            format,
            1 << 30,
            [1.0; 3],
            (2048, 4096),
            &coarse
        ),
        None
    );
    assert!(preview_strides(
        (64, 64, 64),
        1,
        format,
        1 << 30,
        [1.0; 3],
        (2048, 4096),
        &tiny
    )
    .is_some());
}

/// What decides a preview is what the volume's planes take in the file:
/// their samples where they are stored as they are, their pieces as stored
/// where they are compressed, and of a 4D stack only the timepoint's.
#[test]
fn the_bytes_that_decide_a_preview_are_the_files() {
    use fast_tiff_lib::{Compression, SampleType, StackMetaWrite, TiffWriter, WriterOptions};
    let doc = document_of(SampleType::U16, (37, 21), (2, 1, 5));
    let plan = plan_of(&doc, WIDE, usize::MAX, 0);
    assert_eq!(source_bytes(&doc.tiff, &plan), 2 * 5 * 37 * 21 * 2);
    // Four slices of three timepoints: one timepoint's planes.
    let doc = document_of(SampleType::U16, (37, 21), (1, 4, 3));
    let plan = plan_of(&doc, WIDE, usize::MAX, 2);
    assert_eq!(source_bytes(&doc.tiff, &plan), 4 * 37 * 21 * 2);

    // Compressed: what the pieces take, every one of them.
    let opts = WriterOptions::new(64, 64, SampleType::U16)
        .compression(Compression::Lzw)
        .rows_per_strip(16)
        .metadata(StackMetaWrite::new(1, 1));
    let mut wr = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).expect("writer");
    for f in 0..6u16 {
        wr.write_frame_u16(&[f * 3 + 1; 64 * 64]).expect("frame");
    }
    let bytes = wr.finish().expect("finish").into_inner();
    let doc = crate::Document::from_bytes(bytes, "lzw.tif".into(), false).expect("opens");
    let stored: u64 = doc
        .tiff
        .frames
        .iter()
        .flat_map(|f| f.strip_byte_counts.iter().copied())
        .sum();
    assert_eq!(doc.tiff.frames[0].strip_byte_counts.len(), 4);
    let plan = plan_of(&doc, WIDE, usize::MAX, 0);
    assert_eq!(source_bytes(&doc.tiff, &plan), stored);
    assert!(stored < 6 * 64 * 64 * 2, "a flat plane compresses");
}

/// A stack stored a row or two a strip, previewed three or more strips to
/// an output row, decodes only the strip at the top of each row's box, and
/// averages it: a third of each plane, or a fifth, where all of it would be
/// read otherwise, and each output row the mean of its strip's rows of the
/// middle plane. A plane that ends inside a box gives that box what is
/// there of its strip.
#[test]
fn a_preview_of_a_stack_in_thin_strips_decodes_a_strip_of_each_box() {
    use fast_tiff_lib::{SampleType, TiffWriter, WriterOptions};
    let (w, h, depth) = (40u32, 62u32, 16u32);
    // Sample (x, y) of plane f: f * 100 + y.
    for (per, sy) in [(1u32, 3u32), (2, 6), (1, 5)] {
        let what = format!("{per} rows a strip, {sy} to an output row");
        let opts = WriterOptions::new(w, h, SampleType::U16).rows_per_strip(per);
        let mut wr = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).expect("writer");
        for f in 0..depth {
            let plane: Vec<u16> = (0..w * h).map(|i| (f * 100 + i / w) as u16).collect();
            wr.write_frame_u16(&plane).expect("frame");
        }
        let tiff = TiffStack::from_bytes(wr.finish().expect("finish").into_inner()).expect("ok");
        let plan = VolumePlan {
            strides: (1, sy, PREVIEW_DEPTH_STEP),
            level: Level::Preview,
            ..u16_plan(depth as usize)
        };
        let built = build_volume(&tiff, &plan, &CancelToken::never())
            .expect("not cancelled")
            .expect("built");
        let oh = h.div_ceil(sy);
        assert_eq!(built.packed.layout.dims, (w, oh, 2), "{what}");
        // The rows of the strip at the top of each box, the last cut short
        // where the plane ends.
        let rows: Vec<u32> = (0..oh).map(|oy| per.min(h - oy * sy)).collect();
        let read = built.stats.bytes_decoded + built.stats.bytes_borrowed;
        let decoded_rows: u32 = rows.iter().sum();
        assert_eq!(read, 2 * (decoded_rows * w * 2) as u64, "{what}");
        assert!(decoded_rows * 2 < h, "{what}: a fraction of each plane");
        let voxels = level0(&built.packed);
        for oz in 0..2u32 {
            let middle = oz * PREVIEW_DEPTH_STEP + (PREVIEW_DEPTH_STEP - 1) / 2;
            for oy in 0..oh {
                let top = oy * sy;
                let n = rows[oy as usize];
                let mean = (0..n).map(|r| (middle * 100 + top + r) as f32).sum::<f32>() / n as f32;
                for x in [0, w - 1] {
                    let got = voxels[((oz * oh + oy) * w + x) as usize] * 65535.0;
                    assert!(
                        (got - mean).abs() <= 0.51,
                        "{what}: ({x}, {oy}, {oz}) {got} for {mean}"
                    );
                }
            }
        }
    }
}

/// A preview that decodes a strip of each box pays for the rows it decodes,
/// not for its planes' rows: of 1024 x 512 16-bit planes stored a row a
/// strip, previewed three rows to an output row, a plane read is one unit
/// where all of it would be two, so a step of two units reads both of the
/// preview's planes where whole planes would pay for one. Charged a whole
/// plane, a browser's step of a preview read one plane however little of
/// it was decoded.
#[test]
fn a_preview_that_decodes_a_strip_of_each_box_pays_for_those_rows() {
    use fast_tiff_lib::{SampleType, TiffWriter, WriterOptions};
    let (w, h, depth) = (1024u32, 512u32, 16u32);
    let opts = WriterOptions::new(w, h, SampleType::U16).rows_per_strip(1);
    let mut wr = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).expect("writer");
    for f in 0..depth {
        wr.write_frame_u16(&vec![f as u16; (w * h) as usize])
            .expect("frame");
    }
    let tiff = TiffStack::from_bytes(wr.finish().expect("finish").into_inner()).expect("ok");
    let plan = |level| VolumePlan {
        strides: (1, 3, PREVIEW_DEPTH_STEP),
        level,
        ..u16_plan(depth as usize)
    };
    let full = VolumeBuild::new(&tiff, &plan(Level::Full)).expect("a volume");
    assert_eq!(full.shape.read_cost, 2, "a whole plane");
    let preview = VolumeBuild::new(&tiff, &plan(Level::Preview)).expect("a volume");
    assert!(preview.shape.sampled.is_some(), "a strip of each box");
    assert_eq!(preview.shape.read_cost, 1, "171 rows of 1024 samples");
    let (built, _, reads) = stepped(&tiff, preview, 2, None);
    assert_eq!(reads[0], 2, "{reads:?}");
    assert_eq!(built.stats.ifd_reads, 2);
}

/// Cancelling works in both passes: a preview, as a full build, told to
/// stop after its first plane reads none of the others.
#[test]
fn a_cancelled_build_of_either_pass_stops_at_the_next_plane() {
    const DEPTH: u32 = 64;
    let tiff = u16_stack(8, 8, DEPTH, |f, i| (f * 64 + i) as u16);
    for (level, strides) in [
        (Level::Preview, (1, 1, PREVIEW_DEPTH_STEP)),
        (Level::Full, (1, 1, 1)),
    ] {
        let plan = VolumePlan {
            strides,
            level,
            ..u16_plan(DEPTH as usize)
        };
        let (token, asked) = crate::worker::CancelToken::after(1);
        assert_eq!(
            build_volume(&tiff, &plan, &token).map(|_| ()),
            Err(Cancelled),
            "{level:?}"
        );
        let asked = asked.load(std::sync::atomic::Ordering::Relaxed);
        assert!(asked >= 2, "{level:?}: asked again after its one plane");
        #[cfg(not(feature = "threads"))]
        assert_eq!(asked, 2, "{level:?}");
    }
}

/// The builder answers a preview and the full volume of one timepoint under
/// keys of their own: asked for the full volume while its preview builds,
/// it answers the full volume, and nothing is left for the preview's key.
#[cfg(feature = "threads")]
#[test]
fn the_full_volume_asked_for_after_its_preview_is_the_one_answered() {
    let stack = Arc::new(u16_stack(64, 64, 64, |f, i| (f * 7 + i) as u16));
    let builder = VolumeBuilder::new(stack, &kept()).expect("the thread should spawn");
    let preview = VolumePlan {
        strides: (1, 1, PREVIEW_DEPTH_STEP),
        level: Level::Preview,
        ..u16_plan(64)
    };
    assert!(builder.request(1, preview));
    assert!(builder.request(1, u16_plan(64)));
    let mut answer = None;
    within_seconds("the full volume", || {
        answer = builder.take_matching((1, 0, Level::Full));
        answer.is_some()
    });
    let built = answer.expect("answered").expect("built");
    assert_eq!(built.packed.layout.dims, (64, 64, 64));
    assert!(builder.take_matching((1, 0, Level::Preview)).is_none());
}
