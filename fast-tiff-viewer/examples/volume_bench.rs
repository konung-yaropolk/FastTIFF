//! How long the 3D view takes to build its volume, and where the time goes:
//! reading and decoding the planes, averaging and encoding them (the brick
//! maxima are folded in as each row is stored), or the mip chain after, with
//! the merging of each thread's maxima.
//!
//! Run it release; a debug build is many times slower in the pixel loops,
//! which changes which phase dominates:
//!
//! ```text
//! cargo run --release -p fast-tiff-viewer --example volume_bench
//! cargo run --release -p fast-tiff-viewer --example volume_bench -- --only u16-lzw,4d-lzw --rounds 5
//! cargo run --release -p fast-tiff-viewer --example volume_bench -- --help
//! ```
//!
//! Each stack is synthetic, written to the OS temp directory (or `--dir`),
//! opened as the viewer opens a file (memory-mapped), built `--rounds` times
//! through [`fast_tiff_viewer::testing::build_volume`] — the build the 3D
//! view's worker runs, at the reduction the view would plan — and deleted
//! before the next is written, so at most one is on disk at a time. The
//! default sizes are 2 GiB of samples or less each.
//!
//! The first build of a stack is reported apart from the rest: it is the one
//! entering 3D pays, the first touch of every mapped page included. The
//! files were just written, so every build reads them from the OS's cache;
//! a cold read from disk is not measured here. Only each build's times and
//! counts are kept, never the volume it built, so the bench holds one volume
//! at a time and leaves the OS's cache to the stack.
//!
//! "decode" is the time spent on the planes a build decodes, their reads from
//! the file included. A plane stored as its texture wants it (uncompressed,
//! in the host's byte order: `u16-none`, `f32-none`) is not decoded but
//! borrowed where it lies in the mapping, and its pages are read only when it
//! is averaged and encoded: for those stacks, "reduce+encode" includes
//! reading the file, and "MiB borrowed" says how much of it that was.
//!
//! `--digest true` hashes every volume built, every level of every texture and
//! the brick maxima, and prints the first round's hash per stack (every
//! timepoint of a 4D one): equal hashes before and after a change to the build
//! say it packs the same bytes. A build that disagrees with the same
//! timepoint's first is reported. The hashing is outside the timed build.
//!
//! A stack whose planes take more than `--preview-from` bytes of the file is
//! shown by the 3D view as a coarse preview first, built before the full
//! volume on the same worker: each round then builds that preview and then
//! the volume, and the second table gives the time to the first picture (the
//! preview's build, or the volume's where there is none) against the time to
//! the full volume (the two builds together). The first table, and the
//! digest, are the full volume's alone.
//!
//! Uploading the volume to the GPU is not measured here: this crate builds no
//! GPU backend. scivis-render's ignored test `volume_upload_timings`
//! (`cargo test --release -p scivis-render --test it volume_upload_timings
//! -- --ignored --nocapture`) times it, and the first frame drawn after.

#[cfg(feature = "mmap")]
fn main() {
    bench::main();
}

#[cfg(not(feature = "mmap"))]
fn main() {
    eprintln!("volume_bench opens its stacks as files: build it with the `mmap` feature");
}

#[cfg(feature = "mmap")]
mod bench {
    use fast_tiff_lib::{Compression, SampleType, StackMetaWrite, TiffWriter, WriterOptions};
    use fast_tiff_viewer::scivis_render::pack::{PackedVolume, VolumeLayout};
    use fast_tiff_viewer::scivis_render::VolumeCaps;
    use fast_tiff_viewer::testing::{build_preview, build_volume, BuildStats, BuiltVolume, Phases};
    use fast_tiff_viewer::{Document, PhysicalPx, PREVIEW_THRESHOLD};
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    const MIB: f64 = (1u64 << 20) as f64;

    const HELP: &str = "\
volume_bench [options]
  --only NAMES        comma-separated stacks to run (default: all of
                      u8-none,u16-none,u16-lzw,u16-zstd,4d-lzw,f32-none,
                      u32-none,u32-lzw)
  --rounds N          builds of each stack (default 3; a 4D stack builds every
                      timepoint each round)
  --budget-mib N      GPU bytes the volume may take, MiB (default 768: the
                      viewer's budget when the driver cannot say)
  --max-3d N          the device's per-axis 3D-texture limit (default 2048)
  --unorm16 BOOL      the device filters 16-bit unorm (default true)
  --float32 BOOL      the device filters 32-bit float (default false, as wgpu)
  --screen WxH        the screen, for the detail cap (default 1920x1080; 0x0
                      for none)
  --u8 WxHxZ          the 8-bit stack (default 2048x2048x256: 1 GiB)
  --u16 WxHxZ         the 16-bit stacks (default 2048x2048x256: 2 GiB)
  --4d WxHxZxTxC      the 4D stack, 16-bit (default 1024x1024x64x8x2: 2 GiB)
  --f32 WxHxZ         the float stack (default 1024x1024x256: 1 GiB)
  --u32 WxHxZ         the 32-bit integer stacks (default 1024x1024x256: 1 GiB)
  --dir PATH          where the stacks are written (default: the OS temp dir)
  --digest BOOL       hash every volume built and print the first's per stack
                      (default false)
  --preview-from MIB  the file's bytes of a volume's planes past which a
                      preview is built first (default: the viewer's, 256
                      with threads); none for no previews";

    /// A synthetic stack: `c` channels by `z` slices by `t` timepoints of
    /// `w` x `h` samples of `ty`, stored with `compression`.
    #[derive(Clone)]
    struct Stack {
        name: &'static str,
        w: u32,
        h: u32,
        z: u32,
        t: u32,
        c: u32,
        ty: SampleType,
        compression: Compression,
    }

    impl Stack {
        fn planes(&self) -> u64 {
            self.c as u64 * self.z as u64 * self.t as u64
        }

        fn source_bytes(&self) -> u64 {
            self.planes() * self.w as u64 * self.h as u64 * self.ty.bytes() as u64
        }

        /// The timepoints a round builds: each of a 4D stack's, the one
        /// otherwise.
        fn times(&self) -> std::ops::Range<usize> {
            if self.z > 1 && self.t > 1 {
                0..self.t as usize
            } else {
                0..1
            }
        }
    }

    struct Args {
        only: Option<Vec<String>>,
        rounds: usize,
        budget: usize,
        caps: VolumeCaps,
        screen: PhysicalPx,
        u8: (u32, u32, u32),
        u16: (u32, u32, u32),
        four_d: (u32, u32, u32, u32, u32),
        f32: (u32, u32, u32),
        u32: (u32, u32, u32),
        dir: PathBuf,
        digest: bool,
        preview_from: u64,
    }

    fn dims<const N: usize>(text: &str) -> [u32; N] {
        let parts: Vec<u32> = text
            .split('x')
            .map(|p| p.parse().unwrap_or_else(|_| panic!("not a size: {text}")))
            .collect();
        parts
            .try_into()
            .unwrap_or_else(|_| panic!("{text}: want {N} sizes joined by x"))
    }

    fn args() -> Args {
        let mut args = Args {
            only: None,
            rounds: 3,
            budget: 768 << 20,
            caps: VolumeCaps {
                max_3d_size: 2048,
                unorm16: true,
                float32: false,
                half_floats: true,
            },
            screen: PhysicalPx::new(1920.0, 1080.0),
            u8: (2048, 2048, 256),
            u16: (2048, 2048, 256),
            four_d: (1024, 1024, 64, 8, 2),
            f32: (1024, 1024, 256),
            u32: (1024, 1024, 256),
            dir: std::env::temp_dir(),
            digest: false,
            preview_from: PREVIEW_THRESHOLD,
        };
        let mut it = std::env::args().skip(1);
        while let Some(flag) = it.next() {
            if flag == "--help" || flag == "-h" {
                println!("{HELP}");
                std::process::exit(0);
            }
            let value = it
                .next()
                .unwrap_or_else(|| panic!("{flag} wants a value\n{HELP}"));
            let number = || -> usize { value.parse().unwrap_or_else(|_| panic!("{flag} {value}")) };
            let truth = || -> bool { value.parse().unwrap_or_else(|_| panic!("{flag} {value}")) };
            match flag.as_str() {
                "--only" => args.only = Some(value.split(',').map(str::to_owned).collect()),
                "--rounds" => args.rounds = number().max(1),
                "--budget-mib" => args.budget = number() << 20,
                "--max-3d" => args.caps.max_3d_size = number() as u32,
                "--unorm16" => args.caps.unorm16 = truth(),
                "--float32" => args.caps.float32 = truth(),
                "--screen" => {
                    let [w, h] = dims::<2>(&value);
                    args.screen = PhysicalPx::new(w as f32, h as f32);
                }
                "--u8" => {
                    let [w, h, z] = dims::<3>(&value);
                    args.u8 = (w, h, z);
                }
                "--u16" => {
                    let [w, h, z] = dims::<3>(&value);
                    args.u16 = (w, h, z);
                }
                "--4d" => {
                    let [w, h, z, t, c] = dims::<5>(&value);
                    args.four_d = (w, h, z, t, c);
                }
                "--f32" => {
                    let [w, h, z] = dims::<3>(&value);
                    args.f32 = (w, h, z);
                }
                "--u32" => {
                    let [w, h, z] = dims::<3>(&value);
                    args.u32 = (w, h, z);
                }
                "--dir" => args.dir = PathBuf::from(value),
                "--digest" => args.digest = truth(),
                "--preview-from" if value == "none" => args.preview_from = u64::MAX,
                "--preview-from" => args.preview_from = (number() as u64) << 20,
                _ => panic!("unknown option {flag}\n{HELP}"),
            }
        }
        args
    }

    fn stacks(args: &Args) -> Vec<Stack> {
        let (w, h, z) = args.u16;
        let u16 = |name, compression| Stack {
            name,
            w,
            h,
            z,
            t: 1,
            c: 1,
            ty: SampleType::U16,
            compression,
        };
        let (fw, fh, fz, ft, fc) = args.four_d;
        let (pw, ph, pz) = args.f32;
        let (bw, bh, bz) = args.u8;
        let mut all = vec![
            Stack {
                name: "u8-none",
                w: bw,
                h: bh,
                z: bz,
                t: 1,
                c: 1,
                ty: SampleType::U8,
                compression: Compression::None,
            },
            u16("u16-none", Compression::None),
            u16("u16-lzw", Compression::Lzw),
        ];
        // A C dependency, which a build without the feature cannot write.
        if cfg!(feature = "codec-zstd") {
            all.push(u16("u16-zstd", Compression::Zstd));
        }
        all.push(Stack {
            name: "4d-lzw",
            w: fw,
            h: fh,
            z: fz,
            t: ft,
            c: fc,
            ty: SampleType::U16,
            compression: Compression::Lzw,
        });
        all.push(Stack {
            name: "f32-none",
            w: pw,
            h: ph,
            z: pz,
            t: 1,
            c: 1,
            ty: SampleType::F32,
            compression: Compression::None,
        });
        let (w, h, z) = args.u32;
        for (name, compression) in [
            ("u32-none", Compression::None),
            ("u32-lzw", Compression::Lzw),
        ] {
            all.push(Stack {
                name,
                w,
                h,
                z,
                t: 1,
                c: 1,
                ty: SampleType::U32,
                compression,
            });
        }
        match &args.only {
            Some(only) => all
                .into_iter()
                .filter(|s| only.iter().any(|o| o == s.name))
                .collect(),
            None => all,
        }
    }

    /// A small fast generator: the stacks need noise, not good randomness.
    struct XorShift(u32);

    impl XorShift {
        fn next(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            self.0 = x;
            x
        }
    }

    /// A field of soft blobs over a dim background, `w` x `h`, at most about
    /// 3200: what each plane is cut from. Something like a fluorescence
    /// image, so a compressed stack compresses about as well as one would.
    fn blobs(w: u32, h: u32) -> Vec<f32> {
        let mut rng = XorShift(0x9E37_79B9);
        let mut field = vec![200.0f32; (w * h) as usize];
        let count = ((w as u64 * h as u64) / 40_000).clamp(4, 400);
        for _ in 0..count {
            let (cx, cy) = (rng.next() % w, rng.next() % h);
            let r = 6 + rng.next() % 24;
            let peak = 500.0 + (rng.next() % 2500) as f32;
            let (x0, x1) = (cx.saturating_sub(3 * r), (cx + 3 * r).min(w));
            let (y0, y1) = (cy.saturating_sub(3 * r), (cy + 3 * r).min(h));
            let two_r2 = 2.0 * (r * r) as f32;
            for y in y0..y1 {
                for x in x0..x1 {
                    let d2 =
                        ((x as f32 - cx as f32).powi(2) + (y as f32 - cy as f32).powi(2)) / two_r2;
                    field[(y * w + x) as usize] += peak * (-d2).exp();
                }
            }
        }
        field
    }

    /// Plane `p` of the stack: the blob field, its rows rolled by `p` so
    /// that no two planes are alike, and about six bits of noise.
    fn plane(field: &[f32], w: u32, h: u32, p: u64, rng: &mut XorShift) -> Vec<f32> {
        let roll = (p * 7 % h as u64) as usize * w as usize;
        let n = field.len();
        (0..n)
            .map(|i| field[(i + roll) % n] + (rng.next() & 63) as f32)
            .collect()
    }

    fn write(stack: &Stack, path: &Path) -> anyhow::Result<()> {
        let opts = WriterOptions::new(stack.w, stack.h, stack.ty)
            .compression(stack.compression)
            .metadata(StackMetaWrite::new(stack.c as usize, stack.z as usize));
        let mut writer = TiffWriter::create(path, opts)?;
        let field = blobs(stack.w, stack.h);
        let mut rng = XorShift(12345);
        for p in 0..stack.planes() {
            let samples = plane(&field, stack.w, stack.h, p, &mut rng);
            match stack.ty {
                // The field peaks a little over 3200: a sixteenth of it
                // stays in a byte.
                SampleType::U8 => {
                    let samples: Vec<u8> = samples.iter().map(|&v| (v / 16.0) as u8).collect();
                    writer.write_frame_u8(&samples)?;
                }
                SampleType::U16 => {
                    let samples: Vec<u16> = samples.iter().map(|&v| v as u16).collect();
                    writer.write_frame_u16(&samples)?;
                }
                SampleType::F32 => writer.write_frame_f32(&samples)?,
                // Spread past what 16 bits hold, as the data that is stored
                // in 32 is.
                SampleType::U32 => {
                    let bytes: Vec<u8> = samples
                        .iter()
                        .flat_map(|&v| ((v * 1000.0) as u32).to_le_bytes())
                        .collect();
                    writer.write_frame_bytes(&bytes)?;
                }
                ty => anyhow::bail!("no synthetic {ty:?} stack"),
            }
        }
        writer.finish()?;
        Ok(())
    }

    /// The file is deleted when this is dropped, a failed run included.
    struct Removed(PathBuf);

    impl Drop for Removed {
        fn drop(&mut self) {
            if let Err(e) = std::fs::remove_file(&self.0) {
                eprintln!("could not delete {}: {e}", self.0.display());
            }
        }
    }

    /// One build: its wall time and what it reported, and with `--digest`
    /// the hash of what it built. Not the volume: a stack's builds would hold
    /// gigabytes of them by the last round.
    struct Run {
        wall: Duration,
        stats: BuildStats,
        digest: Option<u64>,
        /// The preview built before it, if any: its wall time and reads.
        preview: Option<(Duration, BuildStats)>,
    }

    /// A hash of everything a build hands the upload: every level of every
    /// texture, and the brick maxima. A maximum of -0.0 hashes as 0.0: the
    /// two compare equal, a build now stores every zero maximum as +0.0,
    /// and builds from before that kept whichever zero a brick met first,
    /// so their hashes still compare with today's.
    fn digest(packed: &PackedVolume) -> u64 {
        use std::hash::Hasher;
        let mut h = std::hash::DefaultHasher::new();
        for levels in &packed.levels {
            for level in levels {
                h.write(level);
            }
        }
        for channel in &packed.bricks.max {
            for &m in channel {
                h.write_u32(if m == 0.0 { 0 } else { m.to_bits() });
            }
        }
        h.finish()
    }

    fn median(mut v: Vec<Duration>) -> Duration {
        v.sort();
        if v.is_empty() {
            Duration::ZERO
        } else {
            v[v.len() / 2]
        }
    }

    fn ms(d: Duration) -> String {
        format!("{:.0}", d.as_secs_f64() * 1e3)
    }

    /// A row of the table: the build's wall time, each phase, and the share
    /// of the slice pass (the wall time before the mips) that went on decode,
    /// from the ratio of the per-thread sums.
    fn row(stack: &str, which: &str, runs: &[&Run]) -> String {
        let pick = |f: &dyn Fn(&Run) -> Duration| median(runs.iter().map(|r| f(r)).collect());
        let phase = |f: fn(&Phases) -> Duration| {
            pick(&|r| r.stats.phases.as_ref().map_or(Duration::ZERO, f))
        };
        let wall = pick(&|r| r.wall);
        let (decode, reduce) = (phase(|p| p.decode), phase(|p| p.reduce_encode));
        let finish = phase(|p| p.finish);
        let pass = wall.saturating_sub(finish);
        let share = decode.as_secs_f64() / (decode + reduce).as_secs_f64().max(1e-9);
        format!(
            "| {stack} | {which} ({}) | {} | {} | {} | {} | {} | {:.0}% / {:.0}% |",
            runs.len(),
            ms(wall),
            ms(decode),
            ms(reduce),
            ms(finish),
            ms(pass),
            share * 100.0,
            (1.0 - share) * 100.0,
        )
    }

    /// A row of the second table: how long the view takes to have a picture
    /// to show, and the full volume.
    fn picture_row(stack: &str, which: &str, runs: &[&Run]) -> String {
        let pick = |f: &dyn Fn(&Run) -> Duration| median(runs.iter().map(|r| f(r)).collect());
        let preview = |r: &Run| r.preview.as_ref().map(|p| p.0);
        let first = pick(&|r| preview(r).unwrap_or(r.wall));
        let full = pick(&|r| preview(r).unwrap_or(Duration::ZERO) + r.wall);
        let built = runs.iter().any(|r| r.preview.is_some());
        format!(
            "| {stack} | {which} ({}) | {} | {} | {} | {} |",
            runs.len(),
            ms(first),
            ms(full),
            if built {
                ms(pick(&|r| preview(r).unwrap_or(Duration::ZERO)))
            } else {
                "none".to_string()
            },
            ms(pick(&|r| r.wall)),
        )
    }

    pub(super) fn main() {
        let args = args();
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        println!(
            "volume bench: {threads} threads, budget {} MiB, {:?}, screen {:?}, {} round(s)",
            args.budget >> 20,
            args.caps,
            args.screen,
            args.rounds
        );
        let mut table = vec![
            "| stack | builds | wall ms | decode ms (Σ threads) | reduce+encode ms (Σ threads) \
             | finish ms (mips + merge) | slice pass ms | slice pass: decode / reduce+encode |"
                .to_string(),
            "|---|---|---|---|---|---|---|---|".to_string(),
        ];
        let mut pictures = vec![
            "| stack | builds | first picture ms | full volume ms | preview ms | full build ms |"
                .to_string(),
            "|---|---|---|---|---|---|".to_string(),
        ];
        let mut shapes = Vec::new();
        for stack in stacks(&args) {
            let path = args.dir.join(format!(
                "fasttiff-volume-bench-{}-{}.tif",
                std::process::id(),
                stack.name
            ));
            let started = Instant::now();
            let written = write(&stack, &path);
            let removed = Removed(path.clone());
            if let Err(e) = written {
                eprintln!("{}: could not write {}: {e:#}", stack.name, path.display());
                continue;
            }
            let write_time = started.elapsed();
            let file_bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
            let started = Instant::now();
            let doc = match Document::open(path.clone(), false) {
                Ok(doc) => doc,
                Err(e) => {
                    eprintln!("{}: could not open: {e:#}", stack.name);
                    continue;
                }
            };
            let open_time = started.elapsed();
            let mut runs: Vec<Run> = Vec::new();
            let mut layout: Option<VolumeLayout> = None;
            let mut preview_layout: Option<VolumeLayout> = None;
            for _ in 0..args.rounds {
                for time in stack.times() {
                    let started = Instant::now();
                    let preview = build_preview(
                        &doc,
                        args.caps,
                        args.budget,
                        time,
                        args.screen,
                        args.preview_from,
                    )
                    .map(|built| {
                        let wall = started.elapsed();
                        preview_layout.get_or_insert_with(|| built.packed.layout.clone());
                        (wall, built.stats)
                    });
                    let started = Instant::now();
                    let built = build_volume(
                        &doc,
                        args.caps,
                        args.budget,
                        time,
                        args.screen,
                        args.preview_from,
                    )
                    .expect("a volume");
                    let wall = started.elapsed();
                    let BuiltVolume { packed, stats } = built;
                    let digest = args.digest.then(|| digest(&packed));
                    // The shape is all that is kept of a volume, and only
                    // the first's: every build of a stack is the same size.
                    layout.get_or_insert_with(|| packed.layout.clone());
                    drop(packed);
                    runs.push(Run {
                        wall,
                        stats,
                        digest,
                        preview,
                    });
                }
            }
            // The mapping goes before the file can.
            drop(doc);
            drop(removed);
            let first = &runs[0];
            let layout = layout.expect("a build per round");
            let stats = &first.stats;
            println!(
                "{}: {:.0} MiB of samples, {:.0} MiB on disk (written in {} ms, opened in {} ms); \
                 volume {:?} of {} channel(s) as {:?}, {:.0} MiB packed; \
                 a build: {} IFD reads, {:.0} MiB decoded, {:.0} MiB borrowed",
                stack.name,
                stack.source_bytes() as f64 / MIB,
                file_bytes as f64 / MIB,
                ms(write_time),
                ms(open_time),
                layout.dims,
                layout.channels,
                layout.format,
                layout.total_bytes() as f64 / MIB,
                stats.ifd_reads,
                stats.bytes_decoded as f64 / MIB,
                stats.bytes_borrowed as f64 / MIB,
            );
            shapes.push(format!(
                "{}: {} x {} x {} (x {} t, {} ch), {:?}, {:?} -> {:?}, {:.0} MiB packed",
                stack.name,
                stack.w,
                stack.h,
                stack.z,
                stack.t,
                stack.c,
                stack.ty,
                stack.compression,
                layout.dims,
                layout.total_bytes() as f64 / MIB
            ));
            if args.digest {
                // A round builds every timepoint of a 4D stack, each its own
                // volume: each build is held to the first round's build of
                // its timepoint, and the first round's are hashed together.
                let per_round = stack.times().len();
                let differ = (0..runs.len())
                    .filter(|&i| runs[i].digest != runs[i % per_round].digest)
                    .count();
                let mut h = std::hash::DefaultHasher::new();
                for run in &runs[..per_round] {
                    std::hash::Hasher::write_u64(&mut h, run.digest.unwrap_or(0));
                }
                println!(
                    "{}: digest {:016x}{}",
                    stack.name,
                    std::hash::Hasher::finish(&h),
                    if differ == 0 {
                        String::new()
                    } else {
                        format!(" ({differ} of {} builds differ)", runs.len())
                    }
                );
            }
            if let (Some(p), Some((_, preview))) = (&preview_layout, &first.preview) {
                println!(
                    "{}: preview {:?}, {:.0} MiB packed; its build: {} IFD reads, \
                     {:.0} MiB decoded, {:.0} MiB borrowed",
                    stack.name,
                    p.dims,
                    p.total_bytes() as f64 / MIB,
                    preview.ifd_reads,
                    preview.bytes_decoded as f64 / MIB,
                    preview.bytes_borrowed as f64 / MIB,
                );
            }
            table.push(row(stack.name, "first", &[first]));
            let again: Vec<&Run> = runs.iter().skip(1).collect();
            if !again.is_empty() {
                table.push(row(stack.name, "again, median", &again));
            }
            pictures.push(picture_row(stack.name, "first", &[first]));
            if !again.is_empty() {
                pictures.push(picture_row(stack.name, "again, median", &again));
            }
        }
        println!();
        for line in shapes {
            println!("{line}");
        }
        println!();
        for line in table {
            println!("{line}");
        }
        println!();
        for line in pictures {
            println!("{line}");
        }
        println!();
        println!(
            "first picture: the preview's build where there is one, else the volume's; \
             full volume: the two together, as the view's worker builds them one after \
             the other."
        );
        println!(
            "decode times only the planes decoded. A stack's borrowed planes (\"MiB \
             borrowed\" above) are read off the file as they are encoded: their reads \
             are in reduce+encode."
        );
    }
}
