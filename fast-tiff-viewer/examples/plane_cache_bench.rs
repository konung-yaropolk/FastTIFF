//! What the plane cache saves, and what it costs: scrubbing back and forth
//! over frames of a compressed stack, and playing one round and round.
//!
//! Run it release, one measurement a process, so that each starts with the
//! memory it would have on opening the file:
//!
//! ```text
//! cargo run --release -p fast-tiff-viewer --example plane_cache_bench -- write stack.tif 200
//! cargo run --release -p fast-tiff-viewer --example plane_cache_bench -- scrub stack.tif 30 6
//! cargo run --release -p fast-tiff-viewer --example plane_cache_bench -- play loop.tif 30 3
//! cargo run --release -p fast-tiff-viewer --example plane_cache_bench -- play stack.tif 150 1 threaded
//! ```
//!
//! `write PATH FRAMES [SIDE]` writes a synthetic stack: `FRAMES` planes of
//! `SIDE` x `SIDE` (2048 unless given) unsigned 16-bit samples, LZW
//! compressed with the horizontal predictor, of a smooth background, bright
//! blobs drifting from frame to frame, and eight bits of noise: to about
//! three quarters of its samples, as a fluorescence recording compresses.
//!
//! `scrub PATH SPAN SWEEPS` opens it as the viewer opens a file, and shows
//! frames `0..SPAN` forward, back, forward again, `SWEEPS` sweeps in all,
//! one frame a sync as a scrubber dragged over them would: each sync's time
//! is the time to show its frame. The first sweep is every frame shown for
//! the first time; the rest are what the plane cache is for.
//!
//! `play PATH FPS LOOPS` plays the stack at `FPS` round and round, the
//! viewer's clock ticked and the view synced as the frontend does, and a
//! sync after the last waiting out the frame's interval, as a frontend that
//! asks for a repaint at `1 / FPS` does. Each loop reports the frames shown
//! a second, the CPU the process spent a second (100% is one core), the
//! read-ahead worker's decode and the parallel decode's included, the page
//! faults it took, and the mean demand: how many frames each render was
//! asked to move on, which is 1 while playback keeps up. A rate past what
//! the machine decodes at is playback behind, where the decode is all a
//! frame waits for.
//!
//! Both take a last, optional `auto`, `serial` or `threaded`: the decode
//! mode (`DecodeMode`), `auto` unless given.
//!
//! Every run ends with the plane cache's hits and misses (`n/a` before
//! there was a plane cache), the process's high-water marks of working set
//! and of private memory and its page faults (Windows only), and the memory
//! budget the caches share, which is what the app sets: a quarter of the
//! memory free.
//!
//! The renderer is a stand-in that copies each plane uploaded into a
//! staging buffer, as a GPU backend's queue does; no GPU is touched.

#[cfg(feature = "mmap")]
fn main() {
    bench::main();
}

#[cfg(not(feature = "mmap"))]
fn main() {
    eprintln!("plane_cache_bench opens its stacks as files: build it with the `mmap` feature");
}

#[cfg(feature = "mmap")]
mod bench {
    use fast_tiff_viewer::fast_tiff_lib::{Compression, SampleType, TiffWriter, WriterOptions};
    use fast_tiff_viewer::scivis_render::budget::{Class, GpuLedger, Lease};
    use fast_tiff_viewer::scivis_render::pack::PackedVolume;
    use fast_tiff_viewer::scivis_render::{
        ChannelUniform, VolumeCaps, VolumeImage, VolumeInterp, VolumeParams, VolumeUploadError,
    };
    use fast_tiff_viewer::{
        ChannelKind, DecodeMode, FrameInputs, ImageRenderer, Lut, Viewer, VolumeRenderer,
    };
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    const MIB: f64 = (1u64 << 20) as f64;

    const HELP: &str = "\
plane_cache_bench write PATH FRAMES [SIDE]
plane_cache_bench scrub PATH SPAN SWEEPS [auto|serial|threaded]
plane_cache_bench play PATH FPS LOOPS [auto|serial|threaded]";

    pub(super) fn main() {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let arg = |i: usize| -> &str {
            args.get(i).map(String::as_str).unwrap_or_else(|| {
                eprintln!("{HELP}");
                std::process::exit(2)
            })
        };
        let number = |i: usize| -> u64 {
            arg(i).parse().unwrap_or_else(|_| {
                eprintln!("{HELP}");
                std::process::exit(2)
            })
        };
        let path = PathBuf::from(arg(1));
        let mode = || match args.get(4).map(String::as_str) {
            None | Some("auto") => DecodeMode::Auto,
            Some("serial") => DecodeMode::Serial,
            Some("threaded") => DecodeMode::Threaded,
            Some(_) => {
                eprintln!("{HELP}");
                std::process::exit(2)
            }
        };
        match arg(0) {
            "write" => {
                let side = args.get(3).map_or(2048, |_| number(3) as u32);
                write(&path, number(2) as usize, side);
            }
            "scrub" => scrub(path, number(2) as usize, number(3) as usize, mode()),
            "play" => play(path, number(2) as f32, number(3) as usize, mode()),
            _ => {
                eprintln!("{HELP}");
                std::process::exit(2)
            }
        }
    }

    /// Write the synthetic stack; see the module docs.
    fn write(path: &std::path::Path, frames: usize, side: u32) {
        let n = side as usize * side as usize;
        let s = side as f32;
        // The background: a slow ramp and a vignette, about a fifth of the
        // range, as the autofluorescence of a slice is.
        let background: Vec<f32> = (0..n)
            .map(|i| {
                let (x, y) = (
                    (i % side as usize) as f32 / s,
                    (i / side as usize) as f32 / s,
                );
                let r2 = (x - 0.5).powi(2) + (y - 0.5).powi(2);
                6000.0 + 4000.0 * x + 3000.0 * (1.0 - 2.0 * r2)
            })
            .collect();
        let opts = WriterOptions::new(side, side, SampleType::U16)
            .compression(Compression::Lzw)
            .predictor(true);
        let file = std::io::BufWriter::new(std::fs::File::create(path).expect("create"));
        let mut w = TiffWriter::new(file, opts).expect("writer");
        let mut seed = 0x9e37_79b9_u32;
        let mut plane = vec![0u16; n];
        let start = Instant::now();
        for f in 0..frames {
            // Forty blobs, each drifting a little from frame to frame.
            let t = f as f32 * 0.02;
            let blobs: Vec<(f32, f32, f32)> = (0..40)
                .map(|b| {
                    let b = b as f32;
                    let cx = (0.5 + 0.4 * (b * 1.7 + t).sin()) * s;
                    let cy = (0.5 + 0.4 * (b * 2.3 + t * 0.7).cos()) * s;
                    (cx, cy, 20000.0 + 1000.0 * b % 30000.0)
                })
                .collect();
            for (i, px) in plane.iter_mut().enumerate() {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let noise = (seed & 0xff) as f32;
                *px = (background[i] + noise) as u16;
            }
            for &(cx, cy, peak) in &blobs {
                let r = 24.0;
                let (x0, x1) = (
                    (cx - 3.0 * r).max(0.0) as u32,
                    (cx + 3.0 * r).min(s - 1.0) as u32,
                );
                let (y0, y1) = (
                    (cy - 3.0 * r).max(0.0) as u32,
                    (cy + 3.0 * r).min(s - 1.0) as u32,
                );
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        let d2 = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)) / (r * r);
                        let i = y as usize * side as usize + x as usize;
                        let v = plane[i] as f32 + peak * (-d2).exp();
                        plane[i] = v.min(65535.0) as u16;
                    }
                }
            }
            w.write_frame_u16(&plane).expect("frame");
        }
        w.finish().expect("finish");
        let bytes = std::fs::metadata(path).map_or(0, |m| m.len());
        println!(
            "wrote {} ({frames} frames of {side} x {side}, {:.0} MiB, {:.0}% of the samples) in {:.1} s",
            path.display(),
            bytes as f64 / MIB,
            100.0 * bytes as f64 / (frames * n * 2) as f64,
            start.elapsed().as_secs_f64()
        );
    }

    /// The memory budget the app sets on a desktop: a quarter of what is
    /// free, at least 512 MiB, and a GiB where that cannot be found out.
    fn app_budget() -> u64 {
        fast_tiff_viewer::available_memory().map_or(1 << 30, |free| (free / 4).max(512 << 20))
    }

    /// A viewer with `path` open under the app's budget, decoding as `mode`
    /// says, its first frame shown.
    fn opened(path: PathBuf, r: &mut Staging, mode: DecodeMode) -> Viewer {
        let mut viewer = Viewer::new();
        viewer.set_memory_budget(app_budget());
        viewer.decode_mode = mode;
        viewer.open(path).expect("opens");
        viewer.sync(r, &FrameInputs::default());
        viewer
    }

    fn scrub(path: PathBuf, span: usize, sweeps: usize, mode: DecodeMode) {
        let mut r = Staging::new();
        let mut viewer = opened(path, &mut r, mode);
        let inputs = FrameInputs::default();
        let frames = viewer.document().expect("open").frame_count();
        let span = span.min(frames).max(2);
        let mut first = Vec::new();
        let mut again = Vec::new();
        let cpu = cpu_time();
        let faults = page_faults();
        let mut first_faults = None;
        let wall = Instant::now();
        for sweep in 0..sweeps {
            let order: Vec<usize> = match sweep % 2 {
                0 => (1..span).collect(),
                _ => (0..span - 1).rev().collect(),
            };
            for t in order {
                let start = Instant::now();
                viewer.document_mut().expect("open").set_frame(t);
                viewer.sync(&mut r, &inputs);
                let ms = start.elapsed().as_secs_f64() * 1e3;
                if sweep == 0 { &mut first } else { &mut again }.push(ms);
            }
            if sweep == 0 {
                first_faults = page_faults().zip(faults).map(|(b, a)| b.saturating_sub(a));
            }
        }
        let wall = wall.elapsed();
        let cpu = cpu_time().zip(cpu).map(|(b, a)| b.saturating_sub(a));
        let faults = page_faults().zip(faults).map(|(b, a)| b.saturating_sub(a));
        let all: Vec<f64> = first.iter().chain(&again).copied().collect();
        println!(
            "scrub span={span} sweeps={sweeps} {mode:?}: ms/frame median {:.2} mean {:.2}; first sweep median {:.2} mean {:.2}; later sweeps median {:.2} mean {:.2}; cpu {}; page faults {} (first sweep {})",
            median(&all),
            mean(&all),
            median(&first),
            mean(&first),
            median(&again),
            mean(&again),
            percent(cpu, wall),
            count(faults),
            count(first_faults),
        );
        report(&viewer);
    }

    fn play(path: PathBuf, fps: f32, loops: usize, mode: DecodeMode) {
        let mut r = Staging::new();
        let mut viewer = opened(path, &mut r, mode);
        let inputs = FrameInputs::default();
        viewer.playback.set_fps(fps as f64);
        viewer.playback.play();
        let interval = Duration::from_secs_f64(1.0 / fps as f64);
        let clock = Instant::now();
        let mut done = 0;
        let mut last = viewer.document().expect("open").frame();
        let (mut shown, mut loop_start, mut loop_cpu) = (0usize, clock.elapsed(), cpu_time());
        let mut loop_faults = page_faults();
        // The demand of each render: the frames the time since the last
        // asked it to move on.
        let (mut demand, mut renders, mut ticked) = (0.0, 0usize, None::<f64>);
        while done < loops {
            let tick = Instant::now();
            let now = clock.elapsed().as_secs_f64();
            viewer.tick_playback(now);
            if let Some(then) = ticked.replace(now) {
                demand += (now - then) * fps as f64;
                renders += 1;
            }
            let frame = viewer.document().expect("open").frame();
            if frame < last {
                // Round again: the loop just ended.
                let wall = clock.elapsed() - loop_start;
                let cpu = cpu_time().zip(loop_cpu).map(|(b, a)| b.saturating_sub(a));
                let faults = page_faults()
                    .zip(loop_faults)
                    .map(|(b, a)| b.saturating_sub(a));
                done += 1;
                println!(
                    "play fps={fps} {mode:?} loop {done}: {shown} frames in {:.2} s, {:.1} frames/s, cpu {}, page faults {}, demand {:.2}",
                    wall.as_secs_f64(),
                    shown as f64 / wall.as_secs_f64(),
                    percent(cpu, wall),
                    count(faults),
                    demand / renders.max(1) as f64,
                );
                (shown, loop_start, loop_cpu) = (0, clock.elapsed(), cpu_time());
                (loop_faults, demand, renders) = (page_faults(), 0.0, 0);
            }
            if frame != last {
                shown += 1;
                last = frame;
            }
            viewer.sync(&mut r, &inputs);
            if let Some(rest) = interval.checked_sub(tick.elapsed()) {
                std::thread::sleep(rest);
            }
        }
        report(&viewer);
    }

    /// The plane cache's use, the process's high-water marks, and the budget.
    fn report(viewer: &Viewer) {
        match cache_stats(viewer) {
            Some((hits, misses, kept, evicted, declined)) => println!(
                "plane cache: {hits} hits, {misses} misses ({:.0}% hit), {kept} kept, {evicted} let go of, {declined} declined",
                100.0 * hits as f64 / (hits + misses).max(1) as f64
            ),
            None => println!("plane cache: n/a"),
        }
        let budget = viewer.memory_budget();
        let accounts: Vec<String> = budget
            .report()
            .iter()
            .map(|a| {
                format!(
                    "{} {:.0}/{:.0} MiB",
                    a.name,
                    a.used as f64 / MIB,
                    a.limit as f64 / MIB
                )
            })
            .collect();
        println!(
            "budget {:.0} MiB: {}",
            budget.total() as f64 / MIB,
            accounts.join(", ")
        );
        match peak_memory() {
            Some((working, private)) => println!(
                "peak working set {:.0} MiB, peak private {:.0} MiB",
                working as f64 / MIB,
                private as f64 / MIB
            ),
            None => println!("peak memory: n/a"),
        }
    }

    /// The plane cache's hits, misses, planes kept, let go of and not kept
    /// for playback behind.
    fn cache_stats(viewer: &Viewer) -> Option<(u64, u64, u64, u64, u64)> {
        let s = fast_tiff_viewer::testing::plane_cache_stats(viewer)?;
        Some((s.hits, s.misses, s.kept, s.evicted, s.declined))
    }

    fn count(n: Option<u64>) -> String {
        n.map_or_else(|| "n/a".into(), |n| n.to_string())
    }

    fn median(v: &[f64]) -> f64 {
        if v.is_empty() {
            return f64::NAN;
        }
        let mut v = v.to_vec();
        v.sort_by(f64::total_cmp);
        let mid = v.len() / 2;
        match v.len() % 2 {
            0 => (v[mid - 1] + v[mid]) / 2.0,
            _ => v[mid],
        }
    }

    fn mean(v: &[f64]) -> f64 {
        v.iter().sum::<f64>() / v.len().max(1) as f64
    }

    fn percent(cpu: Option<Duration>, wall: Duration) -> String {
        match cpu {
            Some(cpu) => format!("{:.0}%", 100.0 * cpu.as_secs_f64() / wall.as_secs_f64()),
            None => "n/a".into(),
        }
    }

    #[cfg(windows)]
    mod win {
        #[repr(C)]
        #[derive(Default)]
        pub(super) struct FileTime {
            low: u32,
            high: u32,
        }

        impl FileTime {
            /// In hundreds of nanoseconds.
            pub(super) fn ticks(&self) -> u64 {
                (u64::from(self.high) << 32) | u64::from(self.low)
            }
        }

        #[repr(C)]
        #[derive(Default)]
        pub(super) struct MemoryCounters {
            pub(super) cb: u32,
            pub(super) page_faults: u32,
            pub(super) peak_working_set: usize,
            pub(super) working_set: usize,
            pub(super) quota_peak_paged_pool: usize,
            pub(super) quota_paged_pool: usize,
            pub(super) quota_peak_non_paged_pool: usize,
            pub(super) quota_non_paged_pool: usize,
            pub(super) pagefile: usize,
            pub(super) peak_pagefile: usize,
        }

        #[link(name = "kernel32")]
        extern "system" {
            pub(super) fn GetCurrentProcess() -> isize;
            pub(super) fn GetProcessTimes(
                process: isize,
                creation: *mut FileTime,
                exit: *mut FileTime,
                kernel: *mut FileTime,
                user: *mut FileTime,
            ) -> i32;
            pub(super) fn K32GetProcessMemoryInfo(
                process: isize,
                counters: *mut MemoryCounters,
                cb: u32,
            ) -> i32;
        }
    }

    /// The CPU time the process has spent, on every thread.
    #[cfg(windows)]
    fn cpu_time() -> Option<Duration> {
        let (mut c, mut e, mut k, mut u) = Default::default();
        // SAFETY: the pseudo-handle of this process, and four out-parameters
        // the call writes and nothing else holds.
        let ok = unsafe {
            win::GetProcessTimes(win::GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u)
        };
        let (k, u): (win::FileTime, win::FileTime) = (k, u);
        (ok != 0).then(|| Duration::from_nanos((k.ticks() + u.ticks()) * 100))
    }

    #[cfg(not(windows))]
    fn cpu_time() -> Option<Duration> {
        None
    }

    /// The process's peak working set and peak private bytes.
    #[cfg(windows)]
    fn peak_memory() -> Option<(u64, u64)> {
        let mut counters = win::MemoryCounters {
            cb: std::mem::size_of::<win::MemoryCounters>() as u32,
            ..Default::default()
        };
        // SAFETY: the pseudo-handle of this process, and a struct of the
        // size the call is told, which it fills.
        let ok = unsafe {
            win::K32GetProcessMemoryInfo(win::GetCurrentProcess(), &mut counters, counters.cb)
        };
        (ok != 0).then_some((
            counters.peak_working_set as u64,
            counters.peak_pagefile as u64,
        ))
    }

    #[cfg(not(windows))]
    fn peak_memory() -> Option<(u64, u64)> {
        None
    }

    /// The page faults the process has taken, soft ones included: what a
    /// fresh buffer costs, page by page, as it is first written.
    #[cfg(windows)]
    fn page_faults() -> Option<u64> {
        let mut counters = win::MemoryCounters {
            cb: std::mem::size_of::<win::MemoryCounters>() as u32,
            ..Default::default()
        };
        // SAFETY: as in `peak_memory`.
        let ok = unsafe {
            win::K32GetProcessMemoryInfo(win::GetCurrentProcess(), &mut counters, counters.cb)
        };
        (ok != 0).then_some(u64::from(counters.page_faults))
    }

    #[cfg(not(windows))]
    fn page_faults() -> Option<u64> {
        None
    }

    /// A renderer that keeps nothing but a staging buffer per channel, as a
    /// GPU backend's queue does: an upload is a copy into it.
    struct Staging {
        planes: Vec<Vec<u8>>,
        ledger: Arc<GpuLedger>,
        frame: Lease,
    }

    impl Staging {
        fn new() -> Self {
            let ledger = Arc::new(GpuLedger::default());
            Staging {
                planes: Vec::new(),
                frame: ledger.lease(Class::Frame2d, 0),
                ledger,
            }
        }

        fn upload(&mut self, channel: usize, bytes: &[u8]) {
            if self.planes.len() <= channel {
                self.planes.resize_with(channel + 1, Vec::new);
            }
            let plane = &mut self.planes[channel];
            plane.resize(bytes.len(), 0);
            plane.copy_from_slice(bytes);
        }
    }

    impl ImageRenderer for Staging {
        fn max_2d_texture_size(&self) -> u32 {
            16384
        }
        fn ensure_size(&mut self, width: u32, height: u32, kinds: &[ChannelKind]) {
            let per_texel: usize = kinds.iter().map(|k| k.bytes_per_sample()).sum();
            self.frame
                .resize(width as u64 * height as u64 * per_texel as u64);
        }
        fn upload_channel_u8(&mut self, channel: usize, _: u32, _: u32, samples: &[u8]) {
            self.upload(channel, samples);
        }
        fn upload_channel_u16(&mut self, channel: usize, _: u32, _: u32, samples: &[u16]) {
            self.upload(channel, bytemuck::cast_slice(samples));
        }
        fn upload_channel_f32(&mut self, channel: usize, _: u32, _: u32, samples: &[f32]) {
            self.upload(channel, bytemuck::cast_slice(samples));
        }
        fn upload_lut(&mut self, _: usize, _: &Lut) {}
        fn set_params(&mut self, _: &[ChannelUniform], _: u32, _: [f32; 2], _: [f32; 2]) {}
        fn gpu_ledger(&self) -> &Arc<GpuLedger> {
            &self.ledger
        }
        fn gpu_headroom(&self) -> Option<u64> {
            None
        }
    }

    impl VolumeRenderer for Staging {
        fn volume_caps(&self) -> VolumeCaps {
            VolumeCaps {
                max_3d_size: 2048,
                unorm16: true,
                float32: true,
                half_floats: false,
            }
        }
        fn upload_packed_volume(&mut self, _: &PackedVolume) -> Result<(), VolumeUploadError> {
            Ok(())
        }
        fn release_volume(&mut self) {}
        fn take_late_upload_error(&mut self) -> Option<(VolumeUploadError, usize)> {
            None
        }
        fn volume_pending(&mut self) -> bool {
            false
        }
        fn set_volume_interp(&mut self, _: VolumeInterp) {}
        fn set_volume_acceleration(&mut self, _: bool, _: bool) {}
        fn set_volume_target(&mut self, _: u32, _: u32, _: u32) {}
        fn set_volume_params(&mut self, _: VolumeParams) {}
        fn capture_volume(&mut self, _: u32, _: u32) -> Result<(), String> {
            Ok(())
        }
        fn take_volume_capture(&mut self) -> Option<Result<VolumeImage, String>> {
            None
        }
    }
}
