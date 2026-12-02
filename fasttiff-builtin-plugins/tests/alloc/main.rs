//! What a tool that moves samples allocates: one buffer for the plane it
//! reads and one for what it cuts from it, at the first plane, and nothing
//! plane-sized after, however many planes it moves.
//!
//! A test binary of its own because it replaces the global allocator with
//! one that counts, which would count every other suite's allocations too.
//! The tests take a lock so that only one of them counts at a time.
//!
//! Crop used to read each plane as `f32` and cut the rectangle into a fresh
//! `Vec` for every plane; the slice tools read `f32` into a buffer they kept
//! and narrowed it into another. Now each reads a plane in the stack's own
//! type into a buffer kept for the run, and Crop cuts it into a second one.
#![cfg(feature = "plugin-image-tools")]

use fast_tiff_viewer::plugins::Registry;
use fasttiff_builtin_plugins as builtin;
use fasttiff_plugin_api::{
    HostContext, ImageInfo, ImageSpec, Lut, NativeMut, ParamValue, Params, PixelType, Plane,
    PlaneRef, Plugin, PluginError, Roi, Shape, StackInfo, ViewParams, VolumeMode, VolumeView,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

/// Counts allocations of at least [`AT_LEAST`] bytes.
struct Counting;

static AT_LEAST: AtomicUsize = AtomicUsize::new(usize::MAX);
static COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call is passed on to `System` unchanged; counting reads and
// bumps two atomics and allocates nothing.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= AT_LEAST.load(Ordering::Relaxed) {
            COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: the caller's contract for `alloc`, passed on.
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= AT_LEAST.load(Ordering::Relaxed) {
            COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: the caller's contract for `alloc_zeroed`, passed on.
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size >= AT_LEAST.load(Ordering::Relaxed) {
            COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: the caller's contract for `realloc`, passed on.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract for `dealloc`, passed on.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// A 512 x 512 plane of `u16`: 512 KiB.
const SIDE: u32 = 512;
/// What counts as plane-sized: half of the quarter of a plane Crop keeps.
const PLANE_SIZED: usize = (SIDE as usize / 2) * (SIDE as usize / 2);

/// A host that streams: a 16-bit movie of `frames` frames it makes up as it
/// is read, into the plugin's buffer, and whose result goes nowhere — so
/// whatever is allocated is the plugin's, or the boundary's.
struct Sink {
    info: ImageInfo,
    view: ViewParams,
    stack: StackInfo,
    selection: Vec<Roi>,
    sum: u64,
}

impl Sink {
    fn new(frames: usize) -> Self {
        Sink {
            info: ImageInfo {
                width: SIDE,
                height: SIDE,
                channels: 1,
                slices: 1,
                frames,
                samples_per_pixel: 1,
                pixel_type: PixelType::U16,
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
            stack: StackInfo {
                name: "movie.tif".into(),
                ..StackInfo::default()
            },
            selection: vec![Roi {
                shape: Shape::Rect,
                x: SIDE / 4,
                y: SIDE / 4,
                w: SIDE / 2,
                h: SIDE / 2,
            }],
            sum: 0,
        }
    }
}

impl HostContext for Sink {
    fn image(&self) -> ImageInfo {
        self.info
    }
    fn view(&self) -> &ViewParams {
        &self.view
    }
    fn stack_info(&self) -> &StackInfo {
        &self.stack
    }
    fn selection(&self) -> fasttiff_plugin_api::Selection<'_> {
        &self.selection
    }
    fn read_plane_u16_into(&mut self, p: Plane, out: &mut [u16]) -> Result<(), PluginError> {
        for (i, v) in out.iter_mut().enumerate() {
            *v = (i as u16).wrapping_mul(31) ^ p.t as u16;
        }
        Ok(())
    }
    fn read_plane_f32_into(&mut self, p: Plane, out: &mut [f32]) -> Result<(), PluginError> {
        for (i, v) in out.iter_mut().enumerate() {
            *v = ((i as u16).wrapping_mul(31) ^ p.t as u16) as f32;
        }
        Ok(())
    }
    fn read_plane_native(&mut self, p: Plane, out: NativeMut<'_>) -> Result<(), PluginError> {
        out.fits(&self.info, p)?;
        match out {
            NativeMut::U16(o) => self.read_plane_u16_into(p, o),
            _ => unreachable!("`fits` checked the lane"),
        }
    }
    fn progress(&mut self, _fraction: f32) -> bool {
        true
    }
    fn log(&mut self, _message: &str) {}
    fn streams_results(&self) -> bool {
        true
    }
    fn begin_image(&mut self, _spec: &ImageSpec) -> Result<(), PluginError> {
        Ok(())
    }
    fn describe_image(&mut self, _spec: &ImageSpec) -> Result<(), PluginError> {
        Ok(())
    }
    fn push_plane(&mut self, plane: PlaneRef<'_>) -> Result<(), PluginError> {
        if let PlaneRef::U16(s) = plane {
            self.sum += s[s.len() / 2] as u64;
        }
        Ok(())
    }
    fn set_result_luts(&mut self, _luts: Vec<Lut>) -> Result<(), PluginError> {
        Ok(())
    }
    fn finish_document(&mut self) -> Result<(), PluginError> {
        Ok(())
    }
}

/// Plane-sized allocations made by `run` on a movie of `frames` frames.
fn counted(frames: usize, run: impl FnOnce(&mut Sink)) -> usize {
    let mut host = Sink::new(frames);
    AT_LEAST.store(PLANE_SIZED, Ordering::Relaxed);
    COUNT.store(0, Ordering::Relaxed);
    run(&mut host);
    AT_LEAST.store(usize::MAX, Ordering::Relaxed);
    assert!(host.sum > 0, "nothing pushed");
    COUNT.load(Ordering::Relaxed)
}

/// Keep every frame, as Slice Keeper's dialog does untouched.
fn keep_all(frames: usize) -> Params {
    let mut p = Params::new();
    p.set("axis", ParamValue::Choice(0));
    p.set("first", ParamValue::Int(1));
    p.set("last", ParamValue::Int(frames as i64));
    p.set("increment", ParamValue::Int(1));
    p
}

/// Cropping 100 planes allocates what cropping 10 does: the plane buffer
/// and the cut buffer, once each. So does keeping slices, with the one
/// buffer it reads into.
#[test]
fn moving_a_hundred_planes_allocates_no_plane_after_the_first() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
    let crop = |frames| {
        counted(frames, |h| {
            builtin::Crop.run(h, &Params::new()).unwrap();
        })
    };
    assert_eq!(crop(10), 2, "crop: the plane and the cut, once each");
    assert_eq!(crop(100), 2, "crop: still the plane and the cut");

    let keep = |frames| {
        counted(frames, |h| {
            builtin::SliceKeeper.run(h, &keep_all(frames)).unwrap();
        })
    };
    assert_eq!(keep(10), 1, "keep: the plane, once");
    assert_eq!(keep(100), 1, "keep: still the plane, once");
}

/// The same through the C boundary, as the app runs them: whatever the
/// boundary allocates, it allocates once a run, not once a plane.
#[test]
fn across_the_boundary_too() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
    let mut reg = Registry::new(builtin::register);
    let crop = reg.find("dev.fasttiff.crop").unwrap();
    let keeper = reg.find("dev.fasttiff.stacktools.keeper").unwrap();
    let mut run = |index: usize, frames: usize, params: Params| {
        counted(frames, |h| {
            reg.get_mut(index).unwrap().plugin.run(h, &params).unwrap();
        })
    };
    let (ten, hundred) = (run(crop, 10, Params::new()), run(crop, 100, Params::new()));
    assert_eq!(ten, hundred, "crop: a plane-sized allocation per plane");
    assert!(ten <= 2, "crop: {ten} plane-sized allocations");
    let (ten, hundred) = (
        run(keeper, 10, keep_all(10)),
        run(keeper, 100, keep_all(100)),
    );
    assert_eq!(ten, hundred, "keep: a plane-sized allocation per plane");
    assert!(ten <= 1, "keep: {ten} plane-sized allocations");
}
