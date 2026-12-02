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
            pixel_type: PixelType::F32,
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
        self.read(p, out, f32::to_bits, |v| v as f32)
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
