//! The uniform structs against the WGSL structs they are copied into.
//!
//! `CompositeParams` and its `ChannelParams` (shared with the glow backend, in
//! `uniforms`) and `VolParamsGpu` go to the GPU byte for byte
//! (`bytemuck::bytes_of`), into buffers the shaders read as `Params`,
//! `ChannelParams` and `VolParams`. Nothing but these tests ties the two
//! declarations together. A field added on one side only still compiles and
//! validates; then a buffer of the wrong size is fatal to wgpu at the first
//! draw, or one of the right size is read a field out of step. So each Rust
//! struct is compared with naga's layout of the shader's, field by field:
//! name, offset, size and type, and the size of the whole.

use super::*;
use crate::uniforms::ChannelParams;
use std::mem::{offset_of, size_of, size_of_val};

/// A type's shape, spelled alike for Rust and WGSL: scalars by name, vectors
/// and arrays both as `[element; n]` (the sizes and offsets tell the two
/// apart), structs by their WGSL name. Equal sizes and offsets say the bytes
/// line up; equal shapes say they are read as what they were written as —
/// a `u32` read as an `f32` is the same four bytes.
trait Shape {
    fn shape() -> String;
}

impl Shape for f32 {
    fn shape() -> String {
        "f32".into()
    }
}

impl Shape for u32 {
    fn shape() -> String {
        "u32".into()
    }
}

impl Shape for i32 {
    fn shape() -> String {
        "i32".into()
    }
}

impl<T: Shape, const N: usize> Shape for [T; N] {
    fn shape() -> String {
        format!("[{}; {N}]", T::shape())
    }
}

impl Shape for ChannelParams {
    fn shape() -> String {
        "ChannelParams".into()
    }
}

fn shape_of<T: Shape>(_: &T) -> String {
    T::shape()
}

/// One field of a struct: name, offset, size, shape.
type Field = (String, usize, usize, String);

/// The fields of the uniform struct `$ty`, in order. The pattern names every
/// field with no `..`, so a field added to the struct and not to the list
/// here is a compile error, not a field the test does not look at.
macro_rules! fields {
    ($ty:ident { $($field:ident),* $(,)? }) => {{
        let value: $ty = bytemuck::Zeroable::zeroed();
        let $ty { $($field: _),* } = value;
        vec![$((
            stringify!($field).to_string(),
            offset_of!($ty, $field),
            size_of_val(&value.$field),
            shape_of(&value.$field),
        )),*]
    }};
}

fn shape_in(module: &naga::Module, ty: naga::Handle<naga::Type>) -> String {
    let scalar = |s: &naga::Scalar| match (s.kind, s.width) {
        (naga::ScalarKind::Float, 4) => "f32".to_string(),
        (naga::ScalarKind::Uint, 4) => "u32".to_string(),
        (naga::ScalarKind::Sint, 4) => "i32".to_string(),
        other => format!("{other:?}"),
    };
    let t = &module.types[ty];
    match &t.inner {
        naga::TypeInner::Scalar(s) => scalar(s),
        naga::TypeInner::Vector { size, scalar: s } => format!("[{}; {}]", scalar(s), *size as u8),
        naga::TypeInner::Array {
            base,
            size: naga::ArraySize::Constant(n),
            ..
        } => format!("[{}; {n}]", shape_in(module, *base)),
        naga::TypeInner::Struct { .. } => t.name.clone().unwrap_or_default(),
        other => format!("{other:?}"),
    }
}

/// The struct `name` of the WGSL `src`, as naga lays it out: its size and its
/// members.
fn wgsl_struct(src: &str, name: &str) -> (usize, Vec<Field>) {
    let module =
        naga::front::wgsl::parse_str(src).expect("the shader parses (see tests/it/wgsl.rs)");
    let mut layouter = naga::proc::Layouter::default();
    layouter
        .update(module.to_ctx())
        .expect("the shader's types lay out");
    let (handle, ty) = module
        .types
        .iter()
        .find(|(_, t)| t.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("the shader has no struct `{name}`"));
    let naga::TypeInner::Struct { members, span } = &ty.inner else {
        panic!("`{name}` is not a struct");
    };
    assert_eq!(layouter[handle].size, *span);
    let fields = members
        .iter()
        .map(|m| {
            (
                m.name.clone().unwrap_or_default(),
                m.offset as usize,
                layouter[m.ty].size as usize,
                shape_in(&module, m.ty),
            )
        })
        .collect();
    (*span as usize, fields)
}

/// `rust` (the struct `rust_name`, `rust_size` bytes) is laid out exactly as
/// the shader's struct `wgsl_name` in `src`.
fn assert_same_layout(
    rust_name: &str,
    rust_size: usize,
    rust: Vec<Field>,
    src: &str,
    wgsl_name: &str,
) {
    let (wgsl_size, wgsl) = wgsl_struct(src, wgsl_name);
    let table = |fields: &[Field]| {
        fields
            .iter()
            .map(|(n, o, s, t)| format!("    {o:>4} +{s:<4} {n}: {t}"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert!(
        rust == wgsl && rust_size == wgsl_size,
        "`{rust_name}` ({rust_size} bytes) is not laid out as `{wgsl_name}` in the shader \
         ({wgsl_size} bytes): add, remove or reorder fields on both sides alike\n  \
         {rust_name}:\n{}\n  {wgsl_name}:\n{}",
        table(&rust),
        table(&wgsl),
    );
}

#[test]
fn composite_uniform_is_laid_out_as_the_shader_reads_it() {
    let src = crate::shaders::composite_wgsl();
    assert_same_layout(
        "ChannelParams",
        size_of::<ChannelParams>(),
        fields!(ChannelParams {
            min_max,
            enabled,
            is_float,
        }),
        &src,
        "ChannelParams",
    );
    assert_same_layout(
        "CompositeParams",
        size_of::<CompositeParams>(),
        fields!(CompositeParams {
            channels,
            uv_offset,
            uv_scale,
            num_channels,
            _pad0,
            _pad1,
            _pad2,
        }),
        &src,
        "Params",
    );
}

#[test]
fn volume_uniform_is_laid_out_as_the_shader_reads_it() {
    assert_same_layout(
        "VolParamsGpu",
        size_of::<VolParamsGpu>(),
        fields!(VolParamsGpu {
            channels,
            cam_eye,
            cam_forward,
            cam_right,
            cam_up,
            box_he,
            misc,
            gain,
            modes,
            accel,
        }),
        &crate::shaders::volume_wgsl(),
        "VolParams",
    );
}

// ------------------------------------------------- a volume beside the one drawn

/// The one wgpu device of this test process, made the first time it is
/// asked for (several side by side hang on some drivers): `None` without a
/// hardware adapter, where the tests that need one skip.
fn device() -> Option<&'static (wgpu::Device, wgpu::Queue)> {
    static DEVICE: std::sync::OnceLock<Option<(wgpu::Device, wgpu::Queue)>> =
        std::sync::OnceLock::new();
    DEVICE
        .get_or_init(|| {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::PRIMARY,
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            });
            let adapter =
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    ..Default::default()
                }))
                .ok()?;
            if adapter.get_info().device_type == wgpu::DeviceType::Cpu {
                return None;
            }
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("scivis-render unit tests"),
                required_features: optional_features(&adapter),
                ..Default::default()
            }))
            .ok()
        })
        .as_ref()
}

/// A one-channel 8-bit volume of `dims`, every voxel 0, finished.
fn zeroed(dims: (u32, u32, u32)) -> Arc<PackedVolume> {
    let mut volume =
        PackedVolume::new(crate::pack::VolumeLayout::new(dims, 1, TexelFormat::Unorm8));
    volume.finish();
    Arc::new(volume)
}

/// A volume written beside the one drawn ([`Meanwhile::Previous`]) takes
/// its place only once the device has said there was room for its
/// textures, which WebGPU says late: until then the one drawn stays drawn
/// and the upload is not done, rather than leaving nothing to draw while
/// the answer comes. Both volumes' textures are counted meanwhile. A
/// refusal ends both, as running out of memory does. Natively the answer
/// is in at once; here it is made to wait, as WebGPU's does.
#[test]
fn a_volume_written_beside_the_one_drawn_waits_for_the_devices_answer() {
    let Some((device, queue)) = device() else {
        return;
    };
    let coarse = zeroed((16, 16, 4));
    let full = zeroed((16, 16, 32));
    let (coarse_bytes, full_bytes) = (
        coarse.layout.total_bytes() as u64,
        full.layout.total_bytes() as u64,
    );
    for room in [true, false] {
        let mut r = ImageRenderResources::new(
            device.clone(),
            queue.clone(),
            wgpu::TextureFormat::Rgba8Unorm,
        );
        r.upload_packed_volume(&coarse).expect("it fits");
        assert!(r.volume_drawable());
        let first = r.upload_packed_volume_sliced(&full, 1, Meanwhile::Previous);
        assert_eq!(first.expect("it fits"), UploadProgress::More);
        assert_eq!(r.ledger.used(Class::Volume), coarse_bytes + full_bytes);
        // No answer yet about the new textures, as WebGPU leaves it.
        let answer = LateCheck::default();
        let staged = r.upload.as_mut().and_then(|up| up.staged.as_mut());
        staged.expect("written beside").checks[0] = Some(answer.clone());
        let written = r.upload_packed_volume_sliced(&full, u64::MAX, Meanwhile::Previous);
        assert_eq!(written.expect("it fits"), UploadProgress::More, "{room}");
        assert!(r.volume_pending(), "{room}");
        assert!(r.volume_drawable(), "{room}: the one before drawn still");
        assert_eq!(
            r.volume.layout.as_ref().map(|l| l.total_bytes() as u64),
            Some(coarse_bytes),
            "{room}"
        );

        *answer.lock().unwrap() = Some((!room).then(|| "no room".to_string()));
        let answered = r.upload_packed_volume_sliced(&full, u64::MAX, Meanwhile::Previous);
        if room {
            assert_eq!(answered.expect("it fits"), UploadProgress::Done);
            assert_eq!(
                r.ledger.used(Class::Volume),
                full_bytes,
                "the new one alone"
            );
            assert!(r.volume_drawable() && !r.volume_pending());
        } else {
            assert!(matches!(answered, Err(VolumeUploadError::OutOfMemory(_))));
            assert_eq!(r.ledger.used(Class::Volume), 0, "neither");
            assert!(!r.volume_drawable() && !r.volume_pending());
        }
    }
}
