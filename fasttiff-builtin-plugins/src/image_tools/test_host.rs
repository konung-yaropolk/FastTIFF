//! A host for the image tools' own tests: a stack of a stated shape and
//! sample type, every plane of which holds samples no other plane does,
//! that counts each kind of read it is asked for and keeps whatever result
//! it is handed — streamed, a document at a time, or whole.
//!
//! What the tools that move samples are held to with it: that they read
//! each plane in the stack's own type and never as `f32`, and hand on what
//! they read bit for bit, a signed sample's negative bits included. The run
//! of each tool on a real stack, through the C boundary, is in
//! `tests/it/data_movement.rs`.

use fasttiff_plugin_api::{
    HostContext, ImageInfo, ImageSpec, NativeMut, Outcome, Params, PixelType, Plane, PlaneData,
    PlaneRef, PluginError, Roi, Shape, StackInfo, ViewParams, VolumeMode, VolumeView,
};

/// How many reads of each kind a [`Mock`] was asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Reads {
    pub native: usize,
    pub f32: usize,
    pub u16: usize,
}

/// See the [module documentation](self).
pub(crate) struct Mock {
    info: ImageInfo,
    view: ViewParams,
    stack: StackInfo,
    selection: Vec<Roi>,
    pending: Params,
    streams: bool,
    pub reads: Reads,
    /// What was streamed: each document begun, its type and its planes.
    streamed: Vec<(PixelType, Vec<PlaneData>)>,
}

impl Mock {
    /// A `width` x `height` stack of `channels` x `slices` x `frames` planes
    /// of `pixel_type`, taking results whole.
    pub fn new(pixel_type: PixelType, (width, height): (u32, u32), czt: [usize; 3]) -> Self {
        let [channels, slices, frames] = czt;
        Mock {
            info: ImageInfo {
                width,
                height,
                channels,
                slices,
                frames,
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
            stack: StackInfo {
                name: "probe.tif".into(),
                ..StackInfo::default()
            },
            selection: Vec::new(),
            pending: Params::new(),
            streams: false,
            reads: Reads::default(),
            streamed: Vec::new(),
        }
    }

    /// The same, taking results as they are made.
    pub fn streaming(mut self) -> Self {
        self.streams = true;
        self
    }

    /// The same, with a rectangle drawn on it.
    pub fn with_rect(mut self, x: u32, y: u32, w: u32, h: u32) -> Self {
        self.selection = vec![Roi {
            shape: Shape::Rect,
            x,
            y,
            w,
            h,
        }];
        self
    }

    /// The samples of plane `p` as values: every one a whole number in the
    /// type's range, or for float a fraction, and different from plane to
    /// plane. A signed stack's span the range, so about half of them are
    /// negative, and its first three are the most negative, -1 and the most
    /// positive. A 32-bit stack's are those an `f32` holds exactly, so they
    /// come back the same through either read.
    pub fn values(&self, p: Plane) -> Vec<f32> {
        let tag = (p.c * 7919 + p.z * 613 + p.t * 97) as i64;
        (0..self.info.plane_len() as i64)
            .map(|i| match (self.info.pixel_type, i) {
                (PixelType::U8, _) => ((i * 7 + tag) % 256) as f32,
                (PixelType::U16, _) => ((i * 1009 + tag) % 65536) as f32,
                (PixelType::I16, 0) => -32768.0,
                (PixelType::I16, 1) => -1.0,
                (PixelType::I16, 2) => 32767.0,
                (PixelType::I16, _) => ((i * 1009 + tag) % 65536 - 32768) as f32,
                (PixelType::F32 | PixelType::F64, _) => (i * 1009 + tag) as f32 * 0.37 - 4000.0,
                (PixelType::U32, _) => ((i * 1009 + tag) << 8) as f32,
                (PixelType::I32, 0) => i32::MIN as f32,
                (PixelType::I32, 1) => -1.0,
                (PixelType::I32, _) => (((i * 1009 + tag) << 8) - (1 << 30)) as f32,
            })
            .collect()
    }

    /// Plane `p` as the host hands it over in the stack's own type: a
    /// signed sample as its bits in the unsigned lane of its width.
    pub fn plane(&self, p: Plane) -> PlaneData {
        let values = self.values(p);
        let n = values.len();
        let ty = self.info.pixel_type;
        match ty {
            PixelType::U8 => {
                let mut out = vec![0; n];
                NativeMut::U8(&mut out).narrow_from(ty, &values).unwrap();
                PlaneData::U8(out)
            }
            PixelType::U16 | PixelType::I16 => {
                let mut out = vec![0; n];
                NativeMut::U16(&mut out).narrow_from(ty, &values).unwrap();
                PlaneData::U16(out)
            }
            PixelType::F32 => PlaneData::F32(values),
            PixelType::U32 | PixelType::I32 => {
                let mut out = vec![0; n];
                NativeMut::U32(&mut out).narrow_from(ty, &values).unwrap();
                PlaneData::U32(out)
            }
            PixelType::F64 => {
                let mut out = vec![0.0; n];
                NativeMut::F64(&mut out).narrow_from(ty, &values).unwrap();
                PlaneData::F64(out)
            }
        }
    }

    /// The documents a run made, each its type and its planes, whether they
    /// came back in `out` or were streamed.
    pub fn results(&mut self, out: Outcome) -> Vec<(PixelType, Vec<PlaneData>)> {
        match out {
            Outcome::NewDocument(image) | Outcome::ReplaceDocument(image) => {
                vec![(image.pixel_type, image.planes)]
            }
            Outcome::NewDocuments(documents) => documents
                .into_iter()
                .map(|d| (d.image.pixel_type, d.image.planes))
                .collect(),
            Outcome::Streamed { .. } => std::mem::take(&mut self.streamed),
            other => panic!("not a result: {other:?}"),
        }
    }

    fn check(&self, p: Plane, n: usize) -> Result<(), PluginError> {
        if !self.info.contains(p.c, p.z, p.t) {
            return Err(PluginError::OutOfRange(format!("{p:?}")));
        }
        if n != self.info.plane_len() {
            return Err(PluginError::failed(format!("{n} samples for {p:?}")));
        }
        Ok(())
    }
}

impl HostContext for Mock {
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
    fn pending_params(&self) -> &Params {
        &self.pending
    }
    fn read_plane_u16_into(&mut self, p: Plane, _out: &mut [u16]) -> Result<(), PluginError> {
        self.reads.u16 += 1;
        Err(PluginError::failed(format!("{p:?} read for display")))
    }
    fn read_plane_f32_into(&mut self, p: Plane, out: &mut [f32]) -> Result<(), PluginError> {
        self.reads.f32 += 1;
        self.check(p, out.len())?;
        out.copy_from_slice(&self.values(p));
        Ok(())
    }
    fn read_plane_native(&mut self, p: Plane, out: NativeMut<'_>) -> Result<(), PluginError> {
        self.reads.native += 1;
        self.check(p, out.len())?;
        out.fits(&self.info, p)?;
        match (out, self.plane(p)) {
            (NativeMut::U8(o), PlaneData::U8(v)) => o.copy_from_slice(&v),
            (NativeMut::U16(o), PlaneData::U16(v)) => o.copy_from_slice(&v),
            (NativeMut::F32(o), PlaneData::F32(v)) => o.copy_from_slice(&v),
            (NativeMut::U32(o), PlaneData::U32(v)) => o.copy_from_slice(&v),
            (NativeMut::F64(o), PlaneData::F64(v)) => o.copy_from_slice(&v),
            _ => unreachable!("`fits` checked the lane"),
        }
        Ok(())
    }
    fn progress(&mut self, _fraction: f32) -> bool {
        true
    }
    fn log(&mut self, _message: &str) {}
    fn streams_results(&self) -> bool {
        self.streams
    }
    fn begin_image(&mut self, spec: &ImageSpec) -> Result<(), PluginError> {
        self.streamed.push((spec.pixel_type, Vec::new()));
        Ok(())
    }
    fn describe_image(&mut self, _spec: &ImageSpec) -> Result<(), PluginError> {
        Ok(())
    }
    fn push_plane(&mut self, plane: PlaneRef<'_>) -> Result<(), PluginError> {
        let (_, planes) = self.streamed.last_mut().expect("begun");
        planes.push(plane.to_plane_data());
        Ok(())
    }
    fn set_result_luts(&mut self, _luts: Vec<fasttiff_plugin_api::Lut>) -> Result<(), PluginError> {
        Ok(())
    }
    fn finish_document(&mut self) -> Result<(), PluginError> {
        Ok(())
    }
}

/// `plane`'s samples as the signed values its `U16` lane carries the bits of.
pub(crate) fn signed(plane: &PlaneData) -> Vec<i16> {
    match plane {
        PlaneData::U16(v) => v.iter().map(|&s| s as i16).collect(),
        other => panic!(
            "a signed plane travels in U16, not {:?}",
            other.pixel_type()
        ),
    }
}
