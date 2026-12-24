//! Render the displayed 2D frame for RGB image exporters.
//!
//! # Reproducing the display
//!
//! The contrast window the view describes is in the channel's own sample units
//! — the file's values, what `read_plane_f32` returns — so applying it is a
//! matter of reading the plane in those units too. The exporters do this for
//! integer data: `read_plane_f32`, and the window over that.
//!
//! A plane of floats of any depth or of 32- and 64-bit integers — which the
//! host reports as [`F32`](PixelType::F32), [`U32`](PixelType::U32),
//! [`I32`](PixelType::I32) or [`F64`](PixelType::F64), and draws as a float
//! channel — is read through `read_plane_u16` instead, which hands it over as
//! the 2D view draws it: the window is then already applied, however narrow
//! (a float channel's may span a fraction of one unit, and is drawn as it is
//! set), and the value is the pixel's place in it on the 16-bit scale. It is
//! not windowed again here. Which case applies is read from
//! [`ImageInfo::pixel_type`] ([`windowed_on_read`]).

use fasttiff_plugin_api::{HostContext, HostContextExt, ImageInfo, PixelType, Plane, PluginError};

#[cfg(any(feature = "plugin-jpeg", feature = "plugin-png"))]
pub(crate) fn displayed_rgb(
    host: &mut dyn HostContext,
    info: ImageInfo,
    format: &str,
) -> Result<Vec<u8>, PluginError> {
    let t = host.view().frame_index.min(info.frames.saturating_sub(1));
    // 2D shows the first slice of a stack that has both axes — the frame
    // slider walks time — so that is the slice this writes. Saying which
    // beats guessing at a "current" slice the view does not have.
    if info.frames > 1 || info.slices > 1 {
        host.log(&format!(
            "{format} holds one image: writing c*, z0, t{t} of a {}x{} stack",
            info.slices, info.frames
        ));
    }

    render_frame_rgb(host, info, t, 0.0..1.0)
}

/// Render the first Z slice of a timepoint, reporting within the export's progress range.
pub(crate) fn render_frame_rgb(
    host: &mut dyn HostContext,
    info: ImageInfo,
    t: usize,
    progress: std::ops::Range<f32>,
) -> Result<Vec<u8>, PluginError> {
    let (w, h) = (info.width as usize, info.height as usize);
    if w == 0 || h == 0 {
        return Err(PluginError::unsupported("this stack has no pixels"));
    }
    let view = host.view().clone();
    let windowed_on_read = windowed_on_read(info.pixel_type);
    let len = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| PluginError::unsupported("the displayed frame is too large"))?;
    let mut rgb = vec![0u8; len];
    let mut windowed: Vec<u16> = Vec::new();
    let mut plane: Vec<f32> = Vec::new();
    // The displayed channels, which is what `view` describes — the file may
    // have more than the renderer can show, and an export of the picture
    // should contain what the picture contains.
    let shown = view.channels.len().min(info.channels);
    for c in 0..shown {
        let channel = &view.channels[c];
        if !channel.enabled {
            continue;
        }
        if !host
            .progress(progress.start + (progress.end - progress.start) * c as f32 / shown as f32)
        {
            return Err(PluginError::unsupported("cancelled"));
        }
        let lut = view.luts.get(c).copied().unwrap_or_else(grayscale_ramp);
        let (lo, hi) = (channel.min, channel.max);
        let span = if (hi - lo).abs() > f32::EPSILON {
            hi - lo
        } else {
            1.0
        };
        // Where each pixel sits in the window, 0..=1.
        if windowed_on_read {
            host.read_plane_u16(Plane::new(c, 0, t), &mut windowed)?;
            let scale = f32::from(u16::MAX);
            add_channel(&mut rgb, &lut, windowed.iter().map(|&v| v as f32 / scale));
        } else {
            host.read_plane_f32(Plane::new(c, 0, t), &mut plane)?;
            let fractions = plane.iter().map(|&v| ((v - lo) / span).clamp(0.0, 1.0));
            add_channel(&mut rgb, &lut, fractions);
        }
    }

    Ok(rgb)
}

/// Whether the host's `u16` read of a `pixel_type` plane comes through the
/// channel's window already: for the float channels — floats of every depth
/// and the 32- and 64-bit integers, `F32`, `U32`, `I32` and `F64` — but not
/// the narrower integer ones, whose window is applied here. See the module
/// docs.
fn windowed_on_read(pixel_type: PixelType) -> bool {
    match pixel_type {
        PixelType::F32 | PixelType::U32 | PixelType::I32 | PixelType::F64 => true,
        PixelType::U8 | PixelType::U16 | PixelType::I16 => false,
    }
}

/// Composite one channel into `rgb`: each pixel's place in the window
/// (`fractions`, `0..=1`) looked up in `lut` and added on.
fn add_channel(rgb: &mut [u8], lut: &[[u8; 3]; 256], fractions: impl Iterator<Item = f32>) {
    for (px, t01) in rgb.as_chunks_mut::<3>().0.iter_mut().zip(fractions) {
        let entry = lut[(t01 * 255.0).round().clamp(0.0, 255.0) as usize];
        // Additive, like the composite on screen: two channels lit at one
        // pixel make the sum, and white where they overlap.
        for (out, add) in px.iter_mut().zip(entry) {
            *out = out.saturating_add(add);
        }
    }
}

/// The LUT for a channel the view did not describe: plain grey, so a missing
/// entry produces the image rather than a black one.
fn grayscale_ramp() -> [[u8; 3]; 256] {
    let mut lut = [[0u8; 3]; 256];
    for (i, e) in lut.iter_mut().enumerate() {
        *e = [i as u8, i as u8, i as u8];
    }
    lut
}
