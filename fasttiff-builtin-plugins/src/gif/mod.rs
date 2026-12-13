//! Read and write still and animated GIFs.

mod import;
pub use import::GifImport;

use crate::shared::display_rgb::render_frame_rgb;
use fasttiff_plugin_api::{
    ExportRequest, Exporter, FileType, HostContext, PluginError, PluginInfo,
};
use std::io::{BufWriter, Write};
use std::path::Path;

fn file_type() -> FileType {
    FileType::new("GIF image", &["gif"])
}

#[derive(Default)]
pub struct Gif;

impl Exporter for Gif {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.fasttiff.gif", "GIF")
            .version(env!("CARGO_PKG_VERSION"))
            .author("FastTIFF")
            .description("Export a still or a looping animation with the displayed channel colors and contrast.")
    }

    fn file_types(&self) -> Vec<FileType> {
        vec![file_type()]
    }

    fn export(
        &mut self,
        request: &ExportRequest,
        host: &mut dyn HostContext,
    ) -> Result<(), PluginError> {
        let info = host.image();
        let side = |n: u32| {
            u16::try_from(n).ok().filter(|&v| v > 0).ok_or_else(|| {
                PluginError::unsupported("GIF dimensions must be between 1 and 65535 pixels")
            })
        };
        let (width, height) = (side(info.width)?, side(info.height)?);
        let count = info.frames;
        if count == 0 {
            return Err(PluginError::unsupported("no frames to export"));
        }
        // GIF delays are integer centiseconds. Round the frame boundaries so fractional
        // rates such as 30 fps alternate between 3 and 4 instead of drifting.
        let ticks = (host
            .stack_info()
            .frame_interval_s
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(0.1)
            * 100.0)
            .clamp(1.0, u16::MAX as f64);
        let fail_io = |e| PluginError::failed(format!("writing {}: {e}", request.path.display()));
        let fail_gif = |e| PluginError::failed(format!("encoding GIF: {e}"));
        let dir = request
            .path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut file = tempfile::NamedTempFile::new_in(dir).map_err(fail_io)?;
        let mut encoder =
            ::gif::Encoder::new(BufWriter::new(file.as_file_mut()), width, height, &[])
                .map_err(fail_gif)?;
        if count > 1 {
            encoder
                .set_repeat(::gif::Repeat::Infinite)
                .map_err(fail_gif)?;
        }
        for t in 0..count {
            let start = t as f32 / count as f32;
            if !host.progress(start) {
                return Err(PluginError::failed("cancelled"));
            }
            let rgb = render_frame_rgb(host, info, t, start..(t + 1) as f32 / count as f32)?;
            let mut frame = ::gif::Frame::from_rgb_speed(width, height, &rgb, 10);
            if count > 1 {
                frame.delay =
                    (((t + 1) as f64 * ticks).round() - (t as f64 * ticks).round()) as u16;
            }
            encoder.write_frame(&frame).map_err(fail_gif)?;
        }
        encoder
            .into_inner()
            .map_err(fail_gif)?
            .flush()
            .map_err(fail_io)?;
        if !host.progress(1.0) {
            return Err(PluginError::failed("cancelled"));
        }
        file.persist(&request.path).map_err(|e| fail_io(e.error))?;
        Ok(())
    }
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;
