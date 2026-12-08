//! PNG: the frame on screen, as everything else understands it.
//!
//! The first exporter, and the one that shows what an exporter is for. Saving
//! *the stack* is the host's own job and it does that in TIFF, where the axes,
//! the bit depth and the calibration all survive. PNG can hold none of that. So
//! this does the other thing — it writes **what the window is showing**: one
//! frame, contrast applied, channels composited through their LUTs, 8-bit RGB.
//! A figure, not a copy.

/// Reading one in, which is the other half of the format.
mod import;
pub use import::PngImport;

use crate::shared::display_rgb::displayed_rgb;
use fasttiff_plugin_api::{
    ExportRequest, Exporter, FileType, HostContext, PluginError, PluginInfo,
};
use std::io::BufWriter;

/// Write the displayed frame as an 8-bit RGB PNG.
#[derive(Default)]
pub struct Png;

impl Exporter for Png {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.fasttiff.png", "PNG")
            .version(env!("CARGO_PKG_VERSION"))
            .author("FastTIFF")
            .description("Write the frame on screen as an 8-bit RGB PNG, as it is displayed.")
    }

    fn file_types(&self) -> Vec<FileType> {
        vec![FileType::new("PNG image", &["png"])]
    }

    fn export(
        &mut self,
        request: &ExportRequest,
        host: &mut dyn HostContext,
    ) -> Result<(), PluginError> {
        let info = host.image();
        let rgb = displayed_rgb(host, info, "PNG")?;
        let file = std::fs::File::create(&request.path).map_err(|e| {
            PluginError::failed(format!("creating {}: {e}", request.path.display()))
        })?;
        let mut encoder = png::Encoder::new(BufWriter::new(file), info.width, info.height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|e| PluginError::failed(format!("writing the PNG header: {e}")))?;
        writer
            .write_image_data(&rgb)
            .map_err(|e| PluginError::failed(format!("writing the PNG: {e}")))?;
        writer
            .finish()
            .map_err(|e| PluginError::failed(format!("finishing the PNG: {e}")))?;
        Ok(())
    }
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;
