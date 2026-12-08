//! Import JPEG photographs and export the displayed 2D frame.

mod import;
pub use import::JpegImport;

use crate::shared::display_rgb::displayed_rgb;
use fasttiff_plugin_api::{
    ExportRequest, Exporter, FileType, HostContext, PluginError, PluginInfo,
};
use image::{codecs::jpeg::JpegEncoder, ExtendedColorType};
use std::io::{BufWriter, Write};

const QUALITY: u8 = 90;

fn file_type() -> FileType {
    FileType::new("JPEG image", &["jpg", "jpeg"])
}

/// Write the current frame as an 8-bit RGB JPEG.
#[derive(Default)]
pub struct Jpeg;

impl Exporter for Jpeg {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.fasttiff.jpeg", "JPEG")
            .version(env!("CARGO_PKG_VERSION"))
            .author("FastTIFF")
            .description("Write the displayed frame as an 8-bit RGB JPEG.")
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
        if info.width > u32::from(u16::MAX) || info.height > u32::from(u16::MAX) {
            return Err(PluginError::unsupported(
                "JPEG dimensions cannot exceed 65535 pixels per side",
            ));
        }
        let rgb = displayed_rgb(host, info, "JPEG")?;
        let file = std::fs::File::create(&request.path).map_err(|e| {
            PluginError::failed(format!("creating {}: {e}", request.path.display()))
        })?;
        let mut writer = BufWriter::new(file);
        JpegEncoder::new_with_quality(&mut writer, QUALITY)
            .encode(&rgb, info.width, info.height, ExtendedColorType::Rgb8)
            .map_err(|e| PluginError::failed(format!("encoding JPEG: {e}")))?;
        writer
            .flush()
            .map_err(|e| PluginError::failed(format!("writing {}: {e}", request.path.display())))
    }
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;
