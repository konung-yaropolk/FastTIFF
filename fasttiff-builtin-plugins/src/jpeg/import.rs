use fasttiff_plugin_api::{
    Confidence, DisplayMode, FileType, ImageResult, ImportHost, ImportRequest, ImportResult,
    Importer, PixelType, PlaneData, PluginError, PluginInfo, StackInfo,
};
use image::{codecs::jpeg::JpegDecoder, DynamicImage, ImageDecoder, Limits};
use std::{io::BufReader, path::Path};

/// Open an 8-bit JPEG as one grayscale plane or three RGB planes.
#[derive(Default)]
pub struct JpegImport;

impl Importer for JpegImport {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.fasttiff.jpeg.import", "JPEG")
            .version(env!("CARGO_PKG_VERSION"))
            .author("FastTIFF")
            .description("Read a grayscale or color JPEG image.")
    }

    fn file_types(&self) -> Vec<FileType> {
        vec![super::file_type()]
    }

    fn probe(&self, path: &Path, head: &[u8]) -> Confidence {
        // Start of image followed by a marker. Both JFIF and Exif use this prefix.
        const MAGIC: &[u8] = &[0xff, 0xd8, 0xff];
        if head.starts_with(MAGIC) {
            Confidence::Certain
        } else if MAGIC.starts_with(head) && super::file_type().matches(path) {
            Confidence::Maybe
        } else {
            Confidence::No
        }
    }

    fn import(
        &mut self,
        request: &ImportRequest,
        host: &mut dyn ImportHost,
    ) -> Result<ImportResult, PluginError> {
        if !host.progress(0.0) {
            return Err(PluginError::failed("cancelled"));
        }
        let file = std::fs::File::open(&request.path)
            .map_err(|e| PluginError::failed(format!("reading {}: {e}", request.path.display())))?;
        let decode_error = |e| PluginError::failed(format!("decoding JPEG: {e}"));
        let mut decoder = JpegDecoder::new(BufReader::new(file)).map_err(decode_error)?;
        let mut limits = Limits::default();
        limits
            .reserve(decoder.total_bytes())
            .map_err(decode_error)?;
        decoder.set_limits(limits).map_err(decode_error)?;
        let orientation = decoder.orientation().map_err(decode_error)?;
        let mut image = DynamicImage::from_decoder(decoder).map_err(decode_error)?;
        if !host.progress(0.7) {
            return Err(PluginError::failed("cancelled"));
        }
        image.apply_orientation(orientation);
        let (width, height) = (image.width(), image.height());
        let (planes, mode) = match image {
            DynamicImage::ImageLuma8(gray) => {
                (vec![PlaneData::U8(gray.into_raw())], DisplayMode::Grayscale)
            }
            DynamicImage::ImageRgb8(rgb) => {
                let planes = (0..3)
                    .map(|c| PlaneData::U8(rgb.pixels().map(|p| p[c]).collect()))
                    .collect();
                (planes, DisplayMode::Composite)
            }
            _ => return Err(PluginError::unsupported("unsupported JPEG pixel format")),
        };
        if !host.progress(1.0) {
            return Err(PluginError::failed("cancelled"));
        }
        let name = request
            .path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        Ok(ImportResult {
            image: ImageResult {
                width,
                height,
                channels: planes.len(),
                slices: 1,
                frames: 1,
                pixel_type: PixelType::U8,
                planes,
                channel_colors: Vec::new(),
                metadata: None,
                name: name.clone(),
            },
            info: Some(StackInfo {
                name,
                path: Some(request.path.display().to_string()),
                mode,
                ..Default::default()
            }),
        })
    }
}
