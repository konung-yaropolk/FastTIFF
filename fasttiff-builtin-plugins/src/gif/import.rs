use fasttiff_plugin_api::{
    Confidence, DisplayMode, FileType, ImageResult, ImportHost, ImportRequest, ImportResult,
    Importer, PixelType, PlaneData, PluginError, PluginInfo, StackInfo,
};
use image::{codecs::gif::GifDecoder, AnimationDecoder, ImageDecoder, Limits};
use std::{
    io::{BufReader, Seek},
    path::Path,
};

#[derive(Default)]
pub struct GifImport;

impl Importer for GifImport {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.fasttiff.gif.import", "GIF")
            .version(env!("CARGO_PKG_VERSION"))
            .author("FastTIFF")
            .description("Open a still or animated GIF as an RGB stack.")
    }

    fn file_types(&self) -> Vec<FileType> {
        vec![super::file_type()]
    }

    fn probe(&self, path: &Path, head: &[u8]) -> Confidence {
        let signatures = [b"GIF87a", b"GIF89a"];
        if signatures.iter().any(|&s| head.starts_with(s)) {
            Confidence::Certain
        } else if signatures.iter().any(|s| s.starts_with(head)) && super::file_type().matches(path)
        {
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
        decode(request, host, Limits::default())
    }
}

pub(super) fn decode(
    request: &ImportRequest,
    host: &mut dyn ImportHost,
    limits: Limits,
) -> Result<ImportResult, PluginError> {
    if !host.progress(0.0) {
        return Err(PluginError::failed("cancelled"));
    }
    let file = std::fs::File::open(&request.path)
        .map_err(|e| PluginError::failed(format!("reading {}: {e}", request.path.display())))?;
    let size = file.metadata().map(|m| m.len()).unwrap_or(0).max(1);
    let fail = |e| PluginError::failed(format!("decoding GIF: {e}"));
    let mut decoder = GifDecoder::new(BufReader::new(&file)).map_err(fail)?;
    let (width, height) = decoder.dimensions();
    // The decoder budgets its canvas and temporary buffers for each frame.
    // The RGB stack can be much larger than that working set.
    decoder.set_limits(limits).map_err(fail)?;
    let mut planes = Vec::new();
    let mut duration = 0.0;
    // The animation decoder applies local palettes, offsets, transparency and disposal.
    for frame in decoder.into_frames() {
        if !host.progress(((&file).stream_position().unwrap_or(0) as f32 / size as f32).min(0.99)) {
            return Err(PluginError::failed("cancelled"));
        }
        let frame = frame.map_err(fail)?;
        let (num, den) = frame.delay().numer_denom_ms();
        duration += if num == 0 {
            0.1
        } else {
            f64::from(num) / f64::from(den) / 1000.0
        };
        let pixels = frame.buffer().as_raw().as_chunks::<4>().0;
        let frame_number = planes.len() / 3 + 1;
        let out_of_memory = |_| {
            PluginError::failed(format!(
                "not enough memory for frame {frame_number} of this {width}×{height} GIF"
            ))
        };
        let mut rgb = [Vec::new(), Vec::new(), Vec::new()];
        for channel in &mut rgb {
            channel
                .try_reserve_exact(pixels.len())
                .map_err(out_of_memory)?;
        }
        for &[r, g, b, alpha] in pixels {
            let [r, g, b] = if alpha == 0 { [0; 3] } else { [r, g, b] };
            rgb[0].push(r);
            rgb[1].push(g);
            rgb[2].push(b);
        }
        planes.try_reserve(3).map_err(out_of_memory)?;
        planes.extend(rgb.map(PlaneData::U8));
    }
    let frames = planes.len() / 3;
    if frames == 0 {
        return Err(PluginError::failed("this GIF contains no frames"));
    }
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
            channels: 3,
            slices: 1,
            frames,
            pixel_type: PixelType::U8,
            planes,
            channel_colors: vec![[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            metadata: None,
            name: name.clone(),
        },
        info: Some(StackInfo {
            name,
            path: Some(request.path.display().to_string()),
            mode: DisplayMode::Composite,
            frame_interval_s: (frames > 1).then(|| duration / frames as f64),
            ..Default::default()
        }),
    })
}
