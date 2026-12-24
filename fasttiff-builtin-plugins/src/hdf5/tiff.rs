//! Use the same TIFF decoder as a directly opened file for embedded payloads.
use super::{failed, progress};
use fast_tiff_lib::units::{Display, File, FileF64, Native, Stored, Units};
use fast_tiff_lib::{ByteOrder, DecodeScratch, Frame, SampleFormat, TiffStack};
use fasttiff_plugin_api::*;

/// Sample plane `c` of `frame` in `units`, decoded into the `Vec` that holds
/// it in the result.
fn read_plane<U: Units>(
    frame: &Frame<'_>,
    units: U,
    c: usize,
    scratch: &mut DecodeScratch,
) -> Result<Vec<U::Sample>, PluginError> {
    let mut out = vec![U::Sample::default(); frame.plane_len(units).map_err(failed)?];
    frame
        .read_into(units, c, &mut [&mut out[..]], scratch)
        .map_err(failed)?;
    Ok(out)
}

// Read only the header and IFD of ordinary TIFF byte vectors. The IFD can
// be at the far end of the dataset.
fn plain_frame(ds: &hdf5_reader::Dataset) -> Option<super::FrameShape> {
    use fast_tiff_lib::{ifd, TiffFlavor};
    use hdf5_reader::{SliceInfo, SliceInfoElem};
    let &[len] = ds.shape() else { return None };
    if len < 16 {
        return None;
    }
    let range = |start: u64, size: u64| {
        let end = start.checked_add(size)?;
        if end > len {
            return None;
        }
        ds.read_slice::<u8>(&SliceInfo {
            selections: vec![SliceInfoElem::Slice {
                start,
                end,
                step: 1,
            }],
        })
        .ok()
    };
    let header = range(0, 16)?;
    let (order, flavor, at) = ifd::read_header(header.as_slice()?).ok()?;
    let (prefix, entry, suffix) = match flavor {
        TiffFlavor::Classic => (2, 12, 4),
        TiffFlavor::Big => (8, 20, 8),
    };
    let count = range(at, prefix)?;
    let count = match flavor {
        TiffFlavor::Classic => u64::from(order.u16(count.as_slice()?)),
        TiffFlavor::Big => order.u64(count.as_slice()?),
    };
    let directory = range(at, count.checked_mul(entry)?.checked_add(prefix + suffix)?)?;
    let tags = ifd::read_ifd(directory.as_slice()?, 0, order, flavor).ok()?;
    // ImageJ can describe a contiguous stack in tag 270 with just one IFD.
    // Let the regular indexer resolve that and multi-page channel layouts.
    if tags.next_offset != 0 || tags.entries.iter().any(|e| e.tag == 270) {
        return None;
    }
    let scalar = |tag| {
        tags.entries
            .iter()
            .find(|e| e.tag == tag && e.count == 1)?
            .as_u32(&[], order)
            .ok()
    };
    Some((
        scalar(256)?,
        scalar(257)?,
        scalar(277).unwrap_or(1).max(1) as usize,
    ))
}

pub(super) fn single_frame(ds: &hdf5_reader::Dataset) -> Option<super::FrameShape> {
    plain_frame(ds).or_else(|| {
        // Opaque HDF5 scalars are only readable as a whole. Index them without
        // decoding planes, also the fallback for nontrivial TIFF directories.
        let stack = TiffStack::from_bytes(ds.read_raw_bytes().ok()?).ok()?;
        let first = stack.frames.first()?;
        let (channels, slices, frames) = dimensions(&stack);
        (slices == 1 && frames == 1).then_some((first.width, first.height, channels))
    })
}

fn dimensions(stack: &TiffStack) -> (usize, usize, usize) {
    let components = usize::from(stack.frames[0].samples_per_pixel.max(1));
    let meta = &stack.meta;
    if meta
        .channels
        .checked_mul(meta.slices)
        .and_then(|n| n.checked_mul(meta.frames))
        == Some(stack.frames.len())
    {
        (meta.channels * components, meta.slices, meta.frames)
    } else if meta.slices.checked_mul(meta.frames) == Some(stack.frames.len())
        && meta.channels == components
    {
        (components, meta.slices, meta.frames)
    } else {
        (components, 1, stack.frames.len())
    }
}

pub(super) fn read(
    bytes: Vec<u8>,
    name: &str,
    host: &mut dyn ImportHost,
) -> Result<ImportResult, PluginError> {
    let stack = TiffStack::from_bytes(bytes).map_err(failed)?;
    let first = stack
        .frames
        .first()
        .ok_or_else(|| failed("Empty embedded TIFF"))?;
    let components = usize::from(first.samples_per_pixel.max(1));
    let meta = &stack.meta;
    let (channels, slices, frames) = dimensions(&stack);
    let pixel_type = match (first.bits_per_sample, first.sample_format) {
        (4 | 8, SampleFormat::UnsignedInt) => PixelType::U8,
        (16, SampleFormat::UnsignedInt) => PixelType::U16,
        (8 | 16, SampleFormat::SignedInt) => PixelType::I16,
        (32, SampleFormat::UnsignedInt) => PixelType::U32,
        (32, SampleFormat::SignedInt) => PixelType::I32,
        (32, SampleFormat::Float) => PixelType::F32,
        // Doubles, and 64-bit integers as the nearest double, exact to 2^53,
        // as a directly opened file's are, which is said below.
        (64, _) => PixelType::F64,
        _ => return Err(failed("Unsupported embedded TIFF sample format")),
    };
    let mut planes = Vec::new();
    // One decode scratch for the whole import, so only the planes handed
    // back are allocated frame by frame.
    let mut scratch = DecodeScratch::new();
    for (i, frame) in stack.frames.iter().enumerate() {
        progress(host, i, stack.frames.len())?;
        if (
            frame.width,
            frame.height,
            frame.samples_per_pixel,
            frame.bits_per_sample,
            frame.sample_format,
        ) != (
            first.width,
            first.height,
            first.samples_per_pixel,
            first.bits_per_sample,
            first.sample_format,
        ) {
            return Err(failed(
                "Embedded TIFF contains pages with different dimensions or sample types",
            ));
        }
        let frame = stack.frame(i).map_err(failed)?;
        for c in 0..components {
            let plane = match pixel_type {
                // 8-bit samples as they are; 4-bit palette indices one a byte.
                PixelType::U8 => PlaneData::U8(read_plane(
                    &frame,
                    Stored(ByteOrder::host()),
                    c,
                    &mut scratch,
                )?),
                // The display scale of a 16-bit unsigned plane is its values.
                PixelType::U16 => PlaneData::U16(read_plane(
                    &frame,
                    Display { range: None },
                    c,
                    &mut scratch,
                )?),
                // Signed samples as they are stored, as their bits in the
                // `U16` lane; 8-bit ones sign-extended first.
                PixelType::I16 if first.bits_per_sample == 8 => PlaneData::U16(
                    read_plane(&frame, Native::<i8>::new(), c, &mut scratch)?
                        .into_iter()
                        .map(|v| i16::from(v) as u16)
                        .collect(),
                ),
                PixelType::I16 => PlaneData::U16(
                    read_plane(&frame, Native::<i16>::new(), c, &mut scratch)?
                        .into_iter()
                        .map(|v| v as u16)
                        .collect(),
                ),
                PixelType::F32 => PlaneData::F32(read_plane(&frame, File, c, &mut scratch)?),
                // 32-bit integers as they are stored, a signed one as its
                // bits in the `U32` lane.
                PixelType::U32 => {
                    PlaneData::U32(read_plane(&frame, Native::<u32>::new(), c, &mut scratch)?)
                }
                PixelType::I32 => PlaneData::U32(
                    read_plane(&frame, Native::<i32>::new(), c, &mut scratch)?
                        .into_iter()
                        .map(|v| v as u32)
                        .collect(),
                ),
                PixelType::F64 => PlaneData::F64(read_plane(&frame, FileF64, c, &mut scratch)?),
            };
            planes.push(plane);
        }
    }
    if let (64, format @ (SampleFormat::UnsignedInt | SampleFormat::SignedInt)) =
        (first.bits_per_sample, first.sample_format)
    {
        host.log(super::widened_from_64_bit(
            format == SampleFormat::SignedInt,
        ));
    }
    Ok(ImportResult {
        image: ImageResult {
            width: first.width,
            height: first.height,
            channels,
            slices,
            frames,
            pixel_type,
            planes,
            channel_colors: if meta.has_explicit_luts {
                meta.channel_display.iter().map(|ch| ch.lut[255]).collect()
            } else {
                vec![]
            },
            metadata: None,
            name: name.into(),
        },
        info: Some(StackInfo {
            name: name.into(),
            mode: if channels > 1 {
                DisplayMode::Composite
            } else {
                DisplayMode::Grayscale
            },
            unit: meta.unit.clone(),
            spacing: Spacing {
                x: meta.pixel_width,
                y: meta.pixel_height,
                z: meta.spacing,
            },
            calibration: meta.calibration,
            frame_interval_s: meta.frame_interval_s,
            description: stack.description,
            ..Default::default()
        }),
    })
}

#[cfg(test)]
#[path = "tiff_tests.rs"]
mod tests;
