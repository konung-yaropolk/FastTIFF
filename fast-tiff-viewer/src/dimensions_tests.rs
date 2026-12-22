//! The RGB channel plan: which sample planes of an RGB frame get a display
//! channel, and which of them start on.

use super::*;

#[test]
fn fixed_range_colour_opens_without_a_full_frame_contrast_scan() {
    use crate::LoadStage;
    use fast_tiff_lib::{SampleType, TiffWriter, WriterOptions};

    for (samples, layout) in [(3, ChannelLayout::Rgb), (4, ChannelLayout::Cmyk)] {
        let opts = WriterOptions::new(4, 2, SampleType::U8)
            .samples_per_pixel(samples)
            .cmyk(layout == ChannelLayout::Cmyk);
        let mut writer = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
        writer
            .write_frame_u8(&vec![23; 8 * samples as usize])
            .unwrap();
        let mut stages = Vec::new();
        let doc = Document::from_bytes_reporting(
            writer.finish().unwrap().into_inner(),
            "colour.tif".into(),
            false,
            &mut |stage| stages.push(stage),
        )
        .unwrap();
        assert_eq!(stages, [LoadStage::Reading]);
        assert_eq!(doc.display.layout(), layout);
        assert_eq!(doc.display.channel_count(), 3);
        for channel in doc.display.settings() {
            assert_eq!(channel.window, SampleUnits::RAW8.full_range());
        }
    }
}

#[test]
fn rgb_extra_samples_get_channels_but_start_disabled() {
    // Plain RGB: three channels, all on.
    assert_eq!(rgb_channel_plan(3), vec![true, true, true]);

    // RGBA (what tifffile writes for a (4, H, W) array): the fourth sample is
    // reachable as a channel — the regression this guards — but starts off, so
    // an opaque alpha plane can't wash out a genuine RGBA image on open.
    assert_eq!(rgb_channel_plan(4), vec![true, true, true, false]);

    // More extras stay individually addressable...
    assert_eq!(rgb_channel_plan(5), vec![true, true, true, false, false]);
    // ...up to the shader's channel limit, past which samples are dropped.
    let many = rgb_channel_plan(MAX_CHANNELS + 3);
    assert_eq!(many.len(), MAX_CHANNELS);
    assert_eq!(
        many.iter().filter(|&&on| on).count(),
        3,
        "only R/G/B start on"
    );
}
