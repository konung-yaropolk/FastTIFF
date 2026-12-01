//! The reads the tests make: [`Frame`]'s calls, each into a buffer of its own
//! with a scratch made for the call, for a test that wants the samples rather
//! than a measure of how they were got.
//!
//! One file for the unit tests and the integration suites (`tests/it`
//! includes it), called by module, `reads::plane(..)`: it names the crate as
//! `fast_tiff_lib`, which the crate's own test build also answers to.

#![allow(dead_code)]

use fast_tiff_lib::units::{Display, Units};
use fast_tiff_lib::{ByteOrder, DecodeScratch, DisplayMap, Frame, Result};

/// Plane `plane` of `frame` in `units`.
pub fn plane<U: Units>(frame: &Frame<'_>, units: U, plane: usize) -> Result<Vec<U::Sample>> {
    let mut out = Vec::new();
    let (pixels, _) = frame.read(units, plane, &mut out, &mut DecodeScratch::new())?;
    Ok(pixels.to_vec())
}

/// Every plane of `frame` in `units`, from one pass over its pieces.
pub fn all<U: Units>(frame: &Frame<'_>, units: U) -> Result<Vec<Vec<U::Sample>>> {
    let n = frame.plane_len(units)?;
    let mut planes = vec![vec![U::Sample::default(); n]; frame.planes(units)];
    let mut out: Vec<&mut [U::Sample]> = planes.iter_mut().map(|p| &mut p[..]).collect();
    frame.read_into(units, 0, &mut out, &mut DecodeScratch::new())?;
    Ok(planes)
}

/// Plane `plane` on the display scale, and the map that put it there.
pub fn shown(
    frame: &Frame<'_>,
    range: Option<(f32, f32)>,
    plane: usize,
) -> Result<(Vec<u16>, DisplayMap)> {
    let mut out = Vec::new();
    let (pixels, maps) = frame.read(
        Display { range },
        plane,
        &mut out,
        &mut DecodeScratch::new(),
    )?;
    Ok((pixels.to_vec(), maps.plane(0)))
}

/// The whole frame as the file lays it out, each sample's bytes in `order`.
pub fn stored_frame(frame: &Frame<'_>, order: ByteOrder) -> Result<Vec<u8>> {
    let mut out = vec![0; frame.stored_frame_len()?];
    frame.stored_frame_into(order, &mut out, &mut DecodeScratch::new())?;
    Ok(out)
}
