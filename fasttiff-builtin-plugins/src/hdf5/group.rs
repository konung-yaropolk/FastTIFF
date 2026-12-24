use super::{failed, Entry, FrameShape};
use fasttiff_plugin_api::{
    ImageResult, ImportHost, ImportResult, PixelType, PlaneData, PlaneRef, PluginError, StackInfo,
};
use hdf5_reader::Hdf5File;
use std::cmp::Reverse;
use std::collections::BTreeMap;

pub(super) struct Group {
    shape: FrameShape,
    members: Vec<usize>,
}

pub(super) fn groups(entries: &[Entry]) -> Vec<Group> {
    let mut by_shape = BTreeMap::<FrameShape, Vec<usize>>::new();
    for (i, entry) in entries.iter().enumerate() {
        if let Some(shape) = entry.single_frame {
            by_shape.entry(shape).or_default().push(i);
        }
    }
    let mut groups: Vec<_> = by_shape
        .into_iter()
        .filter(|(_, members)| members.len() > 1)
        .map(|(shape, members)| Group { shape, members })
        .collect();
    groups.sort_by_key(|g| (Reverse(g.members.len()), g.shape));
    groups
}

impl Group {
    pub fn label(&self) -> String {
        let (w, h, c) = self.shape;
        let channels = if c == 1 {
            String::new()
        } else {
            format!(", {c} channels")
        };
        format!(
            "All {w}x{h} images ({} frames{channels})",
            self.members.len()
        )
    }

    pub fn read(
        &self,
        file: &Hdf5File,
        entries: &[Entry],
        filename: &str,
        host: &mut dyn ImportHost,
    ) -> Result<ImportResult, PluginError> {
        // Each frame in its own type while they are read; the stack's type is
        // chosen once all are in, from every member's, so it does not depend
        // on their order, and each plane is converted at most once.
        let mut frames = Vec::with_capacity(self.members.len());
        let mut paths = String::from("HDF5 datasets in frame order:");
        let mut said = Vec::new();
        for (i, &member) in self.members.iter().enumerate() {
            let mut frame_host = FrameProgress {
                host,
                index: i,
                count: self.members.len(),
                said: &mut said,
            };
            let entry = &entries[member];
            let frame = entry.read(file, filename, &mut frame_host)?;
            let image = &frame.image;
            if (image.width, image.height, image.channels) != self.shape
                || image.slices != 1
                || image.frames != 1
            {
                return Err(failed(format!(
                    "{} no longer matches the selected group",
                    entry.path
                )));
            }
            paths.push('\n');
            paths.push_str(&entry.path);
            frames.push(frame);
        }
        let types: Vec<PixelType> = frames.iter().map(|f| f.image.pixel_type).collect();
        let ty = common_type(&types);
        let mut frames = frames.into_iter();
        let mut stack = frames
            .next()
            .ok_or_else(|| failed("The selected HDF5 group is empty"))?;
        promote(&mut stack.image, ty);
        for mut frame in frames {
            let out = &mut stack.image;
            let image = &mut frame.image;
            promote(image, ty);
            out.planes.append(&mut image.planes);
            out.frames += 1;
            if out.channel_colors != image.channel_colors {
                out.channel_colors.clear();
            }
            if let (Some(a), Some(b)) = (&mut stack.info, &frame.info) {
                if a.unit != b.unit || a.spacing != b.spacing {
                    a.spacing = Default::default();
                    a.unit = None;
                }
                if a.calibration != b.calibration {
                    a.calibration = None;
                }
                if a.channel_names != b.channel_names {
                    a.channel_names.clear();
                }
            }
        }
        stack.image.name = format!("{filename} - {}", self.label());
        let info = stack.info.get_or_insert_with(StackInfo::default);
        info.name = stack.image.name.clone();
        info.frame_interval_s = None;
        info.description = Some(paths);
        Ok(stack)
    }
}

/// The narrowest type holding every value of every one of `types`, which
/// frames of them are stored in together: nothing is rounded. It is the
/// first of `U8`, `U16`, `I16`, `F32`, `U32`, `I32` and `F64` that holds them
/// all, so their order does not matter. Among the four-byte types `F32`
/// comes first, holding every 16-bit integer of either sign, so signed and
/// unsigned 16-bit frames together are `F32`, as they always were; with an
/// `I32` frame among them they are `I32`, which holds both. A 32-bit integer
/// frame with one of the other sign, or with `F32` frames, makes `F64`, the
/// one type holding both.
fn common_type(types: &[PixelType]) -> PixelType {
    use PixelType::*;
    [U8, U16, I16, F32, U32, I32, F64]
        .into_iter()
        .find(|&ty| types.iter().all(|&t| holds(ty, t)))
        .unwrap_or(F64)
}

/// Whether every value of `small` is a value of `big`.
fn holds(big: PixelType, small: PixelType) -> bool {
    use PixelType::*;
    big == small
        || match big {
            U8 => false,
            U16 | I16 => small == U8,
            F32 | I32 => matches!(small, U8 | U16 | I16),
            U32 => matches!(small, U8 | U16),
            F64 => true,
        }
}

/// Store `image`'s planes as `ty`, which holds every value of its type
/// ([`common_type`]): each sample's value, from the bits its lane carries,
/// converted straight into `ty`'s lane, one pass and one allocation a plane.
/// Every conversion is exact, `ty` holding the value.
fn promote(image: &mut ImageResult, ty: PixelType) {
    let from = image.pixel_type;
    if from == ty {
        return;
    }
    debug_assert!(holds(ty, from), "{from:?} does not fit in {ty:?}");
    for plane in &mut image.planes {
        let p = plane.as_plane_ref();
        *plane = match ty {
            PixelType::U8 => PlaneData::U8(converted(p, from, |v| v as u8, |v| v as u8)),
            // An I16 value's bits, and a U16 value: `v` is either.
            PixelType::U16 | PixelType::I16 => {
                PlaneData::U16(converted(p, from, |v| v as u16, |v| v as u16))
            }
            PixelType::F32 => PlaneData::F32(converted(p, from, |v| v as f32, |v| v as f32)),
            // An I32 value's bits, and a U32 value.
            PixelType::U32 | PixelType::I32 => {
                PlaneData::U32(converted(p, from, |v| v as u32, |v| v as u32))
            }
            PixelType::F64 => PlaneData::F64(converted(p, from, |v| v as f64, |v| v)),
        };
    }
    image.pixel_type = ty;
}

/// A plane's samples converted one by one into another lane: an integer
/// sample's value through `int`, a float's through `float`. `from` says what
/// the bits of the lane mean, signed in the `U16` lane of an `I16` plane and
/// the `U32` lane of an `I32` one; every integer a plane carries is an `i64`.
fn converted<T>(
    plane: PlaneRef<'_>,
    from: PixelType,
    int: impl Fn(i64) -> T,
    float: impl Fn(f64) -> T,
) -> Vec<T> {
    match plane {
        PlaneRef::U8(v) => v.iter().map(|&x| int(i64::from(x))).collect(),
        PlaneRef::U16(v) if from == PixelType::I16 => {
            v.iter().map(|&x| int(i64::from(x as i16))).collect()
        }
        PlaneRef::U16(v) => v.iter().map(|&x| int(i64::from(x))).collect(),
        PlaneRef::U32(v) if from == PixelType::I32 => {
            v.iter().map(|&x| int(i64::from(x as i32))).collect()
        }
        PlaneRef::U32(v) => v.iter().map(|&x| int(i64::from(x))).collect(),
        PlaneRef::F32(v) => v.iter().map(|&x| float(f64::from(x))).collect(),
        PlaneRef::F64(v) => v.iter().map(|&x| float(x)).collect(),
    }
}

struct FrameProgress<'a> {
    host: &'a mut dyn ImportHost,
    index: usize,
    count: usize,
    /// What the members read so far have logged: a note each of a
    /// thousand datasets of one type would give, such as that their 64-bit
    /// integers are carried as doubles, is said once for the group.
    said: &'a mut Vec<String>,
}
impl ImportHost for FrameProgress<'_> {
    fn progress(&mut self, fraction: f32) -> bool {
        self.host
            .progress((self.index as f32 + fraction) / self.count as f32)
    }
    fn log(&mut self, message: &str) {
        if !self.said.iter().any(|m| m == message) {
            self.said.push(message.to_owned());
            self.host.log(message);
        }
    }
}

#[cfg(test)]
#[path = "group_tests.rs"]
mod tests;
