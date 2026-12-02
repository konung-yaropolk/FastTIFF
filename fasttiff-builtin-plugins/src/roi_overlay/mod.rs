//! ImageJ ROI and Overlay, a document tool. Its inputs attach to an existing
//! image. All entries in an archive are checked before the host applies any.
mod decode;
mod spline;
#[cfg(test)]
mod tests;
pub use decode::{Geometry, Outline, Region};

use anyhow::{ensure, Context, Result};
use std::{
    io::{Cursor, Read, Seek},
    path::Path,
    sync::Arc,
};

pub const MENU: &str = "ROI and Overlay";
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Import,
    Show,
    PointCounter,
}
pub const COMMANDS: &[(&str, Action)] = &[
    ("Import from file…", Action::Import),
    ("Show embedded", Action::Show),
    ("Point counter", Action::PointCounter),
];
pub const EXTENSIONS: &[&str] = &["roi", "zip"];
pub const MAX_BYTES: usize = 64 << 20;

pub fn accepts(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| EXTENSIONS.iter().any(|ext| e.eq_ignore_ascii_case(ext)))
}

/// Original ImageJ axes (one IFD per planar channel, one per chunky RGB image).
#[derive(Clone, Copy)]
pub struct ImageSpace {
    pub size: [u32; 2],
    pub czt: [usize; 3],
    pub planes: usize,
}

impl ImageSpace {
    pub fn matches(&self, region: &Region) -> bool {
        let [x0, y0, x1, y1] = region.bounds;
        let axes_fit = region
            .czt
            .iter()
            .zip(self.czt)
            .all(|(&v, n)| v as usize <= n);
        x0 >= 0.0
            && y0 >= 0.0
            && x1 <= self.size[0] as f32
            && y1 <= self.size[1] as f32
            && axes_fit
            && region.plane as usize <= self.planes
            && match &region.geometry {
                Geometry::Points(groups) => groups.iter().flat_map(|g| &g.points).all(|p| {
                    p.position as usize <= self.planes
                        && p.x < self.size[0] as f32
                        && p.y < self.size[1] as f32
                }),
                _ => true,
            }
    }
}

pub struct Attachment {
    pub region: Region,
    pub bytes: Arc<[u8]>,
}

pub fn read<R: Read + Seek>(
    path: &Path,
    mut input: R,
    space: ImageSpace,
) -> Result<Vec<Attachment>> {
    ensure!(accepts(path), "Choose an ImageJ .roi or ROI set .zip file");
    let mut total = 0;
    let mut entries = Vec::new();
    let mut add = |name: &str, reader: &mut dyn Read| -> Result<()> {
        let mut bytes = Vec::new();
        reader
            .take((MAX_BYTES - total) as u64 + 1)
            .read_to_end(&mut bytes)?;
        let original_len = bytes.len();
        total += original_len;
        ensure!(
            total <= MAX_BYTES,
            "ROI set exceeds the 64 MiB decoded size limit"
        );
        let label = Path::new(name)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(name);
        adopt_manager_label(&mut bytes, label)?;
        total += bytes.len() - original_len;
        ensure!(
            total <= MAX_BYTES,
            "ROI set exceeds the 64 MiB decoded size limit"
        );
        let region = Region::decode(&bytes, label).with_context(|| format!("Reading {name}"))?;
        if let Geometry::Image { rgba, .. } = &region.geometry {
            total += rgba.len();
            ensure!(
                total <= MAX_BYTES,
                "Decoded ROI images exceed the 64 MiB limit"
            );
        }
        ensure!(
            space.matches(&region),
            "{name} has coordinates or a plane position outside this document"
        );
        entries.push(Attachment {
            region,
            bytes: bytes.into(),
        });
        Ok(())
    };
    if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("zip"))
    {
        let mut archive = zip::ZipArchive::new(input).context("Opening ImageJ ROI set")?;
        for i in 0..archive.len() {
            let entry = archive.by_index_raw(i)?;
            let name = entry.name().to_owned();
            if entry.is_dir() || !name.to_ascii_lowercase().ends_with(".roi") {
                continue;
            }
            ensure!(
                entry.size() <= MAX_BYTES as u64,
                "{name} exceeds the ROI size limit"
            );
            drop(entry);
            add(&name, &mut archive.by_index(i)?)?;
        }
    } else {
        add(
            &path.file_name().unwrap_or_default().to_string_lossy(),
            &mut input,
        )?;
    }
    ensure!(!entries.is_empty(), "No ImageJ ROI entries in this file");
    Ok(entries)
}

/// An ROI Manager entry can carry its name and plane solely in its filename.
/// A TIFF overlay has no filename, so make these explicit on attachment.
fn adopt_manager_label(bytes: &mut Vec<u8>, label: &str) -> Result<()> {
    ensure!(
        bytes.len() >= 64 && bytes.starts_with(b"Iout"),
        "invalid ImageJ ROI header"
    );
    let mut at = u32::from_be_bytes(bytes[60..64].try_into().unwrap()) as usize;
    if at == 0 {
        at = bytes.len();
        bytes[60..64].copy_from_slice(&(at as u32).to_be_bytes());
        bytes.resize(at + 64, 0);
    }
    ensure!(
        at >= 64 && at <= bytes.len() - 24,
        "invalid ROI second header"
    );
    if bytes[at + 16..at + 20] == [0; 4] || bytes[at + 20..at + 24] == [0; 4] {
        let start = bytes.len();
        bytes.extend(label.encode_utf16().flat_map(u16::to_be_bytes));
        let length = (bytes.len() - start) / 2;
        bytes[at + 16..at + 20].copy_from_slice(&(start as u32).to_be_bytes());
        bytes[at + 20..at + 24].copy_from_slice(&(length as u32).to_be_bytes());
    }
    if bytes[56..60] == [0; 4] && bytes[at + 4..at + 16] == [0; 12] {
        if let Some((first, tail)) = label.split_once('-') {
            let n = first.len();
            if (4..=6).contains(&n) && tail.as_bytes().get(n) == Some(&b'-') && tail.len() > 2 * n {
                if let Ok(plane) = first.parse::<u32>() {
                    bytes[56..60].copy_from_slice(&plane.to_be_bytes());
                }
            }
        }
    }
    Ok(())
}

pub fn from_bytes(name: &Path, bytes: &[u8], space: ImageSpace) -> Result<Vec<Attachment>> {
    read(name, Cursor::new(bytes), space)
}
