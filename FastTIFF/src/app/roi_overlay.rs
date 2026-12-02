//! Canvas and file-picker adapter for the built-in ROI and Overlay tool.
#[cfg(test)]
#[path = "roi_overlay_tests.rs"]
mod tests;
use super::{
    platform::Platform as _, point_counter, wake_ui, Current, Document, ImageXform, Incoming,
    Opened, ViewerApp,
};
use egui::{Color32, Painter, Rect, Shape, Stroke};
use fast_tiff_lib::PointRoi;
use fasttiff_builtin_plugins::roi_overlay::{
    self as plugin, Attachment, Geometry, ImageSpace, Region,
};
use std::path::Path;

pub(super) use plugin::Action;

pub(super) fn is_attachment(opened: &Opened) -> bool {
    match opened {
        Opened::Path(path) => plugin::accepts(path),
        Opened::Bytes(_, name) => plugin::accepts(Path::new(name)),
        Opened::Source(_) => false,
    }
}

fn space(doc: &Document) -> ImageSpace {
    let (w, h) = doc.dimensions().unwrap_or_default();
    let meta = &doc.tiff().meta;
    let rgb = doc.display().layout().shown_as_rgb();
    let channels = if rgb { 1 } else { meta.channels.max(1) };
    let planes = doc.tiff().frames.len();
    let written = [channels, meta.slices.max(1), meta.frames.max(1)];
    let dims = doc.display().dims();
    let czt = if written.into_iter().try_fold(1usize, usize::checked_mul) == Some(planes) {
        written
    } else {
        [
            if rgb { 1 } else { dims.channels.max(1) },
            dims.slices.max(1),
            dims.frames.max(1),
        ]
    };
    ImageSpace {
        size: [w, h],
        czt,
        planes,
    }
}

/// Each visible display channel can correspond to a different IFD. Recover
/// the C/Z/T of each IFD in the file's axes, even when the viewer folds Z into T.
fn visible_planes(doc: &Document) -> Vec<(usize, [usize; 3])> {
    let written = space(doc).czt;
    let display = doc.display();
    let dims = display.dims();
    let rgb = display.layout().shown_as_rgb();
    let channels = if rgb { 1 } else { dims.channels.max(1) };
    (0..display.channel_count())
        .filter(|&c| display.enabled(c))
        .map(|c| {
            let i = (doc.frame() * dims.slices.max(1) + doc.slice()) * channels
                + if rgb { 0 } else { c };
            (
                i + 1,
                [
                    i % written[0] + 1,
                    i / written[0] % written[1] + 1,
                    i / written[0] / written[1] + 1,
                ],
            )
        })
        .collect()
}

fn on_plane(position: u32, czt: [u32; 3], planes: &[(usize, [usize; 3])]) -> bool {
    planes.iter().any(|&(index, axes)| {
        (position == 0 || index == position as usize)
            && czt
                .iter()
                .zip(axes)
                .all(|(&v, a)| v == 0 || v as usize == a)
    })
}

#[derive(Default)]
pub(super) struct Layer {
    visible: bool,
    revision: u64,
    shapes: Vec<Region>,
    selection: Option<Region>,
    textures: std::collections::HashMap<usize, egui::TextureHandle>,
}
impl Layer {
    fn embedded(doc: &Document) -> (Self, usize) {
        let space = space(doc);
        let mut skipped = 0;
        let mut decode = |bytes: &std::sync::Arc<[u8]>| match Region::decode(bytes, "") {
            Ok(region) if space.matches(&region) => Some(region),
            _ => {
                skipped += 1;
                None
            }
        };
        let shapes = doc
            .overlay_records()
            .iter()
            .filter_map(&mut decode)
            .collect();
        let selection = doc.tiff().meta.selection_roi.as_ref().and_then(decode);
        (
            Self {
                visible: true,
                revision: doc.overlay_revision(),
                shapes,
                selection,
                textures: Default::default(),
            },
            skipped,
        )
    }

    pub(super) fn draw(
        &mut self,
        painter: &Painter,
        xf: &ImageXform,
        doc: &Document,
        draw_points: bool,
    ) {
        if !self.visible {
            return;
        }
        if self.revision != doc.overlay_revision() {
            *self = Self::embedded(doc).0;
        }
        let planes = visible_planes(doc);
        for (i, r) in self.shapes.iter().chain(&self.selection).enumerate() {
            let rect = Rect::from_min_max(
                xf.screen_at((r.bounds[0], r.bounds[1])),
                xf.screen_at((r.bounds[2], r.bounds[3])),
            );
            if !rect.expand(8.).intersects(painter.clip_rect())
                || !on_plane(r.plane, r.czt, &planes)
            {
                continue;
            }
            let rgba = |[r, g, b, a]: [u8; 4]| Color32::from_rgba_unmultiplied(r, g, b, a);
            let color = rgba(r.stroke);
            let stroke = Stroke::new(
                if r.scale_width {
                    (r.width * xf.zoom).max(1.)
                } else {
                    r.width
                },
                color,
            );
            let fill = r.fill.map(rgba).unwrap_or(Color32::TRANSPARENT);
            match &r.geometry {
                Geometry::Image { size, rgba } => {
                    let texture = self.textures.entry(i).or_insert_with(|| {
                        painter.ctx().load_texture(
                            "ImageJ overlay",
                            stamp_image(*size, rgba, painter.ctx().input(|i| i.max_texture_side)),
                            egui::TextureOptions::NEAREST,
                        )
                    });
                    painter.image(
                        texture.id(),
                        rect,
                        Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1., 1.)),
                        Color32::WHITE,
                    );
                }
                Geometry::Oval => {
                    if r.fill.is_some() {
                        painter.add(Shape::ellipse_filled(rect.center(), rect.size() / 2., fill));
                    }
                    painter.add(Shape::ellipse_stroke(
                        rect.center(),
                        rect.size() / 2.,
                        stroke,
                    ));
                }
                Geometry::Rectangle { corner } => {
                    painter.rect(
                        rect,
                        *corner * xf.zoom,
                        fill,
                        stroke,
                        egui::StrokeKind::Middle,
                    );
                }
                Geometry::Paths {
                    outlines,
                    fill_vertices,
                    triangles,
                } => {
                    if !triangles.is_empty() {
                        let mut mesh = egui::Mesh::default();
                        for &[x, y] in fill_vertices {
                            mesh.colored_vertex(xf.screen_at((x, y)), fill);
                        }
                        mesh.indices.clone_from(triangles);
                        painter.add(Shape::mesh(mesh));
                    }
                    for line in outlines {
                        let pts = line
                            .vertices
                            .iter()
                            .map(|&[x, y]| xf.screen_at((x, y)))
                            .collect();
                        painter.add(if line.closed {
                            Shape::closed_line(pts, stroke)
                        } else {
                            Shape::line(pts, stroke)
                        });
                    }
                }
                Geometry::Text {
                    text,
                    size,
                    justification,
                    angle,
                } => {
                    if r.fill.is_some() {
                        painter.rect_filled(rect, 0., fill);
                    }
                    let galley = painter.layout_no_wrap(
                        text.clone(),
                        egui::FontId::proportional((size * xf.zoom).clamp(1., 512.)),
                        color,
                    );
                    let x = match justification {
                        1 => rect.center().x - galley.size().x / 2.,
                        2 => rect.right() - galley.size().x,
                        _ => rect.left(),
                    };
                    painter.add(
                        egui::epaint::TextShape::new(egui::pos2(x, rect.top()), galley, color)
                            .with_angle(-angle),
                    );
                }
                Geometry::Points(groups) if draw_points || i == self.shapes.len() => {
                    draw_groups(painter, xf, groups, &planes, r)
                }
                Geometry::Points(_) => continue,
            }
            if r.label {
                painter.text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    if r.label_names && !r.name.is_empty() {
                        r.name.clone()
                    } else {
                        (i + 1).to_string()
                    },
                    egui::FontId::proportional(12.),
                    color,
                );
            }
        }
    }
}

fn stamp_image(size: [usize; 2], rgba: &[u8], limit: usize) -> egui::ColorImage {
    let step = size[0].max(size[1]).div_ceil(limit.max(1)).max(1);
    if step == 1 {
        return egui::ColorImage::from_rgba_unmultiplied(size, rgba);
    }
    let mut pixels = Vec::new();
    for row in rgba.chunks_exact(4 * size[0]).step_by(step) {
        pixels.extend(
            row.as_chunks::<4>()
                .0
                .iter()
                .step_by(step)
                .flatten()
                .copied(),
        );
    }
    egui::ColorImage::from_rgba_unmultiplied(size.map(|n| n.div_ceil(step)), &pixels)
}

fn draw_groups(
    painter: &Painter,
    xf: &ImageXform,
    groups: &[PointRoi],
    planes: &[(usize, [usize; 3])],
    region: &Region,
) {
    for g in groups {
        let [r, gc, b] = g.color;
        for (i, p) in g.points.iter().enumerate() {
            if on_plane(p.position, g.hyperstack_position, planes) {
                let pos = xf.screen_at((p.x, p.y));
                if painter.clip_rect().expand(6.).contains(pos) {
                    let color = Color32::from_rgb(r, gc, b);
                    let radius = region.point_radius;
                    match region.point_style {
                        2 => {
                            painter.circle_filled(pos, radius, color);
                        }
                        3 => {
                            painter.circle_stroke(pos, radius, Stroke::new(1.0_f32, color));
                        }
                        0 => {
                            point_counter::mark(painter, pos, color);
                            painter.circle_filled(pos, radius * 0.5, color);
                        }
                        _ => point_counter::mark(painter, pos, color),
                    }
                    if region.point_numbers {
                        painter.text(
                            pos + egui::vec2(radius + 2., 0.),
                            egui::Align2::LEFT_BOTTOM,
                            (i + 1).to_string(),
                            egui::FontId::proportional(12.),
                            color,
                        );
                    }
                }
            }
        }
    }
}

impl ViewerApp {
    pub(super) fn roi_action(&mut self, action: Action, _ctx: &egui::Context) {
        let Some(doc) = self.core.document() else {
            self.say("Open an image before importing or showing ROIs".into());
            return;
        };
        match action {
            Action::PointCounter => self.open_point_counter(_ctx),
            Action::Show => {
                if doc.overlay_records().is_empty()
                    && doc.overlay().is_empty()
                    && doc.tiff().meta.selection_roi.is_none()
                {
                    self.say("This document has no embedded ROI or overlay".into());
                    return;
                }
                let (layer, skipped) = Layer::embedded(doc);
                let count = layer.shapes.len() + usize::from(layer.selection.is_some());
                self.regions = layer;
                self.core.view_mode = fast_tiff_viewer::ViewMode::Movie;
                if skipped > 0 {
                    self.say(format!("Showing {count} ROIs. Skipped {skipped} unsupported or incompatible embedded entries."));
                } else {
                    self.report_done(format!("Showing {count} ROIs"));
                }
            }
            Action::Import => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let mut dialog = rfd::FileDialog::new()
                        .add_filter("ImageJ ROI or ROI set", plugin::EXTENSIONS);
                    if let Some(dir) = doc.save_dir() {
                        dialog = dialog.set_directory(dir);
                    }
                    if let Some(path) = dialog.pick_file() {
                        self.import_regions(Opened::Path(path));
                    }
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let tx = self.open_tx.clone();
                    let generation = self.document_generation();
                    let space = space(doc);
                    let ctx = _ctx.clone();
                    wasm_bindgen_futures::spawn_local(async move {
                        if let Some(file) = rfd::AsyncFileDialog::new()
                            .add_filter("ImageJ ROI or ROI set", plugin::EXTENSIONS)
                            .pick_file()
                            .await
                        {
                            let name = file.file_name();
                            let result =
                                plugin::from_bytes(Path::new(&name), &file.read().await, space)
                                    .map_err(|e| format!("{e:#}"));
                            let _ = tx.send(Incoming::Regions(generation, result));
                            ctx.request_repaint();
                        }
                    });
                }
            }
        }
    }

    pub(super) fn import_regions(&mut self, opened: Opened) {
        let Some(doc) = self.core.document() else {
            self.say("Open an image before importing ROIs".into());
            return;
        };
        let space = space(doc);
        let generation = self.document_generation();
        let tx = self.open_tx.clone();
        Current::spawn_job(move || {
            let result = match opened {
                #[cfg(not(target_arch = "wasm32"))]
                Opened::Path(path) => std::fs::File::open(&path)
                    .map_err(anyhow::Error::from)
                    .and_then(|file| plugin::read(&path, std::io::BufReader::new(file), space)),
                Opened::Bytes(bytes, name) => plugin::from_bytes(Path::new(&name), &bytes, space),
                _ => Err(anyhow::anyhow!("Expected a .roi file or ROI set")),
            };
            let _ = tx.send(Incoming::Regions(
                generation,
                result.map_err(|e| format!("{e:#}")),
            ));
            wake_ui();
        });
    }

    pub(super) fn apply_regions(&mut self, result: Result<Vec<Attachment>, String>) {
        let entries = match result {
            Ok(r) => r,
            Err(e) => {
                self.say(format!("Could not import ROIs: {e}"));
                return;
            }
        };
        let Some(doc) = self.core.document() else {
            return;
        };
        if !self.regions.visible || self.regions.revision != doc.overlay_revision() {
            self.regions = Layer::embedded(doc).0;
        }
        let count = entries.len();
        // A cached active-selection stamp follows the last overlay entry.
        self.regions.textures.remove(&self.regions.shapes.len());
        let mut points = Vec::new();
        let mut encoded = Vec::new();
        for entry in entries {
            if let Geometry::Points(groups) = &entry.region.geometry {
                points.extend_from_slice(groups);
            }
            encoded.push(entry.bytes);
            self.regions.shapes.push(entry.region);
        }
        if let Some(session) = self.tools.point_counter.as_mut() {
            if !points.is_empty() {
                let mut added =
                    fast_tiff_viewer::point_counter::PointCounter::from_document_rois(doc, &points);
                let offset = session.counter.groups.len();
                for p in &mut added.points {
                    p.group += offset;
                }
                session.counter.groups.extend(added.groups);
                session.counter.points.extend(added.points);
            }
        }
        self.core
            .document_mut()
            .unwrap()
            .append_regions(points, encoded);
        self.regions.revision = self.core.document().unwrap().overlay_revision();
        self.core.view_mode = fast_tiff_viewer::ViewMode::Movie;
        self.report_done(format!(
            "Imported {count} ImageJ ROI{}",
            if count == 1 { "" } else { "s" }
        ));
    }
}
