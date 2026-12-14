//! Geometry in image-edge coordinates. Pixel-centred line and point selections
//! have a half-pixel offset. Area boundaries already use edge coordinates.
use anyhow::{bail, ensure, Context, Result};
use fast_tiff_lib::units::{File, Stored};
use fast_tiff_lib::{point_rois_from_imagej, ByteOrder, DecodeScratch, PointRoi};
use lyon_tessellation::{math::point, path::Path, FillOptions, FillTessellator, VertexBuffers};

pub type XY = [f32; 2];
pub struct Outline {
    pub vertices: Vec<XY>,
    pub closed: bool,
}
pub enum Geometry {
    Points(Vec<PointRoi>),
    Rectangle {
        corner: f32,
    },
    Oval,
    Image {
        size: [usize; 2],
        rgba: Vec<u8>,
    },
    Paths {
        outlines: Vec<Outline>,
        fill_vertices: Vec<XY>,
        triangles: Vec<u32>,
    },
    Text {
        text: String,
        size: f32,
        justification: u8,
        angle: f32,
    },
}
pub struct Region {
    pub name: String,
    pub bounds: [f32; 4],
    pub plane: u32,
    pub czt: [u32; 3],
    pub stroke: [u8; 4],
    pub fill: Option<[u8; 4]>,
    pub width: f32,
    pub scale_width: bool,
    pub label: bool,
    pub label_names: bool,
    pub point_style: u8,
    pub point_radius: f32,
    pub point_numbers: bool,
    pub geometry: Geometry,
}

struct Header<'a>(&'a [u8]);
impl Header<'_> {
    fn bytes<const N: usize>(&self, i: usize) -> Result<[u8; N]> {
        self.0
            .get(i..i.checked_add(N).context("invalid offset")?)
            .and_then(|v| v.try_into().ok())
            .context("truncated ROI")
    }
    fn u16(&self, i: usize) -> Result<u16> {
        Ok(u16::from_be_bytes(self.bytes(i)?))
    }
    fn int(&self, i: usize) -> Result<i32> {
        Ok(i32::from_be_bytes(self.bytes(i)?))
    }
    fn index(&self, i: usize) -> Result<usize> {
        usize::try_from(self.int(i)?).context("negative ROI offset or length")
    }
    fn coord(&self, i: usize) -> Result<f32> {
        let v = self.u16(i)?;
        let signed = v as i16;
        Ok(if signed < -5000 {
            v as f32
        } else {
            signed as f32
        })
    }
    fn float(&self, i: usize) -> Result<f32> {
        let f = f32::from_be_bytes(self.bytes(i)?);
        ensure!(
            f.is_finite() && f.abs() <= 1e9,
            "invalid ROI coordinate or size"
        );
        Ok(f)
    }
    fn xy(&self, i: usize) -> Result<XY> {
        Ok([self.float(i)?, self.float(i + 4)?])
    }
    fn string(&self, at: usize, n: usize) -> Result<String> {
        let end = n
            .checked_mul(2)
            .and_then(|n| at.checked_add(n))
            .context("invalid ROI text length")?;
        let data = self.0.get(at..end).context("truncated ROI text")?;
        Ok(char::decode_utf16(
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|w| u16::from_be_bytes([w[0], w[1]])),
        )
        .map(|r| r.unwrap_or(char::REPLACEMENT_CHARACTER))
        .collect())
    }
    fn color(&self, i: usize) -> Result<Option<[u8; 4]>> {
        let [a, r, g, b] = self.bytes(i)?;
        Ok(([a, r, g, b] != [0; 4]).then_some([r, g, b, a]))
    }
}

impl Region {
    pub fn decode(bytes: &[u8], fallback: &str) -> Result<Self> {
        ensure!(
            bytes.len() >= 64 && bytes.starts_with(b"Iout"),
            "invalid ImageJ ROI header"
        );
        let h = Header(bytes);
        let kind = bytes[6];
        let version = h.u16(4)?;
        let sub = h.u16(48)?;
        let opts = h.u16(50)?;
        let floats = version >= 222 && opts & 128 != 0;
        let h2 = h.index(60)?;
        ensure!(
            h2 == 0 || (64..=bytes.len().saturating_sub(24)).contains(&h2),
            "invalid ROI second header"
        );
        let body = Header(&bytes[..if h2 == 0 { bytes.len() } else { h2 }]);
        let mut name = fallback.to_owned();
        let mut czt = [0; 3];
        let mut width = h.u16(34)? as f32;
        if h2 != 0 {
            let at = h.index(h2 + 16)?;
            let n = h.index(h2 + 20)?;
            if at > 0 && n > 0 {
                name = h.string(at, n)?;
            }
            for (i, v) in czt.iter_mut().enumerate() {
                *v = h.int(h2 + 4 + 4 * i)?.max(0) as u32;
            }
            if bytes.len() - h2 >= 40 {
                let w = h.float(h2 + 36)?;
                if w > 0. {
                    width = w;
                }
            }
        }
        let fill = h.color(44)?;
        let mut bounds = [h.coord(10)?, h.coord(8)?, h.coord(14)?, h.coord(12)?];
        let shape_words = h.index(36)?;
        if floats && version >= 223 && matches!(kind, 1 | 2) && shape_words == 0 {
            let [x, y] = h.xy(18)?;
            let [w, ht] = h.xy(26)?;
            bounds = [x, y, x + w, y + ht];
        }
        let geometry = if shape_words > 0 {
            ensure!(kind == 1, "invalid ShapeRoi type");
            paths(composite(&body, shape_words)?, fill.is_some(), &mut bounds)?
        } else if kind == 10 {
            let mut groups = point_rois_from_imagej(bytes);
            ensure!(!groups.is_empty(), "invalid ImageJ point ROI");
            for group in &mut groups {
                if group.name.is_empty() {
                    group.name.clone_from(&name);
                }
            }
            bounds = extents(
                groups
                    .iter()
                    .flat_map(|g| g.points.iter().map(|p| [p.x, p.y])),
            )?;
            Geometry::Points(groups)
        } else if sub == 4 && kind == 1 {
            ensure!(h2 != 0, "missing image ROI header");
            let n = h.index(h2 + 32)?;
            let encoded = body
                .0
                .get(64..)
                .and_then(|b| b.get(..n))
                .context("truncated ROI image")?;
            let tiff = fast_tiff_lib::TiffStack::from_bytes(encoded.to_vec())?;
            let frame = tiff.frames.first().context("empty ROI image")?;
            let image = tiff.frame(0)?;
            let mut scratch = DecodeScratch::new();
            let size = [frame.width as usize, frame.height as usize];
            let pixels = size[0]
                .checked_mul(size[1])
                .filter(|&n| n > 0 && n <= super::MAX_BYTES / 4)
                .context("ROI image too large")?;
            let alpha = h.0[h2 + 31];
            let mut rgba = Vec::with_capacity(pixels * 4);
            ensure!(
                (1..=4).contains(&frame.samples_per_pixel),
                "unsupported image ROI samples"
            );
            if frame.bits_per_sample == 8 {
                // The stored bytes, one plane per sample: what an 8-bit image is.
                let units = Stored(ByteOrder::host());
                let len = image.plane_len(units)?;
                let mut data = vec![vec![0u8; len]; image.planes(units)];
                let mut planes: Vec<&mut [u8]> = data.iter_mut().map(|p| &mut p[..]).collect();
                image.read_into(units, 0, &mut planes, &mut scratch)?;
                for i in 0..pixels {
                    let value = data[0][i];
                    let rgb = if data.len() >= 3 {
                        [value, data[1][i], data[2][i]]
                    } else {
                        tiff.meta
                            .channel_display
                            .first()
                            .map_or([value; 3], |c| c.lut[value as usize])
                    };
                    rgba.extend(rgb);
                    rgba.push(if opts & 512 != 0 && rgb == [0; 3] {
                        0
                    } else {
                        alpha
                    });
                }
            } else {
                ensure!(
                    frame.samples_per_pixel == 1,
                    "unsupported multi-sample image ROI"
                );
                let mut data = vec![0f32; image.plane_len(File)?];
                image.read_into(File, 0, &mut [&mut data[..]], &mut scratch)?;
                let (lo, hi) = tiff
                    .meta
                    .channel_display
                    .first()
                    .and_then(|c| c.range)
                    .map(|(a, b)| (a as f32, b as f32))
                    .unwrap_or_else(|| {
                        data.iter()
                            .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &x| {
                                (a.min(x), b.max(x))
                            })
                    });
                for &v in data.iter() {
                    let k = ((v - lo) * 255. / (hi - lo)).round() as u8;
                    rgba.extend(
                        tiff.meta
                            .channel_display
                            .first()
                            .map_or([k; 3], |c| c.lut[k as usize]),
                    );
                    rgba.push(if opts & 512 != 0 && v == 0. { 0 } else { alpha });
                }
            }
            bounds[2] = bounds[0] + size[0] as f32;
            bounds[3] = bounds[1] + size[1] as f32;
            Geometry::Image { size, rgba }
        } else if sub == 1 && kind == 1 {
            let start = 80usize
                .checked_add(body.index(72)?.checked_mul(2).context("invalid font")?)
                .context("invalid text")?;
            let chars = body.index(76)?;
            let text = body.string(start, chars)?;
            Geometry::Text {
                text,
                size: body.index(64)?.clamp(1, 4096) as f32,
                justification: ((body.int(68)? >> 8) & 3) as u8,
                angle: if version >= 225 {
                    body.float(start + 2 * chars)?.to_radians()
                } else {
                    0.
                },
            }
        } else if (kind == 1 || kind == 2) && sub == 0 {
            ensure!(
                bounds[2] > bounds[0] && bounds[3] > bounds[1],
                "empty ROI bounds"
            );
            if kind == 1 {
                Geometry::Rectangle {
                    corner: h.u16(54)? as f32 / 2.,
                }
            } else {
                Geometry::Oval
            }
        } else if kind == 3 && matches!(sub, 0 | 2) {
            let (a, b) = (h.xy(18)?.map(|v| v + 0.5), h.xy(26)?.map(|v| v + 0.5));
            let mut lines = vec![Outline {
                vertices: vec![a, b],
                closed: false,
            }];
            if sub == 2 {
                let head = bytes[53].max(1) as f32;
                arrow(&mut lines, a, b, head);
                if opts & 2 != 0 {
                    arrow(&mut lines, b, a, head);
                }
            }
            paths(lines, false, &mut bounds)?
        } else if matches!(kind, 0 | 4 | 5 | 7 | 8 | 9) && matches!(sub, 0 | 3 | 5) {
            let closed = matches!(kind, 0 | 7 | 8);
            // ImageJ stores the outline coordinates too for rotated rectangles
            // and elliptical selections. Its parametric description is more precise.
            let vertices = if kind == 7 && (sub == 3 || sub == 5) {
                rotated(h.xy(18)?, h.xy(26)?, h.float(52)?, sub == 3)?
            } else {
                let points = polygon(&body, floats, !closed)?;
                if opts & 1 != 0 && points.len() >= 3 {
                    super::spline::fit(&points, closed)?
                } else {
                    points
                }
            };
            ensure!(
                vertices.len() >= if closed { 3 } else { 2 },
                "too few ROI vertices"
            );
            paths(
                vec![Outline { vertices, closed }],
                closed && fill.is_some(),
                &mut bounds,
            )?
        } else {
            bail!("unsupported ImageJ ROI type {kind}, subtype {sub}")
        };
        Ok(Self {
            name,
            bounds,
            plane: if czt == [0; 3] {
                h.int(56)?.max(0) as u32
            } else {
                0
            },
            czt,
            geometry,
            stroke: h.color(40)?.unwrap_or([255, 255, 0, 255]),
            fill,
            width: width.max(1.),
            scale_width: version < 228 || opts & 8192 != 0,
            label: opts & 8 != 0,
            label_names: opts & 16 != 0,
            point_style: bytes[52],
            point_radius: [0.5, 1.5, 2.5, 3.5, 5.5, 8., 12.][(h.u16(34)? as usize).min(6)],
            point_numbers: opts & 1024 != 0,
        })
    }
}

fn extents(points: impl Iterator<Item = XY>) -> Result<[f32; 4]> {
    let mut b = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    for [x, y] in points {
        b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
    }
    ensure!(b.iter().all(|v| v.is_finite()), "empty ROI path");
    Ok(b)
}
fn polygon(h: &Header, floats: bool, line: bool) -> Result<Vec<XY>> {
    let n = h.u16(16)? as usize;
    let n = if n == 0 { h.index(18)? } else { n };
    ensure!(
        n <= h.0.len().saturating_sub(64) / if floats { 12 } else { 4 },
        "truncated coordinates"
    );
    let x = h.coord(10)?;
    let y = h.coord(8)?;
    let offset = if line { 0.5 } else { 0. };
    (0..n)
        .map(|i| {
            let [x, y] = if floats {
                [h.float(64 + 4 * n + 4 * i)?, h.float(64 + 8 * n + 4 * i)?]
            } else {
                [
                    x + h.coord(64 + 2 * i)?.max(0.),
                    y + h.coord(64 + 2 * n + 2 * i)?.max(0.),
                ]
            };
            Ok([x + offset, y + offset])
        })
        .collect()
}
fn arrow(lines: &mut Vec<Outline>, a: XY, b: XY, length: f32) {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let norm = dx.hypot(dy);
    if norm == 0. {
        return;
    }
    let scale = length.min(norm) / norm;
    let (dx, dy) = (dx * scale, dy * scale);
    lines.push(Outline {
        vertices: vec![
            [b[0] - dx - dy * 0.4, b[1] - dy + dx * 0.4],
            b,
            [b[0] - dx + dy * 0.4, b[1] - dy - dx * 0.4],
        ],
        closed: false,
    });
}
fn rotated(a: XY, b: XY, param: f32, ellipse: bool) -> Result<Vec<XY>> {
    let d = [(b[0] - a[0]) / 2., (b[1] - a[1]) / 2.];
    let len = d[0].hypot(d[1]);
    ensure!(len > 0. && param > 0., "invalid rotated ROI");
    let scale = if ellipse { param } else { param / (2. * len) };
    let v = [-d[1] * scale, d[0] * scale];
    let at = |s: f32, t: f32| {
        [
            a[0] + d[0] * (1. + s) + v[0] * t,
            a[1] + d[1] * (1. + s) + v[1] * t,
        ]
    };
    Ok(if ellipse {
        (0..96)
            .map(|i| {
                let (t, s) = (std::f32::consts::TAU * i as f32 / 96.).sin_cos();
                at(s, t)
            })
            .collect()
    } else {
        vec![at(-1., -1.), at(1., -1.), at(1., 1.), at(-1., 1.)]
    })
}

fn composite(h: &Header, words: usize) -> Result<Vec<Outline>> {
    ensure!(
        words <= h.0.len().saturating_sub(64) / 4,
        "truncated composite ROI"
    );
    let mut i = 0;
    let mut vertices = 0usize;
    let mut paths: Vec<Outline> = Vec::new();
    while i < words {
        let op = h.float(64 + 4 * i)?;
        i += 1;
        let n = match op {
            0. | 1. => 1,
            2. => 2,
            3. => 3,
            4. => 0,
            _ => bail!("invalid composite path command"),
        };
        vertices += if n > 1 { 16 } else { n };
        ensure!(vertices <= 1_000_000, "composite ROI has too many vertices");
        ensure!(words - i >= 2 * n, "short composite path command");
        let mut controls = [[0.; 2]; 4];
        for p in &mut controls[1..=n] {
            *p = h.xy(64 + 4 * i)?;
            i += 2;
        }
        if op == 0. {
            paths.push(Outline {
                vertices: vec![controls[1]],
                closed: false,
            });
            continue;
        }
        let path = paths.last_mut().context("composite path has no start")?;
        match n {
            0 => path.closed = true,
            1 => path.vertices.push(controls[1]),
            _ => {
                controls[0] = *path.vertices.last().context("empty path")?;
                for j in 1..=16 {
                    let t = j as f32 / 16.;
                    let mut p = controls;
                    for k in (1..=n).rev() {
                        for a in 0..k {
                            p[a] =
                                [0, 1].map(|axis| p[a][axis] + (p[a + 1][axis] - p[a][axis]) * t);
                        }
                    }
                    path.vertices.push(p[0]);
                }
            }
        }
    }
    Ok(paths)
}

fn paths(outlines: Vec<Outline>, fill: bool, bounds: &mut [f32; 4]) -> Result<Geometry> {
    *bounds = extents(outlines.iter().flat_map(|p| p.vertices.iter().copied()))?;
    let mut mesh: VertexBuffers<lyon_tessellation::math::Point, u32> = VertexBuffers::new();
    if fill {
        let mut builder = Path::builder();
        for p in &outlines {
            if let Some((a, rest)) = p.vertices.split_first() {
                builder.begin(point(a[0], a[1]));
                for b in rest {
                    builder.line_to(point(b[0], b[1]));
                }
                builder.end(p.closed);
            }
        }
        FillTessellator::new()
            .tessellate_path(
                &builder.build(),
                &FillOptions::even_odd(),
                &mut lyon_tessellation::geometry_builder::BuffersBuilder::new(
                    &mut mesh,
                    |v: lyon_tessellation::FillVertex| v.position(),
                ),
            )
            .map_err(|e| anyhow::anyhow!("invalid ROI fill: {e:?}"))?;
    }
    Ok(Geometry::Paths {
        outlines,
        fill_vertices: mesh.vertices.iter().map(|p| [p.x, p.y]).collect(),
        triangles: mesh.indices,
    })
}
