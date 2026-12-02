//! Parametric natural cubic through polygon vertices. ImageJ spaces the knots
//! by the square root of chord length and extends closed paths across the seam.
use super::decode::XY;
use anyhow::{ensure, Result};

pub(super) fn fit(vertices: &[XY], closed: bool) -> Result<Vec<XY>> {
    ensure!(
        vertices.len() <= 250_000,
        "spline has too many control points"
    );
    let count = vertices.len();
    let pad = if closed { 7.min(count - 1) } else { 0 };
    let mut nodes = Vec::with_capacity(count + 2 * pad + 1);
    nodes.extend_from_slice(&vertices[count - pad..]);
    nodes.extend_from_slice(vertices);
    if closed {
        nodes.extend_from_slice(&vertices[..=pad]);
    }
    let last = nodes.len() - 1;
    let mut knots = vec![0f64; nodes.len()];
    let mut length = 0.;
    for (i, pair) in nodes.windows(2).enumerate() {
        let d = f64::from(pair[1][0] - pair[0][0]).hypot(f64::from(pair[1][1] - pair[0][1]));
        knots[i + 1] = knots[i] + d.sqrt().max(0.001);
        if (pad..last - pad).contains(&i) {
            length += d;
        }
    }
    // Thomas elimination on the two coordinate systems with the same diagonal.
    let mut upper = vec![0.; nodes.len()];
    let mut second = vec![[0f64; 2]; nodes.len()];
    for i in 1..last {
        let a = knots[i] - knots[i - 1];
        let b = knots[i + 1] - knots[i];
        let diag = 2. * (a + b) - a * upper[i - 1];
        upper[i] = b / diag;
        for axis in 0..2 {
            let rise = f64::from(nodes[i + 1][axis] - nodes[i][axis]) / b;
            let prior = f64::from(nodes[i][axis] - nodes[i - 1][axis]) / a;
            second[i][axis] = (6. * (rise - prior) - a * second[i - 1][axis]) / diag;
        }
    }
    for i in (1..last).rev() {
        second[i] = [0, 1].map(|axis| second[i][axis] - upper[i] * second[i + 1][axis]);
    }
    let samples = ((length / 2.) as usize).clamp(100, 250_000);
    let mut interval = pad;
    let end = last - pad;
    Ok((0..samples)
        .map(|i| {
            let u = knots[pad] + (knots[end] - knots[pad]) * i as f64 / (samples - 1) as f64;
            while interval + 1 < end && knots[interval + 1] < u {
                interval += 1;
            }
            let width = knots[interval + 1] - knots[interval];
            let b = (u - knots[interval]) / width;
            let a = 1. - b;
            [0, 1].map(|axis| {
                (a * f64::from(nodes[interval][axis])
                    + b * f64::from(nodes[interval + 1][axis])
                    + width * width / 6.
                        * ((a * a * a - a) * second[interval][axis]
                            + (b * b * b - b) * second[interval + 1][axis])) as f32
            })
        })
        .collect())
}
