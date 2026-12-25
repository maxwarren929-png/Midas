//! The forged brain: one small network shared by every asset.
//!
//! Each asset is scored by the same weights, given its own senses plus a pooled
//! summary of every other live asset. Sharing makes the brain indifferent to
//! asset order and universe size, and turns one market day into as many
//! training examples as there are assets.
//!
//! ```text
//! senses -> encoder -+-> judge -> score ----+
//!                    |                      +-> softmax over assets and cash
//!      mean over live assets -> cash score -+
//! ```

use crate::features;
use matrixmultiply::sgemm;
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};

pub const ENCODER: usize = 32;
pub const JUDGE: usize = 16;

const W1: usize = 0;
const B1: usize = W1 + features::COUNT * ENCODER;
const W2: usize = B1 + ENCODER;
const WC: usize = W2 + ENCODER * JUDGE;
const B2: usize = WC + ENCODER * JUDGE;
const W3: usize = B2 + JUDGE;
const W0: usize = W3 + JUDGE;
const B0: usize = W0 + JUDGE;
/// Logit of the fraction of the gap to target closed each day.
pub const PACE: usize = B0 + 1;
pub const PARAMETERS: usize = PACE + 1;

/// Parameter ranges that share a scale, used by weight decay and mutation.
pub const WEIGHT_BLOCKS: [std::ops::Range<usize>; 5] = [W1..B1, W2..WC, WC..B2, W3..W0, W0..B0];

pub fn random_parameters(conviction: f32, pace: f32, rng: &mut ChaCha8Rng) -> Vec<f32> {
    let mut parameters = vec![0.0; PARAMETERS];
    let mut fill = |range: std::ops::Range<usize>, scale: f32| {
        for value in &mut parameters[range] {
            let draw: f32 = StandardNormal.sample(rng);
            *value = draw * scale;
        }
    };
    fill(W1..B1, (features::COUNT as f32).sqrt().recip());
    fill(B1..W2, 0.5);
    fill(W2..WC, (ENCODER as f32).sqrt().recip());
    fill(WC..B2, (ENCODER as f32).sqrt().recip());
    fill(W3..W0, conviction * (JUDGE as f32).sqrt().recip());
    fill(W0..B0, conviction * (JUDGE as f32).sqrt().recip());
    parameters[PACE] = (pace / (1.0 - pace)).ln();
    parameters
}

pub fn pace(parameters: &[f32]) -> f64 {
    sigmoid(f64::from(parameters[PACE]))
}

pub fn sigmoid(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

/// Reusable activations for one contiguous window of days.
#[derive(Default)]
pub struct Workspace {
    days: usize,
    width: usize,
    count: Vec<f32>,
    z1: Vec<f32>,
    h1: Vec<f32>,
    context: Vec<f32>,
    z2: Vec<f32>,
    h2: Vec<f32>,
    pooled: Vec<f32>,
    keep: Vec<f32>,
    shared: Vec<f32>,
    d1: Vec<f32>,
    d2: Vec<f32>,
    spread: Vec<f32>,
    /// `days x (1 + width)` target weights, cash first.
    pub target: Vec<f64>,
}

/// Smooth, exponential-free rectifier that vectorises well.
fn activate(z: &[f32], h: &mut [f32]) {
    for (h, z) in h.iter_mut().zip(z) {
        *h = 0.5 * (z + (z * z + 1.0).sqrt()) - 0.5;
    }
}

fn chain(d: &mut [f32], z: &[f32]) {
    for (d, z) in d.iter_mut().zip(z) {
        *d *= 0.5 * (1.0 + z / (z * z + 1.0).sqrt());
    }
}

/// `c = beta * c + a * b`, or with `a` transposed when `transpose` is set.
/// Shapes are of the product: `c` is `m x n` and the inner dimension is `k`.
#[allow(clippy::too_many_arguments)]
fn multiply(
    (m, k, n): (usize, usize, usize),
    a: &[f32],
    transpose_a: bool,
    b: &[f32],
    transpose_b: bool,
    beta: f32,
    c: &mut [f32],
) {
    assert!(a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
    let strides = |transpose: bool, rows: usize, columns: usize| {
        if transpose {
            (1, rows as isize)
        } else {
            (columns as isize, 1)
        }
    };
    let ((rsa, csa), (rsb, csb)) = (strides(transpose_a, m, k), strides(transpose_b, k, n));
    // SAFETY: the assertion above proves every index reached by these row and
    // column strides lies inside its slice, and `c` is uniquely borrowed.
    unsafe {
        sgemm(
            m,
            k,
            n,
            1.0,
            a.as_ptr(),
            rsa,
            csa,
            b.as_ptr(),
            rsb,
            csb,
            beta,
            c.as_mut_ptr(),
            n as isize,
            1,
        );
    }
}

impl Workspace {
    /// Compute target weights for `days` consecutive rows of senses.
    ///
    /// `live` masks which assets may be held. `dropout` silences whole encoder
    /// units for the entire window and is used only while learning.
    pub fn forward(
        &mut self,
        parameters: &[f32],
        senses: &[f32],
        live: &[bool],
        width: usize,
        dropout: Option<(f32, &mut ChaCha8Rng)>,
    ) {
        assert_eq!(parameters.len(), PARAMETERS);
        assert_eq!(senses.len(), live.len() * features::COUNT);
        let rows = live.len();
        let days = rows / width;
        (self.days, self.width) = (days, width);
        self.keep.clear();
        self.keep.resize(ENCODER, 1.0);
        if let Some((rate, rng)) = dropout {
            for keep in &mut self.keep {
                *keep = if rng.gen_range(0.0..1.0_f32) < rate {
                    0.0
                } else {
                    1.0 / (1.0 - rate)
                };
            }
        }
        for (buffer, size) in [
            (&mut self.z1, rows * ENCODER),
            (&mut self.h1, rows * ENCODER),
            (&mut self.context, days * ENCODER),
            (&mut self.z2, rows * JUDGE),
            (&mut self.h2, rows * JUDGE),
            (&mut self.pooled, days * JUDGE),
        ] {
            zeroed(buffer, size);
        }
        self.count.clear();
        self.count.extend(
            live.chunks_exact(width)
                .map(|day| day.iter().filter(|live| **live).count().max(1) as f32),
        );

        multiply(
            (rows, features::COUNT, ENCODER),
            senses,
            false,
            &parameters[W1..B1],
            false,
            0.0,
            &mut self.z1,
        );
        for row in self.z1.as_chunks_mut::<ENCODER>().0 {
            add(row, &parameters[B1..W2]);
        }
        activate(&self.z1, &mut self.h1);
        for row in self.h1.as_chunks_mut::<ENCODER>().0 {
            for (value, keep) in row.iter_mut().zip(&self.keep) {
                *value *= keep;
            }
        }
        pool(
            &self.h1,
            live,
            &self.count,
            width,
            ENCODER,
            &mut self.context,
        );

        multiply(
            (rows, ENCODER, JUDGE),
            &self.h1,
            false,
            &parameters[W2..WC],
            false,
            0.0,
            &mut self.z2,
        );
        let shared = zeroed(&mut self.shared, days * JUDGE);
        multiply(
            (days, ENCODER, JUDGE),
            &self.context,
            false,
            &parameters[WC..B2],
            false,
            0.0,
            shared,
        );
        for (day, shared) in self
            .z2
            .chunks_exact_mut(width * JUDGE)
            .zip(shared.as_chunks_mut::<JUDGE>().0)
        {
            add(shared, &parameters[B2..W3]);
            for row in day.as_chunks_mut::<JUDGE>().0 {
                add(row, shared);
            }
        }
        activate(&self.z2, &mut self.h2);
        pool(&self.h2, live, &self.count, width, JUDGE, &mut self.pooled);

        self.target.clear();
        for t in 0..days {
            let start = self.target.len();
            let cash = dot(
                &self.pooled[t * JUDGE..(t + 1) * JUDGE],
                &parameters[W0..B0],
            ) + parameters[B0];
            self.target.push(f64::from(cash));
            for a in 0..width {
                let row = t * width + a;
                self.target.push(if live[row] {
                    f64::from(dot(
                        &self.h2[row * JUDGE..(row + 1) * JUDGE],
                        &parameters[W3..W0],
                    ))
                } else {
                    f64::NEG_INFINITY
                });
            }
            softmax(&mut self.target[start..]);
        }
    }

    /// Accumulate parameter gradients given the gradient of the objective with
    /// respect to every target weight from the preceding `forward`.
    pub fn backward(
        &mut self,
        parameters: &[f32],
        senses: &[f32],
        live: &[bool],
        target_gradient: &[f64],
        gradient: &mut [f32],
    ) {
        let (days, width) = (self.days, self.width);
        let rows = days * width;
        let d2 = zeroed(&mut self.d2, rows * JUDGE);
        for t in 0..days {
            let day = t * (width + 1)..(t + 1) * (width + 1);
            let (weights, slopes) = (&self.target[day.clone()], &target_gradient[day]);
            let center = weights.iter().zip(slopes).map(|(p, g)| p * g).sum::<f64>();
            let score = |slot: usize| (weights[slot] * (slopes[slot] - center)) as f32;
            let cash = score(0);
            gradient[B0] += cash;
            axpy(
                cash,
                &self.pooled[t * JUDGE..(t + 1) * JUDGE],
                &mut gradient[W0..B0],
            );
            for a in (0..width).filter(|a| live[t * width + a]) {
                let span = (t * width + a) * JUDGE..(t * width + a + 1) * JUDGE;
                let slope = score(a + 1);
                axpy(slope, &self.h2[span.clone()], &mut gradient[W3..W0]);
                axpy(slope, &parameters[W3..W0], &mut d2[span.clone()]);
                axpy(cash / self.count[t], &parameters[W0..B0], &mut d2[span]);
            }
        }
        chain(d2, &self.z2);
        multiply(
            (ENCODER, rows, JUDGE),
            &self.h1,
            true,
            d2,
            false,
            1.0,
            &mut gradient[W2..WC],
        );
        let shared = zeroed(&mut self.shared, days * JUDGE);
        for (day, shared) in d2
            .chunks_exact(width * JUDGE)
            .zip(shared.as_chunks_mut::<JUDGE>().0)
        {
            for row in day.as_chunks::<JUDGE>().0 {
                add(shared, row);
            }
            add(&mut gradient[B2..W3], shared);
        }
        multiply(
            (ENCODER, days, JUDGE),
            &self.context,
            true,
            shared,
            false,
            1.0,
            &mut gradient[WC..B2],
        );

        let d1 = zeroed(&mut self.d1, rows * ENCODER);
        multiply(
            (rows, JUDGE, ENCODER),
            d2,
            false,
            &parameters[W2..WC],
            true,
            0.0,
            d1,
        );
        let pooled = zeroed(&mut self.spread, days * ENCODER);
        multiply(
            (days, JUDGE, ENCODER),
            shared,
            false,
            &parameters[WC..B2],
            true,
            0.0,
            pooled,
        );
        for (row, d1) in d1.as_chunks_mut::<ENCODER>().0.iter_mut().enumerate() {
            if !live[row] {
                d1.fill(0.0);
                continue;
            }
            let t = row / width;
            axpy(
                self.count[t].recip(),
                &pooled[t * ENCODER..(t + 1) * ENCODER],
                d1,
            );
            for (value, keep) in d1.iter_mut().zip(&self.keep) {
                *value *= keep;
            }
        }
        chain(d1, &self.z1);
        for row in d1.as_chunks::<ENCODER>().0 {
            add(&mut gradient[B1..W2], row);
        }
        multiply(
            (features::COUNT, rows, ENCODER),
            senses,
            true,
            d1,
            false,
            1.0,
            &mut gradient[W1..B1],
        );
    }
}

/// Reuse `buffer`; fresh allocations this large go back to the kernel on every
/// free, and refaulting them cost a third of the run.
fn zeroed(buffer: &mut Vec<f32>, size: usize) -> &mut [f32] {
    buffer.clear();
    buffer.resize(size, 0.0);
    buffer
}

fn pool(
    values: &[f32],
    live: &[bool],
    count: &[f32],
    width: usize,
    size: usize,
    pooled: &mut [f32],
) {
    for (row, values) in values.chunks_exact(size).enumerate() {
        if live[row] {
            let t = row / width;
            axpy(
                count[t].recip(),
                values,
                &mut pooled[t * size..(t + 1) * size],
            );
        }
    }
}

fn softmax(scores: &mut [f64]) {
    let highest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.0;
    for score in scores.iter_mut() {
        *score = (*score - highest).exp();
        total += *score;
    }
    for score in scores {
        *score /= total;
    }
}

fn add(target: &mut [f32], source: &[f32]) {
    axpy(1.0, source, target);
}

fn axpy(scale: f32, source: &[f32], target: &mut [f32]) {
    for (target, source) in target.iter_mut().zip(source) {
        *target += scale * source;
    }
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(l, r)| l * r).sum()
}
