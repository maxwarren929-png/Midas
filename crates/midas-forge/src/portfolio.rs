//! A differentiable portfolio with the canonical engine's timing.
//!
//! At the close of day `t` the brain names a target; at the next open the book
//! moves `pace` of the way there and pays costs; at the next close it is
//! valued. Prices do not react to the agent, so the derivative of log wealth
//! with respect to every past decision is exact and is computed here in one
//! reverse sweep. There is no sampling and no critic.

use crate::panel::Panel;

/// Smooths |x| in turnover so that the objective is differentiable at zero.
const SMOOTH: f64 = 1e-6;

#[derive(Clone, Copy, Debug)]
pub struct Course<'a> {
    /// `days x assets` gross returns from the decision close to the next open.
    pub overnight: &'a [f64],
    /// `days x assets` gross returns from that open to the next close.
    pub intraday: &'a [f64],
    /// Cost per unit of traded notional.
    pub cost: f64,
}

impl<'a> Course<'a> {
    pub fn new(panel: &'a Panel, days: std::ops::Range<usize>, cost: f64) -> Self {
        let cells = days.start * panel.width()..days.end * panel.width();
        Self {
            overnight: &panel.overnight[cells.clone()],
            intraday: &panel.intraday[cells],
            cost,
        }
    }
}

/// Growth to the open, share kept after costs, and growth to the close.
struct Step {
    open_growth: f64,
    kept: f64,
    close_growth: f64,
}

/// What happened along a course.
#[derive(Default)]
pub struct Tape {
    slots: usize,
    steps: Vec<Step>,
    /// `days x slots` weights just before trading, just after, and at the close,
    /// cash first.
    before: Vec<f64>,
    after: Vec<f64>,
    closing: Vec<f64>,
    pub log_growth: Vec<f64>,
    pub turnover: Vec<f64>,
}

impl Tape {
    /// Closing weights after day `t`, cash first.
    pub fn weights(&self, t: usize) -> &[f64] {
        &self.closing[t * self.slots..(t + 1) * self.slots]
    }
}

/// Follow `target` (`days x (1 + assets)`, cash first) from `start`.
/// `pace[t]` is the fraction of the gap to target closed on day `t`.
pub fn follow(course: &Course<'_>, target: &[f64], pace: &[f64], start: &[f64]) -> Tape {
    let slots = start.len();
    let cells = target.len();
    let mut tape = Tape {
        slots,
        before: Vec::with_capacity(cells),
        after: Vec::with_capacity(cells),
        closing: Vec::with_capacity(cells),
        ..Tape::default()
    };
    let mut weights = start.to_vec();
    for (t, target) in target.chunks_exact(slots).enumerate() {
        let day = t * slots;
        let row = t * (slots - 1);
        let gross = |returns: &[f64], slot: usize| {
            if slot == 0 {
                1.0
            } else {
                returns[row + slot - 1]
            }
        };
        tape.before
            .extend((0..slots).map(|slot| weights[slot] * gross(course.overnight, slot)));
        let before = &mut tape.before[day..];
        let open_growth = before.iter().sum::<f64>();
        before.iter_mut().for_each(|value| *value /= open_growth);
        tape.after.extend(
            (0..slots).map(|slot| weights[slot] + pace[t] * (target[slot] - weights[slot])),
        );
        let after = &tape.after[day..];
        let turnover = (1..slots)
            .map(|slot| (after[slot] - before[slot]).hypot(SMOOTH) - SMOOTH)
            .sum::<f64>();
        let kept = 1.0 - course.cost * turnover;
        tape.closing
            .extend((0..slots).map(|slot| after[slot] * gross(course.intraday, slot)));
        let closing = &mut tape.closing[day..];
        let close_growth = closing.iter().sum::<f64>();
        closing.iter_mut().for_each(|value| *value /= close_growth);
        weights.copy_from_slice(closing);
        tape.log_growth
            .push(open_growth.ln() + kept.ln() + close_growth.ln());
        tape.turnover.push(turnover);
        tape.steps.push(Step {
            open_growth,
            kept,
            close_growth,
        });
    }
    tape
}

/// Reverse sweep. Given `slope[t]`, the derivative of the objective with
/// respect to the log growth of day `t`, return the derivatives with respect to
/// every target weight, the pace of each day, and the starting weights.
pub fn reverse(
    course: &Course<'_>,
    tape: &Tape,
    target: &[f64],
    pace: &[f64],
    start: &[f64],
    slope: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let slots = start.len();
    let days = tape.steps.len();
    let mut target_gradient = vec![0.0; target.len()];
    let mut pace_gradient = vec![0.0; days];
    let mut closing_gradient = vec![0.0; slots];
    let mut before_gradient = vec![0.0; slots];
    let mut weight_gradient = vec![0.0; slots];
    for t in (0..days).rev() {
        let step = &tape.steps[t];
        let row = t * (slots - 1);
        let day = t * slots..(t + 1) * slots;
        let (before, after) = (&tape.before[day.clone()], &tape.after[day]);
        let weights = if t == 0 { start } else { tape.weights(t - 1) };
        let drag = -course.cost * slope[t] / step.kept;
        let closing_center = dot(&closing_gradient, tape.weights(t));
        before_gradient.fill(0.0);
        for slot in 0..slots {
            let intraday = if slot == 0 {
                1.0
            } else {
                course.intraday[row + slot - 1]
            };
            let mut after_gradient =
                intraday * (slope[t] + closing_gradient[slot] - closing_center) / step.close_growth;
            if slot > 0 {
                let gap = after[slot] - before[slot];
                let side = drag * gap / gap.hypot(SMOOTH);
                after_gradient += side;
                before_gradient[slot] -= side;
            }
            let goal = t * slots + slot;
            target_gradient[goal] = pace[t] * after_gradient;
            pace_gradient[t] += after_gradient * (target[goal] - weights[slot]);
            weight_gradient[slot] = (1.0 - pace[t]) * after_gradient;
        }
        let before_center = dot(&before_gradient, before);
        for slot in 0..slots {
            let overnight = if slot == 0 {
                1.0
            } else {
                course.overnight[row + slot - 1]
            };
            weight_gradient[slot] +=
                overnight * (slope[t] + before_gradient[slot] - before_center) / step.open_growth;
        }
        closing_gradient.copy_from_slice(&weight_gradient);
    }
    (target_gradient, pace_gradient, closing_gradient)
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(l, r)| l * r).sum()
}
