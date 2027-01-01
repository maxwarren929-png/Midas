use crate::{MidasError, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RewardConfig {
    #[serde(default)]
    pub kind: RewardKind,
    #[serde(default)]
    pub drawdown_penalty_weight: f32,
    #[serde(default)]
    pub turnover_penalty_weight: f32,
    #[serde(default)]
    pub invalid_action_penalty: f32,
    #[serde(default = "default_bankruptcy_penalty")]
    pub bankruptcy_penalty: f32,
    #[serde(default = "default_reward_clip_min")]
    pub clip_min: f32,
    #[serde(default = "default_reward_clip_max")]
    pub clip_max: f32,
    /// Multiplier applied to the clipped reward only where it enters the
    /// learner. Daily log returns are ~1e-2, far below the output scale of an
    /// untrained critic; without scaling, critic noise dominates advantages.
    /// Accounting, metrics, and fitness always use the unscaled reward.
    #[serde(
        default = "default_learning_scale",
        skip_serializing_if = "is_default_learning_scale"
    )]
    pub learning_scale: f32,
}
fn default_learning_scale() -> f32 {
    1.0
}
fn is_default_learning_scale(value: &f32) -> bool {
    *value == default_learning_scale()
}
fn default_bankruptcy_penalty() -> f32 {
    1.0
}
fn default_reward_clip_min() -> f32 {
    -5.0
}
fn default_reward_clip_max() -> f32 {
    5.0
}
impl Default for RewardConfig {
    fn default() -> Self {
        Self {
            kind: RewardKind::LogReturn,
            drawdown_penalty_weight: 0.0,
            turnover_penalty_weight: 0.0,
            invalid_action_penalty: 0.05,
            bankruptcy_penalty: 1.0,
            clip_min: -5.0,
            clip_max: 5.0,
            learning_scale: default_learning_scale(),
        }
    }
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RewardKind {
    #[default]
    LogReturn,
    /// Legacy formulation using full running maximum drawdown and raw notional
    /// turnover. Retained for experiment and checkpoint reproducibility.
    RiskAdjustedReturn,
    /// Unit-safe formulation using only increases in running maximum drawdown
    /// and daily turnover divided by pre-step net worth.
    NormalizedRiskAdjustedReturn,
    /// Asymmetric Sortino convex upside reward: exponentially rewards trend runs
    /// and penalizes downside drops only.
    AsymmetricSortino,
}

impl RewardConfig {
    pub(super) fn validate(&self) -> Result<()> {
        let bad = |message: &str| Err(MidasError::Config(message.into()));
        for (name, value) in [
            (
                "reward.drawdown_penalty_weight",
                self.drawdown_penalty_weight,
            ),
            (
                "reward.turnover_penalty_weight",
                self.turnover_penalty_weight,
            ),
            ("reward.invalid_action_penalty", self.invalid_action_penalty),
            ("reward.bankruptcy_penalty", self.bankruptcy_penalty),
        ] {
            if !value.is_finite() || value < 0.0 {
                return bad(&format!("{name} must be finite and non-negative"));
            }
        }
        if !self.learning_scale.is_finite() || self.learning_scale <= 0.0 {
            return bad("reward.learning_scale must be finite and positive");
        }
        if !self.clip_min.is_finite() || !self.clip_max.is_finite() {
            return bad("reward clip bounds must be finite");
        }
        if self.clip_min >= self.clip_max {
            return bad("reward.clip_min must be less than clip_max");
        }
        Ok(())
    }
}
