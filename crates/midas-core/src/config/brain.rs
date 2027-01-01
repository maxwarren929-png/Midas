use super::market::FeatureKind;
use crate::{MidasError, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BrainConfig {
    pub architecture_version: u32,
    pub hidden_layers: Vec<usize>,
    pub memory_size: usize,
    #[serde(default = "default_activation")]
    pub activation: Activation,
    #[serde(default = "default_policy")]
    pub policy: PolicyKind,
    #[serde(default)]
    pub traits: EvolvableTraitsConfig,
    #[serde(default)]
    pub action_distribution: ActionDistributionConfig,
    #[serde(default)]
    pub trading: TradingConfig,
    #[serde(default, skip_serializing_if = "MomentumConfig::is_default")]
    pub momentum: MomentumConfig,
}
fn default_activation() -> Activation {
    Activation::Gelu
}
fn default_policy() -> PolicyKind {
    PolicyKind::BurnActorCritic
}

impl BrainConfig {
    pub(super) fn validate(&self) -> Result<()> {
        let bad = |message: &str| Err(MidasError::Config(message.into()));
        if self.architecture_version == 0
            || self.hidden_layers.is_empty()
            || self.hidden_layers.contains(&0)
            || self.memory_size == 0
        {
            return bad("brain architecture dimensions must be positive");
        }
        if !self.action_distribution.kind.is_independent_beta()
            || !self.action_distribution.minimum_shape.is_finite()
            || !self.action_distribution.maximum_shape.is_finite()
            || !self.action_distribution.latent_epsilon.is_finite()
            || self.action_distribution.minimum_shape <= 0.0
            || self.action_distribution.maximum_shape <= self.action_distribution.minimum_shape
            || !(0.0..0.5).contains(&self.action_distribution.latent_epsilon)
            || self.action_distribution.latent_epsilon == 0.0
        {
            return bad("bounded impulse Beta action distribution parameters are invalid");
        }
        if !self.trading.maximum_trade_fraction.is_finite()
            || self.trading.maximum_trade_fraction <= 0.0
            || self.trading.maximum_trade_fraction > 1.0
        {
            return bad("brain.trading.maximum_trade_fraction must be in (0, 1]");
        }
        if !self.trading.target_adjustment_rate.is_finite()
            || self.trading.target_adjustment_rate <= 0.0
            || self.trading.target_adjustment_rate > 1.0
        {
            return bad("brain.trading.target_adjustment_rate must be in (0, 1]");
        }
        self.momentum.validate()?;
        for (name, value) in [
            ("learning_rate", &self.traits.learning_rate),
            ("entropy_coefficient", &self.traits.entropy_coefficient),
            ("action_temperature", &self.traits.action_temperature),
            ("temperature_decay", &self.traits.temperature_decay),
            ("drawdown_sensitivity", &self.traits.drawdown_sensitivity),
            ("turnover_sensitivity", &self.traits.turnover_sensitivity),
            ("maximum_allocation", &self.traits.maximum_allocation),
        ] {
            value.validate(name)?;
        }
        if self.traits.maximum_allocation.minimum <= 0.0
            || self.traits.maximum_allocation.maximum > 1.0
        {
            return bad("maximum allocation trait bounds must be within (0, 1]");
        }
        if self.traits.learning_rate.minimum <= 0.0
            || self.traits.action_temperature.minimum <= 0.0
            || self.traits.temperature_decay.minimum < 0.0
            || self.traits.temperature_decay.maximum > 1.0
        {
            return bad("learning and action-temperature trait bounds are invalid");
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Activation {
    Relu,
    Gelu,
    Silu,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyKind {
    Cash,
    Random,
    EqualWeight,
    BuyAndHold,
    BurnActorCritic,
    Momentum,
}

/// Point-in-time cross-sectional momentum benchmark configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MomentumConfig {
    #[serde(default = "default_momentum_signal_feature")]
    pub signal_feature: FeatureKind,
    #[serde(default)]
    pub minimum_signal: f32,
}

fn default_momentum_signal_feature() -> FeatureKind {
    FeatureKind::Return20
}

impl MomentumConfig {
    pub fn is_default(&self) -> bool {
        self == &Self::default()
    }

    fn validate(&self) -> Result<()> {
        if !self.minimum_signal.is_finite() {
            return Err(MidasError::Config(
                "brain.momentum.minimum_signal must be finite".into(),
            ));
        }
        Ok(())
    }
}

impl Default for MomentumConfig {
    fn default() -> Self {
        Self {
            signal_feature: default_momentum_signal_feature(),
            minimum_signal: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionDistributionKind {
    BoundedImpulseBeta,
    #[serde(rename = "bounded_stick_breaking")]
    BoundedStickBreaking,
    /// Same Beta latents as `BoundedImpulseBeta`, but each latent names a
    /// target portfolio weight instead of an open-ended trade. A latent of 0.5
    /// is one equal-weight slot, so an uninformed policy holds the market
    /// rather than drifting into positions.
    TargetWeightBeta,
}

impl ActionDistributionKind {
    /// Whether the kind is implemented by the independent Beta policy head.
    pub fn is_independent_beta(self) -> bool {
        matches!(self, Self::BoundedImpulseBeta | Self::TargetWeightBeta)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssetOrder {
    Stable,
    EpisodeRotated,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionDistributionConfig {
    #[serde(default = "default_action_distribution_kind")]
    pub kind: ActionDistributionKind,
    #[serde(default = "default_minimum_shape")]
    pub minimum_shape: f32,
    #[serde(default = "default_maximum_shape")]
    pub maximum_shape: f32,
    #[serde(default = "default_latent_epsilon")]
    pub latent_epsilon: f32,
    #[serde(default = "default_asset_order")]
    pub asset_order: AssetOrder,
}

fn default_action_distribution_kind() -> ActionDistributionKind {
    ActionDistributionKind::BoundedImpulseBeta
}
fn default_minimum_shape() -> f32 {
    0.1
}
fn default_maximum_shape() -> f32 {
    100.0
}
fn default_latent_epsilon() -> f32 {
    1e-6
}
fn default_asset_order() -> AssetOrder {
    AssetOrder::Stable
}

impl Default for ActionDistributionConfig {
    fn default() -> Self {
        Self {
            kind: default_action_distribution_kind(),
            minimum_shape: default_minimum_shape(),
            maximum_shape: default_maximum_shape(),
            latent_epsilon: default_latent_epsilon(),
            asset_order: default_asset_order(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TradingConfig {
    #[serde(default = "default_maximum_trade_fraction")]
    pub maximum_trade_fraction: f64,
    /// Fraction of the gap to the target weight closed per step. Only used by
    /// `target_weight_beta`; values below one trade less on daily noise.
    #[serde(
        default = "default_target_adjustment_rate",
        skip_serializing_if = "is_default_target_adjustment_rate"
    )]
    pub target_adjustment_rate: f64,
}

fn default_maximum_trade_fraction() -> f64 {
    0.05
}
fn default_target_adjustment_rate() -> f64 {
    1.0
}
fn is_default_target_adjustment_rate(value: &f64) -> bool {
    *value == default_target_adjustment_rate()
}

impl Default for TradingConfig {
    fn default() -> Self {
        Self {
            maximum_trade_fraction: default_maximum_trade_fraction(),
            target_adjustment_rate: default_target_adjustment_rate(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvolvableTraitConfig {
    pub initial: f32,
    pub minimum: f32,
    pub maximum: f32,
    pub mutation_scale: f32,
    pub evolvable: bool,
}

impl EvolvableTraitConfig {
    pub(super) fn validate(&self, name: &str) -> Result<()> {
        if !self.initial.is_finite()
            || !self.minimum.is_finite()
            || !self.maximum.is_finite()
            || !self.mutation_scale.is_finite()
            || self.minimum > self.initial
            || self.initial > self.maximum
            || self.mutation_scale < 0.0
        {
            return Err(MidasError::Config(format!(
                "invalid evolvable trait {name}"
            )));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvolvableTraitsConfig {
    pub learning_rate: EvolvableTraitConfig,
    pub entropy_coefficient: EvolvableTraitConfig,
    pub action_temperature: EvolvableTraitConfig,
    pub temperature_decay: EvolvableTraitConfig,
    pub drawdown_sensitivity: EvolvableTraitConfig,
    pub turnover_sensitivity: EvolvableTraitConfig,
    pub maximum_allocation: EvolvableTraitConfig,
}

impl Default for EvolvableTraitsConfig {
    fn default() -> Self {
        let fixed = |initial, minimum, maximum| EvolvableTraitConfig {
            initial,
            minimum,
            maximum,
            mutation_scale: 0.0,
            evolvable: false,
        };
        Self {
            learning_rate: fixed(0.0003, 0.00001, 0.01),
            entropy_coefficient: fixed(0.01, 0.0, 0.1),
            action_temperature: fixed(1.0, 0.1, 3.0),
            temperature_decay: fixed(0.999, 0.9, 1.0),
            drawdown_sensitivity: fixed(0.1, 0.0, 2.0),
            turnover_sensitivity: fixed(0.01, 0.0, 1.0),
            maximum_allocation: fixed(0.5, 0.01, 1.0),
        }
    }
}
