use crate::{
    MidasError, Result,
    metrics::{AllocationStats, MetricsCollector},
};

use super::{
    DomainEvent, SimulationEngine, SimulationLifecycle, SimulationReport,
    transaction::{StepAbort, StepTransaction},
};

impl SimulationEngine {
    fn lifecycle_error(reason: &str) -> MidasError {
        if let Some(message) = reason.strip_prefix("configuration error: ") {
            MidasError::Config(message.into())
        } else if let Some(message) = reason.strip_prefix("market data error: ") {
            MidasError::Data(message.into())
        } else if let Some(message) = reason.strip_prefix("accounting invariant failed: ") {
            MidasError::Accounting(message.into())
        } else if let Some(message) = reason.strip_prefix("policy error: ") {
            MidasError::Policy(message.into())
        } else if let Some(message) = reason.strip_prefix("checkpoint error: ") {
            MidasError::Checkpoint(message.into())
        } else {
            MidasError::Policy(reason.into())
        }
    }

    pub fn run(&mut self) -> Result<SimulationReport> {
        match &self.lifecycle {
            SimulationLifecycle::Completed => return Ok(self.report()),
            SimulationLifecycle::Failed { reason } => {
                return Err(Self::lifecycle_error(reason));
            }
            SimulationLifecycle::Initialized | SimulationLifecycle::Running => {}
        }
        self.lifecycle = SimulationLifecycle::Running;
        while self.next_step + 1 < self.features.len() {
            self.step()?;
        }
        if let Err(error) = self.flush_learning() {
            self.lifecycle = SimulationLifecycle::Failed {
                reason: error.to_string(),
            };
            return Err(error);
        }
        self.lifecycle = SimulationLifecycle::Completed;
        let date = self.features.last().expect("validated features").date;
        self.emit(DomainEvent::TimelineCompleted { date });
        Ok(self.report())
    }

    /// Rewind a completed run to the start of its split for another training
    /// pass. Living agents keep their trained lifetime parameters, optimizer
    /// moments, and learner state; portfolios, recurrent memory, exploration
    /// temperature, and metrics restart so each pass is scored on its own.
    /// Re-running `simulate` does not do this: it builds a fresh population.
    pub fn begin_training_pass(&mut self) -> Result<()> {
        if self.lifecycle != SimulationLifecycle::Completed {
            return Err(MidasError::Config(
                "another training pass requires a completed run".into(),
            ));
        }
        let birth_date = self.features[0].date;
        let starting_cash = self.config.simulation.starting_cash;
        for agent in self.agents.iter_mut().filter(|agent| agent.state.alive) {
            agent.state.begin_episode(birth_date, starting_cash);
            agent.policy.reset_episode_state();
        }
        self.metrics = MetricsCollector::default();
        self.domain_events.clear();
        self.report_traces.clear();
        self.next_step = 0;
        self.lifecycle = SimulationLifecycle::Initialized;
        let living = self
            .agents
            .iter()
            .filter(|agent| agent.state.alive)
            .map(|agent| agent.state.id)
            .collect::<Vec<_>>();
        for agent_id in living {
            self.emit(DomainEvent::AgentBorn {
                agent_id,
                date: birth_date,
            });
        }
        Ok(())
    }

    /// Run `passes` complete passes over the split, learning throughout.
    pub fn run_passes(&mut self, passes: usize) -> Result<SimulationReport> {
        if passes == 0 {
            return Err(MidasError::Config("passes must be positive".into()));
        }
        let mut report = self.run()?;
        for _ in 1..passes {
            self.begin_training_pass()?;
            report = self.run()?;
        }
        Ok(report)
    }

    pub fn run_steps(&mut self, count: usize) -> Result<()> {
        match &self.lifecycle {
            SimulationLifecycle::Completed => return Ok(()),
            SimulationLifecycle::Failed { reason } => {
                return Err(Self::lifecycle_error(reason));
            }
            SimulationLifecycle::Initialized | SimulationLifecycle::Running => {}
        }
        self.lifecycle = SimulationLifecycle::Running;
        for _ in 0..count {
            if self.next_step + 1 >= self.features.len() {
                break;
            }
            self.step()?;
        }
        Ok(())
    }

    fn step(&mut self) -> Result<()> {
        let agents = match self.fork_agents() {
            Ok(agents) => agents,
            Err(error) => {
                let reason = error.to_string();
                self.lifecycle = SimulationLifecycle::Failed {
                    reason: reason.clone(),
                };
                return Err(error);
            }
        };
        let transaction = StepTransaction {
            agents,
            next_agent_id: self.next_agent_id,
            events: Vec::new(),
            replacement: None,
            evolution: self.evolution.clone(),
            allocation_stats: AllocationStats::default(),
            traces: Vec::new(),
        };
        let mut transaction = transaction;
        match self.execute_step(&mut transaction) {
            Ok(()) => match self.commit_step(transaction) {
                Ok(()) => Ok(()),
                Err(error) => {
                    self.lifecycle = SimulationLifecycle::Failed {
                        reason: error.to_string(),
                    };
                    Err(error)
                }
            },
            Err(StepAbort::Error(error)) => {
                let reason = error.to_string();
                self.lifecycle = SimulationLifecycle::Failed {
                    reason: reason.clone(),
                };
                Err(error)
            }
            Err(StepAbort::FatalExperiment { event, reason }) => {
                self.emit(event);
                self.lifecycle = SimulationLifecycle::Failed {
                    reason: reason.clone(),
                };
                Err(MidasError::Policy(reason))
            }
        }
    }

    fn flush_learning(&mut self) -> Result<()> {
        let mut agents = self.fork_agents()?;
        let mut events = Vec::new();
        let mut traces = Vec::new();
        let date = self.features.last().expect("validated features").date;
        for agent in &mut agents {
            if agent.state.alive {
                self.finish_learning_episode(
                    agent,
                    date,
                    agent.state.portfolio.net_worth,
                    true,
                    &mut events,
                    &mut traces,
                )?;
            }
        }
        self.agents = agents;
        for event in events {
            self.emit(event);
        }
        self.report_traces.extend(traces);
        Ok(())
    }
}
