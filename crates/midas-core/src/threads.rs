//! Where the simulation runs.
//!
//! Burn hands tensor operations to rayon. Called from an ordinary thread, each
//! of those calls wakes a pool worker and sleeps until it answers. The networks
//! here are tiny, so the waking cost more than the arithmetic. Running the
//! whole simulation on a worker of a one-thread pool removes every handoff.
//! Results do not depend on the thread count.

use crate::{MidasError, Result};
use rayon::ThreadPoolBuilder;

/// Runs `work` inside a rayon pool of its own: one thread, unless
/// `RAYON_NUM_THREADS` asks for more.
pub fn inside_pool<T: Send>(work: impl FnOnce() -> T + Send) -> Result<T> {
    // Zero tells rayon to read the environment variable itself.
    let threads = usize::from(std::env::var_os("RAYON_NUM_THREADS").is_none());
    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .stack_size(16 << 20)
        .thread_name(|index| format!("midas-{index}"))
        .build()
        .map_err(|error| MidasError::Config(format!("cannot start the thread pool: {error}")))?;
    Ok(pool.install(work))
}

#[cfg(test)]
mod tests {
    use super::inside_pool;

    #[test]
    fn work_runs_on_a_pool_worker_and_returns_its_value() {
        assert!(rayon::current_thread_index().is_none());
        assert_eq!(inside_pool(rayon::current_thread_index).unwrap(), Some(0));
    }
}
