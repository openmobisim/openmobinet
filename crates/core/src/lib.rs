//! The core of openmobinet, in pure Rust without Python: the kernels on plain arrays.
//!
//! [`graph`] holds the graph that is built once and searched many times; [`trees`] the shortest-path
//! trees and what is read from them (loaded flows, costs, routes); [`routes`] the k cheapest routes
//! of a pair; [`distinct`] the k cheapest that reach no group twice (transit routes); [`strategies`]
//! the optimal strategies of transit travellers.

pub mod distinct;
pub mod graph;
pub mod routes;
pub mod strategies;
pub mod trees;

use std::fmt;
use std::sync::{Arc, Mutex};

use rayon::prelude::*;

/// Why a kernel refused its input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(String);

impl Error {
    pub(crate) fn new(message: String) -> Self {
        Self(message)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

/// A kernel's result.
pub type Result<T> = std::result::Result<T, Error>;

/// The workspace's version, as Cargo writes it (for example `0.1.0-dev`).
#[must_use]
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// The pool of threads kept between calls, with the process that started it and its number of threads.
struct Kept {
    process: u32,
    threads: usize,
    pool: Arc<rayon::ThreadPool>,
}

/// One pool is kept: a call asking for another number of threads replaces it, so the threads alive do not add
/// up over a session.
static POOL: Mutex<Option<Kept>> = Mutex::new(None);

/// The number of threads a call runs on: `threads`, at most one per core; 0 asks for one per core.
fn threads_used(threads: usize) -> usize {
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    if threads == 0 { cores } else { threads.min(cores) }
}

/// The pool of `threads` threads, started at the first call that needs it.
fn pool(threads: usize) -> Result<Arc<rayon::ThreadPool>> {
    let process = std::process::id();
    let mut kept = POOL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match kept.take() {
        Some(now) if now.process == process && now.threads == threads => {
            let pool = Arc::clone(&now.pool);
            *kept = Some(now);
            return Ok(pool);
        }
        // A pool inherited through a fork: its threads live in the parent process only. It is left as it is,
        // never used and never asked to stop.
        Some(old) if old.process != process => std::mem::forget(old.pool),
        // A pool of another number of threads is let go: its threads end with the last call that uses it.
        _ => {}
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|error| Error::new(format!("the threads could not be started: {error}")))?;
    let pool = Arc::new(pool);
    *kept = Some(Kept { process, threads, pool: Arc::clone(&pool) });
    Ok(pool)
}

/// Applies `work` to each block of `size` items, on `threads` threads (0: one per core; never more than one per
/// core), and returns the blocks' results in the blocks' order. The blocks are the same at any number of
/// threads, so what `work` sums inside a block does not depend on it.
pub(crate) fn map_blocks<T, R, F>(
    threads: usize,
    items: &[T],
    size: usize,
    work: F,
) -> Result<Vec<R>>
where
    T: Sync,
    R: Send,
    F: Fn(&[T]) -> R + Sync + Send,
{
    let threads = threads_used(threads);
    if threads == 1 || items.len() <= size {
        return Ok(items.chunks(size).map(work).collect());
    }
    Ok(pool(threads)?.install(|| items.par_chunks(size).map(work).collect()))
}

#[cfg(test)]
mod tests {
    /// The version compiled into the crate is the one written in the workspace's `Cargo.toml`,
    /// read here from the file itself.
    #[test]
    fn version_is_the_one_written_in_the_workspace_manifest() {
        let manifest = include_str!("../../../Cargo.toml");
        let package = manifest.split("[workspace.package]").nth(1).expect("no [workspace.package]");
        let line = package
            .lines()
            .find(|l| l.trim_start().starts_with("version"))
            .expect("no version in [workspace.package]");
        let written = line.split('"').nth(1).expect("the version is not a quoted string");
        assert_eq!(super::version(), written);
    }
}
