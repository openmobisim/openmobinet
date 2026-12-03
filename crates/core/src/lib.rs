//! The core of openmobinet, in pure Rust without Python: the kernels on plain arrays.
//!
//! [`graph`] holds the graph that is built once and searched many times; [`trees`] the least-cost
//! trees and what is read from them (loaded flows, costs, routes).

pub mod graph;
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

/// The pools of threads already started, by their number of threads: a pool is started once and
/// used by every later call that asks for the same number.
static POOLS: Mutex<Vec<(usize, Arc<rayon::ThreadPool>)>> = Mutex::new(Vec::new());

/// The pool of `threads` threads; 0 asks for one thread per core.
fn pool(threads: usize) -> Result<Arc<rayon::ThreadPool>> {
    let mut pools = POOLS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((_, pool)) = pools.iter().find(|(n, _)| *n == threads) {
        return Ok(Arc::clone(pool));
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|error| Error::new(format!("the threads could not be started: {error}")))?;
    let pool = Arc::new(pool);
    pools.push((threads, Arc::clone(&pool)));
    Ok(pool)
}

/// Applies `work` to each block of `size` items, on `threads` threads (0: one per core), and
/// returns the blocks' results in the blocks' order. The blocks are the same at any number of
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
