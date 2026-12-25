//! Session management for in-process prompt rendering.
//!
//! When starship runs as an in-process library (feature `in-process`), this module
//! provides persistent cross-invocation caching so that expensive operations like
//! git status detection don't need to be recomputed from scratch on every prompt
//! render within the same shell session.
//!
//! # Architecture
//!
//! - [`Session`] is a handle that the FFI host (zsh module, pwsh module) holds.
//!   It wraps an `Arc<SessionState>` and has a unique `id`.
//! - [`SessionState`] owns all caches: config, git repo discovery, git repo status,
//!   and directory contents. Each cache entry is keyed by path and invalidated
//!   based on TTL and filesystem metadata (mtime, size).
//! - A global registry maps session IDs to weak references, allowing [`Context`]
//!   to find its session during rendering without threading a reference through
//!   the entire module tree.
//!
//! # Cache Invalidation
//!
//! - **Config**: invalidated when the config file's mtime or size changes.
//! - **Git repo discovery**: invalidated after TTL expiry (path-keyed).
//! - **Git repo status**: invalidated after TTL expiry, OR when `.git/index`,
//!   `HEAD`, or `packed-refs` mtime changes (catches staged changes immediately).
//! - **Directory contents**: invalidated after TTL expiry.
//! - **TTL**: controlled by `STARSHIP_NATIVE_TTL_MS` env var (default 1000ms).
//! - **Force recompute**: set `STARSHIP_NATIVE_NO_CACHE=1` to bypass all caches.

use crate::config::StarshipConfig;
use crate::configs::StarshipRootConfig;
use crate::configs::git_metrics::GitMetricsMode;
use crate::context::{DirContents, GitRepo, JJRepo, Properties, Target};
use std::collections::HashMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::{Arc, atomic};
use std::time::{Duration, Instant};

// Re-export types used by context and modules.
pub use crate::config::StarshipConfig as ConfigForSession;

/// Default cache TTL: 5 second. This means cached results are reused across
/// rapid prompt redraws (e.g. holding down a key in ZLE) but expire quickly
/// enough that the user sees timely updates after git operations.
const DEFAULT_TTL_MS: u64 = 5000;

/// Environment variable to override the cache TTL in milliseconds.
const TTL_ENV: &str = "STARSHIP_NATIVE_TTL_MS";

/// Set this to "1" to disable all caching (force full recompute every render).
const NO_CACHE_ENV: &str = "STARSHIP_NATIVE_NO_CACHE";

// ---------------------------------------------------------------------------
// Cache entry helpers
// ---------------------------------------------------------------------------

/// A cache entry with TTL and optional filesystem metadata for fine-grained
/// invalidation.
struct CacheEntry<T> {
    value: T,
    created: Instant,
    /// Path this entry was computed for.
    path: PathBuf,
    /// Additional invalidation files with their observed mtimes.
    /// If any of these files' mtime has changed, the entry is stale.
    invalidation_files: Vec<(PathBuf, Option<std::time::SystemTime>)>,
}

impl<T> CacheEntry<T> {
    fn new(value: T, path: PathBuf, created: Instant) -> Self {
        Self {
            value,
            created,
            path,
            invalidation_files: Vec::new(),
        }
    }

    fn with_invalidation(mut self, files: Vec<(PathBuf, Option<std::time::SystemTime>)>) -> Self {
        self.invalidation_files = files;
        self
    }

    /// Check if this entry is still valid given the current TTL and filesystem state.
    fn is_valid(&self, ttl: Duration) -> bool {
        // Check TTL
        if self.created.elapsed() > ttl {
            return false;
        }
        // Check invalidation files
        for (file, recorded_mtime) in &self.invalidation_files {
            let current_mtime = std::fs::metadata(file).ok().and_then(|m| m.modified().ok());
            if current_mtime != *recorded_mtime {
                return false;
            }
        }
        true
    }
}

/// Configuration that changes the result of a `git_metrics` computation.
///
/// `git_metrics` supports `unstaged`/`all` modes and ignores submodules on
/// request; a cache hit computed for different settings would report the
/// wrong line counts. Keep those values alongside the cached metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GitMetricsCacheKey {
    mode: GitMetricsMode,
    ignore_submodules: bool,
    use_git_executable: bool,
}

type GitMetricsCache = Option<(GitMetricsCacheKey, CacheEntry<(usize, usize)>)>;

// ---------------------------------------------------------------------------
// SessionState
// ---------------------------------------------------------------------------

/// Holds all cross-invocation caches for a single shell session.
///
/// All fields are behind `parking_lot::Mutex` so that reads (checking validity,
/// cloning cached values) and writes (populating caches) don't block each other
/// for long. The critical sections are very short — just pointer swaps and
/// metadata checks.
pub struct SessionState {
    /// Cached parsed configuration: (path, mtime, size, config, root_config).
    config_cache: parking_lot::Mutex<
        Option<(
            PathBuf,
            Option<std::time::SystemTime>,
            u64,
            Arc<StarshipConfig>,
            Arc<StarshipRootConfig>,
        )>,
    >,

    /// Cached git repository status (the expensive one).
    repo_status_cache:
        parking_lot::Mutex<Option<CacheEntry<Option<Arc<crate::modules::git_status::RepoStatus>>>>>,

    /// Cached git repository discovery result (ancestor walk + config load).
    git_repo_cache: parking_lot::Mutex<Option<CacheEntry<Result<GitRepo, String>>>>,

    /// Cached Jujutsu repository discovery/current-change state.
    jj_repo_cache: parking_lot::Mutex<Option<CacheEntry<Arc<JJRepo>>>>,

    /// Cached git metrics result (blob diff line counts).
    /// Keyed by repo root with the same invalidation as repo_status_cache.
    git_metrics_cache: parking_lot::Mutex<GitMetricsCache>,

    /// Cached directory contents (error stored as string to be cloneable).
    dir_contents_cache: parking_lot::Mutex<Option<CacheEntry<Result<DirContents, String>>>>,

    /// Cached binary path resolution (which::which results).
    binary_cache: parking_lot::Mutex<HashMap<OsString, (Option<PathBuf>, Instant)>>,

    /// Cache hit/miss counters.
    stats: SessionStatsCounters,
}

#[derive(Debug, Default)]
pub struct SessionStatsCounters {
    pub config_hits: atomic::AtomicU64,
    pub config_misses: atomic::AtomicU64,
    pub repo_status_hits: atomic::AtomicU64,
    pub repo_status_misses: atomic::AtomicU64,
    pub git_repo_hits: atomic::AtomicU64,
    pub git_repo_misses: atomic::AtomicU64,
    pub git_metrics_hits: atomic::AtomicU64,
    pub git_metrics_misses: atomic::AtomicU64,
    pub jj_repo_hits: atomic::AtomicU64,
    pub jj_repo_misses: atomic::AtomicU64,
    pub dir_contents_hits: atomic::AtomicU64,
    pub dir_contents_misses: atomic::AtomicU64,
    pub binary_path_hits: atomic::AtomicU64,
    pub binary_path_misses: atomic::AtomicU64,
    pub renders: atomic::AtomicU64,
}

/// Cache performance counters.
#[derive(Debug, Clone, Default)]
pub struct SessionStats {
    pub config_hits: u64,
    pub config_misses: u64,
    pub repo_status_hits: u64,
    pub repo_status_misses: u64,
    pub git_repo_hits: u64,
    pub git_repo_misses: u64,
    pub git_metrics_hits: u64,
    pub git_metrics_misses: u64,
    pub jj_repo_hits: u64,
    pub jj_repo_misses: u64,
    pub dir_contents_hits: u64,
    pub dir_contents_misses: u64,
    pub binary_path_hits: u64,
    pub binary_path_misses: u64,
    pub renders: u64,
}

impl SessionState {
    pub fn new() -> Self {
        Self {
            config_cache: parking_lot::Mutex::new(None),
            repo_status_cache: parking_lot::Mutex::new(None),
            git_repo_cache: parking_lot::Mutex::new(None),
            jj_repo_cache: parking_lot::Mutex::new(None),
            dir_contents_cache: parking_lot::Mutex::new(None),
            git_metrics_cache: parking_lot::Mutex::new(None),
            binary_cache: parking_lot::Mutex::new(HashMap::new()),
            stats: SessionStatsCounters::default(),
        }
    }

    /// Returns the current TTL from the environment, or the default.
    fn ttl() -> Duration {
        let ms = std::env::var(TTL_ENV)
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(DEFAULT_TTL_MS);
        Duration::from_millis(ms)
    }

    /// Returns true if caching is completely disabled.
    fn no_cache() -> bool {
        std::env::var(NO_CACHE_ENV).ok().as_deref() == Some("1")
    }

    // -- Config cache -------------------------------------------------------

    pub fn get_config(
        &self,
        config_path: &Path,
    ) -> Option<(Arc<StarshipConfig>, Arc<StarshipRootConfig>)> {
        if Self::no_cache() {
            self.stats
                .config_misses
                .fetch_add(1, atomic::Ordering::Relaxed);
            return None;
        }

        let (mtime, size) = std::fs::metadata(config_path)
            .ok()
            .map(|m| (m.modified().ok(), m.len()))
            .unwrap_or((None, 0));

        let cache = self.config_cache.lock();
        if let Some((ref cached_path, ref cached_mtime, cached_size, ref config, ref root_config)) =
            *cache
        {
            if cached_path == config_path && *cached_mtime == mtime && cached_size == size {
                self.stats
                    .config_hits
                    .fetch_add(1, atomic::Ordering::Relaxed);
                return Some((Arc::clone(config), Arc::clone(root_config)));
            }
        }

        self.stats
            .config_misses
            .fetch_add(1, atomic::Ordering::Relaxed);
        None
    }

    pub fn put_config(
        &self,
        config_path: PathBuf,
        config: Arc<StarshipConfig>,
        root_config: Arc<StarshipRootConfig>,
    ) {
        let mtime_size = std::fs::metadata(&config_path)
            .ok()
            .map(|m| (m.modified().ok(), m.len()))
            .unwrap_or((None, 0));
        let mut cache = self.config_cache.lock();
        *cache = Some((config_path, mtime_size.0, mtime_size.1, config, root_config));
    }

    // -- Repo status cache --------------------------------------------------

    /// Returns the cached repo status snapshot, if still valid.
    /// The status is keyed by the worktree root path, with additional
    /// invalidation on `.git/index`, `HEAD`, and `packed-refs` mtimes.
    pub fn get_repo_status(
        &self,
        repo_root: &Path,
    ) -> Option<Option<Arc<crate::modules::git_status::RepoStatus>>> {
        if Self::no_cache() {
            self.stats
                .repo_status_misses
                .fetch_add(1, atomic::Ordering::Relaxed);
            return None;
        }

        let cache = self.repo_status_cache.lock();
        if let Some(ref entry) = *cache {
            if entry.path == repo_root && entry.is_valid(Self::ttl()) {
                self.stats
                    .repo_status_hits
                    .fetch_add(1, atomic::Ordering::Relaxed);
                return Some(entry.value.clone());
            }
        }

        self.stats
            .repo_status_misses
            .fetch_add(1, atomic::Ordering::Relaxed);
        None
    }

    pub fn put_repo_status(
        &self,
        repo_root: PathBuf,
        git_dir: PathBuf,
        status: Option<Arc<crate::modules::git_status::RepoStatus>>,
    ) {
        // Do not cache failures: a `None` status is usually a transient
        // timeout/error, and caching it would hide git status (and metrics)
        // for the whole TTL. A later render should retry the computation.
        let Some(status) = status else {
            return;
        };

        // Build invalidation file list: .git/index, HEAD, packed-refs.
        let inval_files = {
            vec![
                (git_dir.join("index"), mtime_of(&git_dir.join("index"))),
                (git_dir.join("HEAD"), mtime_of(&git_dir.join("HEAD"))),
                (
                    git_dir.join("packed-refs"),
                    mtime_of(&git_dir.join("packed-refs")),
                ),
                // Reftable repositories keep refs in files under .git/reftable/.
                (
                    git_dir.join("reftable"),
                    mtime_of(&git_dir.join("reftable")),
                ),
                (
                    git_dir.join("reftable/tables.list"),
                    mtime_of(&git_dir.join("reftable/tables.list")),
                ),
                (git_dir.join("config"), mtime_of(&git_dir.join("config"))),
            ]
        };

        let entry =
            CacheEntry::new(Some(status), repo_root, Instant::now()).with_invalidation(inval_files);
        let mut cache = self.repo_status_cache.lock();
        *cache = Some(entry);
    }

    // -- Git repo discovery cache ------------------------------------------

    /// Look up a cached git repository discovery result for `dir`.
    /// Returns `None` on cache miss or if caching is disabled.
    pub fn get_git_repo(&self, dir: &Path) -> Option<Result<GitRepo, String>> {
        if Self::no_cache() {
            self.stats
                .git_repo_misses
                .fetch_add(1, atomic::Ordering::Relaxed);
            return None;
        }

        let cache = self.git_repo_cache.lock();
        if let Some(ref entry) = *cache {
            if entry.path == dir && entry.is_valid(Self::ttl()) {
                self.stats
                    .git_repo_hits
                    .fetch_add(1, atomic::Ordering::Relaxed);
                match &entry.value {
                    Ok(repo) => return Some(Ok(repo.clone())),
                    Err(e) => return Some(Err(e.clone())),
                }
            }
        }

        self.stats
            .git_repo_misses
            .fetch_add(1, atomic::Ordering::Relaxed);
        None
    }

    pub fn put_git_repo(&self, dir: PathBuf, result: &Result<GitRepo, String>) {
        // The cached GitRepo contains branch/remote/state. Invalidate it when
        // refs or config change so a checkout/fetch is reflected immediately
        // instead of waiting for the TTL.
        let invalidation_files = match result {
            Ok(repo) => git_reference_invalidation_files(&repo.path),
            Err(_) => Vec::new(),
        };
        let entry = CacheEntry::new(result.clone(), dir, Instant::now())
            .with_invalidation(invalidation_files);
        let mut cache = self.git_repo_cache.lock();
        *cache = Some(entry);
    }

    // -- Jujutsu repo cache -------------------------------------------------

    /// Look up a cached Jujutsu repository for `dir`.
    ///
    /// The cached `JJRepo` also owns its `OnceLock<Option<CurrentChange>>`, so
    /// a cache hit also reuses the result of the expensive `jj show` call.
    pub fn get_jj_repo(&self, dir: &Path) -> Option<Arc<JJRepo>> {
        if Self::no_cache() {
            self.stats
                .jj_repo_misses
                .fetch_add(1, atomic::Ordering::Relaxed);
            return None;
        }

        let cache = self.jj_repo_cache.lock();
        if let Some(ref entry) = *cache {
            if entry.path == dir && entry.is_valid(Self::ttl()) {
                self.stats
                    .jj_repo_hits
                    .fetch_add(1, atomic::Ordering::Relaxed);
                return Some(entry.value.clone());
            }
        }

        self.stats
            .jj_repo_misses
            .fetch_add(1, atomic::Ordering::Relaxed);
        None
    }

    pub fn put_jj_repo(&self, dir: PathBuf, repo: &Arc<JJRepo>) {
        let jj_dir = repo.root().join(".jj");
        let invalidation_files = vec![
            (
                jj_dir.join("working_copy"),
                mtime_of(&jj_dir.join("working_copy")),
            ),
            (
                jj_dir.join("repo").join("op_heads"),
                mtime_of(&jj_dir.join("repo").join("op_heads")),
            ),
        ];
        let entry = CacheEntry::new(repo.clone(), dir, Instant::now())
            .with_invalidation(invalidation_files);
        let mut cache = self.jj_repo_cache.lock();
        *cache = Some(entry);
    }

    // -- Git metrics cache -------------------------------------------------

    /// Look up cached git metrics (added, deleted) for a repo root.
    /// Uses the same invalidation-file pattern as repo_status_cache.
    pub fn get_git_metrics(
        &self,
        repo_root: &Path,
        mode: GitMetricsMode,
        ignore_submodules: bool,
        use_git_executable: bool,
    ) -> Option<(usize, usize)> {
        if Self::no_cache() {
            self.stats
                .git_metrics_misses
                .fetch_add(1, atomic::Ordering::Relaxed);
            return None;
        }

        let cache = self.git_metrics_cache.lock();
        if let Some((key, entry)) = cache.as_ref() {
            if key.mode == mode
                && key.ignore_submodules == ignore_submodules
                && key.use_git_executable == use_git_executable
                && entry.path == repo_root
                && entry.is_valid(Self::ttl())
            {
                self.stats
                    .git_metrics_hits
                    .fetch_add(1, atomic::Ordering::Relaxed);
                return Some(entry.value);
            }
        }

        self.stats
            .git_metrics_misses
            .fetch_add(1, atomic::Ordering::Relaxed);
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub fn put_git_metrics(
        &self,
        repo_root: PathBuf,
        git_dir: PathBuf,
        mode: GitMetricsMode,
        ignore_submodules: bool,
        use_git_executable: bool,
        added: usize,
        deleted: usize,
    ) {
        let inval_files = {
            vec![
                (git_dir.join("index"), mtime_of(&git_dir.join("index"))),
                (git_dir.join("HEAD"), mtime_of(&git_dir.join("HEAD"))),
                (
                    git_dir.join("packed-refs"),
                    mtime_of(&git_dir.join("packed-refs")),
                ),
                // Reftable repositories keep refs in files under .git/reftable/.
                (
                    git_dir.join("reftable"),
                    mtime_of(&git_dir.join("reftable")),
                ),
                (
                    git_dir.join("reftable/tables.list"),
                    mtime_of(&git_dir.join("reftable/tables.list")),
                ),
                (git_dir.join("config"), mtime_of(&git_dir.join("config"))),
            ]
        };
        let entry = CacheEntry::new((added, deleted), repo_root, Instant::now())
            .with_invalidation(inval_files);
        let key = GitMetricsCacheKey {
            mode,
            ignore_submodules,
            use_git_executable,
        };
        let mut cache = self.git_metrics_cache.lock();
        *cache = Some((key, entry));
    }

    // -- Directory contents cache -------------------------------------------

    pub fn get_dir_contents(&self, dir: &Path) -> Option<Result<DirContents, std::io::Error>> {
        if Self::no_cache() {
            self.stats
                .dir_contents_misses
                .fetch_add(1, atomic::Ordering::Relaxed);
            return None;
        }

        let cache = self.dir_contents_cache.lock();
        if let Some(ref entry) = *cache {
            if entry.path == dir && entry.is_valid(Self::ttl()) {
                self.stats
                    .dir_contents_hits
                    .fetch_add(1, atomic::Ordering::Relaxed);
                match &entry.value {
                    Ok(dc) => return Some(Ok(dc.clone())),
                    Err(e) => {
                        return Some(Err(std::io::Error::new(
                            std::io::ErrorKind::Other,
                            e.clone(),
                        )));
                    }
                }
            }
        }

        self.stats
            .dir_contents_misses
            .fetch_add(1, atomic::Ordering::Relaxed);
        None
    }

    pub fn put_dir_contents(&self, dir: PathBuf, result: &Result<DirContents, std::io::Error>) {
        let converted = match result {
            Ok(dc) => Ok(dc.clone()),
            Err(e) => Err(e.to_string()),
        };
        let entry = CacheEntry::new(converted, dir, Instant::now());
        let mut cache = self.dir_contents_cache.lock();
        *cache = Some(entry);
    }

    // -- Binary path cache --------------------------------------------------

    /// Look up a binary's full path from the cache.
    /// Returns `Some(Some(path))` if cached and found,
    /// `Some(None)` if cached and not found (don't bother re-checking PATH),
    /// `None` if not yet cached.
    pub fn get_binary_path(&self, binary_name: &OsString) -> Option<Option<PathBuf>> {
        if Self::no_cache() {
            self.stats
                .binary_path_misses
                .fetch_add(1, atomic::Ordering::Relaxed);
            return None;
        }

        let cache = self.binary_cache.lock();
        if let Some((cached_path, created)) = cache.get(binary_name) {
            if created.elapsed() <= Self::ttl() {
                self.stats
                    .binary_path_hits
                    .fetch_add(1, atomic::Ordering::Relaxed);
                return Some(cached_path.clone());
            }
        };

        self.stats
            .binary_path_misses
            .fetch_add(1, atomic::Ordering::Relaxed);
        None
    }

    pub fn put_binary_path(&self, binary_name: OsString, path: Option<PathBuf>) {
        let mut cache = self.binary_cache.lock();
        let mut to_remove: Vec<OsString> = Vec::new();
        let ttl = Self::ttl();
        for (key, val) in cache.iter() {
            if val.1.elapsed() > ttl {
                to_remove.push(key.clone());
            }
        }
        for key in to_remove.iter() {
            cache.remove(key);
        }
        cache.insert(binary_name, (path, Instant::now()));
    }

    // -- Stats --------------------------------------------------------------

    pub fn bump_render(&self) {
        self.stats.renders.fetch_add(1, atomic::Ordering::Relaxed);
    }

    pub fn stats(&self) -> SessionStats {
        SessionStats {
            config_hits: self.stats.config_hits.load(atomic::Ordering::Relaxed),
            config_misses: self.stats.config_misses.load(atomic::Ordering::Relaxed),
            repo_status_hits: self.stats.repo_status_hits.load(atomic::Ordering::Relaxed),
            repo_status_misses: self
                .stats
                .repo_status_misses
                .load(atomic::Ordering::Relaxed),
            git_repo_hits: self.stats.git_repo_hits.load(atomic::Ordering::Relaxed),
            git_repo_misses: self.stats.git_repo_misses.load(atomic::Ordering::Relaxed),
            git_metrics_hits: self.stats.git_metrics_hits.load(atomic::Ordering::Relaxed),
            git_metrics_misses: self
                .stats
                .git_metrics_misses
                .load(atomic::Ordering::Relaxed),
            jj_repo_hits: self.stats.jj_repo_hits.load(atomic::Ordering::Relaxed),
            jj_repo_misses: self.stats.jj_repo_misses.load(atomic::Ordering::Relaxed),
            dir_contents_hits: self.stats.dir_contents_hits.load(atomic::Ordering::Relaxed),
            dir_contents_misses: self
                .stats
                .dir_contents_misses
                .load(atomic::Ordering::Relaxed),
            binary_path_hits: self.stats.binary_path_hits.load(atomic::Ordering::Relaxed),
            binary_path_misses: self
                .stats
                .binary_path_misses
                .load(atomic::Ordering::Relaxed),
            renders: self.stats.renders.load(atomic::Ordering::Relaxed),
        }
    }
}

fn mtime_of(path: &Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(path).ok().and_then(|m| m.modified().ok())
}

/// Files/directories that can change the cached `GitRepo`'s branch, remote, or
/// in-progress state. `HEAD` catches checkouts; refs/packed-refs catch branch
/// and remote-tracking updates; `config` catches remote/config edits;
/// `FETCH_HEAD` catches fetches.
fn git_reference_invalidation_files(
    git_dir: &Path,
) -> Vec<(PathBuf, Option<std::time::SystemTime>)> {
    [
        "HEAD",
        "packed-refs",
        "config",
        "FETCH_HEAD",
        "refs",
        "logs/refs",
        "reftable",
        "reftable/tables.list",
    ]
    .iter()
    .map(|name| {
        let path = git_dir.join(name);
        let mtime = mtime_of(&path);
        (path, mtime)
    })
    .collect()
}

// ---------------------------------------------------------------------------
// Session
// ---------------------------------------------------------------------------

/// A handle to a persistent prompt-rendering session.
///
/// The FFI host creates one `Session` per shell session (via `ssp_session_create`),
/// holds it for the lifetime of the shell, and calls `render()` on every prompt.
pub struct Session {
    /// Scoped rayon thread pool. Wrapped in Option+Mutex so that shutdown()
    /// can take ownership, send the terminate signal, and then wait for
    /// worker threads to actually exit before .so unload.
    rayon_pool: parking_lot::Mutex<Option<rayon::ThreadPool>>,

    state: Arc<SessionState>,
}

impl Session {
    /// Create a new session and register it in the global registry.
    pub fn new() -> Result<Self, rayon::ThreadPoolBuildError> {
        let rayon_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(crate::num_rayon_threads())
            .build()?;

        let state = Arc::new(SessionState::new());
        Ok(Self {
            rayon_pool: parking_lot::Mutex::new(Some(rayon_pool)),
            state: state,
        })
    }

    /// Render a prompt for the given properties and target.
    ///
    /// Uses the session's scoped rayon pool so that worker threads can be
    /// cleanly shut down when the session is destroyed.
    pub fn render(&self, properties: Properties, target: Target) -> Result<String, String> {
        self.state.bump_render();
        let context =
            crate::context::Context::new_for_session(properties, target, Some(self.state.clone()));
        let pool = self.rayon_pool.lock();
        match *pool {
            Some(ref pool) => Ok(pool.install(|| crate::print::get_prompt(&context))),
            None => Err(String::from("render called after pool shutdown")),
        }
    }

    /// Return a reference to the session state.
    pub fn state(&self) -> &Arc<SessionState> {
        &self.state
    }
}

/// Shut down the rayon thread pool and wait for all worker threads to
/// terminate.
///
/// rayon's `ThreadPool::drop()` only signals workers to stop via a
/// terminate latch; it does NOT block until threads actually exit.
/// Unfortunately rayon does not provide a way to join threads.
/// We must take ownership of the pool, trigger termination, and then
/// wait for threads to finish before dlclose unmaps the library.
impl Drop for Session {
    fn drop(&mut self) {
        if let Some(pool) = self.rayon_pool.lock().take() {
            let thread_count = pool.current_num_threads();
            drop(pool); // sends terminate signal to each worker
            // Workers were idle after the last install() returned, so they
            // exit within microseconds. A short sleep covers the race.
            std::thread::sleep(std::time::Duration::from_millis(100));
            log::debug!("rayon pool shutdown complete ({thread_count} workers)");
        }
    }
}

// ---------------------------------------------------------------------------
// RepoStatus re-export for convenience
// ---------------------------------------------------------------------------

/// Re-exported so that `SessionState` can store `RepoStatus` without
/// the `git_status` module needing to depend on `session`.
pub use crate::modules::git_status::RepoStatus;

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn git_metrics_cache_distinguishes_mode_and_submodules() {
        let state = SessionState::new();
        let root = PathBuf::from("/tmp/starship-git-metrics-cache-test");
        let git_dir = root.join(".git");

        state.put_git_metrics(
            root.clone(),
            git_dir.clone(),
            GitMetricsMode::All,
            false,
            false,
            10,
            20,
        );
        assert_eq!(
            state.get_git_metrics(&root, GitMetricsMode::All, false, false),
            Some((10, 20))
        );
        assert_eq!(
            state.get_git_metrics(&root, GitMetricsMode::Unstaged, false, false),
            None
        );
        assert_eq!(
            state.get_git_metrics(&root, GitMetricsMode::All, true, false),
            None
        );
        assert_eq!(
            state.get_git_metrics(&root, GitMetricsMode::All, false, true),
            None
        );

        state.put_git_metrics(
            root.clone(),
            git_dir,
            GitMetricsMode::Unstaged,
            true,
            true,
            1,
            2,
        );
        assert_eq!(
            state.get_git_metrics(&root, GitMetricsMode::Unstaged, true, true),
            Some((1, 2))
        );
    }

    #[test]
    fn jj_repo_cache_roundtrip() {
        let state = SessionState::new();
        let root = PathBuf::from("/tmp/starship-jj-cache-test");
        let repo = Arc::new(JJRepo::with_root(root.clone()));

        assert!(state.get_jj_repo(&root).is_none());
        state.put_jj_repo(root.clone(), &repo);

        let cached = state.get_jj_repo(&root).expect("jj repo cache hit");
        assert_eq!(cached.root(), root.as_path());
        assert!(
            state
                .get_jj_repo(Path::new("/tmp/starship-jj-cache-other"))
                .is_none()
        );
    }
}
