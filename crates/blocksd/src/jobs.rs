//! Job model: one solver worker thread that owns the `Session`, fed by a bounded queue.
//!
//! - Every operation that touches the session is a job with an id, a state and its own
//!   cancellation token. There is no global cancel flag and no session mutex.
//! - Each job runs under `catch_unwind`. A panic fails only that job; the session, whose state
//!   can no longer be trusted, is rebuilt from the factory and `session_generation` is bumped
//!   (model and study ids from the previous generation are gone). The daemon keeps serving.
//! - `health`, `cancel` and job status never touch the session, so they answer immediately
//!   however long a solve runs.
//! - The queue is bounded; when it is full a submit fails fast with `busy`.

use std::collections::{HashMap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use blocks_engine::Session;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::log;
use crate::rpc::RpcFailure;

/// How many finished asynchronous jobs are kept for `job_status` / `job_result`.
pub const FINISHED_JOB_RETENTION: usize = 256;

/// Work executed on the solver thread with exclusive access to the session.
pub type JobFn = Box<dyn FnOnce(&mut Session, &AtomicBool) -> Result<Value, RpcFailure> + Send>;

/// Builds (and after a panic, rebuilds) the session on the worker thread.
pub type SessionFactory = Box<dyn Fn() -> Session + Send>;

/// What a running job last said about how far it is.
///
/// Every number is what the solver reported, or `null`: the daemon never estimates an
/// iteration count, a residual or a completed fraction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct JobProgress {
    /// What the job is doing, e.g. `loading_geometry`, `configuring_study`, `solving`.
    pub phase: String,
    /// Iteration (or time step) of the current phase; `null` when the solver did not report one.
    pub iteration: Option<u64>,
    /// Iteration cap of the current phase; `null` when unknown.
    pub max_iterations: Option<u64>,
    /// Current residual of the phase's convergence measure; `null` when unknown.
    pub residual: Option<f64>,
    /// Completed fraction in `[0, 1]`; `null` when unknown. Never invented.
    pub fraction: Option<f64>,
}

impl JobProgress {
    /// A phase with nothing else known.
    pub fn phase(phase: impl Into<String>) -> Self {
        Self {
            phase: phase.into(),
            iteration: None,
            max_iterations: None,
            residual: None,
            fraction: None,
        }
    }

    /// Drop anything that cannot go on the wire as a number: a non-finite residual or
    /// fraction becomes `null`, and a fraction is clamped to `[0, 1]`.
    fn sanitised(mut self) -> Self {
        self.residual = self.residual.filter(|r| r.is_finite());
        self.fraction = self
            .fraction
            .filter(|f| f.is_finite())
            .map(|f| f.clamp(0.0, 1.0));
        self
    }
}

type ProgressSlot = Arc<Mutex<Option<JobProgress>>>;

thread_local! {
    /// Progress slot of the job running on this (solver worker) thread.
    static CURRENT_PROGRESS: std::cell::RefCell<Option<ProgressSlot>> =
        const { std::cell::RefCell::new(None) };
}

/// Handle through which a job reports progress. Cheap to clone and `Send + Sync`, so it can be
/// moved into a solver callback that runs on another thread.
///
/// The `solve` and `sprint_verify` jobs hand `Session::solve_with_progress` a closure that
/// copies each engine report into it (`rpc::engine_progress_sink`).
#[derive(Clone, Default)]
pub struct ProgressReporter {
    slot: Option<ProgressSlot>,
}

impl ProgressReporter {
    /// Record the latest progress of the job this reporter belongs to. A reporter taken
    /// outside a job does nothing.
    pub fn report(&self, progress: JobProgress) {
        if let Some(slot) = &self.slot {
            *lock(slot) = Some(progress.sanitised());
        }
    }

    /// Shorthand for a phase change with nothing else known.
    pub fn phase(&self, phase: &str) {
        self.report(JobProgress::phase(phase));
    }
}

/// The reporter of the job running on the calling thread. Call it from inside a [`JobFn`];
/// anywhere else it returns a reporter that does nothing.
pub fn progress_reporter() -> ProgressReporter {
    ProgressReporter {
        slot: CURRENT_PROGRESS.with(|c| c.borrow().clone()),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

impl JobState {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Cancelled)
    }
}

struct JobRecord {
    method: String,
    state: JobState,
    cancel: Arc<AtomicBool>,
    submitted: Instant,
    submitted_unix_ms: u64,
    started: Option<Instant>,
    finished: Option<Instant>,
    outcome: Option<Result<Value, RpcFailure>>,
    progress: ProgressSlot,
    /// Synchronous jobs are dropped from the table as soon as their caller collects the result.
    ephemeral: bool,
}

/// Point-in-time view of a job, safe to serialise to clients.
#[derive(Clone, Debug, Serialize, schemars::JsonSchema)]
pub struct JobStatus {
    pub job_id: String,
    pub method: String,
    pub state: JobState,
    pub cancel_requested: bool,
    pub submitted_unix_ms: u64,
    /// Time spent waiting in the queue so far (or in total once started).
    pub queued_ms: u64,
    /// Time spent running so far (or in total once finished); absent while queued.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_ms: Option<u64>,
    /// Latest progress the job reported; `null` until it reports something (a queued job, or
    /// a method that reports nothing). Stays on a finished job.
    pub progress: Option<JobProgress>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<crate::rpc::RpcError>,
    /// HTTP status equivalent of `error` (not serialised; used by the HTTP job routes).
    #[serde(skip)]
    #[schemars(skip)]
    pub error_http_status: Option<u16>,
}

struct QueuedJob {
    id: String,
    run: JobFn,
    cancel: Arc<AtomicBool>,
}

#[derive(Default)]
struct Table {
    jobs: HashMap<String, JobRecord>,
    finished_order: VecDeque<String>,
    queued: usize,
    running: usize,
}

/// Counters exposed through `/v1/metrics`.
#[derive(Default)]
pub struct JobCounters {
    pub submitted: AtomicU64,
    pub succeeded: AtomicU64,
    pub failed: AtomicU64,
    pub cancelled: AtomicU64,
    pub panicked: AtomicU64,
    pub rejected_busy: AtomicU64,
}

struct Shared {
    table: Mutex<Table>,
    changed: Condvar,
    counters: JobCounters,
    session_generation: AtomicU64,
    worker_alive: AtomicBool,
    backend_name: Mutex<String>,
    memory_budget_bytes: AtomicU64,
    /// Unix seconds at which a job last finished (activity for the idle timeout).
    last_finish_unix_s: AtomicU64,
}

/// Lock a mutex, recovering the data if a previous holder panicked. Every critical section
/// guarded this way only performs infallible bookkeeping, so the data is always consistent.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub struct JobManager {
    shared: Arc<Shared>,
    tx: Mutex<Option<SyncSender<QueuedJob>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
    next_id: AtomicU64,
    queue_capacity: usize,
}

impl JobManager {
    /// Start the solver worker. The session is built on the worker thread by `factory`; this
    /// call returns once it is ready, or an error if building it panicked.
    pub fn start(factory: SessionFactory, queue_capacity: usize) -> Result<Self, String> {
        let queue_capacity = queue_capacity.max(1);
        let shared = Arc::new(Shared {
            table: Mutex::new(Table::default()),
            changed: Condvar::new(),
            counters: JobCounters::default(),
            session_generation: AtomicU64::new(0),
            worker_alive: AtomicBool::new(false),
            backend_name: Mutex::new(String::new()),
            memory_budget_bytes: AtomicU64::new(0),
            last_finish_unix_s: AtomicU64::new(0),
        });
        let (tx, rx) = sync_channel::<QueuedJob>(queue_capacity);
        let (ready_tx, ready_rx) = sync_channel::<Result<(), String>>(1);
        let worker_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("blocksd-solver".into())
            .spawn(move || {
                let shared = worker_shared;
                let mut session = match catch_unwind(AssertUnwindSafe(&factory)) {
                    Ok(s) => s,
                    Err(p) => {
                        let _ = ready_tx.send(Err(format!(
                            "building the engine session panicked: {}",
                            log::panic_message(p.as_ref())
                        )));
                        return;
                    }
                };
                record_session_info(&shared, &session);
                shared.session_generation.store(1, Ordering::SeqCst);
                shared.worker_alive.store(true, Ordering::SeqCst);
                let _ = ready_tx.send(Ok(()));

                for job in rx {
                    if !run_one(&shared, &factory, &mut session, job) {
                        break;
                    }
                }
                shared.worker_alive.store(false, Ordering::SeqCst);
                fail_all_queued(&shared);
            })
            .map_err(|e| format!("failed to spawn solver worker: {e}"))?;

        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(e),
            Err(_) => return Err("solver worker exited during start-up".into()),
        }
        Ok(Self {
            shared,
            tx: Mutex::new(Some(tx)),
            worker: Mutex::new(Some(worker)),
            next_id: AtomicU64::new(1),
            queue_capacity,
        })
    }

    pub fn counters(&self) -> &JobCounters {
        &self.shared.counters
    }

    pub fn queue_capacity(&self) -> usize {
        self.queue_capacity
    }

    pub fn worker_alive(&self) -> bool {
        self.shared.worker_alive.load(Ordering::SeqCst)
    }

    /// Incremented every time the session is rebuilt after a panic. Ids from an older
    /// generation no longer exist.
    pub fn session_generation(&self) -> u64 {
        self.shared.session_generation.load(Ordering::SeqCst)
    }

    pub fn backend_name(&self) -> String {
        lock(&self.shared.backend_name).clone()
    }

    pub fn memory_budget_bytes(&self) -> u64 {
        self.shared.memory_budget_bytes.load(Ordering::Relaxed)
    }

    /// Unix seconds at which a job last finished (`0` if none has).
    pub fn last_finish_unix_s(&self) -> u64 {
        self.shared.last_finish_unix_s.load(Ordering::Relaxed)
    }

    /// `(queued, running)` right now.
    pub fn load(&self) -> (usize, usize) {
        let t = lock(&self.shared.table);
        (t.queued, t.running)
    }

    /// True while any job is queued or running (counts as activity for the idle timeout).
    pub fn has_active_jobs(&self) -> bool {
        let (q, r) = self.load();
        q + r > 0
    }

    fn enqueue(
        &self,
        method: &str,
        run: JobFn,
        ephemeral: bool,
        client_id: Option<&str>,
    ) -> Result<String, RpcFailure> {
        if !self.worker_alive() {
            return Err(RpcFailure::unavailable(
                "the solver worker is not running; restart blocksd",
            ));
        }
        if let Some(cid) = client_id {
            validate_client_job_id(cid)?;
        }
        let cancel = Arc::new(AtomicBool::new(false));
        // Insert the record before sending so the worker always finds it.
        let id = {
            let mut t = lock(&self.shared.table);
            let id = match client_id {
                Some(cid) => {
                    if t.jobs.contains_key(cid) {
                        return Err(RpcFailure::job_id_conflict(format!(
                            "client_job_id '{cid}' is already in use by a job that is queued, running or still retained; choose another id"
                        )));
                    }
                    cid.to_string()
                }
                // Daemon ids never collide with a client-chosen id that happens to look alike.
                None => loop {
                    let candidate = format!("job_{}", self.next_id.fetch_add(1, Ordering::Relaxed));
                    if !t.jobs.contains_key(&candidate) {
                        break candidate;
                    }
                },
            };
            t.jobs.insert(
                id.clone(),
                JobRecord {
                    method: method.to_string(),
                    state: JobState::Queued,
                    cancel: Arc::clone(&cancel),
                    submitted: Instant::now(),
                    submitted_unix_ms: log::now_unix_ms(),
                    started: None,
                    finished: None,
                    outcome: None,
                    progress: Arc::new(Mutex::new(None)),
                    ephemeral,
                },
            );
            t.queued += 1;
            id
        };
        // `Err(true)` = queue full, `Err(false)` = worker gone.
        let send_result: Result<(), bool> = match lock(&self.tx).as_ref() {
            Some(tx) => tx
                .try_send(QueuedJob {
                    id: id.clone(),
                    run,
                    cancel,
                })
                .map_err(|e| matches!(e, TrySendError::Full(_))),
            None => Err(false),
        };
        if let Err(full) = send_result {
            let mut t = lock(&self.shared.table);
            t.jobs.remove(&id);
            t.queued = t.queued.saturating_sub(1);
            drop(t);
            if full {
                self.shared
                    .counters
                    .rejected_busy
                    .fetch_add(1, Ordering::Relaxed);
                log::warn(
                    "job_rejected",
                    json!({ "method": method, "reason": "queue_full", "capacity": self.queue_capacity }),
                );
                return Err(RpcFailure::busy(format!(
                    "the job queue is full ({} queued); retry later or cancel a job",
                    self.queue_capacity
                )));
            }
            return Err(RpcFailure::unavailable(
                "the solver worker is not running; restart blocksd",
            ));
        }
        self.shared
            .counters
            .submitted
            .fetch_add(1, Ordering::Relaxed);
        log::info(
            "job_submitted",
            json!({ "job_id": id, "method": method, "sync": ephemeral }),
        );
        Ok(id)
    }

    /// Queue an asynchronous job and return its id immediately.
    pub fn submit(&self, method: &str, run: JobFn) -> Result<String, RpcFailure> {
        self.enqueue(method, run, false, None)
    }

    /// Like [`Self::submit`], but the job is registered under `client_id` when one is given.
    /// A malformed id is `invalid_params`; an id already in the job table (queued, running or
    /// a retained finished job) is `job_id_conflict`.
    pub fn submit_as(
        &self,
        method: &str,
        run: JobFn,
        client_id: Option<&str>,
    ) -> Result<String, RpcFailure> {
        self.enqueue(method, run, false, client_id)
    }

    /// Queue a job and block until it finishes, returning its result.
    pub fn run_sync(&self, method: &str, run: JobFn) -> Result<Value, RpcFailure> {
        self.run_sync_as(method, run, None)
    }

    /// Like [`Self::run_sync`], but the job is registered under `client_id` (when given) for as
    /// long as the call is open, so another connection can cancel it by that id. A malformed id
    /// is `invalid_params`; an id already in the job table is `job_id_conflict` (HTTP 409).
    pub fn run_sync_as(
        &self,
        method: &str,
        run: JobFn,
        client_id: Option<&str>,
    ) -> Result<Value, RpcFailure> {
        let id = self.enqueue(method, run, true, client_id)?;
        let mut t = lock(&self.shared.table);
        loop {
            match t.jobs.get(&id) {
                Some(rec) if rec.state.is_terminal() => break,
                Some(_) => {}
                None => {
                    return Err(RpcFailure::internal("job record disappeared while waiting"));
                }
            }
            t = self
                .shared
                .changed
                .wait(t)
                .unwrap_or_else(|e| e.into_inner());
        }
        let rec = t.jobs.remove(&id);
        t.finished_order.retain(|j| j != &id);
        drop(t);
        match rec.and_then(|r| r.outcome) {
            Some(outcome) => outcome,
            None => Err(RpcFailure::internal("job finished without an outcome")),
        }
    }

    fn status_of(id: &str, rec: &JobRecord) -> JobStatus {
        let now = Instant::now();
        let queued_end = rec.started.or(rec.finished).unwrap_or(now);
        let run_ms = rec
            .started
            .map(|s| rec.finished.unwrap_or(now).duration_since(s).as_millis() as u64);
        JobStatus {
            job_id: id.to_string(),
            method: rec.method.clone(),
            state: rec.state,
            cancel_requested: rec.cancel.load(Ordering::Relaxed),
            submitted_unix_ms: rec.submitted_unix_ms,
            queued_ms: queued_end.duration_since(rec.submitted).as_millis() as u64,
            run_ms,
            progress: lock(&rec.progress).clone(),
            error: match &rec.outcome {
                Some(Err(e)) => Some(e.to_wire()),
                _ => None,
            },
            error_http_status: match &rec.outcome {
                Some(Err(e)) => Some(e.http_status),
                _ => None,
            },
        }
    }

    /// Status of one job, or `None` if the id is unknown (never existed or already evicted).
    pub fn status(&self, id: &str) -> Option<JobStatus> {
        let t = lock(&self.shared.table);
        t.jobs.get(id).map(|rec| Self::status_of(id, rec))
    }

    /// Status of every job currently known (queued, running and retained finished jobs).
    pub fn list(&self) -> Vec<JobStatus> {
        let t = lock(&self.shared.table);
        let mut v: Vec<JobStatus> = t
            .jobs
            .iter()
            .map(|(id, rec)| Self::status_of(id, rec))
            .collect();
        v.sort_by_key(|s| s.submitted_unix_ms);
        v
    }

    /// Wait up to `wait` for a job to finish, then return its status and, if it succeeded, its
    /// result. `None` if the id is unknown.
    pub fn result(&self, id: &str, wait: Duration) -> Option<(JobStatus, Option<Value>)> {
        let deadline = Instant::now() + wait;
        let mut t = lock(&self.shared.table);
        loop {
            let rec = t.jobs.get(id)?;
            let now = Instant::now();
            if rec.state.is_terminal() || now >= deadline {
                let status = Self::status_of(id, rec);
                let value = match &rec.outcome {
                    Some(Ok(v)) => Some(v.clone()),
                    _ => None,
                };
                return Some((status, value));
            }
            let (guard, _) = self
                .shared
                .changed
                .wait_timeout(t, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            t = guard;
        }
    }

    /// Request cancellation of one job. Sets only that job's token; never blocks on the solver.
    /// Returns the job's status after the request, or `None` if the id is unknown.
    pub fn cancel(&self, id: &str) -> Option<JobStatus> {
        let t = lock(&self.shared.table);
        let rec = t.jobs.get(id)?;
        if !rec.state.is_terminal() {
            rec.cancel.store(true, Ordering::SeqCst);
            log::info(
                "job_cancel_requested",
                json!({ "job_id": id, "state": rec.state }),
            );
        }
        Some(Self::status_of(id, rec))
    }

    /// Request cancellation of every queued and running job; returns the ids affected.
    pub fn cancel_all(&self) -> Vec<String> {
        let t = lock(&self.shared.table);
        let mut ids = Vec::new();
        for (id, rec) in &t.jobs {
            if !rec.state.is_terminal() {
                rec.cancel.store(true, Ordering::SeqCst);
                ids.push(id.clone());
            }
        }
        ids.sort();
        if !ids.is_empty() {
            log::info("job_cancel_all_requested", json!({ "job_ids": ids }));
        }
        ids
    }

    /// Stop accepting work, cancel what is in flight and wait for the worker to exit.
    pub fn shutdown(&self) {
        self.cancel_all();
        lock(&self.tx).take();
        if let Some(h) = lock(&self.worker).take() {
            let _ = h.join();
        }
    }
}

impl Drop for JobManager {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Longest accepted `client_job_id`.
pub const MAX_CLIENT_JOB_ID_LEN: usize = 64;

/// A client-chosen job id is 1-64 characters of `[A-Za-z0-9_-]`.
pub fn validate_client_job_id(id: &str) -> Result<(), RpcFailure> {
    let ok = !id.is_empty()
        && id.len() <= MAX_CLIENT_JOB_ID_LEN
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if ok {
        Ok(())
    } else {
        Err(RpcFailure::invalid_params(format!(
            "client_job_id must be 1-{MAX_CLIENT_JOB_ID_LEN} characters of [A-Za-z0-9_-]"
        )))
    }
}

fn record_session_info(shared: &Shared, session: &Session) {
    *lock(&shared.backend_name) = session.backend_name();
    shared
        .memory_budget_bytes
        .store(session.memory_budget_bytes() as u64, Ordering::Relaxed);
}

fn finish(shared: &Shared, id: &str, state: JobState, outcome: Result<Value, RpcFailure>) {
    let mut t = lock(&shared.table);
    let mut log_fields = None;
    let mut was_running = false;
    let mut was_queued = false;
    let mut retain = false;
    if let Some(rec) = t.jobs.get_mut(id) {
        was_running = rec.state == JobState::Running;
        was_queued = rec.state == JobState::Queued;
        let now = Instant::now();
        rec.state = state;
        rec.finished = Some(now);
        let run_ms = rec
            .started
            .map(|s| now.duration_since(s).as_millis() as u64);
        let queued_ms = rec
            .started
            .unwrap_or(now)
            .duration_since(rec.submitted)
            .as_millis() as u64;
        log_fields = Some(json!({
            "job_id": id,
            "method": rec.method,
            "state": state,
            "queued_ms": queued_ms,
            "run_ms": run_ms,
            "error_code": outcome.as_ref().err().map(|e| e.error_code.clone()),
            "error": outcome.as_ref().err().map(|e| e.message.clone()),
        }));
        rec.outcome = Some(outcome);
        retain = !rec.ephemeral;
    }
    if was_running {
        t.running = t.running.saturating_sub(1);
    }
    if was_queued {
        t.queued = t.queued.saturating_sub(1);
    }
    if retain {
        t.finished_order.push_back(id.to_string());
        while t.finished_order.len() > FINISHED_JOB_RETENTION {
            if let Some(old) = t.finished_order.pop_front() {
                t.jobs.remove(&old);
            }
        }
    }
    drop(t);
    shared
        .last_finish_unix_s
        .store(log::now_unix_ms() / 1000, Ordering::Relaxed);
    shared.changed.notify_all();
    match state {
        JobState::Succeeded => shared.counters.succeeded.fetch_add(1, Ordering::Relaxed),
        JobState::Cancelled => shared.counters.cancelled.fetch_add(1, Ordering::Relaxed),
        _ => shared.counters.failed.fetch_add(1, Ordering::Relaxed),
    };
    if let Some(f) = log_fields {
        log::info("job_finished", f);
    }
}

fn fail_all_queued(shared: &Shared) {
    let ids: Vec<String> = {
        let t = lock(&shared.table);
        t.jobs
            .iter()
            .filter(|(_, r)| !r.state.is_terminal())
            .map(|(id, _)| id.clone())
            .collect()
    };
    for id in ids {
        finish(
            shared,
            &id,
            JobState::Failed,
            Err(RpcFailure::unavailable(
                "the solver worker stopped before this job could run",
            )),
        );
    }
}

/// Run one job. Returns `false` if the worker can no longer continue (session rebuild failed).
fn run_one(
    shared: &Shared,
    factory: &SessionFactory,
    session: &mut Session,
    job: QueuedJob,
) -> bool {
    if job.cancel.load(Ordering::SeqCst) {
        finish(
            shared,
            &job.id,
            JobState::Cancelled,
            Err(RpcFailure::cancelled("job was cancelled before it started")),
        );
        return true;
    }
    let slot = {
        let mut t = lock(&shared.table);
        let slot = t.jobs.get_mut(&job.id).map(|rec| {
            rec.state = JobState::Running;
            rec.started = Some(Instant::now());
            Arc::clone(&rec.progress)
        });
        t.queued = t.queued.saturating_sub(1);
        t.running += 1;
        slot
    };
    CURRENT_PROGRESS.with(|c| *c.borrow_mut() = slot);
    shared.changed.notify_all();
    log::info("job_started", json!({ "job_id": job.id }));

    let QueuedJob { id, run, cancel } = job;
    let result = catch_unwind(AssertUnwindSafe(|| run(session, &cancel)));
    CURRENT_PROGRESS.with(|c| *c.borrow_mut() = None);
    match result {
        Ok(Ok(v)) => finish(shared, &id, JobState::Succeeded, Ok(v)),
        Ok(Err(e)) => {
            if cancel.load(Ordering::SeqCst) {
                finish(
                    shared,
                    &id,
                    JobState::Cancelled,
                    Err(RpcFailure::cancelled(format!(
                        "job was cancelled ({})",
                        e.message
                    ))),
                );
            } else {
                finish(shared, &id, JobState::Failed, Err(e));
            }
        }
        Err(payload) => {
            let msg = log::panic_message(payload.as_ref());
            shared.counters.panicked.fetch_add(1, Ordering::Relaxed);
            log::error("job_panicked", json!({ "job_id": id, "message": msg }));
            // The session may be half-updated: replace it before anything else runs.
            let rebuilt = catch_unwind(AssertUnwindSafe(factory));
            match rebuilt {
                Ok(new_session) => {
                    let old = std::mem::replace(session, new_session);
                    // Dropping corrupted state must not take the worker down either.
                    let _ = catch_unwind(AssertUnwindSafe(move || drop(old)));
                    record_session_info(shared, session);
                    let generation = shared.session_generation.fetch_add(1, Ordering::SeqCst) + 1;
                    log::warn(
                        "session_rebuilt",
                        json!({ "session_generation": generation }),
                    );
                    finish(
                        shared,
                        &id,
                        JobState::Failed,
                        Err(RpcFailure::internal_panic(format!(
                            "the solver panicked while running this job ({msg}); the engine session was rebuilt, so all previously loaded models and studies are gone (session_generation is now {generation})"
                        ))),
                    );
                }
                Err(p2) => {
                    log::error(
                        "session_rebuild_failed",
                        json!({ "message": log::panic_message(p2.as_ref()) }),
                    );
                    finish(
                        shared,
                        &id,
                        JobState::Failed,
                        Err(RpcFailure::internal_panic(format!(
                            "the solver panicked while running this job ({msg}) and the engine session could not be rebuilt; blocksd must be restarted"
                        ))),
                    );
                    return false;
                }
            }
        }
    }
    true
}
