//! Solve progress reporting.
//!
//! Every iterative loop in the solvers calls [`report`] once per outer iteration with what it
//! actually knows: the loop it is in, the iteration number, the iteration cap, the current
//! residual and, only where it is well defined, the completed fraction. Nothing is estimated:
//! a residual-driven Krylov loop has no honest "percent done", so its fraction is `None`.
//!
//! The sink is installed for the duration of a call with [`with_sink`] and is scoped to the
//! calling thread. The solvers' outer loops run on the thread that called them (only the
//! kernels inside an iteration fan out to the Rayon pool), so a sink installed around
//! `Session::solve` sees every loop of that solve. With no sink installed a report costs one
//! thread-local read.

use std::cell::RefCell;

use serde::{Deserialize, Serialize};

/// One progress sample of a running solve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SolveProgress {
    /// Which loop is running, for example `structural_pcg`, `modal_subspace`, `thermal_pcg`,
    /// `fluid_lbm`, `cht_energy`. A stage wrapped with [`scoped_stage`] is prefixed with the
    /// stage name and a slash, for example `error_estimate_2h/structural_pcg`.
    pub phase: String,
    /// 1-based iteration (or time step) of that loop; `0` for a stage announcement.
    pub iteration: u64,
    /// Iteration cap of the loop, when it has one.
    #[serde(default)]
    pub max_iterations: Option<u64>,
    /// Current convergence measure of the loop (relative residual, or relative change for
    /// fixed-point loops), when the loop has one.
    #[serde(default)]
    pub residual: Option<f64>,
    /// Completed share of this loop in `0..=1`. Only set for loops with a fixed amount of
    /// work (a time-step budget); `None` for residual-driven loops, where it is unknown.
    #[serde(default)]
    pub fraction: Option<f64>,
}

type Sink<'a> = &'a (dyn Fn(&SolveProgress) + 'a);

struct Installed {
    /// Erased pointer to the caller's sink; valid for as long as the `with_sink` frame that
    /// installed it is on this thread's stack.
    sink: *const (dyn Fn(&SolveProgress) + 'static),
    stages: Vec<&'static str>,
}

thread_local! {
    static SINK: RefCell<Option<Installed>> = const { RefCell::new(None) };
}

/// Restores the previously installed sink when a `with_sink` frame ends, including on unwind.
struct Restore(Option<Installed>);

impl Drop for Restore {
    fn drop(&mut self) {
        let prev = self.0.take();
        SINK.with(|s| *s.borrow_mut() = prev);
    }
}

/// Run `f` with `sink` receiving every [`report`] made on this thread. `None` runs `f` with
/// reporting switched off (also hiding any outer sink).
pub fn with_sink<R>(sink: Option<Sink<'_>>, f: impl FnOnce() -> R) -> R {
    let installed = sink.map(|s| {
        // SAFETY: only the lifetime is erased. The pointer is removed from the thread-local by
        // `Restore` before this function returns or unwinds, so it is never dereferenced after
        // `sink` goes out of scope, and it never leaves this thread.
        let erased: *const (dyn Fn(&SolveProgress) + 'static) =
            unsafe { std::mem::transmute::<Sink<'_>, Sink<'static>>(s) };
        Installed {
            sink: erased,
            stages: Vec::new(),
        }
    });
    let prev = SINK.with(|s| s.replace(installed));
    let _restore = Restore(prev);
    f()
}

/// Run `f` as a named stage: reports made inside carry `stage/` in front of their phase.
/// Announces the stage with an `iteration == 0` report.
pub fn scoped_stage<R>(stage: &'static str, f: impl FnOnce() -> R) -> R {
    struct Pop(bool);
    impl Drop for Pop {
        fn drop(&mut self) {
            if self.0 {
                SINK.with(|s| {
                    if let Some(i) = s.borrow_mut().as_mut() {
                        i.stages.pop();
                    }
                });
            }
        }
    }
    let pushed = SINK.with(|s| match s.borrow_mut().as_mut() {
        Some(i) => {
            i.stages.push(stage);
            true
        }
        None => false,
    });
    let _pop = Pop(pushed);
    if pushed {
        emit(String::new(), 0, None, None, None);
    }
    f()
}

/// `true` when a sink is installed on this thread (lets a loop skip computing a residual it
/// would only need for the report).
pub fn is_active() -> bool {
    SINK.with(|s| s.borrow().is_some())
}

fn emit(
    phase: String,
    iteration: u64,
    max_iterations: Option<u64>,
    residual: Option<f64>,
    fraction: Option<f64>,
) {
    // Copy what is needed out of the thread-local first so the sink may itself call `report`
    // or `scoped_stage` without a re-entrant borrow.
    let Some((sink, prefix)) =
        SINK.with(|s| s.borrow().as_ref().map(|i| (i.sink, i.stages.join("/"))))
    else {
        return;
    };
    let phase = match (prefix.is_empty(), phase.is_empty()) {
        (true, _) => phase,
        (false, true) => prefix,
        (false, false) => format!("{prefix}/{phase}"),
    };
    let sample = SolveProgress {
        phase,
        iteration,
        max_iterations,
        residual: residual.filter(|r| r.is_finite()),
        fraction: fraction
            .filter(|f| f.is_finite())
            .map(|f| f.clamp(0.0, 1.0)),
    };
    // SAFETY: see `with_sink`; the pointer is live while it is installed on this thread.
    unsafe { (*sink)(&sample) }
}

/// Report one iteration of a residual-driven loop (its completed fraction is unknown).
pub fn report(phase: &str, iteration: usize, max_iterations: Option<usize>, residual: Option<f64>) {
    if is_active() {
        emit(
            phase.to_string(),
            iteration as u64,
            max_iterations.map(|m| m as u64),
            residual,
            None,
        );
    }
}

/// Report one step of a loop with a fixed budget: `fraction = step / budget`.
pub fn report_budgeted(phase: &str, step: usize, budget: usize, residual: Option<f64>) {
    if is_active() {
        let fraction = (budget > 0).then_some(step as f64 / budget as f64);
        emit(
            phase.to_string(),
            step as u64,
            Some(budget as u64),
            residual,
            fraction,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell as Cell;

    #[test]
    fn reports_reach_the_installed_sink_with_stage_prefixes_and_nothing_invented() {
        // No sink: reporting is a no-op.
        assert!(!is_active());
        report("structural_pcg", 1, Some(10), Some(0.5));

        let seen: Cell<Vec<SolveProgress>> = Cell::new(Vec::new());
        let sink = |p: &SolveProgress| seen.borrow_mut().push(p.clone());
        let out = with_sink(Some(&sink), || {
            assert!(is_active());
            report("structural_pcg", 3, Some(60), Some(1e-2));
            scoped_stage("error_estimate_2h", || {
                report("structural_pcg", 1, Some(60), Some(f64::NAN));
                report_budgeted("fluid_lbm", 50, 200, None);
            });
            report_budgeted("fluid_lbm", 5, 0, None);
            7
        });
        assert_eq!(out, 7);
        assert!(!is_active(), "the sink is removed when the call returns");
        let seen = seen.into_inner();
        assert_eq!(seen.len(), 5);
        assert_eq!(seen[0].phase, "structural_pcg");
        assert_eq!(seen[0].iteration, 3);
        assert_eq!(seen[0].max_iterations, Some(60));
        assert_eq!(seen[0].residual, Some(1e-2));
        assert_eq!(
            seen[0].fraction, None,
            "a Krylov loop has no known fraction"
        );
        assert_eq!(seen[1].phase, "error_estimate_2h");
        assert_eq!(seen[1].iteration, 0);
        assert_eq!(seen[2].phase, "error_estimate_2h/structural_pcg");
        assert_eq!(
            seen[2].residual, None,
            "a NaN residual is not reported as a number"
        );
        assert_eq!(seen[3].fraction, Some(0.25));
        assert_eq!(seen[4].phase, "fluid_lbm", "the stage ended with its scope");
        assert_eq!(seen[4].fraction, None, "no budget, no fraction");
    }

    #[test]
    fn sinks_nest_and_are_restored_after_a_panic() {
        let outer: Cell<usize> = Cell::new(0);
        let inner: Cell<usize> = Cell::new(0);
        let so = |_: &SolveProgress| *outer.borrow_mut() += 1;
        let si = |_: &SolveProgress| *inner.borrow_mut() += 1;
        with_sink(Some(&so), || {
            report("a", 1, None, None);
            with_sink(Some(&si), || report("b", 1, None, None));
            with_sink(None, || report("hidden", 1, None, None));
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                with_sink(Some(&si), || panic!("boom"))
            }));
            assert!(r.is_err());
            report("c", 1, None, None);
        });
        assert_eq!(*outer.borrow(), 2);
        assert_eq!(*inner.borrow(), 1);
        assert!(!is_active());
    }
}
