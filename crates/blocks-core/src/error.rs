use thiserror::Error;

pub type Result<T> = std::result::Result<T, BlocksError>;

#[derive(Debug, Error)]
pub enum BlocksError {
    #[error("invalid geometry: {0}")]
    InvalidGeometry(String),

    #[error("unbounded SDF: {0}")]
    UnboundedSdf(String),

    #[error("invalid mesh: {0}")]
    InvalidMesh(String),

    #[error("empty active domain (no voxels matched the requested phase)")]
    EmptyDomain,

    #[error("unsupported feature '{feature}' for physics '{physics}'")]
    UnsupportedFeature { physics: String, feature: String },

    #[error("invalid solver parameter: {0}")]
    InvalidParameter(String),

    #[error("GPU compute backend unavailable: {0}")]
    GpuUnavailable(String),

    #[error("linear algebra / solver failure: {0}")]
    SolverFailure(String),

    /// A solution vector or reported scalar contained NaN/Inf. Never returned as a success.
    #[error("non-finite result: {0}")]
    NonFiniteResult(String),

    /// The problem as posed has no unique/meaningful solution (unconstrained body, no loads,
    /// a boundary condition that resolves to zero tagged voxels, steady thermal without a sink).
    #[error("ill-posed problem: {0}")]
    IllPosed(String),

    /// The solve was cancelled cooperatively. Nothing was cached; no partial result exists.
    #[error("solve cancelled: {0}")]
    Cancelled(String),

    /// The request exceeds the session memory budget.
    #[error("memory budget exceeded: {0}")]
    MemoryBudgetExceeded(String),

    /// An id (model, study, material, ...) that does not name anything in this session.
    #[error("not found: {0}")]
    NotFound(String),

    /// The study exists but holds no solved result (never solved, or its results were evicted
    /// from the session cache). Solve it (again) before probing, comparing or exporting.
    #[error("not solved: {0}")]
    NotSolved(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl BlocksError {
    /// Stable machine-readable error code for MCP and daemon clients.
    pub fn code(&self) -> &'static str {
        match self {
            Self::InvalidGeometry(_) => "invalid_geometry",
            Self::UnboundedSdf(_) => "unbounded_sdf",
            Self::InvalidMesh(_) => "invalid_mesh",
            Self::EmptyDomain => "empty_domain",
            Self::UnsupportedFeature { .. } => "unsupported_feature",
            Self::InvalidParameter(_) => "invalid_parameter",
            Self::GpuUnavailable(_) => "gpu_unavailable",
            Self::SolverFailure(_) => "solver_failure",
            Self::NonFiniteResult(_) => "non_finite_result",
            Self::IllPosed(_) => "ill_posed",
            Self::Cancelled(_) => "cancelled",
            Self::MemoryBudgetExceeded(_) => "memory_budget_exceeded",
            Self::NotFound(_) => "not_found",
            Self::NotSolved(_) => "not_solved",
            Self::Io(_) => "io_error",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_failure_class_has_a_distinct_machine_code() {
        let errs = [
            BlocksError::InvalidGeometry(String::new()),
            BlocksError::UnboundedSdf(String::new()),
            BlocksError::InvalidMesh(String::new()),
            BlocksError::EmptyDomain,
            BlocksError::UnsupportedFeature {
                physics: String::new(),
                feature: String::new(),
            },
            BlocksError::InvalidParameter(String::new()),
            BlocksError::GpuUnavailable(String::new()),
            BlocksError::SolverFailure(String::new()),
            BlocksError::NonFiniteResult(String::new()),
            BlocksError::IllPosed(String::new()),
            BlocksError::Cancelled(String::new()),
            BlocksError::MemoryBudgetExceeded(String::new()),
            BlocksError::NotFound(String::new()),
            BlocksError::NotSolved(String::new()),
            BlocksError::Io(std::io::Error::other("x")),
        ];
        let mut codes: Vec<&str> = errs.iter().map(|e| e.code()).collect();
        codes.sort_unstable();
        let n = codes.len();
        codes.dedup();
        assert_eq!(codes.len(), n, "error codes must be unique");
        assert_eq!(BlocksError::Cancelled("x".into()).code(), "cancelled");
        assert_eq!(BlocksError::NotFound("x".into()).code(), "not_found");
        assert_eq!(BlocksError::NotSolved("x".into()).code(), "not_solved");
        assert_ne!(
            BlocksError::Cancelled("x".into()).code(),
            BlocksError::SolverFailure("x".into()).code()
        );
    }
}
