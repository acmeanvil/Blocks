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
            Self::Io(_) => "io_error",
        }
    }
}
