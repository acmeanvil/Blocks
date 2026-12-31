//! Workspace-root path containment for every file-system path that reaches Blocks from a
//! client (HTTP, IPC or MCP): STL / 3MF source paths, design-package directories and export
//! `out_dir`s.
//!
//! Policy:
//! - A [`WorkspaceRoots`] allow-list is configured at startup (`--workspace-root DIR`,
//!   repeatable, and/or the `BLOCKS_WORKSPACE_ROOTS` environment variable, `:`-separated).
//! - **Default: no roots.** With no roots every client-supplied path is refused, so file-path
//!   geometry sources and exports are unavailable until the operator names a workspace.
//! - A path is accepted only if it has no `..` component and, after resolving symlinks in the
//!   part of it that exists, lies inside one of the roots.
//! - The refusal message is the same whether or not the path exists, so a refused request
//!   cannot be used to probe the file system.

use std::ffi::OsString;
use std::path::{Component, Path, PathBuf};

use blocks_core::BlocksError;
use blocks_engine::{GeometrySourceSpec, Session};
use blocks_puzzle::{ExportPolicy, StudyBundle, check_export_destination};

/// Environment variable holding a `:`-separated list of workspace roots.
pub const ENV_WORKSPACE_ROOTS: &str = "BLOCKS_WORKSPACE_ROOTS";

/// A client-supplied path was refused by the containment policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PathDenied(pub String);

impl std::fmt::Display for PathDenied {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PathDenied {}

/// Failure of a contained file operation: either the path policy refused it or the engine did.
#[derive(Debug)]
pub enum ContainedOpError {
    Denied(PathDenied),
    Engine(BlocksError),
}

impl From<PathDenied> for ContainedOpError {
    fn from(e: PathDenied) -> Self {
        Self::Denied(e)
    }
}

impl From<BlocksError> for ContainedOpError {
    fn from(e: BlocksError) -> Self {
        Self::Engine(e)
    }
}

/// Canonical allow-list of directories that client-supplied paths must stay inside.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorkspaceRoots {
    roots: Vec<PathBuf>,
    /// Directory against which relative client paths are resolved; `None` refuses relative paths.
    relative_base: Option<PathBuf>,
}

impl WorkspaceRoots {
    /// The default policy: no roots, every client-supplied path refused.
    pub fn none() -> Self {
        Self::default()
    }

    /// Build an allow-list. Every root must be an existing directory; each is canonicalised.
    /// The file-system root itself is refused because it would disable containment.
    pub fn new<I, P>(roots: I) -> Result<Self, String>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        let mut out: Vec<PathBuf> = Vec::new();
        for r in roots {
            let r = r.as_ref();
            let canon = std::fs::canonicalize(r)
                .map_err(|e| format!("workspace root '{}' is not usable: {e}", r.display()))?;
            if !canon.is_dir() {
                return Err(format!(
                    "workspace root '{}' is not a directory",
                    r.display()
                ));
            }
            if canon.parent().is_none() {
                return Err(format!(
                    "workspace root '{}' is the file-system root; that would disable path containment",
                    r.display()
                ));
            }
            if !out.contains(&canon) {
                out.push(canon);
            }
        }
        Ok(Self {
            roots: out,
            relative_base: None,
        })
    }

    /// Roots from `BLOCKS_WORKSPACE_ROOTS` followed by `extra` (e.g. `--workspace-root` flags).
    pub fn from_env_and_flags(extra: &[PathBuf]) -> Result<Self, String> {
        let mut all: Vec<PathBuf> = Vec::new();
        if let Some(v) = std::env::var_os(ENV_WORKSPACE_ROOTS) {
            all.extend(std::env::split_paths(&v).filter(|p| !p.as_os_str().is_empty()));
        }
        all.extend(extra.iter().cloned());
        Self::new(all)
    }

    /// Resolve relative client paths against `base` (which must itself be inside a root).
    /// Without this, relative paths are refused.
    pub fn with_relative_base(mut self, base: &Path) -> Result<Self, String> {
        let canon = std::fs::canonicalize(base)
            .map_err(|e| format!("relative base '{}' is not usable: {e}", base.display()))?;
        if !self.contains_canonical(&canon) {
            return Err(format!(
                "relative base '{}' is not inside a workspace root",
                base.display()
            ));
        }
        self.relative_base = Some(canon);
        Ok(self)
    }

    pub fn is_empty(&self) -> bool {
        self.roots.is_empty()
    }

    pub fn roots(&self) -> &[PathBuf] {
        &self.roots
    }

    fn contains_canonical(&self, p: &Path) -> bool {
        self.roots.iter().any(|r| p.starts_with(r))
    }

    fn denied(&self, what: &str) -> PathDenied {
        if self.roots.is_empty() {
            PathDenied(format!(
                "{what}: file-system paths are refused because no workspace root is configured (start with --workspace-root DIR or set {ENV_WORKSPACE_ROOTS})"
            ))
        } else {
            PathDenied(format!(
                "{what}: path is not inside a configured workspace root"
            ))
        }
    }

    /// Lexically validate `p`, make it absolute, resolve symlinks in the longest existing
    /// prefix and check containment. Returns the resolved path (which may not exist yet).
    fn resolve(&self, p: &Path, what: &str) -> Result<PathBuf, PathDenied> {
        if self.roots.is_empty() {
            return Err(self.denied(what));
        }
        if p.as_os_str().is_empty() {
            return Err(PathDenied(format!("{what}: empty path")));
        }
        if p.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err(PathDenied(format!(
                "{what}: '..' path components are not allowed"
            )));
        }
        let abs = if p.is_absolute() {
            p.to_path_buf()
        } else {
            match &self.relative_base {
                Some(base) => base.join(p),
                None => {
                    return Err(PathDenied(format!(
                        "{what}: relative paths are not allowed; send an absolute path inside a workspace root"
                    )));
                }
            }
        };

        // Canonicalise the longest prefix that exists; the remainder (which does not exist, so
        // cannot contain symlinks) is appended verbatim.
        let mut existing = abs.as_path();
        let mut tail: Vec<OsString> = Vec::new();
        let resolved_prefix = loop {
            match std::fs::canonicalize(existing) {
                Ok(c) => break c,
                Err(_) => match (existing.parent(), existing.file_name()) {
                    (Some(parent), Some(name)) => {
                        tail.push(name.to_os_string());
                        existing = parent;
                    }
                    _ => return Err(self.denied(what)),
                },
            }
        };
        let mut resolved = resolved_prefix;
        for name in tail.iter().rev() {
            resolved.push(name);
        }
        if !self.contains_canonical(&resolved) {
            return Err(self.denied(what));
        }
        Ok(resolved)
    }

    /// Resolve a path that must already exist as a regular file inside a root.
    pub fn resolve_existing_file(&self, p: &Path, what: &str) -> Result<PathBuf, PathDenied> {
        let r = self.resolve(p, what)?;
        if !r.is_file() {
            return Err(PathDenied(format!(
                "{what}: '{}' is not an existing file",
                r.display()
            )));
        }
        Ok(r)
    }

    /// Resolve a path that must already exist as a directory inside a root.
    pub fn resolve_existing_dir(&self, p: &Path, what: &str) -> Result<PathBuf, PathDenied> {
        let r = self.resolve(p, what)?;
        if !r.is_dir() {
            return Err(PathDenied(format!(
                "{what}: '{}' is not an existing directory",
                r.display()
            )));
        }
        Ok(r)
    }

    /// Resolve a path that may not exist yet (an export directory). It must lie inside a root
    /// (a root directory itself is allowed as a destination).
    pub fn resolve_for_output(&self, p: &Path, what: &str) -> Result<PathBuf, PathDenied> {
        self.resolve(p, what)
    }
}

/// Apply containment to every file-system path inside a geometry source, replacing each with
/// its resolved (canonical) form so the engine opens exactly the file that was checked.
pub fn contain_geometry_source(
    roots: &WorkspaceRoots,
    source: &mut GeometrySourceSpec,
) -> Result<(), PathDenied> {
    match source {
        GeometrySourceSpec::StlFile { path, .. } => {
            *path = roots.resolve_existing_file(path, "source.path (stl_file)")?;
        }
        GeometrySourceSpec::ThreeMfFile { path } => {
            *path = roots.resolve_existing_file(path, "source.path (three_mf_file)")?;
        }
        GeometrySourceSpec::DesignPackage { dir } => {
            *dir = roots.resolve_existing_dir(dir, "source.dir (design_package)")?;
        }
        GeometrySourceSpec::Rhai { .. }
        | GeometrySourceSpec::SprintMesh { .. }
        | GeometrySourceSpec::Box { .. }
        | GeometrySourceSpec::Sphere { .. }
        | GeometrySourceSpec::Cylinder { .. } => {}
    }
    Ok(())
}

/// An export destination that has passed containment and the overwrite pre-check.
#[derive(Clone, Debug)]
pub struct ContainedExport {
    pub out_dir: PathBuf,
    pub overwrite: bool,
}

/// Validate an export destination: containment, then "refuse a non-empty directory unless
/// `overwrite`". Done before the request is queued so a refusal is immediate.
pub fn contain_export(
    roots: &WorkspaceRoots,
    out_dir: &Path,
    overwrite: bool,
) -> Result<ContainedExport, ContainedOpError> {
    let resolved = roots.resolve_for_output(out_dir, "out_dir")?;
    check_export_destination(
        &resolved,
        ExportPolicy {
            overwrite_existing: overwrite,
        },
    )?;
    Ok(ContainedExport {
        out_dir: resolved,
        overwrite,
    })
}

/// Run `Session::export_study_bundle` against a contained destination. The exporter stages
/// the bundle in a sibling directory and renames it into place; without `overwrite` it refuses a
/// non-empty destination, with it only the bundle's own files are replaced.
pub fn export_contained(
    session: &Session,
    dest: &ContainedExport,
    study_id: &str,
    design_name: Option<&str>,
    write_vti: bool,
) -> Result<StudyBundle, BlocksError> {
    session.export_study_bundle(
        study_id,
        &dest.out_dir,
        design_name,
        write_vti,
        dest.overwrite,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn unique_dir(tag: &str) -> PathBuf {
        static N: AtomicU64 = AtomicU64::new(0);
        let d = std::env::temp_dir().join(format!(
            "blocksd_paths_{tag}_{}_{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn no_roots_refuses_everything_with_one_message() {
        let roots = WorkspaceRoots::none();
        let existing = unique_dir("noroots");
        let e1 = roots.resolve_existing_dir(&existing, "p").unwrap_err();
        let e2 = roots
            .resolve_existing_dir(Path::new("/definitely/not/here"), "p")
            .unwrap_err();
        assert_eq!(e1, e2, "refusal must not reveal whether the path exists");
        assert!(e1.0.contains("no workspace root is configured"));
        let _ = fs::remove_dir_all(&existing);
    }

    #[test]
    fn containment_accepts_inside_and_refuses_outside_parent_and_relative() {
        let base = unique_dir("contain");
        let root = base.join("ws");
        fs::create_dir_all(root.join("sub")).unwrap();
        fs::write(root.join("sub/part.stl"), "solid").unwrap();
        fs::write(base.join("outside.stl"), "solid").unwrap();
        let roots = WorkspaceRoots::new([&root]).unwrap();

        // inside
        let ok = roots
            .resolve_existing_file(&root.join("sub/part.stl"), "p")
            .unwrap();
        assert!(ok.ends_with("sub/part.stl"));
        // not-yet-existing output inside
        let out = roots
            .resolve_for_output(&root.join("new/pkg"), "p")
            .unwrap();
        assert!(out.starts_with(&roots.roots()[0]));
        // outside, existing and missing: identical refusal
        let a = roots
            .resolve_existing_file(&base.join("outside.stl"), "p")
            .unwrap_err();
        let b = roots
            .resolve_existing_file(&base.join("missing.stl"), "p")
            .unwrap_err();
        assert_eq!(a, b);
        // absolute system path
        assert!(
            roots
                .resolve_existing_file(Path::new("/etc/passwd"), "p")
                .is_err()
        );
        assert!(roots.resolve_for_output(Path::new("/tmp"), "p").is_err());
        // `..` anywhere, even when the result would land back inside the root
        let dotdot = root.join("sub/../sub/part.stl");
        let err = roots.resolve_existing_file(&dotdot, "p").unwrap_err();
        assert!(err.0.contains("'..'"), "{err}");
        assert!(
            roots
                .resolve_for_output(&root.join("../escape"), "p")
                .is_err()
        );
        // relative
        let err = roots.resolve_for_output(Path::new("pkg"), "p").unwrap_err();
        assert!(err.0.contains("relative paths"), "{err}");
        // empty
        assert!(roots.resolve_for_output(Path::new(""), "p").is_err());
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn symlink_out_of_the_root_is_refused() {
        let base = unique_dir("symlink");
        let root = base.join("ws");
        fs::create_dir_all(&root).unwrap();
        let outside = base.join("outside");
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("secret.stl"), "solid").unwrap();
        std::os::unix::fs::symlink(&outside, root.join("link")).unwrap();
        let roots = WorkspaceRoots::new([&root]).unwrap();
        assert!(
            roots
                .resolve_existing_file(&root.join("link/secret.stl"), "p")
                .is_err()
        );
        assert!(
            roots
                .resolve_for_output(&root.join("link/new_pkg"), "p")
                .is_err()
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn relative_base_enables_relative_paths_inside_the_root() {
        let root = unique_dir("relbase");
        let roots = WorkspaceRoots::new([&root])
            .unwrap()
            .with_relative_base(&root)
            .unwrap();
        let out = roots
            .resolve_for_output(Path::new("export/pkg"), "p")
            .unwrap();
        assert!(out.starts_with(&roots.roots()[0]) && out.ends_with("export/pkg"));
        assert!(roots.resolve_for_output(Path::new("../x"), "p").is_err());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn filesystem_root_and_missing_directories_are_not_valid_roots() {
        assert!(WorkspaceRoots::new(["/"]).is_err());
        assert!(WorkspaceRoots::new(["/definitely/not/here"]).is_err());
    }

    #[test]
    fn geometry_source_paths_are_contained_and_canonicalised() {
        let base = unique_dir("geom");
        let root = base.join("ws");
        fs::create_dir_all(root.join("pkg")).unwrap();
        fs::write(root.join("a.stl"), "solid").unwrap();
        fs::write(root.join("a.3mf"), "x").unwrap();
        fs::write(base.join("evil.stl"), "solid").unwrap();
        let roots = WorkspaceRoots::new([&root]).unwrap();
        let none = WorkspaceRoots::none();

        let mut ok = GeometrySourceSpec::StlFile {
            path: root.join("a.stl"),
            unit_scale: 1.0,
        };
        contain_geometry_source(&roots, &mut ok).unwrap();
        assert!(contain_geometry_source(&none, &mut ok.clone()).is_err());

        for mut bad in [
            GeometrySourceSpec::StlFile {
                path: base.join("evil.stl"),
                unit_scale: 1.0,
            },
            GeometrySourceSpec::StlFile {
                path: root.join("../evil.stl"),
                unit_scale: 1.0,
            },
            GeometrySourceSpec::StlFile {
                path: PathBuf::from("/etc/passwd"),
                unit_scale: 1.0,
            },
            GeometrySourceSpec::ThreeMfFile {
                path: base.join("evil.stl"),
            },
            GeometrySourceSpec::ThreeMfFile {
                path: root.join("pkg/../../evil.stl"),
            },
            GeometrySourceSpec::ThreeMfFile {
                path: PathBuf::from("/etc/hosts"),
            },
            GeometrySourceSpec::DesignPackage { dir: base.clone() },
            GeometrySourceSpec::DesignPackage {
                dir: root.join("pkg/.."),
            },
            GeometrySourceSpec::DesignPackage {
                dir: PathBuf::from("/etc"),
            },
        ] {
            assert!(
                contain_geometry_source(&roots, &mut bad).is_err(),
                "{bad:?}"
            );
        }

        let mut three = GeometrySourceSpec::ThreeMfFile {
            path: root.join("a.3mf"),
        };
        contain_geometry_source(&roots, &mut three).unwrap();
        let mut pkg = GeometrySourceSpec::DesignPackage {
            dir: root.join("pkg"),
        };
        contain_geometry_source(&roots, &mut pkg).unwrap();

        // Sources without paths are unaffected even with no roots.
        let mut prim = GeometrySourceSpec::Box {
            min_m: [0.0; 3],
            max_m: [1.0; 3],
        };
        contain_geometry_source(&none, &mut prim).unwrap();
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn export_destination_precheck() {
        let base = unique_dir("export");
        let root = base.join("ws");
        fs::create_dir_all(root.join("full")).unwrap();
        fs::write(root.join("full/keep.txt"), "x").unwrap();
        let roots = WorkspaceRoots::new([&root]).unwrap();

        assert!(contain_export(&roots, &root.join("new"), false).is_ok());
        assert!(matches!(
            contain_export(&roots, &root.join("full"), false),
            Err(ContainedOpError::Engine(_))
        ));
        assert!(contain_export(&roots, &root.join("full"), true).is_ok());
        assert!(matches!(
            contain_export(&roots, &base.join("elsewhere"), true),
            Err(ContainedOpError::Denied(_))
        ));
        assert!(matches!(
            contain_export(&roots, &root.join("../elsewhere"), true),
            Err(ContainedOpError::Denied(_))
        ));
        assert!(matches!(
            contain_export(&WorkspaceRoots::none(), &root.join("new"), true),
            Err(ContainedOpError::Denied(_))
        ));
        let _ = fs::remove_dir_all(&base);
    }
}
