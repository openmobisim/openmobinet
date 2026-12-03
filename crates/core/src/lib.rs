//! The core of openmobinet, in pure Rust without Python. For now it holds the package's version.

/// The workspace's version, as Cargo writes it (for example `0.1.0-dev`).
#[must_use]
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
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
