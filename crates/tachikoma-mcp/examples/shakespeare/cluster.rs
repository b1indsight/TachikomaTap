//! A private Unix socket lets simultaneous demos reuse the default port number.

use anyhow::{Context, Result, ensure};
use std::{fs, process::Command};
use tempfile::TempDir;

pub struct Cluster(TempDir);

fn run(command: &mut Command) -> Result<()> {
    let output = command
        .output()
        .with_context(|| format!("Cannot run {command:?}"))?;
    ensure!(
        output.status.success(),
        "{command:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(())
}

impl Cluster {
    pub fn start() -> Result<Self> {
        Self::configured("")
    }

    #[cfg(test)]
    pub fn sql(&self, sql: &str) -> Result<()> {
        run(Command::new("psql").args([
            "-X",
            "-v",
            "ON_ERROR_STOP=1",
            "-d",
            &self.database(),
            "-c",
            sql,
        ]))
    }

    pub fn configured(options: &str) -> Result<Self> {
        let dir = tempfile::tempdir()?;
        run(Command::new("initdb").arg("-D").arg(dir.path()).args([
            "-U",
            "postgres",
            "-E",
            "UTF8",
            "--no-locale",
            "--no-sync",
            "--auth-local=trust",
            "--auth-host=reject",
        ]))?;
        // The server resolves '.' inside its private, mode-0700 data directory.
        let log = dir.path().join("server.log");
        let cluster = Self(dir);
        run(cluster.pg_ctl().arg("start").arg("-l").arg(&log).args([
            "-o",
            &format!("-c listen_addresses='' -k . -p 5432 {options}"),
        ]))
        .with_context(|| {
            fs::read_to_string(log).unwrap_or_else(|_| "PostgreSQL startup failed".into())
        })?;
        Ok(cluster)
    }

    fn pg_ctl(&self) -> Command {
        let mut command = Command::new("pg_ctl");
        command
            .arg("-D")
            .arg(self.0.path())
            .args(["-w", "-t", "15"]);
        command
    }

    #[cfg(test)]
    pub fn log(&self) -> Result<String> {
        Ok(fs::read_to_string(self.0.path().join("server.log"))?)
    }

    #[cfg(test)]
    pub fn restart(&self) -> Result<()> {
        run(self
            .pg_ctl()
            .args(["restart", "-m", "fast", "-l"])
            .arg(self.0.path().join("server.log")))
    }

    pub fn stop(&self) -> Result<()> {
        run(self.pg_ctl().args(["stop", "-m", "fast"]))
    }

    pub fn database(&self) -> String {
        let path = self
            .0
            .path()
            .to_string_lossy()
            .replace('\\', "\\\\")
            .replace('\'', "\\'");
        format!("host='{path}' port=5432 user=postgres dbname=postgres")
    }
}

impl Drop for Cluster {
    fn drop(&mut self) {
        if self.0.path().join("postmaster.pid").exists()
            && let Err(error) = self.stop()
        {
            // Never delete a data directory while its server may still be running.
            self.0.disable_cleanup(true);
            eprintln!(
                "Could not stop demo PostgreSQL, keeping {:?}: {error:#}",
                self.0.path()
            );
        }
    }
}
