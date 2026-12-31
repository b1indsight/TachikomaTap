//! Process acceptance reuses the example's real rmcp client and private cluster.
#![cfg(feature = "models")]

#[allow(dead_code)]
#[path = "../examples/shakespeare/client.rs"]
mod client;
#[allow(dead_code)]
#[path = "../examples/shakespeare/cluster.rs"]
mod cluster;
#[allow(dead_code)]
#[path = "../examples/shakespeare/corpus.rs"]
mod corpus;

use anyhow::{Result, ensure};
use client::Client;
use cluster::Cluster;
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    process::{Child, Command},
    time::Duration,
};
use tokio::time::{sleep, timeout};

const BIN: &str = env!("CARGO_BIN_EXE_tachikoma-tap");

fn command() -> Command {
    let mut command = Command::new(BIN);
    // The caller may also run a resident daemon. Keep its settings out of
    // the test process except for the explicitly provisioned checkpoints.
    for (key, _) in std::env::vars_os() {
        if let Some(key) = key.to_str()
            && key.starts_with("TACHIKOMA_")
            && !matches!(
                key,
                "TACHIKOMA_EMBED" | "TACHIKOMA_RERANK" | "TACHIKOMA_INSTRUCT"
            )
        {
            command.env_remove(key);
        }
    }
    command
}

#[test]
fn invalid_settings_fail_before_loading_or_announcing() -> Result<()> {
    let root = tempfile::tempdir()?;
    for (key, value) in [
        ("LISTEN", "0.0.0.0:8787"),
        ("LISTEN", "127.0.0.1:0"),
        ("PATH", "/{param}"),
        ("PARENT", "768"),
        ("MAX_BATCHES", "0"),
        ("PRECISION", "auto"),
        ("MEMORY_BYTES", "not a number"),
    ] {
        let output = command()
            .env("TACHIKOMA_DATABASE", "password=never-log-this")
            .env("TACHIKOMA_MODEL_ID", "test")
            .envs(
                ["ASSETS", "EMBED", "RERANK", "INSTRUCT"]
                    .map(|k| (format!("TACHIKOMA_{k}"), root.path())),
            )
            .env(format!("TACHIKOMA_{key}"), value)
            .output()?;
        let message = String::from_utf8(output.stderr)?;
        ensure!(!output.status.success() && output.stdout.is_empty());
        ensure!(
            message.contains(&format!("TACHIKOMA_{key}")) && !message.contains("never-log-this")
        );
    }
    Ok(())
}

fn empty_packages(root: &std::path::Path, addr: SocketAddr) -> Command {
    let mut child = command();
    child
        .env("TACHIKOMA_LISTEN", addr.to_string())
        .env(
            "TACHIKOMA_DATABASE",
            "host=127.0.0.1 port=1 connect_timeout=1",
        )
        .env("TACHIKOMA_MODEL_ID", "test")
        .envs(["ASSETS", "EMBED", "RERANK", "INSTRUCT"].map(|k| (format!("TACHIKOMA_{k}"), root)));
    child
}

#[test]
fn collision_precedes_model_startup_and_failure_releases_the_address() -> Result<()> {
    let root = tempfile::tempdir()?;
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    let mut child = empty_packages(root.path(), addr);
    // No package can load. A duplicate launch should still diagnose the port.
    let conflict = child.output()?;
    assert_eq!(conflict.status.code(), Some(98));
    assert!(conflict.stdout.is_empty());
    assert!(String::from_utf8(conflict.stderr)?.contains("Cannot bind MCP listener"));
    drop(listener);

    let missing_models = child.output()?;
    assert_eq!(missing_models.status.code(), Some(1));
    assert!(missing_models.stdout.is_empty());
    assert!(String::from_utf8(missing_models.stderr)?.contains("Local model startup failed"));
    drop(TcpListener::bind(addr)?);
    Ok(())
}

#[test]
fn unwritable_assets_fail_before_readiness() -> Result<()> {
    use std::os::unix::fs::PermissionsExt;

    let root = tempfile::tempdir()?;
    fs::set_permissions(root.path(), fs::Permissions::from_mode(0o500))?;
    // Privileged users can bypass the mode bits. Only skip when a real
    // write probe shows that this directory cannot model a read-only root.
    if tempfile::tempfile_in(root.path()).is_ok() {
        fs::set_permissions(root.path(), fs::Permissions::from_mode(0o700))?;
        return Ok(());
    }
    let addr = TcpListener::bind("127.0.0.1:0")?.local_addr()?;
    let output = empty_packages(root.path(), addr).output()?;
    fs::set_permissions(root.path(), fs::Permissions::from_mode(0o700))?;
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8(output.stderr)?.contains("TACHIKOMA_ASSETS must be writable"));
    assert_eq!(root.path().read_dir()?.count(), 0);
    Ok(())
}

struct Process(Child);

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Process {
    /// None means the binary reported an occupied listener. All other
    /// failures, including a readiness timeout, abort the test immediately.
    async fn launch(command: &mut Command, addr: SocketAddr) -> Result<Option<Self>> {
        let log = tempfile::NamedTempFile::new()?;
        let mut process = Self(
            command
                .env("TACHIKOMA_LISTEN", addr.to_string())
                .stdout(log.reopen()?)
                .spawn()?,
        );
        let ready = format!("Listening on http://{addr}/mcp");
        timeout(Duration::from_secs(180), async {
            loop {
                if let Some(status) = process.0.try_wait()? {
                    ensure!(
                        status.code() == Some(98),
                        "daemon exited before readiness with {status}"
                    );
                    return Ok(None);
                }
                if fs::read_to_string(log.path())?
                    .lines()
                    .any(|line| line == ready)
                {
                    return Ok(Some(process));
                }
                sleep(Duration::from_millis(100)).await;
            }
        })
        .await?
    }

    async fn signal(&self, signal: &str, address: SocketAddr) -> Result<()> {
        ensure!(
            Command::new("kill")
                .arg(signal)
                .arg(self.0.id().to_string())
                .status()?
                .success()
        );
        timeout(Duration::from_secs(3), async {
            while tokio::net::TcpStream::connect(address).await.is_ok() {
                sleep(Duration::from_millis(10)).await;
            }
        })
        .await?;
        Ok(())
    }

    async fn wait_for_exit(mut self) -> Result<()> {
        timeout(Duration::from_secs(10), async {
            loop {
                if let Some(status) = self.0.try_wait()? {
                    ensure!(status.success(), "daemon exited with {status}");
                    break;
                }
                sleep(Duration::from_millis(20)).await;
            }
            Ok::<_, anyhow::Error>(())
        })
        .await??;
        Ok(())
    }
}

async fn status(reader: &Client, receipt: &Value) -> Result<Value> {
    reader
        .call("memory_job_status", json!({"job_id":receipt["job_id"]}))
        .await
}

async fn live_and_durable(url: &str) -> Result<(Value, Value)> {
    let writer = Client::connect(url).await?;
    let reader = Client::connect(url).await?;
    let planner = Client::connect(url).await?;
    let mut note = json!({"namespace":"shakespeare","session_id":"s","topic":"db","key":"metric",
        "agent_id":"a","content":"Use inner product for normalized embeddings.","ttl_seconds":1800,
        "expected_version":0,"tags":["decision"]});
    let first = writer.call("blackboard_put", note.clone()).await?;
    assert_eq!(
        reader.sync("s", 0).await?["entries"][0]["entry_id"],
        first["entry_id"]
    );
    note["agent_id"] = json!("b");
    assert_eq!(
        planner.rejection("blackboard_put", note.clone()).await?,
        json!({"code":"CONFLICT_VERSION_MISMATCH","expected":0,"actual":1})
    );
    let delta = reader.sync("s", 1).await?;
    assert_eq!(delta["entries"], json!([]));
    assert_eq!(delta["next_cursor"], 1);
    let foreign = json!({"namespace":"other","session_id":"s","since_cursor":0,"limit":10});
    assert_eq!(
        planner.call("blackboard_sync", foreign).await?["entries"],
        json!([])
    );

    let receipt = planner
        .call(
            "blackboard_flush",
            json!({"namespace":"shakespeare","session_id":"s"}),
        )
        .await?;
    let job = timeout(Duration::from_secs(180), async {
        loop {
            let job = status(&reader, &receipt).await?;
            ensure!(job["status"] != "failed", "{job}");
            if job["status"] == "succeeded" {
                break Ok::<_, anyhow::Error>(job);
            }
            sleep(Duration::from_millis(200)).await;
        }
    })
    .await??;
    assert_eq!(job["sources"]["entries"][0]["entry_id"], first["entry_id"]);
    let mut query = json!({"namespace":"shakespeare","scope":"both","session_id":"s",
        "mode":"hybrid","query":"inner product","top_k":10,"rerank":true});
    let hits = reader.call("memory_query", query.clone()).await?;
    assert_eq!(hits["degraded"], false);
    let blocks = hits["blocks"].as_array().unwrap();
    assert!(blocks.iter().any(|b| b["tier"] == "short_term"));
    assert!(
        blocks
            .iter()
            .any(|b| b["tier"] == "long_term" && b["metadata"]["sources"] == job["sources"])
    );
    query["namespace"] = json!("other");
    assert_eq!(
        planner.call("memory_query", query.clone()).await?["blocks"],
        json!([])
    );

    for key in ["one", "two"] {
        note["session_id"] = json!("auto");
        note["key"] = json!(key);
        writer.call("blackboard_put", note.clone()).await?;
    }
    let summaries = json!({"namespace":"shakespeare","scope":"long_term","mode":"metadata_exact",
        "filters":{"metadata":{"sources":{"session_id":"auto"}}},"top_k":10});
    timeout(Duration::from_secs(180), async {
        loop {
            let hits = reader.call("memory_query", summaries.clone()).await?;
            if hits["blocks"][0]["metadata"]["sources"]["entries"]
                .as_array()
                .is_some_and(|v| v.len() == 2)
            {
                break Ok::<_, anyhow::Error>(());
            }
            sleep(Duration::from_millis(500)).await;
        }
    })
    .await??;

    let save = upload(&writer, &reader).await?;
    writer.close().await?;
    reader.close().await?;
    planner.close().await?;
    Ok((receipt, save))
}

async fn upload(writer: &Client, reader: &Client) -> Result<Value> {
    let image = json!({"mime_type":"image/png","base64":"iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAEklEQVR4nGP8z4AdMOEQH6QSAM1BAQ/oQeJvAAAAAElFTkSuQmCC"});
    let mut save = json!({"namespace":"shakespeare","source_id":"palette","agent_id":"a",
        "title":"Color","content":"Brand color sample","metadata":{"project":"atlas"},"attachments":[image]});
    writer.save_document(save.clone()).await?;
    let exact = json!({"namespace":"shakespeare","scope":"long_term","mode":"metadata_exact",
        "filters":{"metadata":{"project":"atlas"}},"top_k":5});
    let result = reader.call("memory_query", exact).await?;
    let uri = &result["media_attachments"][0]["uri"];
    assert!(uri.is_string());
    save["attachments"] = json!([{"mime_type":"image/png","uri":uri}]);
    Ok(save)
}

async fn after_restart(url: &str, receipt: Value, mut save: Value) -> Result<()> {
    let client = Client::connect(url).await?;
    assert_eq!(status(&client, &receipt).await?["status"], "succeeded");
    let page = client.sync("s", 0).await?;
    assert_eq!(page["next_cursor"], 0);
    assert_eq!(page["entries"], json!([]));
    let mut query = json!({"namespace":"shakespeare","scope":"long_term","mode":"hybrid",
        "filters":{"source_id":"palette"},"query_modality":"image","query_attachments":save["attachments"],
        "top_k":5,"rerank":true});
    let hits = client.call("memory_query", query.clone()).await?;
    assert_eq!(
        hits["media_attachments"][0]["uri"],
        save["attachments"][0]["uri"]
    );
    assert_eq!(
        hits["rerank_skipped_reason"],
        "non_text_query_without_text_surrogate"
    );
    assert_eq!(hits["degraded"], false);
    query["namespace"] = json!("other");
    assert_eq!(
        client.rejection("memory_query", query).await?["code"],
        "INVALID_INPUT"
    );
    save["attachments"] = json!([]);
    save["content"] = json!("Replacement");
    client.save_document(save).await?;
    let exact = json!({"namespace":"shakespeare","scope":"long_term","mode":"metadata_exact",
        "filters":{"metadata":{"project":"atlas"}},"top_k":5});
    let hits = client.call("memory_query", exact.clone()).await?;
    assert_eq!(hits["media_attachments"], json!([]));
    assert_eq!(hits["blocks"][0]["content"], "Replacement");
    client
        .call(
            "memory_delete",
            json!({"namespace":"shakespeare","source_id":"palette"}),
        )
        .await?;
    assert_eq!(
        client.call("memory_query", exact).await?["blocks"],
        json!([])
    );
    client.close().await
}

#[tokio::test]
#[ignore = "requires three local model packages and PostgreSQL with vector and pg_textsearch"]
async fn offline_process() -> Result<()> {
    let db = Cluster::configured("-c shared_preload_libraries=pg_textsearch")?;
    db.sql("CREATE EXTENSION vector; CREATE EXTENSION pg_textsearch")?;
    let assets = tempfile::tempdir()?;
    let mut command = command();
    command
        .env("TACHIKOMA_DATABASE", db.database())
        .env("TACHIKOMA_PATH", "/mcp")
        .env("TACHIKOMA_MODEL_ID", "embeddinggemma2-f9972ac2-omni-768")
        .env("TACHIKOMA_SUMMARY_COUNT", "2")
        .env("TACHIKOMA_ASSETS", assets.path());
    // Force the first collision. A real race can also occur between
    // releasing a candidate port and starting the next process.
    let occupied = TcpListener::bind("127.0.0.1:0")?;
    let mut addr = occupied.local_addr()?;
    let mut retries = 3;
    let first = loop {
        if let Some(process) = Process::launch(&mut command, addr).await? {
            break process;
        }
        ensure!(retries > 0, "no free port after three retries");
        retries -= 1;
        addr = TcpListener::bind("127.0.0.1:0")?.local_addr()?;
    };
    assert_ne!(addr, occupied.local_addr()?);
    let url = format!("http://{addr}/mcp");
    let (receipt, document) = live_and_durable(&url).await?;
    // Hold a real request through SIGTERM. Only send its body once the
    // listener closes, so an immediate exit cannot look like a clean drain.
    let body = json!({"jsonrpc":"2.0","id":42,"method":"initialize","params":{
        "protocolVersion":"2025-11-25","capabilities":{},
        "clientInfo":{"name":"drain","version":"1"}
    }})
    .to_string();
    let mut stream = TcpStream::connect(addr)?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n\
         Accept: application/json, text/event-stream\r\nContent-Length: {}\r\n\
         Connection: close\r\nExpect: 100-continue\r\n\r\n",
        body.len()
    )?;
    let mut response = BufReader::new(&stream);
    let mut line = String::new();
    response.read_line(&mut line)?;
    assert!(line.starts_with("HTTP/1.1 100"), "{line}");
    first.signal("-TERM", addr).await?;
    (&stream).write_all(body.as_bytes())?;
    let mut reply = String::new();
    response.read_to_string(&mut reply)?;
    assert!(reply.trim_start().starts_with("HTTP/1.1 200"), "{reply}");
    assert!(
        reply.contains("\"serverInfo\"") && reply.contains("\"id\":42"),
        "{reply}"
    );
    first.wait_for_exit().await?;
    let second = Process::launch(&mut command, addr)
        .await?
        .ok_or_else(|| anyhow::anyhow!("listener still occupied on restart"))?;
    after_restart(&url, receipt, document).await?;
    second.signal("-INT", addr).await?;
    second.wait_for_exit().await?;
    db.stop()
}
