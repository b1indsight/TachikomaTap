//! Exercise the private temporary directory through a real MCP handler.
use super::{Daemon, Duration, json};

#[allow(dead_code)]
#[path = "../examples/shakespeare/cluster.rs"]
mod cluster;

#[tokio::test]
async fn temporary_media_outlives_accepted_put_on_drop() -> anyhow::Result<()> {
    use rmcp::{
        ServiceExt, model::CallToolRequestParams, transport::StreamableHttpClientTransport,
    };
    use tokio::time::timeout;

    let db = cluster::Cluster::start()?;
    let daemon = Daemon::start(&db.database()).await?;
    let root = daemon.temporary.as_ref().unwrap().path().to_owned();
    let client = ().serve(StreamableHttpClientTransport::from_uri(daemon.url.clone())).await?;
    // Hold the same directory lock as publication so the accepted call
    // cannot finish before the daemon owner goes away.
    let lock = std::fs::File::open(&root)?;
    lock.lock()?;
    let put = tokio::spawn(async move {
        let args = json!({
            "namespace":"team","session_id":"s","topic":"db","key":"diagram","agent_id":"a",
            "content":"Layout","ttl_seconds":60,"expected_version":0,
            "attachments":[{"mime_type":"image/png","base64":"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="}]
        });
        client
            .call_tool(
                CallToolRequestParams::new("blackboard_put")
                    .with_arguments(serde_json::from_value(args).unwrap()),
            )
            .await
    });
    let handlers = daemon.handlers.clone();
    timeout(Duration::from_secs(3), async {
        // The server, its Tools clone and call_tool's shutdown future.
        while handlers.receiver_count() < 3 {
            tokio::task::yield_now().await;
        }
    })
    .await?;
    drop(daemon);
    assert!(root.is_dir());
    drop(lock);
    let result = timeout(Duration::from_secs(3), put).await???;
    assert_eq!(result.structured_content.unwrap()["version"], 1);
    timeout(Duration::from_secs(3), handlers.closed()).await?;
    assert!(!root.try_exists()?);

    let restarted = Daemon::start(&db.database()).await?;
    let root = restarted.temporary.as_ref().unwrap().path().to_owned();
    restarted.stop().await?;
    assert!(!root.try_exists()?);
    db.stop()
}
