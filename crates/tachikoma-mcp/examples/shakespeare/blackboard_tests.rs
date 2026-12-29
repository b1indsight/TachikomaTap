//! Two MCP clients share a filtered feed through a real loopback daemon.

use super::{Client, Cluster, Daemon};
use anyhow::Result;
use serde_json::json;

#[tokio::test]
async fn filtered_sync_and_conditional_delete() -> Result<()> {
    let cluster = Cluster::start()?;
    let daemon = Daemon::start(&cluster.database()).await?;
    let writer = Client::connect(&daemon.url).await?;
    let reader = Client::connect(&daemon.url).await?;

    let put = |key: &str, topic: &str, tags: &[&str]| {
        json!({
            "namespace":"team","session_id":"s","topic":topic,"key":key,
            "agent_id":"a","content":"Use inner product","tags":tags,
            "ttl_seconds":1800,"expected_version":0
        })
    };
    let mut invalid = put("ip", "db", &["pg"]);
    invalid["ttl_seconds"] = json!(86401);
    assert_eq!(
        writer.rejection("blackboard_put", invalid).await?["code"],
        "INVALID_INPUT"
    );

    let tags = &["pg", "decision"];
    let first = writer.call("blackboard_put", put("ip", "db", tags)).await?;
    assert_eq!(first["version"], 1);
    assert_eq!(first["session_cursor"], 1);
    let poll = |cursor: u64| {
        json!({
            "namespace":"team","session_id":"s","topic":"db","tags":["decision","pg","pg"],
            "since_cursor":cursor,"limit":1
        })
    };
    let page = reader.call("blackboard_sync", poll(0)).await?;
    assert_eq!(page["entries"][0]["tags"], json!(tags));
    assert_eq!(page["entries"][0]["entry_id"], first["entry_id"]);
    assert_eq!(page["next_cursor"], 1);
    assert_eq!(page["has_more"], false);

    let mut delete = json!({
        "namespace":"team","session_id":"s","topic":"db","key":"ip","expected_version":2
    });
    let conflict = reader
        .rejection("blackboard_delete", delete.clone())
        .await?;
    assert_eq!(
        conflict,
        json!({"code":"CONFLICT_VERSION_MISMATCH","expected":2,"actual":1})
    );
    assert_eq!(reader.call("blackboard_sync", poll(0)).await?, page);
    delete["expected_version"] = json!(1);
    let stale_delete = delete.clone();
    let result = reader.call("blackboard_delete", delete.clone()).await?;
    assert_eq!(result, json!({"deleted":true,"session_cursor":2}));
    delete.as_object_mut().unwrap().remove("expected_version");
    assert_eq!(
        writer.call("blackboard_delete", delete).await?,
        json!({"deleted":false,"session_cursor":2})
    );
    assert_eq!(
        reader.call("blackboard_sync", poll(1)).await?,
        json!({"entries":[],"next_cursor":2,"has_more":false})
    );

    // Nonmatches around page boundaries must never consume the limit or hide a later hit.
    for note in [
        put("a", "other", tags),
        put("b", "db", tags),
        put("c", "db", &["decision", "decision"]),
        put("d", "db", tags),
        put("e", "db", &["pg"]),
    ] {
        writer.call("blackboard_put", note).await?;
    }
    let first = reader.call("blackboard_sync", poll(2)).await?;
    assert_eq!(first["entries"].as_array().unwrap().len(), 1);
    assert_eq!(first["entries"][0]["key"], "b");
    assert_eq!(first["next_cursor"], 4);
    assert_eq!(first["has_more"], true);
    let last = reader.call("blackboard_sync", poll(4)).await?;
    assert_eq!(last["entries"].as_array().unwrap().len(), 1);
    assert_eq!(last["entries"][0]["key"], "d");
    assert_eq!(last["next_cursor"], 7);
    assert_eq!(last["has_more"], false);
    assert_eq!(
        reader.call("blackboard_sync", poll(6)).await?,
        json!({"entries":[],"next_cursor":7,"has_more":false})
    );

    let mut revision = put("b", "db", &["draft"]);
    revision["expected_version"] = first["entries"][0]["version"].clone();
    let updated = writer.call("blackboard_put", revision).await?;
    assert_eq!(updated["entry_id"], first["entries"][0]["entry_id"]);
    assert_eq!(updated["version"], 8);
    let page = reader.call("blackboard_sync", poll(0)).await?;
    assert_eq!(page["entries"][0]["key"], "d");
    assert_eq!(page["next_cursor"], 8);

    // Retries from the first client may arrive after the key has changed hands.
    let replacement = writer.call("blackboard_put", put("ip", "db", tags)).await?;
    let mut stale_put = put("ip", "db", &["draft"]);
    stale_put["expected_version"] = json!(1);
    for (tool, request) in [
        ("blackboard_delete", stale_delete),
        ("blackboard_put", stale_put),
    ] {
        assert_eq!(
            reader.rejection(tool, request).await?,
            json!({"code":"CONFLICT_VERSION_MISMATCH","expected":1,"actual":9})
        );
    }
    let page = reader.call("blackboard_sync", poll(8)).await?;
    assert_eq!(page["entries"][0]["entry_id"], replacement["entry_id"]);
    assert_eq!(page["next_cursor"], 9);

    reader.close().await?;
    writer.close().await?;
    daemon.stop().await?;
    cluster.stop()
}
