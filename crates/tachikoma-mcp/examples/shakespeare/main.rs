//! Run the acceptance scenario over real Streamable HTTP and PostgreSQL.

#[cfg(test)]
mod blackboard_tests;
mod client;
mod cluster;
#[cfg(test)]
mod consolidation_tests;
mod corpus;
#[cfg(feature = "models")]
mod evaluation;
#[cfg(test)]
mod multimodal_tests;
#[cfg(test)]
mod passage_tests;

use anyhow::{Result, ensure};
use client::Client;
use cluster::Cluster;
use corpus::{PLAYS, Passage};
use serde_json::{Value, json};
use std::time::Duration;
use tachikoma_mcp::Daemon;

const NOTE: &str = "Compare sleep in Hamlet and Macbeth.";

async fn share_note(reader: &Client, editor: &Client) -> Result<()> {
    let mut note = json!({
        "namespace": "shakespeare", "session_id": "reading", "agent_id": "reader",
        "topic": "motifs", "key": "sleep", "content": NOTE, "expected_version": 0, "ttl_seconds": 1800
    });
    let put = reader.call("blackboard_put", note.clone()).await?;
    ensure!(
        put["version"] == 1
            && put["session_cursor"] == 1
            && put["consolidation_scheduled"] == false
    );
    let page = editor.sync("reading", 0).await?;
    let entries = &page["entries"];
    ensure!(entries.as_array().is_some_and(|rows| rows.len() == 1));
    ensure!(
        entries[0]["content"] == NOTE && entries[0]["version"] == 1 && page["next_cursor"] == 1
    );
    let next = editor.sync("reading", 1).await?;
    ensure!(next["entries"] == json!([]) && next["next_cursor"] == 1);
    ensure!(editor.sync("other", 0).await?["entries"] == json!([]));

    note["agent_id"] = json!("editor");
    note["content"] = json!("Stale draft");
    let conflict = editor.rejection("blackboard_put", note).await?;
    ensure!(conflict == json!({"code":"CONFLICT_VERSION_MISMATCH", "expected":0, "actual":1}));
    ensure!(editor.sync("reading", 0).await? == page);
    println!("Shared note: {NOTE} Conflict rejected, cursor still 1.");
    Ok(())
}

fn lexical(text: &str, limit: usize) -> Value {
    json!({
        "namespace": "shakespeare", "scope": "long_term", "mode": "lexical_bm25",
        "query_modality": "text", "query": text, "top_k": limit, "rerank": false
    })
}

/// Expected sources and snippets are independent of the ingestion fixtures.
async fn check_sources(editor: &Client) -> Result<()> {
    for (query, limit, source, snippet) in [
        (
            "sleep perchance",
            2,
            "hamlet-3-1",
            "To sleep, perchance to dream",
        ),
        (
            "murder sleep",
            1,
            "macbeth-2-2",
            "Macbeth does murder sleep",
        ),
        ("rose sweet", 1, "romeo-and-juliet-2-2", "smell as sweet"),
    ] {
        let result = editor.call("memory_query", lexical(query, limit)).await?;
        let blocks = result["blocks"].as_array().unwrap();
        ensure!(blocks.len() == limit, "{query}: {result}");
        let best = &blocks[limit - 1];
        ensure!(
            best["source"] == source && best["tier"] == "long_term",
            "{query}: {result}"
        );
        let text = best["content"].as_str().unwrap();
        ensure!(text.contains(snippet));
        if limit == 2 {
            ensure!(blocks[0]["source"] == "macbeth-2-2");
            ensure!(blocks[0]["score"].as_f64().unwrap() < best["score"].as_f64().unwrap());
        }
        let context = result["formatted_context"].as_str().unwrap();
        ensure!(
            context
                .trim_end()
                .ends_with(&format!("source=\"{source}\">{text}</memory_block>"))
        );
        println!("\n{query} → {source}\n{text}");
    }
    Ok(())
}

async fn check_routes(editor: &Client) -> Result<()> {
    let mut both = lexical("sleep perchance", 3);
    both["scope"] = json!("both");
    both["session_id"] = json!("reading");
    let result = editor.call("memory_query", both).await?;
    let blocks = result["blocks"].as_array().unwrap();
    ensure!(
        blocks
            .iter()
            .any(|b| b["tier"] == "short_term" && b["content"] == NOTE)
    );
    ensure!(blocks.iter().filter(|b| b["tier"] == "long_term").count() == 2);
    println!(
        "\nBoth tiers\n{}",
        result["formatted_context"].as_str().unwrap()
    );

    // A note matching every term used to beat weaker BM25 hits even at
    // one slot. Model-based interleaving must not change that cutoff.
    let mut one = lexical("sleep", 1);
    one["scope"] = json!("both");
    one["session_id"] = json!("reading");
    let winner = editor.call("memory_query", one).await?;
    ensure!(
        winner["blocks"].as_array().unwrap().len() == 1
            && winner["blocks"][0]["content"] == NOTE
            && winner["blocks"][0]["score"] == 1.0,
        "{winner}"
    );

    let exact = editor
        .call(
            "memory_query",
            json!({
                "namespace": "shakespeare", "scope": "long_term", "mode": "metadata_exact",
                "filters": {"metadata": {"play": "Macbeth"}}, "top_k": 3
            }),
        )
        .await?;
    ensure!(
        exact["blocks"].as_array().unwrap().len() == 1
            && exact["blocks"][0]["source"] == "macbeth-2-2"
    );
    let mut isolated = lexical("sleep", 3);
    isolated["namespace"] = json!("other");
    for request in [isolated, lexical("spaceship", 3)] {
        ensure!(editor.call("memory_query", request).await?["blocks"] == json!([]));
    }
    let mut unsupported = lexical("sleep", 3);
    unsupported["mode"] = json!("hybrid");
    ensure!(
        editor.rejection("memory_query", unsupported).await?["code"] == "INVALID_QUERY_ROUTING"
    );
    Ok(())
}

async fn check_replacement(reader: &Client, editor: &Client) -> Result<()> {
    let before = editor.call("memory_query", lexical("perchance", 3)).await?;
    let original = &before["blocks"][0]["doc_id"];
    ensure!(reader.save(&PLAYS[0]).await? == *original);
    let result = editor.call("memory_query", lexical("perchance", 3)).await?;
    ensure!(
        result["blocks"].as_array().unwrap().len() == 1
            && result["blocks"][0]["doc_id"] == *original
    );
    let replacement = Passage {
        text: "The slings and arrows of outrageous fortune,",
        ..PLAYS[0]
    };
    ensure!(reader.save(&replacement).await? == *original);
    ensure!(editor.call("memory_query", lexical("perchance", 3)).await?["blocks"] == json!([]));
    let result = editor.call("memory_query", lexical("arrows", 3)).await?;
    ensure!(
        result["blocks"][0]["doc_id"] == *original
            && result["blocks"][0]["content"] == replacement.text
    );
    println!("\nRepeated save and replacement verified.");
    Ok(())
}

async fn scenario(database: &str) -> Result<()> {
    let daemon = Daemon::start(database).await?;
    let reader = Client::connect(&daemon.url).await?;
    let editor = Client::connect(&daemon.url).await?;
    share_note(&reader, &editor).await?;
    for passage in &PLAYS {
        reader.save(passage).await?;
    }
    check_sources(&editor).await?;
    check_routes(&editor).await?;
    reader.close().await?;
    editor.close().await?;
    daemon.stop().await?;

    println!("Restarting the daemon with the same database...");
    let daemon = Daemon::start(database).await?;
    let reader = Client::connect(&daemon.url).await?;
    let editor = Client::connect(&daemon.url).await?;
    let page = editor.sync("reading", 0).await?;
    ensure!(page["entries"] == json!([]) && page["next_cursor"] == 0);
    println!("Empty blackboard, cursor 0.");
    check_sources(&editor).await?;
    check_replacement(&reader, &editor).await?;
    reader.close().await?;
    editor.close().await?;
    daemon.stop().await?;
    Ok(())
}

async fn run() -> Result<()> {
    let cluster = Cluster::start()?;
    tokio::time::timeout(Duration::from_secs(30), scenario(&cluster.database())).await??;
    cluster.stop()?;
    println!("Shakespeare memory checks passed.");
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    if std::env::args().nth(1).as_deref() == Some("--evaluate") {
        #[cfg(feature = "models")]
        return evaluation::run().await;
        #[cfg(not(feature = "models"))]
        anyhow::bail!("Use --features models with --evaluate");
    }
    run().await
}

#[tokio::test]
async fn shakespeare_memory_across_restart() -> Result<()> {
    run().await
}
