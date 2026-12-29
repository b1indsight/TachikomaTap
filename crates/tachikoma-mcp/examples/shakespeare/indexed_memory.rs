//! Real MCP and native PostgreSQL acceptance cases. Each owns a private cluster.
use super::{Client, Cluster, Daemon, Fixture, direction, lexical, scene};
use anyhow::{Result, ensure};
use serde_json::json;
use std::sync::Arc;
use tachikoma_store_pg::PgStore;

#[tokio::test]
#[ignore = "requires PostgreSQL 17 with vector and pg_textsearch"]
async fn upgrade_and_delete() -> Result<()> {
    use tachikoma_mcp::Chunking;

    let db = Cluster::configured("-c shared_preload_libraries=pg_textsearch")?;
    let database = db.database();
    let settings = Chunking::new(64, 12, 3)?;
    let models = Arc::new(Fixture::default());
    let start = || Daemon::production(&database, models.clone(), settings);
    ensure!(
        start()
            .await
            .err()
            .is_some_and(|e| e.to_string().contains("vector"))
    );
    db.sql("CREATE EXTENSION vector")?;
    ensure!(
        start()
            .await
            .err()
            .is_some_and(|e| e.to_string().contains("pg_textsearch"))
    );
    db.sql("CREATE EXTENSION pg_textsearch")?;
    let demo = Daemon::with_models(&database, Some(models.clone())).await?;
    let client = Client::connect(&demo.url).await?;
    let legacy = client.save_document(scene("old", "old")).await?;
    client.close().await?;
    demo.stop().await?;

    let server = start().await?;
    let client = Client::connect(&server.url).await?;
    ensure!(
        client.call("memory_query", lexical("old", 10)).await?["blocks"][0]["parent_id"]
            == legacy["document_id"]
    );
    let text = "# Intro\n中文检索 Rust 🧭\n\n- 检索说明\n- 查询步骤\n# Next\n检索 API";
    let mut save = json!({"namespace":"shakespeare","source_id":"scene","title":"Guide",
        "agent_id":"author","content":text,"tags":["db"],"metadata":{"edition":2},"valid_from":"2025-01-01T00:00:00Z"});
    let job = client.save_document(save.clone()).await?;
    ensure!(job["document_id"] == legacy["document_id"]);
    ensure!(job["embedding_count"].as_i64().unwrap() > 2);
    ensure!(client.call("memory_query", lexical("old", 10)).await?["blocks"] == json!([]));
    save["namespace"] = json!("other");
    client.save_document(save.clone()).await?;
    let mut query = lexical("检索 rUST", 10);
    query["filters"] = json!({"tags":["db"],"metadata":{"edition":2},"document_id":job["document_id"],"source_id":"scene"});
    let result = client.call("memory_query", query.clone()).await?;
    let blocks = result["blocks"].as_array().unwrap();
    ensure!(blocks.len() >= 2, "{result}");
    let context = result["formatted_context"].as_str().unwrap();
    ensure!(
        context.matches("<memory_block ").count() == 2
            && context.contains("# Next\n检索 API")
            && context.contains(text.split_once("# Next").unwrap().0),
        "{context}"
    );
    ensure!(blocks.iter().all(|b| b["agent_id"] == "author"
        && b["valid_from"] == "2025-01-01T00:00:00Z"
        && b["doc_id"] == job["document_id"]));
    for mode in ["hybrid", "vector", "metadata_exact", "lexical_bm25"] {
        query["mode"] = json!(mode);
        let found = client.call("memory_query", query.clone()).await?;
        ensure!(
            found["formatted_context"]
                .as_str()
                .unwrap()
                .matches("<memory_block ")
                .count()
                == 2,
            "{found}"
        );
        if mode == "metadata_exact" {
            let children = found["blocks"].as_array().unwrap();
            ensure!(
                children
                    .iter()
                    .any(|child| child["overlap_prefix_len"] == 3)
            );
            for child in children {
                let from = child["start_byte"].as_u64().unwrap() as usize;
                let to = child["end_byte"].as_u64().unwrap() as usize;
                ensure!(child["content"] == text[from..to] && text[from..to].chars().count() <= 12);
            }
        }
        let mut empty = query.clone();
        empty["filters"]["tags"] = json!(["no"]);
        ensure!(client.call("memory_query", empty).await?["blocks"] == json!([]));
    }
    // Force a failure inside replacement after removal of the old postings.
    db.sql("ALTER TABLE shakespeare_demo.passages ADD CHECK (content <> 'reject')")?;
    save["namespace"] = json!("shakespeare");
    save["content"] = json!("reject");
    ensure!(client.save_document(save.clone()).await.is_err());
    client.close().await?;
    server.stop().await?;
    db.restart()?;
    ensure!(PgStore::production(&database, "wrong").await.is_err());
    let server = start().await?;
    let client = Client::connect(&server.url).await?;
    ensure!(client.call("memory_query", query.clone()).await?["blocks"] == result["blocks"]);
    let key = json!({"namespace":"shakespeare","document_id":job["document_id"]});
    for bad in [
        json!({"namespace":"shakespeare"}),
        json!({"namespace":"shakespeare","document_id":job["document_id"],"source_id":"scene"}),
    ] {
        ensure!(client.rejection("memory_delete", bad).await?["code"] == "INVALID_INPUT");
    }
    let counts = client.call("memory_delete", key).await?;
    ensure!(counts == json!({"deleted_documents":1,"deleted_chunks":job["embedding_count"]}));
    let mut key = json!({"namespace":"shakespeare","source_id":"scene"});
    ensure!(
        client.call("memory_delete", key.clone()).await?
            == json!({"deleted_documents":0,"deleted_chunks":0})
    );
    for mode in ["lexical_bm25", "vector"] {
        let mut q = lexical("检索", 10);
        q["mode"] = json!(mode);
        ensure!(client.call("memory_query", q).await?["blocks"] == json!([]));
    }
    key["namespace"] = json!("other");
    ensure!(client.call("memory_delete", key).await? == counts);
    client.close().await?;
    server.stop().await?;
    db.stop()
}

#[tokio::test]
#[ignore = "requires vector, pg_textsearch and auto_explain"]
async fn plans_and_ties() -> Result<()> {
    let db = Cluster::configured(
        "-c shared_preload_libraries=pg_textsearch,auto_explain -c auto_explain.log_min_duration=0",
    )?;
    db.sql("CREATE EXTENSION vector; CREATE EXTENSION pg_textsearch")?;
    let server = Daemon::production(
        &db.database(),
        Arc::new(Fixture::default()),
        Default::default(),
    )
    .await?;
    let client = Client::connect(&server.url).await?;
    let spans: Vec<_> = (1..=120)
        .map(|i| json!({"end":6*i-1,"metadata":{}}))
        .collect();
    client.save_document(json!({"namespace":"shakespeare","agent_id":"a","source_id":"x","title":"T","content":(["sleep";120]).join("\n"),"spans":spans})).await?;
    // A realistic spread of documents lets the planner choose ordered scans.
    db.sql("SET search_path TO shakespeare_demo, public;
        INSERT INTO documents(namespace,source_id,revision,title,agent_id,metadata)
        SELECT 'shakespeare',i::text,gen_random_uuid(),'Other','a','{}' FROM generate_series(1,3000) i;
        INSERT INTO passages(document_id,position,heading_path,overlap_prefix_len,content,metadata,tokens,embedding,model,parent_id,parent_title)
        SELECT document_id,1,title,0,'other','{}','{other}',ARRAY[0,1]::real[] || array_fill(0::real,ARRAY[766]),'test',document_id,title
        FROM documents WHERE title='Other'; ANALYZE documents; ANALYZE passages")?;
    for mode in ["lexical_bm25", "vector"] {
        let mut query = lexical("sleep", 10);
        query["mode"] = json!(mode);
        let result = client.call("memory_query", query).await?;
        let positions: Vec<_> = result["blocks"]
            .as_array()
            .unwrap()
            .iter()
            .rev()
            .map(|hit| hit["position"].as_u64().unwrap())
            .collect();
        assert_eq!(positions, (1..=10).collect::<Vec<_>>(), "{mode}");
    }
    let log = db.log()?;
    for name in ["passages_bm25", "passages_ip"] {
        ensure!(
            log.contains(&format!("Index Scan using {name}")),
            "Missing {name} index scan"
        );
    }
    client.close().await?;
    server.stop().await?;
    db.stop()
}

#[tokio::test]
#[ignore = "requires vector and pg_textsearch"]
async fn stale_workers_cannot_overwrite_or_resurrect() -> Result<()> {
    use tachikoma_core::{LongTermStore, Passage, Save, words};
    let db = Cluster::configured("-c shared_preload_libraries=pg_textsearch")?;
    db.sql("CREATE EXTENSION vector; CREATE EXTENSION pg_textsearch")?;
    let store = PgStore::production(&db.database(), "test").await?;
    let request = || serde_json::from_value::<Save>(scene("stale", "old")).unwrap();
    let passage = || Passage {
        parent_order: 0,
        start_byte: 0,
        end_byte: 5,
        content: "stale".into(),
        heading_path: "Hamlet".into(),
        tokens: words("Hamlet stale"),
        metadata: Default::default(),
        overlap_prefix_len: 0,
        vector: Some(direction(0)),
    };
    let pending = store.enqueue(&request()).await?;
    store.begin(pending.job_id).await?;
    // Starting another worker while the first is encoding must leave it live.
    let server = Daemon::production(
        &db.database(),
        Arc::new(Fixture::default()),
        Default::default(),
    )
    .await?;
    let client = Client::connect(&server.url).await?;
    ensure!(store.status(pending.job_id).await?.status == "running");
    let job = client.save_document(scene("current", "revision")).await?;
    ensure!(
        store
            .commit(pending.job_id, request(), vec![passage()], Some("test"))
            .await
            .is_err()
    );
    ensure!(
        client.call("memory_query", lexical("current", 1)).await?["blocks"][0]["doc_id"]
            == job["document_id"]
    );
    let pending = store.enqueue(&request()).await?;
    store.begin(pending.job_id).await?;
    let key = json!({"namespace":"shakespeare","source_id":"scene"});
    ensure!(client.call("memory_delete", key).await?["deleted_chunks"] == 2);
    let new = client.save_document(scene("fresh", "start")).await?;
    ensure!(new["document_id"] != job["document_id"]);
    ensure!(
        store
            .commit(pending.job_id, request(), vec![passage()], Some("test"))
            .await
            .is_err()
    );
    ensure!(store.status(pending.job_id).await?.status == "failed");
    ensure!(client.call("memory_query", lexical("stale", 1)).await?["blocks"] == json!([]));
    client.close().await?;
    server.stop().await?;
    drop(store);
    db.stop()
}

#[tokio::test]
async fn unversioned_text_and_receipts_survive_upgrade() -> Result<()> {
    let db = Cluster::start()?;
    db.sql(include_str!("../../../tachikoma-store-pg/src/schema.sql"))?;
    db.sql("SET search_path TO shakespeare_demo;
        INSERT INTO documents(namespace,source_id,title,agent_id,metadata,revision)
        VALUES ('shakespeare','legacy','Title','a','{}','10000000-0000-0000-0000-000000000000');
        INSERT INTO jobs(document_id,job_id,status) SELECT document_id, revision,'succeeded' FROM documents;
        INSERT INTO passages(document_id,position,heading_path,overlap_prefix_len,content,metadata,tokens)
        SELECT document_id,1,title,0,'检索旧语料','{}','{检索旧语料}' FROM documents")?;
    let demo = Daemon::start(&db.database()).await?;
    let client = Client::connect(&demo.url).await?;
    let job = client
        .call(
            "memory_job_status",
            json!({"job_id":"10000000-0000-0000-0000-000000000000"}),
        )
        .await?;
    ensure!(job["status"] == "succeeded");
    let hits = client.call("memory_query", lexical("检索", 2)).await?;
    ensure!(hits["blocks"][0]["parent_id"] == job["document_id"]);
    ensure!(
        hits["formatted_context"]
            .as_str()
            .unwrap()
            .contains("检索旧语料")
    );
    client.close().await?;
    demo.stop().await?;
    db.stop()
}

#[tokio::test]
async fn recursive_parents_keep_heading_paths_and_offsets() -> Result<()> {
    let db = Cluster::start()?;
    let server = Daemon::start(&db.database()).await?;
    let client = Client::connect(&server.url).await?;
    let text = format!(
        "# Guide\n## 目录\n说明\n\n{}\n\n- final",
        "中🧭文".repeat(1600)
    );
    let request = json!({"namespace":"shakespeare","source_id":"article","title":"Book","agent_id":"reader","content":text});
    let query = json!({"namespace":"shakespeare","mode":"metadata_exact","scope":"long_term","filters":{"source_id":"article"},"top_k":20});
    let mut parents = vec![];
    for _ in 0..2 {
        client.save_document(request.clone()).await?;
        let result = client.call("memory_query", query.clone()).await?;
        let hits = result["blocks"].as_array().unwrap();
        ensure!(hits.iter().any(|hit| hit["content"] == "## 目录\n说明\n\n"));
        let mut body = String::new();
        let mut ids = vec![];
        for hit in hits.iter().rev() {
            let content = hit["content"].as_str().unwrap();
            ensure!(content.chars().count() <= 768);
            let overlap = hit["overlap_prefix_len"].as_u64().unwrap() as usize;
            body.extend(content.chars().skip(overlap));
            if ids.last() != Some(&hit["parent_id"]) {
                ensure!(overlap == 0);
                ids.push(hit["parent_id"].clone());
            }
        }
        ensure!(body == text && ids.len() >= 3);
        let context = result["formatted_context"].as_str().unwrap();
        ensure!(
            context.contains("Book / Guide / 目录")
                && context.matches("<memory_block ").count() == ids.len()
        );
        if !parents.is_empty() {
            ensure!(ids == parents);
        }
        parents = ids;
    }
    client.close().await?;
    server.stop().await?;
    db.stop()
}
