//! Real MCP and native PostgreSQL acceptance cases. Each owns a private cluster.
use super::{Client, Cluster, Daemon, Fixture, direction, lexical, scene};
use anyhow::{Result, ensure};
use serde_json::json;
use std::sync::Arc;
use tachikoma_store_pg::PgStore;

fn indexed_cluster() -> Result<Cluster> {
    let db = Cluster::configured("-c shared_preload_libraries=pg_textsearch")?;
    db.sql("CREATE EXTENSION vector; CREATE EXTENSION pg_textsearch")?;
    Ok(db)
}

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
    let db = indexed_cluster()?;
    let store = PgStore::production(&db.database(), "test").await?;
    let request = || serde_json::from_value::<Save>(scene("stale", "old")).unwrap();
    let passage = || Passage {
        original: None,
        parent_order: 0,
        parent_title: "Hamlet".into(),
        joiner: String::new(),
        suffix: String::new(),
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
    let attempt = tachikoma_core::Attempt::first(pending.job_id);
    assert_eq!(store.begin(attempt).await?, tachikoma_core::Start::Started);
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
            .commit(attempt, request(), vec![passage()], Some("test"))
            .await
            .is_err()
    );
    ensure!(
        client.call("memory_query", lexical("current", 1)).await?["blocks"][0]["doc_id"]
            == job["document_id"]
    );
    let pending = store.enqueue(&request()).await?;
    let attempt = tachikoma_core::Attempt::first(pending.job_id);
    assert_eq!(store.begin(attempt).await?, tachikoma_core::Start::Started);
    let key = json!({"namespace":"shakespeare","source_id":"scene"});
    ensure!(client.call("memory_delete", key).await?["deleted_chunks"] == 2);
    let new = client.save_document(scene("fresh", "start")).await?;
    ensure!(new["document_id"] != job["document_id"]);
    ensure!(
        store
            .commit(attempt, request(), vec![passage()], Some("test"))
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
async fn v6_rebuilds_chinese_terms_without_moving_passages() -> Result<()> {
    let db = Cluster::start()?;
    let database = db.database();
    let start = || Daemon::with_models(&database, Some(Arc::new(Fixture::default())));
    let server = start().await?;
    let client = Client::connect(&server.url).await?;
    client.save_document(scene("向量的召回", "sleep")).await?;
    let query = lexical("向量召回为什么下降？", 5);
    let fresh = client.call("memory_query", query.clone()).await?;
    assert_eq!(fresh["blocks"][0]["content"], "向量的召回");
    client.close().await?;
    server.stop().await?;

    db.sql(
        "SET search_path TO shakespeare_demo;
        CREATE TABLE before_upgrade AS SELECT document_id, position, parent_id,
            start_byte, end_byte, content, embedding, tokens FROM passages;
        UPDATE passages SET tokens=ARRAY['hamlet','向','量','的','召','回'] WHERE position=1;
        UPDATE memory_schema SET version=6",
    )?;
    let server = start().await?;
    let client = Client::connect(&server.url).await?;
    let upgraded = client.call("memory_query", query).await?;
    assert_eq!(upgraded["blocks"], fresh["blocks"]);
    db.sql(
        "SET search_path TO shakespeare_demo;
        DO $$ BEGIN IF (SELECT version FROM memory_schema) <> 7 OR EXISTS (
            SELECT * FROM before_upgrade EXCEPT SELECT document_id, position, parent_id,
                start_byte, end_byte, content, embedding, tokens FROM passages)
            THEN RAISE EXCEPTION 'v6 passage migration mismatch'; END IF; END $$",
    )?;

    let mut stop_words = lexical("我 的 了", 1);
    let hits = client.call("memory_query", stop_words.clone()).await?;
    assert_eq!(hits["blocks"], json!([]));
    for mode in ["hybrid", "vector"] {
        stop_words["mode"] = json!(mode);
        let hits = client.call("memory_query", stop_words.clone()).await?;
        assert_eq!(hits["blocks"][0]["content"], "sleep");
    }
    client.close().await?;
    server.stop().await?;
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

#[tokio::test]
#[ignore = "requires vector and pg_textsearch"]
async fn overlap_keeps_searchable_words() -> Result<()> {
    let db = indexed_cluster()?;
    let server = Daemon::production(
        &db.database(),
        Arc::new(Fixture::default()),
        tachikoma_mcp::Chunking::new(64, 12, 3)?,
    )
    .await?;
    let client = Client::connect(&server.url).await?;
    // A fixed three-character prefix leaves only nine characters for PostgreSQL.
    for text in [
        "foo bar PostgreSQL",
        "🧭中文 PostgreSQL",
        "foo bar /PostgreSQL",
        "中文指南PostgreSQL",
    ] {
        client
            .save_document(json!({"namespace":"shakespeare","source_id":"guide",
            "title":"Guide","agent_id":"a","content":text}))
            .await?;
        let result = client
            .call("memory_query", lexical("PostgreSQL", 5))
            .await?;
        let best = &result["blocks"][0];
        ensure!(
            best["content"]
                .as_str()
                .is_some_and(|s| s.ends_with("PostgreSQL") && s.chars().count() <= 12),
            "{result}"
        );
        ensure!(best["overlap_prefix_len"] == 2);
        ensure!(result["formatted_context"].as_str().unwrap().contains(text));
    }
    client.close().await?;
    server.stop().await?;
    db.stop()
}

#[tokio::test]
async fn fenced_comments_do_not_change_the_heading_path() -> Result<()> {
    let db = Cluster::start()?;
    let server = Daemon::start(&db.database()).await?;
    let client = Client::connect(&server.url).await?;
    for fence in ["````", "~~~~", ""] {
        // Shorter runs and the other delimiter inside a fence are literal.
        let text = if fence.is_empty() {
            "# Setup\n\n    # install\n\nAfter\n## Real\nFinal".to_string()
        } else {
            format!("# Setup\n{fence}sh\n```\n~~~\n# install\n{fence}\nAfter\n## Real\nFinal")
        };
        client
            .save_document(json!({"namespace":"shakespeare","source_id":"guide",
            "title":"Guide","agent_id":"a","content":text}))
            .await?;
        let result = client
            .call("memory_query", lexical("After Final", 5))
            .await?;
        let hits = result["blocks"].as_array().unwrap();
        ensure!(hits.len() == 2);
        ensure!(hits.iter().any(|h| h["heading_path"] == "Guide / Setup"
            && h["content"].as_str().unwrap().contains("# install")));
        ensure!(
            hits.iter()
                .any(|h| h["heading_path"] == "Guide / Setup / Real")
        );
    }
    client.close().await?;
    server.stop().await?;
    db.stop()
}

#[tokio::test]
#[ignore = "requires vector and pg_textsearch"]
async fn reject_wrong_native_index_definitions() -> Result<()> {
    let db = indexed_cluster()?;
    let database = db.database();
    let start = || Daemon::production(&database, Arc::new(Fixture::default()), Default::default());
    let server = start().await?;
    let client = Client::connect(&server.url).await?;
    let receipt = client.save_document(scene("first", "second")).await?;
    client.close().await?;
    server.stop().await?;
    // A ready index with the right name may still implement another metric.
    for (index, wrong) in [
        ("passages_ip", "(position)"),
        ("passages_ip", "USING hnsw(dense vector_cosine_ops)"),
        (
            "passages_bm25",
            "USING bm25(content) WITH (text_config='simple')",
        ),
    ] {
        db.sql(&format!(
            "SET search_path TO shakespeare_demo,public;
            ALTER INDEX {index} RENAME TO good_index;
            CREATE INDEX {index} ON passages {wrong}"
        ))?;
        ensure!(
            start()
                .await
                .err()
                .is_some_and(|e| e.to_string().contains(index))
        );
        db.sql(&format!(
            "SET search_path TO shakespeare_demo,public;
            DROP INDEX {index}; ALTER INDEX good_index RENAME TO {index}"
        ))?;
    }
    let server = start().await?;
    let client = Client::connect(&server.url).await?;
    ensure!(
        client.call("memory_query", lexical("first", 2)).await?["blocks"][0]["doc_id"]
            == receipt["document_id"]
    );
    client.close().await?;
    server.stop().await?;
    db.stop()
}

#[tokio::test]
#[ignore = "requires vector and pg_textsearch"]
async fn paged_upgrade_rolls_back_then_retries() -> Result<()> {
    let db = indexed_cluster()?;
    db.sql(include_str!("../../../tachikoma-store-pg/src/schema.sql"))?;
    // Repeated positions across documents and a final-page failure exercise
    // both cursor columns and rollback of already rewritten batches.
    db.sql("SET search_path TO shakespeare_demo;
        INSERT INTO documents(namespace,source_id,title,agent_id,metadata,revision)
        SELECT 'shakespeare',i::text,'Title','a','{}',gen_random_uuid() FROM generate_series(1,2) i;
        INSERT INTO passages(document_id,position,heading_path,overlap_prefix_len,content,metadata,tokens,embedding,model)
        SELECT document_id,i,title,0,body,'{}',ARRAY[body],ARRAY[1]::real[] || array_fill(0::real,ARRAY[767]),'test'
        FROM documents CROSS JOIN (SELECT i, CASE WHEN i=271 THEN repeat('x',1001) WHEN i=270 THEN 'ΟΣ' ELSE '中文记忆' END AS body
            FROM generate_series(1,271) i) input;
        ALTER TABLE passages ADD CONSTRAINT reject_last CHECK(position<>271 OR cardinality(tokens)=1)")?;
    let database = db.database();
    ensure!(PgStore::connect(&database).await.is_err());
    db.sql("SET search_path TO shakespeare_demo;
        DO $$ BEGIN IF EXISTS(SELECT FROM passages WHERE cardinality(tokens)<>1)
            OR to_regclass('memory_schema') IS NOT NULL THEN RAISE EXCEPTION 'partial upgrade'; END IF; END $$;
        ALTER TABLE passages DROP CONSTRAINT reject_last")?;
    for indexed in [false, true, true] {
        let server = if indexed {
            Daemon::production(&database, Arc::new(Fixture::default()), Default::default()).await?
        } else {
            Daemon::start(&database).await?
        };
        let client = Client::connect(&server.url).await?;
        let result = client
            .call("memory_query", lexical(&"x".repeat(1001), 5))
            .await?;
        ensure!(result["blocks"].as_array().unwrap().len() == 2);
        let greek = client.call("memory_query", lexical("ος", 5)).await?;
        ensure!(
            greek["blocks"].as_array().unwrap().len() == 2,
            "Lost final sigma on upgrade"
        );
        db.sql(
            "SET search_path TO shakespeare_demo;
            DO $$ BEGIN IF (SELECT count(*) FROM passages WHERE
                tokens=CASE WHEN position=271 THEN ARRAY['title',repeat('x',1000),'x']
                       WHEN position=270 THEN ARRAY['title','ος'] ELSE ARRAY['title','中文','记忆'] END)<>542
                THEN RAISE EXCEPTION 'missing rows'; END IF; END $$",
        )?;
        client.close().await?;
        server.stop().await?;
    }
    db.stop()
}

#[tokio::test]
#[ignore = "requires vector and pg_textsearch"]
async fn filtered_snapshot_and_native_routes_agree() -> Result<()> {
    let db = indexed_cluster()?;
    let models = Arc::new(Fixture::default());
    let demo = Daemon::with_models(&db.database(), Some(models.clone())).await?;
    let client = Client::connect(&demo.url).await?;
    let mut ids = Vec::new();
    for (namespace, source, tag) in [
        ("shakespeare", "one", "red"),
        ("shakespeare", "two", "blue"),
        ("other", "one", "red"),
    ] {
        let job = client
            .save_document(json!({"namespace":namespace,"source_id":source,
            "title":"Title","agent_id":"reader","content":"sleep","tags":["common",tag],
            "metadata":{"name":source}}))
            .await?;
        ids.push(job["document_id"].clone());
    }
    client.close().await?;
    // Change just one predicate on successive queries, including after an
    // empty result, so a stale demo snapshot cannot silently satisfy the test.
    let run = async |url: &str| {
        let client = Client::connect(url).await?;
        for mode in ["vector", "lexical_bm25", "metadata_exact"] {
            for (ns, filters, want) in [
                ("shakespeare", json!({"tags":["common","red"]}), Some(0)),
                ("other", json!({"tags":["common","red"]}), Some(2)),
                ("shakespeare", json!({"tags":["blue"]}), Some(1)),
                ("shakespeare", json!({"tags":["blue","red"]}), None),
                ("shakespeare", json!({"metadata":{"name":"one"}}), Some(0)),
                ("shakespeare", json!({"metadata":{"name":"two"}}), Some(1)),
                ("shakespeare", json!({"document_id":ids[2]}), None),
                ("shakespeare", json!({"document_id":ids[0]}), Some(0)),
                ("shakespeare", json!({"document_id":ids[1]}), Some(1)),
                ("shakespeare", json!({"source_id":"one"}), Some(0)),
                ("shakespeare", json!({"source_id":"two"}), Some(1)),
                (
                    "shakespeare",
                    json!({"source_id":"two","document_id":ids[0]}),
                    None,
                ),
            ] {
                let result = client
                    .call(
                        "memory_query",
                        json!({"namespace":ns,"scope":"long_term",
                    "mode":mode,"query":"sleep","filters":filters,"top_k":10}),
                    )
                    .await?;
                let hits = result["blocks"].as_array().unwrap();
                assert_eq!(hits.len(), usize::from(want.is_some()), "{mode} {filters}");
                if let Some(i) = want {
                    assert_eq!(hits[0]["doc_id"], ids[i]);
                }
            }
        }
        client.close().await
    };
    run(&demo.url).await?;
    demo.stop().await?;
    let server = Daemon::production(&db.database(), models, Default::default()).await?;
    run(&server.url).await?;
    server.stop().await?;
    db.stop()
}

#[tokio::test]
async fn final_sigma_matches_in_both_tiers() -> Result<()> {
    let db = Cluster::start()?;
    let server = Daemon::start(&db.database()).await?;
    let client = Client::connect(&server.url).await?;
    client
        .call(
            "blackboard_put",
            json!({"namespace":"shakespeare","session_id":"s",
        "topic":"letters","key":"sigma","agent_id":"a","content":"ΟΣ","ttl_seconds":600,"expected_version":0}),
        )
        .await?;
    client.save_document(scene("ΟΣ", "ending")).await?;
    for scope in ["short_term", "long_term"] {
        let mut query = lexical("ος", 5);
        query["scope"] = json!(scope);
        query["session_id"] = json!("s");
        let hits = client.call("memory_query", query).await?;
        ensure!(
            hits["blocks"][0]["content"] == "ΟΣ",
            "Missing {scope} final sigma"
        );
    }
    client.close().await?;
    server.stop().await?;
    db.stop()
}

#[tokio::test]
async fn default_parent_omits_whole_blank_windows() -> Result<()> {
    let db = Cluster::start()?;
    let server = Daemon::start(&db.database()).await?;
    let client = Client::connect(&server.url).await?;
    let padding = 1 << 20;
    client
        .save_document(json!({"namespace":"shakespeare","source_id":"guide",
        "title":"Guide","agent_id":"a","content":format!("{}needle", " ".repeat(padding))}))
        .await?;
    let result = client.call("memory_query", lexical("needle", 5)).await?;
    let hit = &result["blocks"][0];
    ensure!(hit["start_byte"] == padding && hit["end_byte"] == padding + 6);
    let context = result["formatted_context"].as_str().unwrap();
    ensure!(
        context.matches("<memory_block ").count() == 1
            && context.contains(">needle</memory_block>")
    );
    client.close().await?;
    server.stop().await?;
    db.stop()
}

#[tokio::test]
#[ignore = "requires vector and pg_textsearch"]
async fn whitespace_is_context_without_blank_hits() -> Result<()> {
    let db = indexed_cluster()?;
    let server = Daemon::production(
        &db.database(),
        Arc::new(Fixture::default()),
        tachikoma_mcp::Chunking::new(64, 12, 3)?,
    )
    .await?;
    let client = Client::connect(&server.url).await?;
    // Keep indentation and trailing gaps inside the same parent only.
    let padded = format!(
        "{}PostgreSQL{}中文{}",
        " ".repeat(16),
        "\t".repeat(16),
        "\n".repeat(20)
    );
    let first = format!("PostgreSQL{}", "\u{2003}".repeat(54));
    let second = "    中文";
    for (text, mut expected) in [
        ("    PostgreSQL".to_owned(), vec!["    PostgreSQL"]),
        (
            format!("{}{padded}{}", " ".repeat(192), "\n".repeat(192)),
            vec![padded.as_str()],
        ),
        (
            format!("{first}{}{second}", "\u{2003}".repeat(192)),
            vec![first.as_str(), second],
        ),
    ] {
        client
            .save_document(json!({"namespace":"shakespeare","source_id":"guide",
            "title":"Guide","agent_id":"a","content":text}))
            .await?;
        let result = client.call("memory_query", lexical("Guide", 20)).await?;
        let hits = result["blocks"].as_array().unwrap();
        ensure!(!hits.is_empty());
        for hit in hits {
            let body = hit["content"].as_str().unwrap();
            let start = hit["start_byte"].as_u64().unwrap() as usize;
            let end = hit["end_byte"].as_u64().unwrap() as usize;
            ensure!(
                !body.trim().is_empty() && body.chars().count() <= 12 && body == &text[start..end],
                "{hit}"
            );
        }
        let found = client
            .call("memory_query", lexical("PostgreSQL", 5))
            .await?;
        ensure!(
            found["blocks"][0]["content"]
                .as_str()
                .unwrap()
                .contains("PostgreSQL")
        );
        let context = result["formatted_context"].as_str().unwrap();
        let mut bodies: Vec<_> = context
            .split_terminator("</memory_block>\n")
            .map(|block| block.split_once('>').unwrap().1)
            .collect();
        ensure!(bodies.iter().all(|body| body.chars().count() <= 64));
        bodies.sort_unstable();
        expected.sort_unstable();
        assert_eq!(bodies, expected);
    }
    client.close().await?;
    server.stop().await?;
    db.stop()
}

#[tokio::test]
async fn oversized_headings_fail_before_replacement() -> Result<()> {
    let db = Cluster::start()?;
    let server = Daemon::start(&db.database()).await?;
    let client = Client::connect(&server.url).await?;
    client.save_document(scene("preserved", "original")).await?;
    let mut save = scene("text", "next");
    save["spans"][0]["heading_path"] = json!("x".repeat(4097));
    let mut title = save.clone();
    title["spans"] = json!([]);
    title["title"] = json!("x".repeat(1025));
    let mut heading = title.clone();
    heading["title"] = json!("Doc");
    heading["content"] = json!(format!("# {}", "a".repeat(32768)));
    let mut deep = heading.clone();
    deep["content"] = json!(
        (1..=4)
            .map(|depth| format!("{} {}\n", "#".repeat(depth), "a".repeat(1024)))
            .collect::<String>()
    );
    // Small children can exhaust the total budget by repeating a legal title.
    let mut repeated = title.clone();
    repeated["title"] = json!("a".repeat(1024));
    repeated["content"] = json!("# h\n".repeat(2000));
    let mut explicit = repeated.clone();
    explicit["content"] = json!(vec!["x"; 2000].join("\n"));
    explicit["spans"] = json!(
        (1..=2000)
            .map(|i| json!({"end":i*2-1,"metadata":{}}))
            .collect::<Vec<_>>()
    );
    for input in [heading, deep, title, save, repeated, explicit] {
        let error = client.save_document(input).await.unwrap_err();
        ensure!(error.to_string().contains("budget"), "{error}");
    }
    ensure!(
        client.call("memory_query", lexical("preserved", 1)).await?["blocks"][0]["content"]
            == "preserved"
    );
    client.close().await?;
    server.stop().await?;
    db.stop()
}

#[tokio::test]
#[ignore = "requires vector and pg_textsearch"]
async fn indexed_v2_rebuilds_context_sensitive_terms() -> Result<()> {
    let db = indexed_cluster()?;
    // Version 2 stored per-character lowercasing and ignored the first joiner.
    db.sql(include_str!("../../../tachikoma-store-pg/src/schema.sql"))?;
    db.sql(&format!("SET search_path TO shakespeare_demo,public;
        CREATE TABLE memory_schema(singleton boolean PRIMARY KEY DEFAULT true,
            version int NOT NULL, checkpoint text UNIQUE);
        INSERT INTO memory_schema(version,checkpoint) VALUES(2,'test');
        INSERT INTO documents(namespace,source_id,title,agent_id,metadata,revision)
        SELECT 'shakespeare','prior-'||i,'Title','reader','{{}}',gen_random_uuid() FROM generate_series(1,257) AS i;
        INSERT INTO passages(document_id,position,heading_path,overlap_prefix_len,content,metadata,tokens,embedding,model)
        SELECT document_id,1,title,0,'ΟΣ','{{}}',ARRAY['title','οσ'],ARRAY[1]::real[] || array_fill(0::real,ARRAY[767]),'test'
        FROM documents;
        {}
        {}
        UPDATE memory_schema SET version=2;",
        include_str!("../../../tachikoma-store-pg/src/v1.sql"),
        include_str!("../../../tachikoma-store-pg/src/v2.sql")))?;
    // Sequence increments survive rollback, exposing even aborted updates.
    db.sql(
        "SET search_path TO shakespeare_demo, public;
        CREATE SEQUENCE token_writes;
        CREATE FUNCTION count_tokens() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            PERFORM nextval('shakespeare_demo.token_writes');
            RETURN NEW;
        END $$;
        CREATE TRIGGER count_tokens BEFORE UPDATE OF tokens ON passages
            FOR EACH ROW EXECUTE FUNCTION count_tokens()",
    )?;
    ensure!(
        PgStore::production(&db.database(), "wrong")
            .await
            .err()
            .is_some_and(|e| e.to_string().contains("Embedding model mismatch"))
    );
    db.sql(
        "DO $$ BEGIN
        IF (SELECT is_called FROM shakespeare_demo.token_writes) THEN
            RAISE EXCEPTION 'checkpoint mismatch rewrote tokens';
        END IF;
        END $$;
        ALTER SEQUENCE shakespeare_demo.token_writes MAXVALUE 256",
    )?;

    // Fail on the first update of the third page, then retry the same database.
    ensure!(PgStore::production(&db.database(), "test").await.is_err());
    db.sql("SET search_path TO shakespeare_demo, public;
        DO $$ BEGIN
        IF (SELECT last_value FROM token_writes) <> 256
            OR (SELECT version FROM memory_schema) <> 2
            OR EXISTS (SELECT FROM pg_attribute WHERE attrelid='passages'::regclass AND attname='suffix')
            OR EXISTS (SELECT FROM passages WHERE tokens <> ARRAY['title','οσ']) THEN
            RAISE EXCEPTION 'incomplete version 2 rollback';
        END IF;
        END $$;
        ALTER SEQUENCE token_writes NO MAXVALUE RESTART WITH 1")?;
    let server = Daemon::production(
        &db.database(),
        Arc::new(Fixture::default()),
        Default::default(),
    )
    .await?;
    db.sql(
        "SET search_path TO shakespeare_demo, public;
        DO $$ BEGIN
        IF (SELECT last_value FROM token_writes) <> 257
            OR (SELECT version FROM memory_schema) <> 7
            OR (SELECT count(*) FROM passages WHERE tokens = ARRAY['title','ος']) <> 257 THEN
            RAISE EXCEPTION 'incomplete version 7 migration';
        END IF;
        END $$",
    )?;
    let client = Client::connect(&server.url).await?;
    let result = client.call("memory_query", lexical("ος", 2)).await?;
    ensure!(
        result["formatted_context"]
            .as_str()
            .unwrap()
            .contains(">ΟΣ</memory_block>"),
        "{result}"
    );
    client.close().await?;
    server.stop().await?;
    db.stop()
}
