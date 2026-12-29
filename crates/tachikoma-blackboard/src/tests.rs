use super::*;
use std::{sync::Barrier, thread};

fn put(key: &str) -> Put {
    Put {
        namespace: "n".into(),
        session_id: "s".into(),
        topic: "t".into(),
        key: key.into(),
        agent_id: "a".into(),
        content: key.into(),
        tags: vec![],
        expected_version: 0,
        ttl_seconds: 60,
    }
}

fn delete(key: &str, expected_version: Option<u64>) -> Delete {
    Delete {
        namespace: "n".into(),
        session_id: "s".into(),
        topic: "t".into(),
        key: key.into(),
        expected_version,
    }
}

fn sync(namespace: &str, session: &str) -> SyncRequest {
    SyncRequest {
        namespace: namespace.into(),
        session_id: session.into(),
        topic: None,
        tags: vec![],
        since_cursor: 0,
        limit: None,
    }
}

fn keys(board: &Blackboard) -> Vec<String> {
    board
        .sync(sync("n", "s"))
        .entries
        .into_iter()
        .map(|e| e.key)
        .collect()
}

#[test]
fn simultaneous_update_and_delete_have_one_winner() {
    let board = Blackboard::default();
    let first = board.put(put("a")).unwrap();
    let barrier = Barrier::new(2);
    let (update, removal) = thread::scope(|scope| {
        let writer = scope.spawn(|| {
            barrier.wait();
            board.put(Put {
                expected_version: 1,
                ..put("a")
            })
        });
        barrier.wait();
        let removal = board.delete(delete("a", Some(1)));
        (writer.join().unwrap(), removal)
    });
    let page = board.sync(sync("n", "s"));
    assert_eq!(page.next_cursor, 2);
    match (update, removal) {
        (
            Ok(entry),
            Err(BlackboardError::Conflict {
                expected: 1,
                actual: 2,
            }),
        ) => {
            assert_eq!(entry.entry_id, first.entry_id);
            assert_eq!(page.entries[0].version, 2);
        }
        (
            Err(BlackboardError::Conflict {
                expected: 1,
                actual: 0,
            }),
            Ok(result),
        ) => {
            assert!(result.deleted && page.entries.is_empty());
        }
        outcome => panic!("inconsistent CAS results: {outcome:?}"),
    }
}

#[test]
fn namespace_session_and_topic_isolate_mutations_and_search() {
    let board = Blackboard::default();
    for (namespace, session_id, topic) in [
        ("n", "s", "t"),
        ("other", "s", "t"),
        ("n", "other", "t"),
        ("n", "s", "other"),
    ] {
        board
            .put(Put {
                namespace: namespace.into(),
                session_id: session_id.into(),
                topic: topic.into(),
                ..put("a")
            })
            .unwrap();
    }
    assert_eq!(board.delete(delete("a", None)).unwrap().session_cursor, 3);
    let remaining = board.search("n", "s", &words("a"));
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].source, "other/a");
    for request in [sync("other", "s"), sync("n", "other")] {
        let page = board.sync(request);
        assert_eq!(page.next_cursor, 1);
        assert_eq!(page.entries.len(), 1);
    }
    assert!(board.search("other", "other", &words("a")).is_empty());
    let fresh = board.put(put("a")).unwrap();
    assert_eq!((fresh.version, fresh.session_cursor), (1, 4));
}

#[test]
fn ttl_bound_lazy_expiry_and_idle_sweep_preserve_cursors() {
    let board = Blackboard::new(Limits {
        max_ttl_seconds: 60,
        ..Limits::default()
    });
    for ttl_seconds in [0, 61] {
        assert_eq!(
            board
                .put(Put {
                    ttl_seconds,
                    ..put("a")
                })
                .unwrap_err(),
            BlackboardError::InvalidTtl { max_seconds: 60 }
        );
    }
    let first = board.put(put("a")).unwrap();
    // Move the stored deadline across the boundary without sleeping in real time.
    let expire = || board.state.lock().unwrap().notes[0].entry.expires_at = Utc::now();
    expire();
    assert!(board.search("n", "s", &words("a")).is_empty());
    assert_eq!(
        board.delete(delete("a", Some(1))).unwrap_err(),
        BlackboardError::Conflict {
            expected: 1,
            actual: 0
        }
    );
    let new = board.put(put("a")).unwrap();
    assert_ne!(first.entry_id, new.entry_id);
    assert_eq!((new.version, new.session_cursor), (1, 2));
    expire();
    board.sweep_expired();
    assert!(board.state.lock().unwrap().notes.is_empty());
    let page = board.sync(sync("n", "s"));
    assert!(page.entries.is_empty());
    assert_eq!(page.next_cursor, 2);
}

// The one-character fixtures occupy six UTF-8 bytes each. Exercise each cap alone.
const TWO_NOTES: [Capacity; 2] = [
    Capacity {
        entries: 2,
        bytes: 100,
    },
    Capacity {
        entries: 10,
        bytes: 12,
    },
];

#[test]
fn session_budgets_evict_only_local_lru_and_ignore_sync_lookahead() {
    for per_session in TWO_NOTES {
        let board = Blackboard::new(Limits {
            per_session,
            ..Limits::default()
        });
        board
            .put(Put {
                namespace: "x".into(),
                ..put("a")
            })
            .unwrap();
        board.put(put("a")).unwrap();
        board.put(put("b")).unwrap();
        let page = board.sync(SyncRequest {
            limit: std::num::NonZeroUsize::new(1),
            ..sync("n", "s")
        });
        assert!(page.has_more);
        assert_eq!(page.entries[0].key, "a");
        board.put(put("c")).unwrap();
        assert_eq!(keys(&board), ["a", "c"]);
        assert_eq!(board.sync(sync("x", "s")).entries.len(), 1);
    }
}

#[test]
fn global_budgets_use_search_hits_and_keep_evicted_session_cursor() {
    for global in TWO_NOTES {
        let board = Blackboard::new(Limits {
            global,
            ..Limits::default()
        });
        board.put(put("a")).unwrap();
        board
            .put(Put {
                namespace: "x".into(),
                ..put("b")
            })
            .unwrap();
        assert_eq!(board.search("n", "s", &words("a")).len(), 1);
        board.put(put("c")).unwrap();
        let empty = board.sync(sync("x", "s"));
        assert!(empty.entries.is_empty());
        assert_eq!(empty.next_cursor, 1);
        assert_eq!(keys(&board), ["a", "c"]);
        let next = board
            .put(Put {
                namespace: "x".into(),
                ..put("d")
            })
            .unwrap();
        assert_eq!(next.session_cursor, 2);
    }
}

#[test]
fn byte_pressure_replaces_once_and_rejects_oversized_notes_atomically() {
    let board = Blackboard::new(Limits {
        per_session: Capacity {
            entries: 4,
            bytes: 18,
        },
        ..Limits::default()
    });
    for key in ["a", "b", "c"] {
        board.put(put(key)).unwrap();
    }
    let update = || Put {
        expected_version: 1,
        ..put("a")
    };
    for invalid in [
        Put {
            tags: vec!["tag".repeat(10)],
            ..update()
        },
        Put {
            content: "界".repeat(5),
            ..update()
        },
    ] {
        assert_eq!(
            board.put(invalid).unwrap_err(),
            BlackboardError::EntryTooLarge
        );
    }
    assert_eq!(keys(&board), ["a", "b", "c"]);
    let replace = board.put(update()).unwrap();
    assert_eq!(replace.session_cursor, 4);
    assert_eq!(keys(&board), ["b", "c", "a"]);
    board
        .put(Put {
            content: "1234567".into(),
            ..put("d")
        })
        .unwrap();
    assert_eq!(keys(&board), ["a", "d"]);
}

#[test]
fn exhausted_cursor_history_only_rejects_new_sessions() {
    let board = Blackboard::default();
    board.put(put("a")).unwrap();
    board.state.lock().unwrap().history_bytes = HISTORY_BYTES;
    let other = Put {
        namespace: "x".into(),
        ..put("a")
    };
    assert_eq!(
        board.put(other).unwrap_err(),
        BlackboardError::SessionCapacity
    );
    assert_eq!(board.sync(sync("x", "s")).next_cursor, 0);
    assert_eq!(board.put(put("b")).unwrap().session_cursor, 2);
}
