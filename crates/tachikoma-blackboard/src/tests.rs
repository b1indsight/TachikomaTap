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
        attachments: vec![],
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
    assert_eq!((fresh.version, fresh.session_cursor), (4, 4));
}

fn expire_first_note(board: &Blackboard) {
    // Move the stored deadline across the boundary without sleeping in real time.
    let mut state = board.state.lock().unwrap();
    let note = state.notes.values_mut().next().unwrap();
    note.entry.expires_at = Utc::now();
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
    expire_first_note(&board);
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
    assert_eq!((new.version, new.session_cursor), (2, 2));
    expire_first_note(&board);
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
    // A short key with a large backing allocation must fit the exact remaining budget.
    let mut first = put("a");
    first.namespace.reserve(4096);
    first.session_id.reserve(4096);
    let cost = first.namespace.len() + first.session_id.len() + size_of::<(Scope, Session)>();
    board.state.lock().unwrap().history_bytes = HISTORY_BYTES - cost;
    let other = Put {
        namespace: "x".into(),
        ..put("a")
    };
    // Either contender fits alone. Preflight cannot reserve the last slot.
    board.preflight(&other).unwrap();
    board.preflight(&first).unwrap();
    assert_eq!(
        board.state.lock().unwrap().history_bytes,
        HISTORY_BYTES - cost
    );
    assert_eq!(board.put(first).unwrap().session_cursor, 1);
    assert_eq!(board.state.lock().unwrap().history_bytes, HISTORY_BYTES);
    assert_eq!(
        board.preflight(&other),
        Err(BlackboardError::SessionCapacity)
    );
    assert_eq!(
        board.put(other).unwrap_err(),
        BlackboardError::SessionCapacity
    );
    assert_eq!(board.sync(sync("x", "s")).next_cursor, 0);
    board.preflight(&put("b")).unwrap();
    assert_eq!(board.put(put("b")).unwrap().session_cursor, 2);
}

#[test]
fn stale_mutations_cannot_target_a_recreated_note() {
    // A delayed request can outlive the original note even without an explicit delete.
    for removal in ["delete", "expiry", "eviction"] {
        let board = Blackboard::new(Limits {
            per_session: Capacity {
                entries: 1,
                bytes: 100,
            },
            ..Limits::default()
        });
        let old = board.put(put("a")).unwrap();
        match removal {
            "delete" => assert!(
                board
                    .delete(delete("a", Some(old.version)))
                    .unwrap()
                    .deleted
            ),
            "expiry" => expire_first_note(&board),
            "eviction" => {
                board.put(put("other")).unwrap();
            }
            _ => unreachable!(),
        }
        let new = board
            .put(Put {
                content: "replacement".into(),
                ..put("a")
            })
            .unwrap();
        assert_ne!(new.entry_id, old.entry_id);
        let conflict = BlackboardError::Conflict {
            expected: old.version,
            actual: new.version,
        };
        let stale_delete = board.delete(delete("a", Some(old.version)));
        let stale_update = board.put(Put {
            expected_version: old.version,
            ..put("a")
        });
        assert_eq!(stale_delete.unwrap_err(), conflict, "{removal}");
        assert_eq!(stale_update.unwrap_err(), conflict, "{removal}");
        let page = board.sync(sync("n", "s"));
        assert_eq!(page.next_cursor, new.session_cursor);
        assert_eq!(page.entries.len(), 1);
        let kept = &page.entries[0];
        assert_eq!(kept.entry_id, new.entry_id);
        assert_eq!(kept.version, new.version);
        assert_eq!(kept.content, "replacement");
    }
}

#[test]
fn reading_another_session_does_not_sweep_unrelated_notes() {
    let board = Blackboard::default();
    board.put(put("a")).unwrap();
    board
        .put(Put {
            session_id: "other".into(),
            ..put("b")
        })
        .unwrap();
    expire_first_note(&board);
    assert!(board.sync(sync("other", "s")).entries.is_empty());
    assert_eq!(board.sync(sync("n", "other")).entries.len(), 1);
    assert_eq!(board.search("n", "other", &words("b")).len(), 1);
    assert_eq!(board.state.lock().unwrap().notes.len(), 2);
    assert!(board.sync(sync("n", "s")).entries.is_empty());
    assert_eq!(board.state.lock().unwrap().notes.len(), 1);
}

mod consolidation;

#[test]
fn media_handles_charge_session_and_global_capacity() {
    use tachikoma_core::media::Attachment;
    // A second handle alone tips this otherwise tiny note over either budget.
    let handle = Attachment::validated("n", "image/png", "blob:example".into(), 1024);
    let exact = Capacity {
        entries: 10,
        bytes: handle.resident_bytes() + 6,
    };
    for global in [false, true] {
        let mut limits = Limits::default();
        if global {
            limits.global = exact;
        } else {
            limits.per_session = exact;
        }
        let board = Blackboard::new(limits);
        let note = |key: &str| Put {
            attachments: vec![handle.clone()],
            ..put(key)
        };
        board.put(note("a")).unwrap();
        let too_big = Put {
            attachments: vec![handle.clone(); 2],
            expected_version: 1,
            ..put("a")
        };
        assert!(matches!(
            board.put(too_big),
            Err(BlackboardError::EntryTooLarge)
        ));
        assert_eq!(keys(&board), ["a"]);
        let mut second = note("b");
        if global {
            second.session_id = "x".into();
        }
        board.put(second).unwrap();
        let page = board.sync(sync("n", "s"));
        if global {
            assert!(page.entries.is_empty());
            assert_eq!(page.next_cursor, 1);
        } else {
            assert_eq!(keys(&board), ["b"]);
            assert_eq!(page.next_cursor, 2);
        }
    }
}
