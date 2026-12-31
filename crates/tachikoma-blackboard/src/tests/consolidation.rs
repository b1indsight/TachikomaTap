use super::*;
use std::{num::NonZeroUsize, sync::mpsc, time::Duration as Window};
use tachikoma_core::consolidation::{
    Capture, CaptureError, ConsolidationSource, SummaryBatch, Trigger,
};

fn manual() -> Policy {
    Policy {
        count: None,
        tokens: None,
        idle: None,
        pre_expiry: None,
        max_batches: NonZeroUsize::new(2).unwrap(),
    }
}

fn board(policy: Policy) -> Blackboard {
    let (board, _) = Blackboard::with_consolidation(Limits::default(), policy);
    at(&board, 0);
    board
}

fn at(board: &Blackboard, seconds: i64) {
    board.state.lock().unwrap().now = Some(DateTime::UNIX_EPOCH + Duration::seconds(seconds));
}

fn flush(topics: Option<&[String]>) -> Capture<'_> {
    Capture::Flush {
        namespace: "n",
        session_id: "s",
        topics,
    }
}

fn claim(board: &Blackboard, request: Capture<'_>, trigger: Trigger) -> Box<dyn SummaryBatch> {
    let batch = board.capture(request).unwrap().unwrap();
    assert_eq!(batch.snapshot().trigger, trigger);
    batch
}

#[test]
fn filtered_flush_keeps_older_topics_and_concurrent_edits() {
    // A high-water mark at db would skip design, and ack by ID alone would lose the edit.
    let board = board(Policy {
        count: NonZeroUsize::new(3),
        ..manual()
    });
    let design = board
        .put(Put {
            topic: "design".into(),
            ..put("a")
        })
        .unwrap();
    let db = board
        .put(Put {
            topic: "db".into(),
            ..put("b")
        })
        .unwrap();
    for (namespace, session_id) in [("other", "s"), ("n", "other")] {
        board
            .put(Put {
                namespace: namespace.into(),
                session_id: session_id.into(),
                topic: "db".into(),
                ..put("b")
            })
            .unwrap();
    }
    assert!(board.capture(flush(Some(&[]))).unwrap().is_none());
    let topics = ["db".into(), "db".into()];
    let batch = claim(&board, flush(Some(&topics)), Trigger::Flush);
    assert!(board.capture(flush(Some(&topics))).unwrap().is_none());
    let edited = thread::scope(|threads| {
        threads
            .spawn(|| {
                board
                    .put(Put {
                        topic: "db".into(),
                        content: "edited".into(),
                        expected_version: db.version,
                        ..put("b")
                    })
                    .unwrap()
            })
            .join()
            .unwrap()
    });
    assert_eq!(batch.snapshot().entries.len(), 1);
    assert_eq!(batch.snapshot().entries[0].content, "b");
    assert_eq!(edited.entry_id, db.entry_id);
    batch.acknowledge();

    let rest = claim(&board, flush(None), Trigger::Flush);
    let versions = |batch: &dyn SummaryBatch| {
        batch
            .snapshot()
            .entries
            .iter()
            .map(|e| (e.entry_id, e.version))
            .collect::<Vec<_>>()
    };
    let expected = [
        (design.entry_id, design.version),
        (db.entry_id, edited.version),
    ];
    assert_eq!(versions(&*rest), expected);
    rest.release();
    let retry = claim(&board, Capture::Automatic, Trigger::Retry);
    assert_eq!(versions(&*retry), expected);
    retry.acknowledge();
    assert!(board.capture(flush(None)).unwrap().is_none());
    assert_eq!(board.sync(sync("n", "s")).next_cursor, 3);
}

#[test]
fn competing_workers_cannot_claim_the_same_revision() {
    // A timer and a manual flush can race before either job reaches the queue.
    let board = board(Policy {
        count: NonZeroUsize::new(1),
        ..manual()
    });
    board.put(put("a")).unwrap();
    let start = Barrier::new(2);
    let (a, b) = thread::scope(|threads| {
        let automatic = threads.spawn(|| {
            start.wait();
            board.capture(Capture::Automatic).unwrap()
        });
        start.wait();
        (
            board.capture(flush(None)).unwrap(),
            automatic.join().unwrap(),
        )
    });
    let winner = a.xor(b).expect("exactly one worker owns the note");
    board.delete(delete("a", Some(1))).unwrap();
    let replacement = board.put(put("a")).unwrap();
    assert_ne!(winner.snapshot().entries[0].entry_id, replacement.entry_id);
    winner.acknowledge();
    let next = claim(&board, Capture::Automatic, Trigger::Count);
    assert_eq!(next.snapshot().entries[0].entry_id, replacement.entry_id);
    next.acknowledge();
    assert_eq!(board.sync(sync("n", "s")).next_cursor, 3);
}

#[test]
fn thresholds_count_available_live_content_per_session() {
    // An overwrite replaces the estimate. Neither a reserved nor a completed note counts.
    let board = board(Policy {
        count: NonZeroUsize::new(2),
        tokens: NonZeroUsize::new(3),
        ..manual()
    });
    board.put(put("12345678")).unwrap();
    board
        .put(Put {
            session_id: "other".into(),
            ..put("a")
        })
        .unwrap();
    assert!(board.capture(Capture::Automatic).unwrap().is_none());
    board
        .put(Put {
            expected_version: 1,
            content: "摘要词".into(),
            ..put("12345678")
        })
        .unwrap();
    let first = claim(&board, Capture::Automatic, Trigger::Tokens);
    board.put(put("b")).unwrap();
    assert!(board.capture(Capture::Automatic).unwrap().is_none());
    first.acknowledge();
    assert!(board.capture(Capture::Automatic).unwrap().is_none());
    board.put(put("c")).unwrap();
    let second = claim(&board, Capture::Automatic, Trigger::Count);
    assert_eq!(second.snapshot().entries.len(), 2);
    second.acknowledge();
}

#[test]
fn idle_uses_successful_mutations_even_after_delete() {
    // A polling reader and a stale writer must not keep a quiet session awake.
    let board = board(Policy {
        idle: Some(Window::from_secs(10)),
        ..manual()
    });
    let start = std::time::Instant::now();
    let elapsed = |seconds| {
        let mut state = board.state.lock().unwrap();
        state.scheduler.as_mut().unwrap().monotonic = Some(start + Window::from_secs(seconds));
    };
    elapsed(0);
    board.put(put("a")).unwrap();
    board.put(put("b")).unwrap();
    elapsed(7);
    board.delete(delete("b", None)).unwrap();
    elapsed(16);
    // UTC jumps forward, then backward. Only elapsed time should govern idle.
    at(&board, 40);
    assert!(board.capture(Capture::Automatic).unwrap().is_none());
    assert!(board.put(put("a")).is_err());
    assert_eq!(keys(&board), ["a"]);
    elapsed(17);
    at(&board, 0);
    claim(&board, Capture::Automatic, Trigger::Idle).acknowledge();
    assert!(board.capture(Capture::Automatic).unwrap().is_none());
}

#[test]
fn pre_expiry_only_triggers_for_live_tagged_or_priority_notes() {
    // A timer may hit the exact TTL while a prior claim is still processing.
    for tag in ["decision", "priority:high"] {
        let board = board(Policy {
            pre_expiry: Some(Window::from_secs(5)),
            ..manual()
        });
        board
            .put(Put {
                ttl_seconds: 56,
                ..put("a")
            })
            .unwrap();
        board
            .put(Put {
                tags: vec![tag.into()],
                ..put("b")
            })
            .unwrap();
        at(&board, 54);
        assert!(board.capture(Capture::Automatic).unwrap().is_none());
        at(&board, 55);
        let batch = claim(&board, Capture::Automatic, Trigger::PreExpiry);
        assert_eq!(batch.snapshot().entries.len(), 2);
        at(&board, 60);
        batch.release();
        assert!(board.capture(Capture::Automatic).unwrap().is_none());
        assert_eq!(board.sync(sync("n", "s")).next_cursor, 2);
        assert!(
            board
                .state
                .lock()
                .unwrap()
                .scheduler
                .as_ref()
                .unwrap()
                .active
                .is_empty()
        );
    }
}

#[test]
fn saturated_wakes_and_cancelled_batches_recover_without_another_write() {
    // One notification must cover multiple sessions. Even an evicted or
    // deleted snapshot still occupies its slot until the owner drops it.
    let (board, mut wakes) = Blackboard::with_consolidation(
        Limits::default(),
        Policy {
            count: NonZeroUsize::new(1),
            max_batches: NonZeroUsize::MIN,
            ..manual()
        },
    );
    at(&board, 0);
    let (_, sent) = board.put_with_schedule(put("a")).unwrap();
    let (_, coalesced) = board
        .put_with_schedule(Put {
            namespace: "other".into(),
            ..put("a")
        })
        .unwrap();
    assert!(sent && coalesced);
    assert_eq!(std::iter::from_fn(|| wakes.try_recv().ok()).count(), 1);
    let first = claim(&board, Capture::Automatic, Trigger::Count);
    board.delete(delete("a", None)).unwrap();
    board.put(put("a")).unwrap();
    assert!(matches!(
        board.capture(flush(None)),
        Err(CaptureError::AtCapacity)
    ));
    wakes.try_recv().unwrap();
    drop(first);
    wakes.try_recv().unwrap();
    let second = claim(&board, Capture::Automatic, Trigger::Count);
    assert_eq!(second.snapshot().namespace, "other");
    drop(second);
    let third = claim(&board, Capture::Automatic, Trigger::Count);
    assert_eq!(third.snapshot().namespace, "n");
    assert_eq!(third.snapshot().entries[0].version, 3);
    third.acknowledge();
    let last = claim(&board, Capture::Automatic, Trigger::Count);
    assert_eq!(last.snapshot().namespace, "other");
    last.acknowledge();
    assert!(board.capture(Capture::Automatic).unwrap().is_none());
}

#[test]
fn rejected_manual_handoff_retries_only_its_topics() {
    // Queue rejection drops the claim before a worker can report failure.
    let board = board(manual());
    board.put(put("a")).unwrap();
    board
        .put(Put {
            topic: "other".into(),
            ..put("b")
        })
        .unwrap();
    let (queue, _receiver) = mpsc::sync_channel(0);
    let batch = claim(&board, flush(Some(&["t".into()])), Trigger::Flush);
    assert!(matches!(
        queue.try_send(batch),
        Err(mpsc::TrySendError::Full(_))
    ));
    let retry = claim(&board, Capture::Automatic, Trigger::Retry);
    assert_eq!(retry.snapshot().entries.len(), 1);
    assert_eq!(retry.snapshot().entries[0].key, "a");
    retry.acknowledge();
    assert!(board.capture(Capture::Automatic).unwrap().is_none());
    let rest = claim(&board, flush(None), Trigger::Flush);
    assert_eq!(rest.snapshot().entries[0].key, "b");
}

#[test]
fn reserved_notes_neither_refresh_lru_nor_pin_replacements() {
    // A slow worker holding the oldest note must not change the eviction victim.
    let (board, _) = Blackboard::with_consolidation(
        Limits {
            global: Capacity {
                entries: 2,
                bytes: 1024,
            },
            ..Limits::default()
        },
        manual(),
    );
    at(&board, 0);
    board.put(put("a")).unwrap();
    board
        .put(Put {
            topic: "other".into(),
            ..put("b")
        })
        .unwrap();
    let old = claim(&board, flush(Some(&["t".into()])), Trigger::Flush);
    board.put(put("c")).unwrap();
    assert_eq!(keys(&board), ["b", "c"]);
    old.release();
    assert!(board.capture(Capture::Automatic).unwrap().is_none());
    assert_eq!(board.sync(sync("n", "s")).next_cursor, 3);
}

#[test]
fn cancelling_an_old_version_cannot_unlock_a_newer_claim() {
    // A stalled task can be cancelled after another worker takes the edit.
    let board = board(manual());
    board.put(put("a")).unwrap();
    let old = claim(&board, flush(None), Trigger::Flush);
    board
        .put(Put {
            expected_version: 1,
            ..put("a")
        })
        .unwrap();
    let current = claim(&board, flush(None), Trigger::Flush);
    drop(old);
    assert!(board.capture(flush(None)).unwrap().is_none());
    assert!(board.capture(Capture::Automatic).unwrap().is_none());
    current.release();
    let retry = claim(&board, Capture::Automatic, Trigger::Retry);
    assert_eq!(retry.snapshot().entries[0].version, 2);
    retry.acknowledge();
}

#[test]
fn exhausted_manual_job_waits_for_explicit_flush() {
    // Retrying an exhausted job via the fallback trigger would reset its retry budget.
    let board = board(manual());
    let original = board.put(put("a")).unwrap();
    claim(&board, flush(None), Trigger::Flush).fail_permanently();
    assert!(board.capture(Capture::Automatic).unwrap().is_none());
    assert_eq!(keys(&board), ["a"]);
    let manual_retry = claim(&board, flush(Some(&["t".into()])), Trigger::Flush);
    let captured = &manual_retry.snapshot().entries[0];
    assert_eq!(
        (captured.entry_id, captured.version),
        (original.entry_id, original.version)
    );
    manual_retry.acknowledge();
    assert!(board.capture(flush(None)).unwrap().is_none());
    assert_eq!(board.sync(sync("n", "s")).next_cursor, 1);
}

#[test]
fn automatic_batches_exclude_exhausted_versions_across_topics() {
    // The failed note alone met the token threshold. A sibling must still
    // wait for a second pending note and capture only its own topic.
    let board = board(Policy {
        count: NonZeroUsize::new(2),
        tokens: NonZeroUsize::new(2),
        ..manual()
    });
    board.put(put("alpha")).unwrap();
    claim(&board, Capture::Automatic, Trigger::Tokens).fail_permanently();
    let sibling = |key| Put {
        topic: "other".into(),
        ..put(key)
    };
    board.put(sibling("b")).unwrap();
    assert!(board.capture(Capture::Automatic).unwrap().is_none());
    board.put(sibling("c")).unwrap();
    let other = claim(&board, Capture::Automatic, Trigger::Count);
    assert_eq!(other.snapshot().entries.len(), 2);
    assert!(
        other
            .snapshot()
            .entries
            .iter()
            .all(|entry| entry.topic == "other")
    );
    other.acknowledge();
    board
        .put(Put {
            expected_version: 1,
            ..put("alpha")
        })
        .unwrap();
    let edit = claim(&board, Capture::Automatic, Trigger::Tokens);
    assert_eq!(edit.snapshot().entries[0].version, 4);
    edit.acknowledge();
}

#[test]
fn late_success_and_failure_only_affect_the_claimed_version() {
    // Two workers finish opposite outcomes out of order while a writer edits the key.
    let board = board(Policy {
        count: NonZeroUsize::new(1),
        ..manual()
    });
    board.put(put("a")).unwrap();
    let oldest = claim(&board, Capture::Automatic, Trigger::Count);
    board
        .put(Put {
            expected_version: 1,
            ..put("a")
        })
        .unwrap();
    let failed = claim(&board, Capture::Automatic, Trigger::Count);
    failed.fail_permanently();
    oldest.acknowledge();
    assert!(board.capture(Capture::Automatic).unwrap().is_none());
    let manual_retry = claim(&board, flush(None), Trigger::Flush);
    thread::scope(|threads| {
        threads.spawn(|| {
            board
                .put(Put {
                    expected_version: 2,
                    ..put("a")
                })
                .unwrap()
        });
    });
    manual_retry.fail_permanently();
    let latest = claim(&board, Capture::Automatic, Trigger::Count);
    assert_eq!(latest.snapshot().entries[0].version, 3);
    latest.acknowledge();
}

#[test]
fn a_queued_snapshot_does_not_keep_the_board_alive() {
    // Shutdown must disconnect the receiver even if a worker still owns its snapshot.
    let (board, mut wakes) = Blackboard::with_consolidation(Limits::default(), manual());
    board.put(put("a")).unwrap();
    let queued = claim(&board, flush(None), Trigger::Flush);
    wakes.try_recv().unwrap();
    drop(board);
    assert_eq!(
        wakes.try_recv(),
        Err(tokio::sync::mpsc::error::TryRecvError::Disconnected)
    );
    assert_eq!(queued.snapshot().entries[0].key, "a");
    queued.acknowledge();
}

#[test]
fn media_snapshot_survives_replacement_cancellation_and_expiry() {
    use tachikoma_core::media::Attachment;
    let board = board(manual());
    let write = |version, uri: &str| {
        board
            .put(Put {
                attachments: vec![Attachment::validated("n", "image/png", uri.into(), 68)],
                expected_version: version,
                ..put("a")
            })
            .unwrap()
    };
    let original = write(0, "blob:first");
    let old = claim(&board, flush(None), Trigger::Flush);
    let replacement = write(1, "blob:second");
    assert_eq!(old.snapshot().entries[0].attachments, original.attachments);
    old.acknowledge();
    drop(claim(&board, flush(None), Trigger::Flush));
    let retry = claim(&board, flush(None), Trigger::Flush);
    at(&board, 61);
    board.sweep_expired();
    assert_eq!(
        retry.snapshot().entries[0].attachments,
        replacement.attachments
    );
    assert!(keys(&board).is_empty());
    write(0, "blob:third");
    retry.acknowledge();
    assert_eq!(
        board.sync(sync("n", "s")).entries[0].attachments[0].uri(),
        "blob:third"
    );
}
