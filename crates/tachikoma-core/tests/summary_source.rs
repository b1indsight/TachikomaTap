use tachikoma_core::{
    Entry,
    consolidation::{Snapshot, Trigger},
    media::Attachment,
};

#[test]
fn stable_source_with_nested_attachments() {
    let mut entry = Entry {
        entry_id: "09511729-ea83-4e2b-83f6-1510d7c71d27".parse().unwrap(),
        topic: "db".into(),
        key: "索引".into(),
        agent_id: "A".into(),
        content: "private".into(),
        tags: vec!["memory".into()],
        version: 1,
        session_cursor: 1,
        expires_at: "2030-01-01T00:00:00Z".parse().unwrap(),
        attachments: vec![
            Attachment::validated("n", "image/png", "a".into(), 42),
            Attachment::validated("n", "audio/wav", "b".into(), 64),
        ],
    };
    let mut snapshot = Snapshot {
        namespace: "n".into(),
        session_id: "s".into(),
        trigger: Trigger::Count,
        entries: vec![entry.clone()],
    };
    entry.entry_id = "ba609edb-9f08-4f36-9206-ffd2b51fecb4".parse().unwrap();
    entry.key = "other".into();
    entry.version = 3;
    entry.session_cursor = 3;
    entry.attachments.clear();
    snapshot.entries.push(entry);
    let expected =
        "blackboard:summary:50e7d70e70d83eb98a1f482582f9b3730f98942b272c927092abf9dd3378f04f";
    assert_eq!(snapshot.source().unwrap().id(), expected);
    snapshot.trigger = Trigger::Flush;
    assert_eq!(snapshot.source().unwrap().id(), expected);
    snapshot.entries[0].attachments.reverse();
    assert_ne!(snapshot.source().unwrap().id(), expected);
    snapshot.entries.swap(0, 1);
    assert!(snapshot.source().is_err());
}
