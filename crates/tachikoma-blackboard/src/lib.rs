//! Volatile, session-scoped reading notes.

use chrono::{Duration, Utc};
use std::{collections::HashMap, sync::Mutex};
use tachikoma_core::{BlackboardStore, Block, Entry, Put, SyncPage, SyncRequest, Tier, words};
use uuid::Uuid;

#[derive(Default)]
struct Session {
    cursor: u64,
    notes: HashMap<(String, String), Entry>,
}

impl Session {
    fn expire(&mut self) {
        let now = Utc::now();
        self.notes.retain(|_, entry| entry.expires_at > now);
    }
}

/// All clients of one daemon share this instance. CAS and cursor updates
/// occur under one lock, with no I/O or await points in the critical section.
#[derive(Default)]
pub struct Blackboard {
    sessions: Mutex<HashMap<(String, String), Session>>,
}

impl BlackboardStore for Blackboard {
    fn put(&self, request: Put) -> Result<Entry, u64> {
        let mut sessions = self.sessions.lock().unwrap();
        let session = sessions
            .entry((request.namespace, request.session_id))
            .or_default();
        session.expire();
        let key = (request.topic, request.key);
        let previous = session.notes.get(&key);
        let actual = previous.map_or(0, |note| note.version);
        if request.expected_version != actual {
            return Err(actual);
        }
        session.cursor += 1;
        let entry = Entry {
            entry_id: previous.map_or_else(Uuid::new_v4, |note| note.entry_id),
            topic: key.0.clone(),
            key: key.1.clone(),
            agent_id: request.agent_id,
            content: request.content,
            version: actual + 1,
            session_cursor: session.cursor,
            expires_at: Utc::now() + Duration::seconds(request.ttl_seconds.into()),
        };
        session.notes.insert(key, entry.clone());
        Ok(entry)
    }

    fn sync(&self, request: SyncRequest) -> SyncPage {
        let mut sessions = self.sessions.lock().unwrap();
        let Some(session) = sessions.get_mut(&(request.namespace, request.session_id)) else {
            return SyncPage {
                entries: vec![],
                next_cursor: 0,
                has_more: false,
            };
        };
        session.expire();
        let mut entries: Vec<_> = session
            .notes
            .values()
            .filter(|note| note.session_cursor > request.since_cursor)
            .cloned()
            .collect();
        entries.sort_by_key(|note| note.session_cursor);
        let limit = request.limit.map_or(100, |n| n.get());
        let has_more = entries.len() > limit;
        entries.truncate(limit);
        let next_cursor = if has_more {
            entries.last().unwrap().session_cursor
        } else {
            session.cursor
        };
        SyncPage {
            entries,
            next_cursor,
            has_more,
        }
    }

    fn search(&self, namespace: &str, session: &str, terms: &[String]) -> Vec<Block> {
        let mut sessions = self.sessions.lock().unwrap();
        let Some(session) = sessions.get_mut(&(namespace.into(), session.into())) else {
            return vec![];
        };
        session.expire();
        session
            .notes
            .values()
            .filter_map(|note| {
                let tokens = words(&note.content);
                let matches = terms.iter().filter(|term| tokens.contains(term)).count();
                (matches > 0).then(|| Block {
                    parent_revision: None,
                    parent_id: None,
                    heading_path: None,
                    tier: Tier::ShortTerm,
                    passage_id: note.entry_id.to_string(),
                    position: 1,
                    metadata: Default::default(),
                    doc_id: note.entry_id,
                    source: format!("{}/{}", note.topic, note.key),
                    content: note.content.clone(),
                    score: matches as f64 / terms.len() as f64,
                })
            })
            .collect()
    }
}
