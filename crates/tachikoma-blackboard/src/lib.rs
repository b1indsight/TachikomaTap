//! Volatile, session-scoped reading notes.

use chrono::{Duration, Utc};
use std::{
    collections::{HashMap, HashSet},
    sync::{Mutex, MutexGuard},
};
use tachikoma_core::{
    BlackboardError, BlackboardStore, Block, Delete, DeleteResult, Entry, Put, SyncPage,
    SyncRequest, Tier, words,
};
use uuid::Uuid;

#[cfg(test)]
mod tests;

/// Live entry and payload limits. Both must accommodate a new note before eviction.
#[derive(Clone, Copy)]
pub struct Capacity {
    pub entries: usize,
    pub bytes: usize,
}

/// Server policy applied to every writer, including direct callers.
pub struct Limits {
    pub max_ttl_seconds: u32,
    pub per_session: Capacity,
    pub global: Capacity,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_ttl_seconds: 86_400,
            per_session: Capacity {
                entries: 512,
                bytes: 4 << 20,
            },
            global: Capacity {
                entries: 4096,
                bytes: 32 << 20,
            },
        }
    }
}

const HISTORY_BYTES: usize = 16 << 20;

struct Note {
    session: usize,
    entry: Entry,
    bytes: usize,
    last_used: u64,
}

impl Note {
    fn touch(&mut self, clock: &mut u64) {
        *clock += 1;
        self.last_used = *clock;
    }
}

#[derive(Clone, Copy)]
struct Session {
    id: usize,
    cursor: u64,
}

#[derive(Default)]
struct State {
    // Cursor history must survive the last note. Bound it separately so cycling
    // through new session names cannot defeat the live payload budget.
    sessions: HashMap<(String, String), Session>,
    history_bytes: usize,
    // Appending replacements keeps every session in cursor order, independent of LRU.
    notes: Vec<Note>,
    clock: u64,
}

impl State {
    /// Treat a missing (including expired) note as version zero for both mutations.
    fn check_version(
        &self,
        scope: &(String, String),
        topic: &str,
        key: &str,
        expected: Option<u64>,
    ) -> Result<Option<usize>, BlackboardError> {
        let index = self.sessions.get(scope).and_then(|session| {
            self.notes.iter().position(|note| {
                note.session == session.id && note.entry.topic == topic && note.entry.key == key
            })
        });
        let actual = index.map_or(0, |i| self.notes[i].entry.version);
        if let Some(expected) = expected
            && expected != actual
        {
            return Err(BlackboardError::Conflict { expected, actual });
        }
        Ok(index)
    }

    /// Allocate a session only for a successful first put, then advance its cursor.
    fn advance(&mut self, scope: (String, String)) -> Result<Session, BlackboardError> {
        let id = self.sessions.len();
        let session = match self.sessions.entry(scope) {
            std::collections::hash_map::Entry::Occupied(existing) => existing.into_mut(),
            std::collections::hash_map::Entry::Vacant(new) => {
                let (namespace, session) = new.key();
                let cost = namespace.len() + session.len() + size_of::<(String, String, Session)>();
                if self.history_bytes + cost > HISTORY_BYTES {
                    return Err(BlackboardError::SessionCapacity);
                }
                self.history_bytes += cost;
                new.insert(Session { id, cursor: 0 })
            }
        };
        session.cursor += 1;
        Ok(*session)
    }

    /// Evict in one batch, preserving cursor order. Only sort on pressure.
    fn make_room(&mut self, capacity: Capacity, bytes: usize, session: Option<usize>) {
        let in_scope = |note: &Note| session.is_none_or(|id| id == note.session);
        let mut count = 0;
        let mut total = bytes;
        for note in self.notes.iter().filter(|n| in_scope(n)) {
            count += 1;
            total += note.bytes;
        }
        if count < capacity.entries && total <= capacity.bytes {
            return;
        }
        let mut oldest: Vec<_> = self.notes.iter().filter(|n| in_scope(n)).collect();
        oldest.sort_unstable_by_key(|n| n.last_used);
        for note in oldest {
            count -= 1;
            total -= note.bytes;
            if count < capacity.entries && total <= capacity.bytes {
                let cutoff = note.last_used;
                self.notes.retain(|n| !in_scope(n) || n.last_used > cutoff);
                break;
            }
        }
    }
}

/// A daemon shares one board. Expiry, CAS, cursor and eviction decisions are
/// atomic, with no I/O or await points in the critical section.
#[derive(Default)]
pub struct Blackboard {
    limits: Limits,
    state: Mutex<State>,
}

impl Blackboard {
    /// Start an empty board with explicit TTL and capacity limits.
    pub fn new(limits: Limits) -> Self {
        Self {
            limits,
            state: Mutex::default(),
        }
    }

    fn live(&self) -> MutexGuard<'_, State> {
        let mut state = self.state.lock().unwrap();
        let now = Utc::now();
        state.notes.retain(|note| note.entry.expires_at > now);
        state
    }

    /// Reclaim expired notes even when no clients are accessing the board.
    pub fn sweep_expired(&self) {
        drop(self.live());
    }
}

impl BlackboardStore for Blackboard {
    fn put(&self, request: Put) -> Result<Entry, BlackboardError> {
        let Limits {
            max_ttl_seconds,
            per_session,
            global,
        } = self.limits;
        if !(1..=max_ttl_seconds).contains(&request.ttl_seconds) {
            return Err(BlackboardError::InvalidTtl {
                max_seconds: max_ttl_seconds,
            });
        }
        let scope_bytes = request.namespace.len() + request.session_id.len();
        let bytes = scope_bytes
            + request.topic.len()
            + request.key.len()
            + request.agent_id.len()
            + request.content.len()
            + request
                .tags
                .iter()
                .map(|tag| size_of::<String>() + tag.len())
                .sum::<usize>();
        if [per_session, global]
            .iter()
            .any(|cap| cap.entries == 0 || bytes > cap.bytes)
        {
            return Err(BlackboardError::EntryTooLarge);
        }

        let mut state = self.live();
        let scope = (request.namespace, request.session_id);
        let previous = state.check_version(
            &scope,
            &request.topic,
            &request.key,
            Some(request.expected_version),
        )?;
        let session = state.advance(scope)?;
        let entry = Entry {
            entry_id: previous.map_or_else(Uuid::new_v4, |i| state.notes.remove(i).entry.entry_id),
            topic: request.topic,
            key: request.key,
            agent_id: request.agent_id,
            content: request.content,
            tags: request.tags,
            version: request.expected_version + 1,
            session_cursor: session.cursor,
            expires_at: Utc::now() + Duration::seconds(request.ttl_seconds.into()),
        };
        // Reclaim locally first to avoid displacing another session unnecessarily.
        state.make_room(per_session, bytes, Some(session.id));
        state.make_room(global, bytes, None);
        let mut note = Note {
            session: session.id,
            entry: entry.clone(),
            bytes,
            last_used: 0,
        };
        note.touch(&mut state.clock);
        state.notes.push(note);
        Ok(entry)
    }

    fn delete(&self, request: Delete) -> Result<DeleteResult, BlackboardError> {
        let mut state = self.live();
        let scope = (request.namespace, request.session_id);
        let index = state.check_version(
            &scope,
            &request.topic,
            &request.key,
            request.expected_version,
        )?;
        let session_cursor = if let Some(index) = index {
            let cursor = state.advance(scope)?.cursor;
            state.notes.remove(index);
            cursor
        } else {
            state.sessions.get(&scope).map_or(0, |s| s.cursor)
        };
        Ok(DeleteResult {
            deleted: index.is_some(),
            session_cursor,
        })
    }

    fn sync(&self, request: SyncRequest) -> SyncPage {
        let tags: HashSet<_> = request.tags.iter().collect();
        let mut state = self.live();
        let mut page = SyncPage {
            entries: vec![],
            next_cursor: 0,
            has_more: false,
        };
        let Some(&session) = state.sessions.get(&(request.namespace, request.session_id)) else {
            return page;
        };
        let limit = request.limit.map_or(100, |n| n.get());
        let State { notes, clock, .. } = &mut *state;
        for note in notes {
            let entry = &note.entry;
            if note.session != session.id
                || entry.session_cursor <= request.since_cursor
                || request
                    .topic
                    .as_ref()
                    .is_some_and(|topic| *topic != entry.topic)
                || !tags.is_empty() && !tags.is_subset(&entry.tags.iter().collect())
            {
                continue;
            }
            if page.entries.len() == limit {
                page.has_more = true;
                return page;
            }
            page.next_cursor = entry.session_cursor;
            page.entries.push(entry.clone());
            note.touch(clock);
        }
        page.next_cursor = session.cursor;
        page
    }

    fn search(&self, namespace: &str, session: &str, terms: &[String]) -> Vec<Block> {
        let mut state = self.live();
        let Some(&session) = state.sessions.get(&(namespace.into(), session.into())) else {
            return vec![];
        };
        let State { notes, clock, .. } = &mut *state;
        notes
            .iter_mut()
            .filter(|n| n.session == session.id)
            .filter_map(|item| {
                let tokens = words(&item.entry.content);
                let matches = terms.iter().filter(|term| tokens.contains(term)).count();
                (matches > 0).then(|| {
                    item.touch(clock);
                    let note = &item.entry;
                    Block {
                        parent_revision: None,
                        heading_path: None,
                        tier: Tier::ShortTerm,
                        passage_id: note.entry_id.to_string(),
                        position: 1,
                        metadata: Default::default(),
                        doc_id: note.entry_id,
                        source: format!("{}/{}", note.topic, note.key),
                        content: note.content.clone(),
                        score: matches as f64 / terms.len() as f64,
                    }
                })
            })
            .collect()
    }
}
