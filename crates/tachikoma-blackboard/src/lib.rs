//! Volatile, session-scoped reading notes.

use chrono::{DateTime, Duration, Utc};
use consolidation::{Progress, Scheduler};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    ops::{RangeBounds, RangeInclusive},
    sync::{Arc, Mutex},
};
use tachikoma_core::media::{MAX_ATTACHMENTS, MAX_BATCH_BYTES, MAX_BLOB_BYTES, MediaError};
use tachikoma_core::{
    BlackboardError, BlackboardStore, Block, Delete, DeleteResult, Entry, Put, SyncPage,
    SyncRequest, Tier, words,
};
use uuid::Uuid;

mod consolidation;
pub use consolidation::Policy;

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

// Boxed keys retain exactly the bytes charged to cursor history.
type Scope = (Box<str>, Box<str>);
type Position = (usize, u64);

struct Note {
    entry: Entry,
    bytes: usize,
    last_used: u64,
    progress: Progress,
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

fn session_range(id: usize) -> RangeInclusive<Position> {
    (id, 0)..=(id, u64::MAX)
}

#[derive(Default)]
struct State {
    // Cursor history must survive the last note. Bound it separately so cycling
    // through new session names cannot defeat the live payload budget.
    sessions: HashMap<Scope, Session>,
    history_bytes: usize,
    // Session ranges stay in cursor order independently of reads and eviction.
    notes: BTreeMap<Position, Note>,
    clock: u64,
    scheduler: Option<Scheduler>,
    #[cfg(test)]
    now: Option<DateTime<Utc>>,
}

impl State {
    fn now(&self) -> DateTime<Utc> {
        #[cfg(test)]
        if let Some(now) = self.now {
            return now;
        }
        Utc::now()
    }

    /// Keep scheduling metadata only for sessions with live notes.
    fn prune_activity(&mut self, id: usize) {
        if let Some(scheduler) = &mut self.scheduler
            && self.notes.range(session_range(id)).next().is_none()
        {
            scheduler.active.remove(&id);
        }
    }

    fn remove(&mut self, position: Position) {
        self.notes.remove(&position);
        self.prune_activity(position.0);
    }

    fn expire(&mut self, range: impl RangeBounds<Position>) -> DateTime<Utc> {
        let now = self.now();
        let mut affected = Vec::new();
        for ((id, _), _) in self
            .notes
            .extract_if(range, |_, note| note.entry.expires_at <= now)
        {
            // Positions are ordered by session, then by cursor.
            if self.scheduler.is_some() && affected.last() != Some(&id) {
                affected.push(id);
            }
        }
        for id in affected {
            self.prune_activity(id);
        }
        now
    }

    /// A poll only expires the requested session, even on a shared board.
    fn live_session(&mut self, scope: &Scope) -> Option<Session> {
        let session = *self.sessions.get(scope)?;
        self.expire(session_range(session.id));
        Some(session)
    }

    /// Treat a missing (including expired) note as version zero for both mutations.
    fn check_version(
        &self,
        scope: &Scope,
        topic: &str,
        key: &str,
        expected: Option<u64>,
    ) -> Result<Option<Position>, BlackboardError> {
        let current = self.sessions.get(scope).and_then(|session| {
            self.notes
                .range(session_range(session.id))
                .find(|(_, note)| note.entry.topic == topic && note.entry.key == key)
        });
        let actual = current.map_or(0, |(_, note)| note.entry.version);
        if let Some(expected) = expected
            && expected != actual
        {
            return Err(BlackboardError::Conflict { expected, actual });
        }
        Ok(current.map(|(&position, _)| position))
    }

    /// Check admission without reserving history while media is published.
    fn new_session_cost(&self, scope: &Scope) -> Result<usize, BlackboardError> {
        let cost = scope.0.len() + scope.1.len() + size_of::<(Scope, Session)>();
        if self.history_bytes + cost > HISTORY_BYTES {
            return Err(BlackboardError::SessionCapacity);
        }
        Ok(cost)
    }

    /// Allocate a session only for a successful first put, then advance its cursor.
    fn advance(&mut self, scope: &Scope) -> Result<Session, BlackboardError> {
        if let Some(session) = self.sessions.get_mut(scope) {
            session.cursor += 1;
            return Ok(*session);
        }
        self.history_bytes += self.new_session_cost(scope)?;
        let session = Session {
            id: self.sessions.len(),
            cursor: 1,
        };
        self.sessions.insert(scope.clone(), session);
        Ok(session)
    }

    /// Evict in one batch, preserving cursor order. Only sort on pressure.
    fn make_room(
        &mut self,
        capacity: Capacity,
        bytes: usize,
        range: impl RangeBounds<Position> + Clone,
    ) {
        let mut count = 1;
        let mut total = bytes;
        for (_, note) in self.notes.range(range.clone()) {
            count += 1;
            total += note.bytes;
        }
        if count <= capacity.entries && total <= capacity.bytes {
            return;
        }
        let mut oldest: Vec<_> = self
            .notes
            .range(range)
            .map(|(&position, note)| (note.last_used, position, note.bytes))
            .collect();
        oldest.sort_unstable();
        for (_, position, size) in oldest {
            self.remove(position);
            count -= 1;
            total -= size;
            if count <= capacity.entries && total <= capacity.bytes {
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
    state: Arc<Mutex<State>>,
}

impl Blackboard {
    /// Start an empty board with explicit TTL and capacity limits.
    pub fn new(limits: Limits) -> Self {
        Self {
            limits,
            state: Arc::default(),
        }
    }

    /// Reclaim expired notes even when no clients are accessing the board.
    pub fn sweep_expired(&self) {
        self.state.lock().unwrap().expire(..);
    }

    /// Check a prospective write before publishing media. This reserves
    /// nothing. The final put repeats CAS under the board lock.
    pub fn preflight(&self, request: &Put) -> Result<(), BlackboardError> {
        self.payload_bytes(request)?;
        let scope = (
            request.namespace.as_str().into(),
            request.session_id.as_str().into(),
        );
        let mut state = self.state.lock().unwrap();
        let session = state.live_session(&scope);
        state.check_version(
            &scope,
            &request.topic,
            &request.key,
            Some(request.expected_version),
        )?;
        if session.is_none() {
            state.new_session_cost(&scope)?;
        }
        Ok(())
    }

    fn payload_bytes(&self, request: &Put) -> Result<usize, BlackboardError> {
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
        MediaError::check("attachments", request.attachments.len(), MAX_ATTACHMENTS)
            .map_err(BlackboardError::Media)?;
        let mut handles = 0;
        let mut originals = 0;
        for attachment in &request.attachments {
            if !attachment.belongs_to(&request.namespace) {
                return Err(BlackboardError::Media(MediaError::InvalidInput));
            }
            MediaError::check("blob_bytes", attachment.bytes(), MAX_BLOB_BYTES)
                .map_err(BlackboardError::Media)?;
            originals += attachment.bytes();
            handles += attachment.resident_bytes();
        }
        MediaError::check("batch_bytes", originals, MAX_BATCH_BYTES)
            .map_err(BlackboardError::Media)?;
        MediaError::check("attachment_memory", handles, 4096).map_err(BlackboardError::Media)?;
        let bytes = scope_bytes
            + handles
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

        Ok(bytes)
    }
}

impl Blackboard {
    /// Write a note and report whether its wake was sent or coalesced.
    /// With no live receiver the note remains available to board readers.
    pub fn put_with_schedule(&self, request: Put) -> Result<(Entry, bool), BlackboardError> {
        let bytes = self.payload_bytes(&request)?;
        let Limits {
            per_session,
            global,
            ..
        } = self.limits;
        let scope = (request.namespace.into(), request.session_id.into());
        let mut state = self.state.lock().unwrap();
        // Global eviction must reclaim expired notes before considering live victims.
        state.expire(..);
        let previous = state.check_version(
            &scope,
            &request.topic,
            &request.key,
            Some(request.expected_version),
        )?;
        let session = state.advance(&scope)?;
        let now = state.now();
        let entry = Entry {
            // Replacement keeps this session active throughout the write.
            entry_id: previous.map_or_else(Uuid::new_v4, |i| {
                state.notes.remove(&i).unwrap().entry.entry_id
            }),
            topic: request.topic,
            key: request.key,
            agent_id: request.agent_id,
            content: request.content,
            tags: request.tags,
            attachments: request.attachments,
            // A delayed CAS must never match a replacement after delete, TTL or LRU.
            version: session.cursor,
            session_cursor: session.cursor,
            expires_at: now + Duration::seconds(request.ttl_seconds.into()),
        };
        // Reclaim locally first to avoid displacing another session unnecessarily.
        state.make_room(per_session, bytes, session_range(session.id));
        state.make_room(global, bytes, ..);
        let mut note = Note {
            entry: entry.clone(),
            bytes,
            last_used: 0,
            progress: Progress::Pending,
        };
        note.touch(&mut state.clock);
        state.notes.insert((session.id, session.cursor), note);
        let scheduled = state
            .scheduler
            .as_mut()
            .is_some_and(|scheduler| scheduler.record(session, scope));
        Ok((entry, scheduled))
    }
}

impl BlackboardStore for Blackboard {
    fn put(&self, request: Put) -> Result<Entry, BlackboardError> {
        self.put_with_schedule(request).map(|(entry, _)| entry)
    }

    fn delete(&self, request: Delete) -> Result<DeleteResult, BlackboardError> {
        let scope = (request.namespace.into(), request.session_id.into());
        let mut state = self.state.lock().unwrap();
        let current = state.live_session(&scope);
        let index = state.check_version(
            &scope,
            &request.topic,
            &request.key,
            request.expected_version,
        )?;
        let session_cursor = if let Some(index) = index {
            let cursor = state.advance(&scope)?.cursor;
            state.remove(index);
            if let Some(scheduler) = &mut state.scheduler {
                scheduler.deleted(index.0);
            }
            cursor
        } else {
            current.map_or(0, |s| s.cursor)
        };
        Ok(DeleteResult {
            deleted: index.is_some(),
            session_cursor,
        })
    }

    fn sync(&self, request: SyncRequest) -> SyncPage {
        let tags: HashSet<_> = request.tags.iter().collect();
        let mut matched: HashSet<&String> = HashSet::new();
        let scope = (request.namespace.into(), request.session_id.into());
        let mut state = self.state.lock().unwrap();
        let mut page = SyncPage {
            entries: vec![],
            next_cursor: 0,
            has_more: false,
        };
        let Some(session) = state.live_session(&scope) else {
            return page;
        };
        let limit = request.limit.map_or(100, |n| n.get());
        let State { notes, clock, .. } = &mut *state;
        for (_, note) in notes.range_mut(session_range(session.id)) {
            let entry = &note.entry;
            if entry.session_cursor <= request.since_cursor
                || request
                    .topic
                    .as_ref()
                    .is_some_and(|topic| *topic != entry.topic)
            {
                continue;
            }
            if !tags.is_empty() {
                // Hash request tags once before locking. Repeated stored tags count once.
                matched.clear();
                matched.extend(entry.tags.iter().filter_map(|tag| tags.get(tag)));
                if matched.len() != tags.len() {
                    continue;
                }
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
        let scope = (namespace.into(), session.into());
        let mut state = self.state.lock().unwrap();
        let Some(session) = state.live_session(&scope) else {
            return vec![];
        };
        let State { notes, clock, .. } = &mut *state;
        notes
            .range_mut(session_range(session.id))
            .filter_map(|(_, item)| {
                let tokens = words(&item.entry.content);
                let matches = terms.iter().filter(|term| tokens.contains(term)).count();
                (matches > 0).then(|| {
                    item.touch(clock);
                    let note = &item.entry;
                    Block {
                        parent_revision: None,
                        parent_id: None,
                        provenance: None,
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
