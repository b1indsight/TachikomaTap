//! Worker-side trigger evaluation and exclusive claims on live revisions.

use super::{Blackboard, Limits, Note, Scope, Session, State, session_range};
use chrono::{DateTime, Utc};
use std::{
    collections::{BTreeMap, HashSet},
    num::NonZeroUsize,
    sync::{
        Arc, Mutex, Weak,
        mpsc::{self, Receiver, SyncSender},
    },
    time::{Duration, Instant},
};
use tachikoma_core::consolidation::{
    Capture, CaptureError, ConsolidationSource, Snapshot, SummaryBatch, Trigger,
};

/// Inclusive session thresholds. None disables that trigger. A zero idle
/// window is immediate. Estimate tokens as ceil(UTF-8 content bytes / 4)
/// per note. Each outstanding claim can retain up to one session's payload.
pub struct Policy {
    pub count: Option<NonZeroUsize>,
    pub tokens: Option<NonZeroUsize>,
    pub idle: Option<Duration>,
    /// Remaining lifetime for any tagged note, including "priority:high".
    pub pre_expiry: Option<Duration>,
    pub max_batches: NonZeroUsize,
}

impl Blackboard {
    /// Enable worker capture. Drain automatic work on a wake or timer tick.
    /// Wakes coalesce, carry no data and are optional for correctness.
    pub fn with_consolidation(limits: Limits, policy: Policy) -> (Self, Receiver<()>) {
        let (wake, receiver) = mpsc::sync_channel(1);
        let board = Self::new(limits);
        board.state.lock().unwrap().scheduler = Some(Scheduler {
            policy,
            wake,
            active: BTreeMap::new(),
            outstanding: 0,
            next: 0,
            #[cfg(test)]
            monotonic: None,
        });
        (board, receiver)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Progress {
    Pending,
    InFlight,
    Done,
    Retry,
    ManualOnly,
}

impl Progress {
    fn available(self, request: Capture<'_>) -> bool {
        match self {
            Self::Pending | Self::Retry => true,
            Self::ManualOnly => matches!(request, Capture::Flush { .. }),
            Self::InFlight | Self::Done => false,
        }
    }
}

pub(super) struct Activity {
    scope: Scope,
    changed: Instant,
}

pub(super) struct Scheduler {
    policy: Policy,
    wake: SyncSender<()>,
    // Avoid scanning retained cursor history for each automatic claim.
    pub(super) active: BTreeMap<usize, Activity>,
    outstanding: usize,
    next: usize,
    #[cfg(test)]
    pub(super) monotonic: Option<Instant>,
}

impl Scheduler {
    fn now(&self) -> Instant {
        #[cfg(test)]
        if let Some(now) = self.monotonic {
            return now;
        }
        Instant::now()
    }

    fn notify(&self) {
        // A full channel already promises a scan. A disconnected worker
        // can still poll the board, which owns all pending work.
        let _ = self.wake.try_send(());
    }

    pub(super) fn record(&mut self, session: Session, scope: Scope) {
        let changed = self.now();
        self.active
            .entry(session.id)
            .and_modify(|activity| activity.changed = changed)
            .or_insert(Activity { scope, changed });
        self.notify();
    }

    pub(super) fn deleted(&mut self, id: usize) {
        let now = self.now();
        if let Some(activity) = self.active.get_mut(&id) {
            activity.changed = now;
        }
    }

    /// Round-robin across live sessions so a repeatedly released batch
    /// cannot permanently hide another session when capacity is one.
    fn due(&self, state: &State, now: DateTime<Utc>) -> Option<(usize, Trigger)> {
        let instant = self.now();
        self.active
            .range(self.next..)
            .chain(self.active.range(..self.next))
            .find_map(|(&id, activity)| {
                let notes = state
                    .notes
                    .range(session_range(id))
                    .map(|(_, note)| note)
                    .filter(|note| note.progress.available(Capture::Automatic));
                self.policy
                    .trigger(notes, instant.duration_since(activity.changed), now)
                    .map(|reason| (id, reason))
            })
    }
}

impl Policy {
    /// Released versions are retryable even after a filtered manual flush
    /// below every threshold. Keep that retry scoped to those revisions.
    fn trigger<'a>(
        &self,
        notes: impl Iterator<Item = &'a Note>,
        idle_for: Duration,
        now: DateTime<Utc>,
    ) -> Option<Trigger> {
        let mut count = 0;
        let mut tokens = 0;
        let mut urgent = false;
        let mut retry = false;
        for note in notes {
            retry |= note.progress == Progress::Retry;
            count += 1;
            tokens += note.entry.content.len().div_ceil(4);
            urgent |= !note.entry.tags.is_empty()
                && self.pre_expiry.is_some_and(|window| {
                    (note.entry.expires_at - now)
                        .to_std()
                        .is_ok_and(|remaining| remaining <= window)
                });
        }
        if count == 0 {
            None
        } else if urgent {
            Some(Trigger::PreExpiry)
        } else if self.count.is_some_and(|limit| count >= limit.get()) {
            Some(Trigger::Count)
        } else if self.tokens.is_some_and(|limit| tokens >= limit.get()) {
            Some(Trigger::Tokens)
        } else if self.idle.is_some_and(|window| idle_for >= window) {
            Some(Trigger::Idle)
        } else {
            retry.then_some(Trigger::Retry)
        }
    }
}

impl ConsolidationSource for Blackboard {
    fn capture(&self, request: Capture<'_>) -> Result<Option<Box<dyn SummaryBatch>>, CaptureError> {
        let topics = match request {
            Capture::Flush {
                topics: Some(topics),
                ..
            } => Some(topics.iter().collect::<HashSet<_>>()),
            _ => None,
        };
        let mut state = self.state.lock().unwrap();
        let scheduler = state.scheduler.as_ref().ok_or(CaptureError::Disabled)?;
        if scheduler.outstanding == scheduler.policy.max_batches.get() {
            return Err(CaptureError::AtCapacity);
        }
        let selected = match request {
            Capture::Automatic => {
                let now = state.expire(..);
                state.scheduler.as_ref().unwrap().due(&state, now)
            }
            Capture::Flush {
                namespace,
                session_id,
                ..
            } => state
                .live_session(&(namespace.into(), session_id.into()))
                .map(|session| (session.id, Trigger::Flush)),
        };
        let Some((id, trigger)) = selected else {
            return Ok(None);
        };
        let mut entries = Vec::new();
        for (_, note) in state.notes.range_mut(session_range(id)) {
            if note.progress.available(request)
                && (trigger != Trigger::Retry || note.progress == Progress::Retry)
                && topics
                    .as_ref()
                    .is_none_or(|set| set.contains(&note.entry.topic))
            {
                entries.push(note.entry.clone());
                note.progress = Progress::InFlight;
            }
        }
        if entries.is_empty() {
            return Ok(None);
        }
        let scheduler = state.scheduler.as_mut().unwrap();
        scheduler.outstanding += 1;
        if trigger != Trigger::Flush {
            scheduler.next = id + 1;
        }
        let (namespace, session_id) = &scheduler.active[&id].scope;
        Ok(Some(Box::new(Claim {
            state: Arc::downgrade(&self.state),
            id,
            snapshot: Snapshot {
                namespace: namespace.to_string(),
                session_id: session_id.to_string(),
                trigger,
                entries,
            },
            outcome: Progress::Retry,
        })))
    }
}

/// The claim owns the only snapshot. Cleanup runs exactly once, including
/// when a cancelled task or a rejected queue item drops its box.
struct Claim {
    state: Weak<Mutex<State>>,
    id: usize,
    snapshot: Snapshot,
    outcome: Progress,
}

impl SummaryBatch for Claim {
    fn snapshot(&self) -> &Snapshot {
        &self.snapshot
    }

    fn acknowledge(mut self: Box<Self>) {
        self.outcome = Progress::Done;
    }

    fn release(self: Box<Self>) {
        drop(self);
    }

    fn fail_permanently(mut self: Box<Self>) {
        self.outcome = Progress::ManualOnly;
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        let Some(state) = self.state.upgrade() else {
            return;
        };
        let mut state = state.lock().unwrap();
        for entry in &self.snapshot.entries {
            // The version is the immutable session position. Delete, expiry,
            // eviction or a concurrent edit may have removed it permanently.
            if let Some(note) = state.notes.get_mut(&(self.id, entry.version))
                && note.entry.entry_id == entry.entry_id
            {
                note.progress = self.outcome;
            }
        }
        let scheduler = state.scheduler.as_mut().unwrap();
        scheduler.outstanding -= 1;
        scheduler.notify();
    }
}
