//! William Shakespeare, public-domain English excerpts with normalized punctuation.

pub struct Passage {
    pub source: &'static str,
    pub play: &'static str,
    pub act: u8,
    pub scene: u8,
    pub text: &'static str,
}

pub const PLAYS: [Passage; 3] = [
    Passage {
        source: "hamlet-3-1",
        play: "Hamlet",
        act: 3,
        scene: 1,
        text: "To die, to sleep—\nTo sleep, perchance to dream. Ay, there's the rub,\nFor in that sleep of death what dreams may come",
    },
    Passage {
        source: "macbeth-2-2",
        play: "Macbeth",
        act: 2,
        scene: 2,
        text: "Methought I heard a voice cry ‘Sleep no more!\nMacbeth does murder sleep’, the innocent sleep,\nSleep that knits up the ravell'd sleeve of care,",
    },
    Passage {
        source: "romeo-and-juliet-2-2",
        play: "Romeo and Juliet",
        act: 2,
        scene: 2,
        text: "What's in a name? That which we call a rose\nBy any other name would smell as sweet.",
    },
];
