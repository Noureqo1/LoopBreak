"""Shared model settings. Import these instead of hard-coding state names or slot lengths."""

STATES = ["Deep Work", "Quick Check", "Social Feed", "Doomscroll Loop", "Rest"]
SLOT_MINUTES = 5
WAKING_HOURS = 16
SLOTS_PER_DAY = WAKING_HOURS * 60 // SLOT_MINUTES  # 192

FOCUS_STATE = "Deep Work"  # the state the lever ranker tries to grow by default
DEFAULT_ALPHA = 0.5  # additive (Laplace) smoothing strength used by estimate_P
MIN_TRANSITIONS_PER_ROW = 30  # fewer observed transitions out of a state than this -> "not enough data" warning
MAX_GAP_HOURS = 3  # a longer gap between two check-ins is sleep / away: the path is cut, no transition counted
DISTRACTION_STATES = ["Quick Check", "Social Feed", "Doomscroll Loop"]  # used only to pick what the UI talks about
