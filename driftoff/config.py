"""Shared model settings. Import these instead of hard-coding state names or slot lengths."""

STATES = ["Deep Work", "Quick Check", "Social Feed", "Doomscroll Loop", "Rest"]
SLOT_MINUTES = 5
WAKING_HOURS = 16
SLOTS_PER_DAY = WAKING_HOURS * 60 // SLOT_MINUTES  # 192
