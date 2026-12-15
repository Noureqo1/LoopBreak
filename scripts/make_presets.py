"""Phase 5: write the three demo profiles as ordinary check-in logs under data/presets/.

Run with `make presets` (or `python scripts/make_presets.py`). Each preset is 14 simulated waking days from one
archetype (driftoff/synthetic.py), with fixed seeds so the files are reproducible. The app reads them exactly like a
user's own log, so they exercise the whole pipeline: CSV -> slots -> estimate_P -> engine.
"""

from pathlib import Path

from driftoff import io as dio
from driftoff.estimation import count_transitions, data_health
from driftoff.synthetic import ARCHETYPES

PRESET_DIR = Path(__file__).resolve().parent.parent / "data" / "presets"
N_DAYS = 14


def slug(name):
    return name.lower().replace("-", "_").replace(" ", "_")


def main():
    PRESET_DIR.mkdir(parents=True, exist_ok=True)
    for seed, (name, P) in enumerate(ARCHETYPES.items()):
        out = PRESET_DIR / f"{slug(name)}.csv"
        dio.write_log(dio.make_preset(P, n_days=N_DAYS, seed=seed), out)
        segs, issues = dio.load_paths(out)
        h = data_health(count_transitions(segs, len(P)))
        print(f"{name:24s} -> {out.relative_to(PRESET_DIR.parent.parent)}  "
              f"({h['days']:.1f} days, {h['transitions']} transitions, thin states: {h['thin_states'] or 'none'})")
        assert not issues, issues


if __name__ == "__main__":
    main()
