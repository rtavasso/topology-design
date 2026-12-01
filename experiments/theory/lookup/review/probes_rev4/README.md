# Reviewer's probes behind the reviews of DESIGN revisions 4 and 5

**ONE-SEED PROBES AND EXACT CHECKS BY THE INDEPENDENT REVIEWER — not readings (lesson L30), not a stage of
DESIGN.md.** Copied unedited from the session scratch directory on 30 Nov 2026 (history Entry 129) because
history Entries 121–122 and `review_design_rev4.md` / `review_design_rev5.md` quote numbers that rest on them.

| File | What it is |
|---|---|
| `p0.py` | exact checks against stored numbers, no training |
| `p1.py`, `p2.py`, `p1_results.jsonl` | pooled gate (`streams_self`) and per-item gate (`tok_streams`) at different numbers of blocks, names carrier |
| `p13.py` | exact check: are four passes one pass with a larger step; does the order of primitives matter |
| `p4.py`, `p4b.py`, `p4_results.jsonl` | stage-C probe: `sum`, evidence items, train on primitives 0–4, add primitive 5 |
| `p5.py` | exact checks of the constructions in `tests/test_binding.py` with the margin and bids varied |
| `p6.py`, `p6_results.jsonl` | post-hoc removals on a trained pooled gate (the 0.454 → 0.272 / 0.325 / 0.093 numbers of Entry 122) |

They import `worlds` (`experiments/theory/worlds/worlds.py`; the reviewer's copy was identical) and some hold
absolute paths from the session's container; to re-run, put `experiments/theory/worlds` on `PYTHONPATH` and fix
the paths. Nothing here is tested or maintained.
