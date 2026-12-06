"""Comparing a drafted lexicon with narrative frames, and the piece that does it."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from semantic_sensemaking import sample_corpus_path
from semantic_sensemaking.core.types import Lexicon, LexiconEntry
from semantic_sensemaking.errors import ConfigError
from semantic_sensemaking.pieces import run_piece
from semantic_sensemaking.workflows.narrative import compare_lexicon_with_frames, render_comparison
from semantic_sensemaking.workflows.narrative.compare import MATCH_COLUMNS

LEXICON = Lexicon((
    LexiconEntry("Fire", ("wildfire", "smoke"), "The fire itself"),
    LexiconEntry("Insurance", ("insurance", "claim")),
    LexiconEntry("Drought", ("drought",)),
    LexiconEntry("Volcano", ("lava",)),
))
FRAMES = pd.DataFrame([
    {"frame": "Evacuation", "description": "Leaving ahead of the fire", "n_passages": 6,
     "terms": "getting out, smoke, evacuation", "keywords": "smoke, evacuation",
     "central_passage": "We left when the smoke came over the ridge."},
    {"frame": "Claims Process", "description": "Dealing with insurers", "n_passages": 4,
     "terms": "insurance claim, adjuster", "keywords": "adjuster", "central_passage": "The adjuster came twice."},
    {"frame": "Rebuilding", "description": "Permits and contractors", "n_passages": 5,
     "terms": "permits, rebuild", "keywords": "permits, rebuild", "central_passage": "Permits took a year."},
])


def _long(rows):
    return pd.DataFrame(
        [{"doc_id": d, "doc": d, "group": g, "count": c} for d, g, c in rows],
        columns=["doc_id", "doc", "group", "count"],
    )


# Fire is talked about in d1-d2, where Evacuation lives; Insurance in d3-d4 with Claims;
# Drought only in d6, where no frame is; Rebuilding mostly in d5, where the draft finds nothing.
LEXICON_COUNTS = _long([
    ("d1", "Fire", 5), ("d2", "Fire", 5), ("d3", "Insurance", 4), ("d4", "Insurance", 4),
    ("d6", "Drought", 3), ("d1", "Volcano", 0),
])
FRAME_COUNTS = _long([
    ("d1", "Evacuation", 3), ("d2", "Evacuation", 3), ("d3", "Claims Process", 2), ("d4", "Claims Process", 2),
    ("d4", "Rebuilding", 1), ("d5", "Rebuilding", 4),
])


@pytest.fixture
def comparison():
    return compare_lexicon_with_frames(LEXICON, LEXICON_COUNTS, FRAMES, FRAME_COUNTS)


def _pair(comparison, group, frame):
    m = comparison.matches
    return m[(m["group"] == group) & (m["frame"] == frame)].iloc[0]


def test_one_row_per_concept_and_frame(comparison):
    assert list(comparison.matches.columns) == MATCH_COLUMNS
    assert len(comparison.matches) == len(LEXICON) * len(FRAMES)
    assert comparison.documents == 6


def test_concepts_and_frames_in_the_same_documents_are_linked(comparison):
    fire = _pair(comparison, "Fire", "Evacuation")
    assert fire["association"] == pytest.approx(1.0) and fire["linked"]
    assert fire["documents_both"] == 2 and fire["shared_keywords"] == "smoke"
    claims = _pair(comparison, "Insurance", "Claims Process")
    assert claims["association"] > 0.9 and claims["linked"]
    assert claims["shared_terms"] == "insurance, claim"  # whole-word parts of "insurance claim"
    assert not _pair(comparison, "Fire", "Claims Process")["linked"]


def test_the_gaps_are_the_ones_each_side_leaves(comparison):
    assert list(comparison.frame_gaps()["frame"]) == ["Rebuilding"]
    assert list(comparison.group_gaps()["group"]) == ["Drought"]
    assert comparison.unfound_groups() == ["Volcano"]
    rebuilding = comparison.frame_gaps().iloc[0]
    # It goes against every concept, so none is called closest.
    assert rebuilding["closest_group"] == "" and rebuilding["association"] == 0.0


def test_each_concept_has_at_most_one_best_frame(comparison):
    best = comparison.matches[comparison.matches["best_frame_for_group"]]
    assert sorted(best["group"]) == ["Fire", "Insurance"]  # Drought and Volcano meet no frame
    assert dict(zip(best["group"], best["frame"])) == {"Fire": "Evacuation", "Insurance": "Claims Process"}


def test_a_shared_term_is_evidence_not_a_link():
    apart = FRAME_COUNTS.assign(doc_id=FRAME_COUNTS["doc_id"].replace({"d3": "d7", "d4": "d8"}))
    never = compare_lexicon_with_frames(LEXICON, LEXICON_COUNTS, FRAMES, apart)
    pair = _pair(never, "Insurance", "Claims Process")
    assert pair["shared_terms"] == "insurance, claim" and pair["documents_both"] == 0
    assert pair["association"] < 0.3 and not pair["linked"]


def test_a_frame_spread_evenly_over_every_document_links_to_no_concept():
    # Every document has passages; Background holds exactly half of each document's.
    counts = pd.concat([FRAME_COUNTS, _long([("d6", "Rebuilding", 1)])])
    per_doc = counts.groupby("doc_id")["count"].sum()
    everywhere = pd.concat([counts, _long([(d, "Background", n) for d, n in per_doc.items()])])
    frames = pd.concat([FRAMES, pd.DataFrame([{"frame": "Background", "n_passages": 12, "keywords": "smoke"}])])
    comparison = compare_lexicon_with_frames(LEXICON, LEXICON_COUNTS, frames, everywhere)
    background = comparison.matches[comparison.matches["frame"] == "Background"]
    assert (background["association"] == 0.0).all() and not background["linked"].any()
    assert "Background" in set(comparison.frame_gaps()["frame"])
    assert _pair(comparison, "Fire", "Evacuation")["linked"]


def test_a_part_of_a_word_is_not_a_shared_term():
    lexicon = Lexicon((LexiconEntry("Ash", ("ash",)),))
    frames = FRAMES.iloc[:1].assign(terms="washington", keywords="ashes")
    counts = _long([("d1", "Ash", 1)])
    pair = compare_lexicon_with_frames(lexicon, counts, frames, FRAME_COUNTS).matches.iloc[0]
    assert pair["shared_terms"] == "" and pair["shared_keywords"] == ""


def test_bad_inputs_are_named():
    with pytest.raises(ConfigError, match="between 0 and 1"):
        compare_lexicon_with_frames(LEXICON, LEXICON_COUNTS, FRAMES, FRAME_COUNTS, min_association=1.5)
    with pytest.raises(ConfigError, match="frame counts table has no count"):
        compare_lexicon_with_frames(LEXICON, LEXICON_COUNTS, FRAMES, FRAME_COUNTS.drop(columns="count"))
    with pytest.raises(ConfigError, match="frames table has no frame"):
        compare_lexicon_with_frames(LEXICON, LEXICON_COUNTS, FRAMES.drop(columns="frame"), FRAME_COUNTS)


def test_the_report_lists_the_gaps_for_a_reviewer(comparison):
    text = render_comparison(comparison)
    for heading in ("Frames no drafted concept covers", "Drafted concepts no frame carries",
                    "Drafted concepts not found in the corpus", "Linked pairs", "How to read this"):
        assert f"## {heading}" in text
    assert "### Rebuilding" in text and "Permits took a year." in text
    assert "- Volcano" in text and "**Only 6 document(s):**" in text


def test_the_report_does_not_warn_with_enough_documents():
    many = pd.concat([LEXICON_COUNTS.assign(doc_id=LEXICON_COUNTS["doc_id"] + f"-{i}") for i in range(2)])
    frames = pd.concat([FRAME_COUNTS.assign(doc_id=FRAME_COUNTS["doc_id"] + f"-{i}") for i in range(2)])
    assert "Only" not in render_comparison(compare_lexicon_with_frames(LEXICON, many, FRAMES, frames))


def test_the_report_warns_when_there_are_too_few_documents():
    few = compare_lexicon_with_frames(
        LEXICON, LEXICON_COUNTS[LEXICON_COUNTS["doc_id"] == "d1"], FRAMES, FRAME_COUNTS[FRAME_COUNTS["doc_id"] == "d1"])
    assert "**Only 1 document(s):**" in render_comparison(few)


# ── the piece ───────────────────────────────────────────────────────────────


def run(name: str, **inputs) -> dict:
    return json.loads(run_piece(name, inputs))


def test_the_piece_compares_a_scored_lexicon_with_discovered_frames(tmp_path):
    out = str(tmp_path / "run")
    ingested = run("ingest_corpus", SOURCE_URI=str(sample_corpus_path()), OUTPUT_URI=out, MIN_CHARS="0")
    # Each step writes into its own folder, as in a flow: both name their counts term_counts.csv.
    scored = run("score_lexicon", SOURCE_RESULT=json.dumps(ingested), OUTPUT_URI=str(tmp_path / "score"))
    frames = run("discover_frames", SOURCE_RESULT=json.dumps(ingested), OUTPUT_URI=str(tmp_path / "frames"),
                 EMBEDDING_KIND="hashing", SEGMENT_WORDS="40", MAX_FRAMES="4")
    result = run(
        "compare_frames", OUTPUT_URI=out, LEXICON_URI=scored["lexicon_uri"],
        TERM_COUNTS_URI=scored["term_counts_uri"], FRAMES_URI=frames["frames_uri"],
        FRAME_COUNTS_URI=frames["term_counts_uri"], MIN_ASSOCIATION="0.4",
    )
    matches = pd.read_csv(result["concept_frame_match_uri"], encoding="utf-8-sig")
    assert list(matches.columns) == MATCH_COLUMNS
    assert len(matches) == scored["lexicon_groups"] * frames["frames"]
    assert result["linked_pairs"] == int(matches["linked"].sum())
    assert result["concepts_not_found"] < scored["lexicon_groups"]  # the lexicon's own counts were read
    assert result["linked_pairs"] > 0
    report = Path(result["comparison_report_uri"]).read_text(encoding="utf-8")
    assert report.startswith("# Drafted lexicon compared with narrative frames") and "0.4" in report
    settings = json.loads(Path(result["settings_compare_frames_uri"]).read_text(encoding="utf-8"))
    assert settings["settings"]["MIN_ASSOCIATION"] == "0.4"


def test_the_piece_names_an_unlinked_input_and_a_bad_threshold(tmp_path):
    with pytest.raises(ConfigError, match="FRAMES_URI"):
        run("compare_frames", OUTPUT_URI=str(tmp_path), LEXICON_URI="l.json", TERM_COUNTS_URI="t.csv")
    linked = dict(LEXICON_URI="l.json", TERM_COUNTS_URI="t.csv", FRAMES_URI="f.csv", FRAME_COUNTS_URI="c.csv")
    with pytest.raises(ConfigError, match="must be a number"):
        run("compare_frames", OUTPUT_URI=str(tmp_path), MIN_ASSOCIATION="high", **linked)
