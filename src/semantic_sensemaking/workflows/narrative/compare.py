"""Compare a drafted lexicon with the frames the narrative workflow found.

A lexicon says what a team expects a corpus to talk about; frames say what it
does talk about. Matching the two shows the gaps: drafted concepts no frame
carries, and frames no drafted concept covers.

The match uses two signals, both plain counting with no model:

- **Shared terms**: a drafted term that is also one of a frame's terms or
  keywords, or a whole-word part of one (``smoke`` and ``wildfire smoke``).
  Keywords come from the frame's own passages; a frame's other terms may be a
  chat model's words, so the two are reported apart.
- **Association**: whether the two rise and fall together across documents.
  Each concept and each frame gets a profile, its share of every document
  (term hits over all the lexicon's hits in that document; passages over the
  document's passages), and the association is the correlation of the two
  profiles, from -1 to 1. A correlation, not a cosine: a frame spread evenly
  over every document goes with no concept in particular, so it links to none.

A pair is linked on association alone. Shared terms are evidence for a
reviewer, not a link: single generic words ("management", "area") are shared
far too easily.

It is computed per document, as the rest of the library counts. With very few
documents the association says little, and the report says so.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from semantic_sensemaking.core.types import Lexicon
from semantic_sensemaking.errors import ConfigError

MATCH_COLUMNS = [
    "group", "frame", "association", "documents_both", "group_documents", "frame_documents",
    "shared_keywords", "shared_terms", "linked", "best_frame_for_group", "best_group_for_frame",
]
FEW_DOCUMENTS = 10
"""Below this many documents the association is reported but flagged as weak."""
DEFAULT_MIN_ASSOCIATION = 0.3


@dataclass(frozen=True)
class FrameComparison:
    matches: pd.DataFrame
    """One row per drafted group × frame, columns ``MATCH_COLUMNS``."""
    lexicon: Lexicon
    frames: pd.DataFrame
    """The narrative workflow's ``frames.csv``."""
    group_totals: dict[str, int]
    """Term hits per drafted group across the corpus."""
    documents: int
    min_association: float

    def unfound_groups(self) -> list[str]:
        """Drafted groups whose terms never occur in the corpus."""
        return [e.name for e in self.lexicon if not self.group_totals.get(e.name)]

    def group_gaps(self) -> pd.DataFrame:
        """Drafted groups that occur in the corpus but are linked to no frame, with their best frame."""
        found = set(self.lexicon.names()) - set(self.unfound_groups())
        linked = set(self.matches.loc[self.matches["linked"], "group"])
        best = self.matches[self.matches["best_frame_for_group"]].set_index("group")
        rows = [
            {
                "group": entry.name,
                "description": entry.description or "",
                "hits": self.group_totals.get(entry.name, 0),
                "closest_frame": best.at[entry.name, "frame"] if entry.name in best.index else "",
                "association": float(best.at[entry.name, "association"]) if entry.name in best.index else 0.0,
            }
            for entry in self.lexicon
            if entry.name in found and entry.name not in linked
        ]
        return pd.DataFrame(rows, columns=["group", "description", "hits", "closest_frame", "association"])

    def frame_gaps(self) -> pd.DataFrame:
        """Frames linked to no drafted group: what the corpus talks about that the draft leaves out."""
        linked = set(self.matches.loc[self.matches["linked"], "frame"])
        best = self.matches[self.matches["best_group_for_frame"]].set_index("frame")
        rows = []
        for _, frame in self.frames.iterrows():
            name = frame["frame"]
            if name in linked:
                continue
            rows.append({
                "frame": name,
                "description": _text(frame.get("description")),
                "passages": int(frame.get("n_passages") or 0),
                "keywords": _text(frame.get("keywords")),
                "closest_group": best.at[name, "group"] if name in best.index else "",
                "association": float(best.at[name, "association"]) if name in best.index else 0.0,
                "central_passage": _text(frame.get("central_passage")),
            })
        return pd.DataFrame(rows, columns=[
            "frame", "description", "passages", "keywords", "closest_group", "association", "central_passage",
        ])

    def links(self) -> pd.DataFrame:
        """The linked pairs, strongest first."""
        linked = self.matches[self.matches["linked"]]
        return linked.sort_values(["association", "group"], ascending=[False, True], kind="stable")[
            ["group", "frame", "association", "documents_both", "shared_keywords", "shared_terms"]
        ].reset_index(drop=True)


def compare_lexicon_with_frames(
    lexicon: Lexicon,
    lexicon_counts: pd.DataFrame,
    frames: pd.DataFrame,
    frame_counts: pd.DataFrame,
    *,
    min_association: float = DEFAULT_MIN_ASSOCIATION,
) -> FrameComparison:
    """Match every drafted group with every frame.

    ``lexicon_counts`` and ``frame_counts`` are long tables with ``doc_id``,
    ``group`` and ``count`` (term hits per document for the lexicon; passages
    per document for the frames, the frame's name in ``group``), as the
    score-lexicon and discover-frames pieces write them. ``frames`` is the
    narrative workflow's ``frames.csv``.

    A pair is *linked* when its association is at least ``min_association``.
    """
    if not 0.0 <= min_association <= 1.0:
        raise ConfigError("min_association must be between 0 and 1")
    for name, table in (("lexicon counts", lexicon_counts), ("frame counts", frame_counts)):
        missing = {"doc_id", "group", "count"} - set(table.columns)
        if missing:
            raise ConfigError(f"The {name} table has no {', '.join(sorted(missing))} column")
    if "frame" not in frames.columns:
        raise ConfigError("The frames table has no frame column")

    groups = list(lexicon.names())
    frame_names = [str(f) for f in frames["frame"]]
    documents = sorted(set(lexicon_counts["doc_id"].astype(str)) | set(frame_counts["doc_id"].astype(str)))
    group_profile = _profiles(lexicon_counts, documents, groups)
    frame_profile = _profiles(frame_counts, documents, frame_names)
    association = _correlation(group_profile, frame_profile)
    group_present = group_profile > 0
    frame_present = frame_profile > 0
    both = group_present.T.astype(int) @ frame_present.astype(int)

    frame_keywords = {str(f["frame"]): _split(f.get("keywords")) for _, f in frames.iterrows()}
    frame_terms = {str(f["frame"]): _split(f.get("terms")) for _, f in frames.iterrows()}

    rows = []
    for gi, entry in enumerate(lexicon):
        for fi, frame in enumerate(frame_names):
            keywords = _shared(entry.terms, frame_keywords.get(frame, ()))
            terms = _shared(entry.terms, frame_terms.get(frame, ()))
            score = float(association[gi, fi])
            together = int(both[gi, fi])
            rows.append({
                "group": entry.name,
                "frame": frame,
                "association": round(score, 4),
                "documents_both": together,
                "group_documents": int(group_present[:, gi].sum()),
                "frame_documents": int(frame_present[:, fi].sum()),
                "shared_keywords": ", ".join(keywords),
                "shared_terms": ", ".join(terms),
                "linked": score >= min_association,
            })
    matches = pd.DataFrame(rows, columns=MATCH_COLUMNS[:-2])
    matches["best_frame_for_group"] = _best(matches, "group")
    matches["best_group_for_frame"] = _best(matches, "frame")

    totals = lexicon_counts.groupby(lexicon_counts["group"].astype(str))["count"].sum()
    return FrameComparison(
        matches=matches[MATCH_COLUMNS],
        lexicon=lexicon,
        frames=frames,
        group_totals={g: int(totals.get(g, 0)) for g in groups},
        documents=len(documents),
        min_association=min_association,
    )


def render_comparison(comparison: FrameComparison) -> str:
    """The gaps as Markdown, for a person reviewing the drafted lexicon."""
    from semantic_sensemaking.report import markdown_table, render_summary

    group_gaps, frame_gaps, links = comparison.group_gaps(), comparison.frame_gaps(), comparison.links()
    unfound = comparison.unfound_groups()
    facts = [
        ("Documents", comparison.documents),
        ("Drafted concepts", len(comparison.lexicon)),
        ("Frames", len(comparison.frames)),
        ("Linked pairs", len(links)),
        ("Concepts no frame carries", len(group_gaps)),
        ("Frames no concept covers", len(frame_gaps)),
        ("Concepts not found in the corpus", len(unfound)),
    ]
    rule = (
        f"A concept and a frame are linked when their association is at least "
        f"{comparison.min_association:g}. Association is the correlation, across documents, of "
        "each one's share of the document: near 1 when they rise and fall together, near 0 when "
        "they are unrelated, negative when one is high where the other is low. A frame spread "
        "evenly over every document goes with no concept in particular. Shared terms are listed "
        "as evidence; they do not link a pair on their own."
    )
    if comparison.documents < FEW_DOCUMENTS:
        rule += (
            f"\n\n**Only {comparison.documents} document(s):** a correlation across so few "
            "documents is noisy, so treat the links as leads and check the shared terms and the "
            "frames' passages."
        )
    sections = [
        ("How to read this", rule),
        ("Frames no drafted concept covers", _frame_gap_text(frame_gaps)),
        ("Drafted concepts no frame carries", markdown_table(group_gaps, floatfmt=".2f")),
        ("Drafted concepts not found in the corpus", "\n".join(f"- {g}" for g in unfound) or "_(none)_"),
        ("Linked pairs", markdown_table(links, floatfmt=".2f")),
    ]
    return render_summary("Drafted lexicon compared with narrative frames", facts, sections)


# ── helpers ─────────────────────────────────────────────────────────────────


def _profiles(counts: pd.DataFrame, documents: list[str], names: list[str]) -> np.ndarray:
    """Documents × names matrix of each name's share of the document's total."""
    table = counts.assign(doc_id=counts["doc_id"].astype(str), group=counts["group"].astype(str))
    pivot = (
        table.pivot_table(index="doc_id", columns="group", values="count", aggfunc="sum", fill_value=0)
        .reindex(index=documents, columns=names, fill_value=0)
        .to_numpy(dtype=float)
    )
    totals = pivot.sum(axis=1, keepdims=True)
    return np.divide(pivot, totals, out=np.zeros_like(pivot), where=totals > 0)


def _correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation between every column of ``a`` and every column of ``b``.

    0 for a column that does not vary across documents (absent, or the same share
    everywhere): it goes with nothing in particular.
    """
    a = a - a.mean(axis=0, keepdims=True)
    b = b - b.mean(axis=0, keepdims=True)
    scale = np.outer(np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0))
    dots = a.T @ b
    return np.divide(dots, scale, out=np.zeros_like(dots), where=scale > 1e-12)


def _best(matches: pd.DataFrame, by: str) -> pd.Series:
    """True on the row with the highest association per ``by`` value (first wins a tie); none when all are 0."""
    best = pd.Series(False, index=matches.index)
    for _, rows in matches.groupby(by, sort=False):
        top = rows["association"].idxmax()
        if rows.at[top, "association"] > 0:
            best[top] = True
    return best


def _normal(term: str) -> str:
    return " ".join(str(term).lower().split())


def _shared(terms, others) -> list[str]:
    """Drafted terms equal to, or a whole-word part of, one of ``others`` (or the reverse)."""
    others = [_normal(o) for o in others if _normal(o)]
    found = []
    for term in dict.fromkeys(_normal(t) for t in terms):
        if term and any(term == o or _contains(o, term) or _contains(term, o) for o in others):
            found.append(term)
    return found


def _contains(longer: str, shorter: str) -> bool:
    return len(shorter) < len(longer) and re.search(rf"(?<!\w){re.escape(shorter)}(?!\w)", longer) is not None


def _split(value) -> tuple[str, ...]:
    """A comma-joined cell from frames.csv as its items."""
    text = _text(value)
    return tuple(part.strip() for part in text.split(",") if part.strip())


def _text(value) -> str:
    return "" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)


def _frame_gap_text(frame_gaps: pd.DataFrame) -> str:
    if frame_gaps.empty:
        return "_(none)_"
    blocks = []
    for _, row in frame_gaps.iterrows():
        lines = [f"### {row['frame']}", ""]
        if row["description"]:
            lines += [row["description"], ""]
        lines.append(f"- **Passages**: {row['passages']}")
        if row["keywords"]:
            lines.append(f"- **Keywords**: {row['keywords']}")
        if row["closest_group"]:
            lines.append(f"- **Closest drafted concept**: {row['closest_group']} ({row['association']:.2f})")
        if row["central_passage"]:
            lines += ["", f"> {row['central_passage']}"]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)
