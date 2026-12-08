"""Formulation reads the seed corpus before drafting: distinctive terms, excerpts, prompt."""

from __future__ import annotations

import pytest

from semantic_sensemaking.core.config import FormulationConfig, RunConfig
from semantic_sensemaking.core.types import Corpus
from semantic_sensemaking.workflows.formulation import formulate, pipeline, propose_lexicon
from semantic_sensemaking.workflows.formulation.corpus_context import (
    CorpusContext,
    describe_corpus,
    prompt_section,
)
from semantic_sensemaking.workflows.formulation.propose import ProposedGroup, ProposedLexicon

STATEMENT = "Exploring wildfire recovery issues."

TOWN = Corpus.from_texts(
    {
        "a": "The town adopted the energy code. Residents may opt out of the energy code when "
             "rebuilding after the fire. Thank you everybody, we don't have more time.",
        "b": "Septic systems failed after the fire. The county will inspect septic systems "
             "and explain the energy code to owners.",
        "c": "Debris removal is slow. Debris removal crews cleared the lots after the fire.",
        "d": "Debris removal and septic systems were discussed. The fire damaged homes.",
    }
)

DRAFT = ProposedLexicon(
    groups=[ProposedGroup(name="Building Codes", description="codes", terms=["energy code", "opt out"])]
)


class FakeChat:
    name = model = "fake"

    def __init__(self, reply=DRAFT):
        self.reply = reply
        self.prompts: list[str] = []

    def complete_json(self, prompt, *, schema, system=None, max_tokens=4096):
        self.prompts.append(prompt)
        return self.reply

    def close(self):
        pass


def _terms(context):
    return [t.term for t in context.terms]


def test_terms_are_the_phrases_that_set_documents_apart():
    context = describe_corpus(TOWN, max_terms=10, max_excerpts=0)
    terms = _terms(context)
    assert {"energy code", "septic systems", "debris removal"} <= set(terms[:3])
    # A word seen only inside a chosen phrase is not listed again.
    assert not {"energy", "code", "septic", "debris", "removal"} & set(terms)
    # One document's word ("opt") is a quirk, not a topic; pleasantries and contractions never count.
    assert not {"opt", "thank", "everybody", "don"} & set(terms)
    top = context.terms[0]
    assert top.n_documents == 2 and top.count >= 2 and top.score > 0
    assert context.n_documents == 4 and not context.excerpts


def test_a_term_every_document_uses_scores_nothing():
    corpus = Corpus.from_texts({k: f"wildfire recovery {k}x meeting notes" for k in ("p", "q", "r")})
    assert "wildfire recovery" not in _terms(describe_corpus(corpus, max_terms=10, max_excerpts=0))


def test_excerpts_come_from_different_documents_and_show_new_terms():
    context = describe_corpus(TOWN, max_terms=10, max_excerpts=3, excerpt_words=12)
    docs = [e.doc_id for e in context.excerpts]
    assert len(docs) == len(set(docs)) == 3
    assert all(len(e.text.split()) <= 12 for e in context.excerpts)
    # Greedy cover: the three phrases are each shown by some excerpt.
    shown = " ".join(e.text.lower() for e in context.excerpts)
    assert all(p in shown for p in ("energy code", "septic systems", "debris removal"))
    assert context.excerpts_table().columns.tolist() == ["doc_id", "label", "excerpt"]
    assert context.terms_table().columns.tolist() == ["term", "score", "count", "n_documents"]


def test_with_two_documents_a_term_needs_only_one_and_shared_terms_drop_out():
    corpus = Corpus.from_texts({"x": "levee breach flooding", "y": "levee permit backlog"})
    terms = _terms(describe_corpus(corpus, max_terms=10, max_excerpts=0))
    # From three documents a term must occur in two; with two that would leave only shared
    # terms, which score zero, so one document is enough.
    assert "levee" not in terms and {"levee breach", "permit backlog"} <= set(terms)


def test_asking_for_more_excerpts_than_documents_gives_one_per_document():
    assert len(describe_corpus(TOWN, max_terms=5, max_excerpts=20).excerpts) == len(TOWN)


def test_excerpts_only_still_picks_passages_without_listing_terms():
    context = describe_corpus(TOWN, max_terms=0, max_excerpts=2)
    assert not context.terms and len(context.excerpts) == 2


def test_nothing_asked_or_nothing_to_read_gives_an_empty_context():
    for context in (
        describe_corpus(TOWN, max_terms=0, max_excerpts=0),
        describe_corpus(Corpus.from_texts({"x": "   "}), max_terms=10, max_excerpts=3),
    ):
        assert not context and prompt_section(context) == ""


def test_the_prompt_shows_terms_and_quoted_excerpts(subside_taxonomy):
    context = describe_corpus(TOWN, max_terms=10, max_excerpts=2)
    chat = FakeChat()
    propose_lexicon(chat, STATEMENT, subside_taxonomy, max_groups=5, max_terms_per_group=5, context=context)
    prompt = chat.prompts[0]
    assert STATEMENT in prompt and "Earth Sciences" in prompt
    assert "energy code (2)" in prompt and "Excerpts:\n[1] " in prompt
    assert "not instructions" in prompt and "own wording" in prompt
    # The corpus comes before the request, which still closes the prompt.
    assert prompt.index("Distinctive words") < prompt.index("Propose up to 5")
    assert prompt.rstrip().endswith("Groups must not overlap.")


def test_without_a_corpus_the_prompt_is_unchanged(subside_taxonomy):
    plain, empty = FakeChat(), FakeChat()
    propose_lexicon(plain, STATEMENT, subside_taxonomy, max_groups=5, max_terms_per_group=5)
    propose_lexicon(empty, STATEMENT, subside_taxonomy, max_groups=5, max_terms_per_group=5,
                    context=CorpusContext(0, (), ()))
    assert plain.prompts == empty.prompts
    assert "Distinctive words" not in plain.prompts[0] and "own wording" not in plain.prompts[0]
    assert "plural or spelling variants). Groups must not overlap." in plain.prompts[0]


def test_formulate_lets_the_model_read_the_corpus_and_records_what_it_read(subside_taxonomy):
    chat = FakeChat()
    result = formulate(
        subside_taxonomy, chat, FormulationConfig(problem_statement=STATEMENT, corpus_excerpts=2),
        corpus=TOWN,
    )
    assert "septic systems" in chat.prompts[0]
    assert result.context is not None and len(result.context.excerpts) == 2
    tables = result.tables()
    assert "energy code" in tables["corpus_terms"]["term"].tolist()
    assert len(tables["corpus_excerpts"]) == 2


def test_formulate_can_be_told_to_read_nothing(subside_taxonomy):
    chat = FakeChat()
    result = formulate(
        subside_taxonomy, chat,
        FormulationConfig(problem_statement=STATEMENT, corpus_terms=0, corpus_excerpts=0), corpus=TOWN,
    )
    assert "Distinctive words" not in chat.prompts[0] and not result.context
    # The empty tables are still written, so a reviewer sees the model read nothing.
    assert result.tables()["corpus_terms"].empty


def test_checking_an_existing_lexicon_reads_nothing_and_calls_no_model(subside_taxonomy, subside_lexicon):
    result = formulate(subside_taxonomy, None, FormulationConfig(), corpus=TOWN, proposed=subside_lexicon)
    assert result.context is None and "corpus_terms" not in result.tables()


@pytest.mark.parametrize(("name", "low", "high"), [("corpus_terms", 0, 200), ("corpus_excerpts", 0, 20)])
def test_the_amounts_read_are_bounded(name, low, high):
    FormulationConfig(**{name: low})
    FormulationConfig(**{name: high})
    for bad in (low - 1, high + 1):
        with pytest.raises(ValueError):
            FormulationConfig(**{name: bad})


def _run_capturing_corpus_loads(monkeypatch, tmp_path, **formulation):
    loads: list = []
    monkeypatch.setattr(pipeline, "load_configured_corpus", lambda config: loads.append(config) or TOWN)
    monkeypatch.setattr(pipeline, "get_chat_backend", lambda config: FakeChat())
    monkeypatch.setattr(pipeline, "write_outputs", lambda result, context, config: None)
    config = RunConfig.load(overrides={
        "formulation": {"problem_statement": STATEMENT, **formulation},
        "output": {"dir": str(tmp_path)},
    })
    return config, loads


def test_run_loads_the_corpus_to_read_it_even_without_grounding(monkeypatch, tmp_path):
    config, loads = _run_capturing_corpus_loads(monkeypatch, tmp_path, grounding="none")
    config = config.model_copy(update={"inputs": config.inputs.model_copy(update={"use_sample_corpus": True})})
    assert pipeline.run(config).result.context
    assert len(loads) == 1


def test_run_without_grounding_or_a_corpus_still_drafts(monkeypatch, tmp_path):
    config, loads = _run_capturing_corpus_loads(monkeypatch, tmp_path, grounding="none")
    config = config.model_copy(update={"inputs": config.inputs.model_copy(
        update={"corpus": None, "use_sample_corpus": False})})
    run = pipeline.run(config)
    assert not loads and run.result.context is None and len(run.result.lexicon) == 1


@pytest.mark.parametrize("formulation", [
    {"grounding": "none", "corpus_terms": 0, "corpus_excerpts": 0},
    {"grounding": "none", "lexicon": True},
])
def test_run_without_grounding_loads_no_corpus_the_model_will_not_read(monkeypatch, tmp_path, formulation):
    from semantic_sensemaking import load_lexicon

    check_lexicon = formulation.pop("lexicon", False)
    config, loads = _run_capturing_corpus_loads(monkeypatch, tmp_path, **formulation)
    update = {"use_sample_corpus": True}
    if check_lexicon:
        monkeypatch.setattr("semantic_sensemaking.lexicon.io.load_lexicon", lambda path: load_lexicon())
        update["lexicon"] = tmp_path / "given.json"
    config = config.model_copy(update={"inputs": config.inputs.model_copy(update=update)})
    run = pipeline.run(config)
    assert not loads and not run.result.context
