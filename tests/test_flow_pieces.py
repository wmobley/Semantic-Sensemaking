"""The pieces as registered for DYNAMO flows."""

import json
import os
from typing import get_args

import pytest

from semantic_sensemaking.core.config import (
    BackendConfig,
    CorpusConfig,
    FormulationConfig,
    MatchMode,
    NarrativeConfig,
    ScoringConfig,
)
from semantic_sensemaking.pieces import flow_catalog
from semantic_sensemaking.pieces.entrypoints import PIECES

# Pieces whose code is in a commit they can be pinned to; only these have a source.
RELEASED = sorted(filter(flow_catalog.released, flow_catalog.PIECES))
UNRELEASED = sorted(set(flow_catalog.PIECES) - set(RELEASED))


@pytest.fixture
def pin_unreleased(monkeypatch):
    """Give every unreleased piece a stand-in pin, for tests of its registration row."""
    for slug in UNRELEASED:
        monkeypatch.setitem(flow_catalog.PINS, slug, ("e" * 40, "f" * 64))


@pytest.mark.parametrize("slug", RELEASED)
def test_each_piece_has_a_source_that_compiles_and_names_a_library_piece(slug):
    piece = flow_catalog.PIECES[slug][0]
    assert piece in PIECES
    source = flow_catalog.source(slug)
    compile(source, slug, "exec")
    assert flow_catalog.REF in source and flow_catalog.ARCHIVE_SHA256 in source
    assert "--require-hashes" in source and "--no-deps" in source
    assert len(source.encode()) < 64_000


@pytest.mark.parametrize("slug", RELEASED)
def test_each_registration_numbers_its_inputs_and_outputs_from_zero(slug):
    row = flow_catalog.registration(slug)
    for role in ("input", "output"):
        positions = [c["position"] for c in row["contracts"]["data"] if c["role"] == role]
        assert positions == list(range(len(positions))) and positions
    runtime = row["runtime_json"]
    assert runtime["env_from_args"]["OUTPUT_URI"] == "output_uri"
    assert runtime["parameters_schema_json"]["required"] == ["output_uri", *flow_catalog.REQUIRED.get(slug, ())]
    json.dumps(row)


def test_every_locked_dependency_is_pinned_with_a_hash():
    lines = [line for line in flow_catalog.LOCK.splitlines() if line.strip()]
    assert lines and all("==" in line and "--hash=sha256:" in line for line in lines)


def test_a_piece_refuses_to_run_with_an_input_left_unlinked():
    scope: dict = {}
    exec(compile(flow_catalog.source("map-and-project"), "piece", "exec"), scope)
    with pytest.raises(ValueError, match="LEXICON_URI"):
        scope["transform"]({"SOURCE_0": "term_counts.csv", "OUTPUT_URI": "out"})


@pytest.mark.parametrize("slug", sorted(flow_catalog.SECRETS))
def test_a_piece_that_calls_a_model_server_declares_the_credential_not_settings(slug, pin_unreleased):
    runtime = flow_catalog.registration(slug)["runtime_json"]
    settings = set(runtime["parameters_schema_json"]["properties"])
    filled = set(runtime["secrets"][0]["env"])
    # Nothing a credential fills can also be a setting or a run argument.
    assert not {name.upper() for name in settings} & filled
    assert not set(runtime["env_from_args"]) & filled
    assert {"model_api_key", "chat_base_url", "embedding_base_url"}.isdisjoint(settings)
    assert runtime["sends_data_to"] and flow_catalog.registration(slug)["id"].endswith(f"-r{flow_catalog.REVISION[slug]}")


def test_a_piece_that_calls_no_model_server_declares_no_credential():
    runtime = flow_catalog.registration("score-lexicon")["runtime_json"]
    assert "secrets" not in runtime and "sends_data_to" not in runtime
    assert flow_catalog.registration("score-lexicon")["id"].endswith("-r2")


@pytest.mark.parametrize("slug", RELEASED)
def test_each_committed_source_file_matches_the_template(slug):
    """DYNAMO registers a piece from its committed file on GitHub, so the file must be
    exactly what source(slug) produces. If this fails, run
    ``python -m semantic_sensemaking.pieces.flow_catalog --write-sources``."""
    with open(flow_catalog.source_path(slug), encoding="utf-8") as handle:
        committed = handle.read()
    assert committed == flow_catalog.source(slug)
    assert "def transform(inputs):" in committed
    assert len(committed.encode()) < 64_000


# ── settings: titles, types, choices, defaults and bounds ───────────────────

# Settings need no pin, so they are checked for every piece, released or not.
SLUGS = sorted(flow_catalog.PIECES)


def _properties(slug):
    return flow_catalog.parameters_schema(slug)["properties"]


def _all_settings():
    return [(slug, name, spec) for slug in SLUGS for name, spec in _properties(slug).items()]


def _field(model, name):
    return model.model_fields[name]


def _literal(model, name):
    return list(get_args(_field(model, name).annotation))


def _bound(model, name, kind):
    return next((getattr(m, kind) for m in _field(model, name).metadata if hasattr(m, kind)), None)


# setting -> (the library's allowed values, its default), read from the config models
CHOICES = {
    "match_mode": ([m.value for m in MatchMode], ScoringConfig.model_fields["match_mode"].default.value),
    # the credential-free piece offers the methods that compare words; 'embedding' is its own piece
    "mapping_method": (
        [m for m in _literal(ScoringConfig, "mapping_method") if m != "embedding"],
        _field(ScoringConfig, "mapping_method").default,
    ),
    "unmapped_groups": (_literal(ScoringConfig, "unmapped_groups"), _field(ScoringConfig, "unmapped_groups").default),
    "grounding": (_literal(FormulationConfig, "grounding"), _field(FormulationConfig, "grounding").default),
}
# setting -> (config model, field); the integer settings the library bounds
INTEGERS = {
    "max_files": (CorpusConfig, "max_files"), "min_chars": (CorpusConfig, "min_chars"),
    "max_frames": (NarrativeConfig, "max_frames"), "segment_words": (NarrativeConfig, "segment_words"),
    "corpus_terms": (FormulationConfig, "corpus_terms"), "corpus_excerpts": (FormulationConfig, "corpus_excerpts"),
}
# Backend kinds a piece can use: the library's kinds that give embeddings or chat, none being "not set".
EMBEDDING_KINDS = {"openai_compatible", "huggingface_local", "hashing"}
CHAT_KINDS = {"openai_compatible", "anthropic"}


@pytest.mark.parametrize(("slug", "name", "spec"), _all_settings())
def test_every_setting_has_a_title_a_description_and_a_type(slug, name, spec):
    assert spec["title"].strip() and spec["description"].strip()
    assert spec["title"][0].isupper() and name not in spec["title"]
    assert spec["type"] in {"string", "integer", "number", "boolean"}


@pytest.mark.parametrize(("slug", "name", "spec"), _all_settings())
def test_every_choice_is_explained_and_the_default_is_one_of_them(slug, name, spec):
    choices = spec.get("oneOf", [])
    for choice in choices:
        assert choice["title"].strip() and choice["description"].strip()
        assert "const" in choice
    if choices and "default" in spec:
        assert spec["default"] in [c["const"] for c in choices]


@pytest.mark.parametrize("name", sorted(CHOICES))
def test_choices_and_defaults_are_the_librarys(name):
    allowed, default = CHOICES[name]
    spec = flow_catalog.SETTINGS[name]
    assert [c["const"] for c in spec["oneOf"]] == allowed
    assert spec["default"] == default


@pytest.mark.parametrize("name", sorted(INTEGERS))
def test_counts_are_integers_with_the_librarys_default_and_bounds(name):
    model, field = INTEGERS[name]
    spec = flow_catalog.SETTINGS[name]
    assert spec["type"] == "integer" and isinstance(spec["default"], int)
    assert spec["default"] == _field(model, field).default
    assert spec.get("minimum") == _bound(model, field, "ge")
    assert spec.get("maximum") == _bound(model, field, "le")


def test_backend_kinds_are_kinds_the_library_has_and_the_factory_accepts():
    kinds = set(get_args(BackendConfig.model_fields["kind"].annotation))
    for name, expected in (("embedding_kind", EMBEDDING_KINDS), ("chat_kind", CHAT_KINDS)):
        offered = {c["const"] for c in flow_catalog.SETTINGS[name]["oneOf"]}
        assert offered == expected and offered <= kinds
        # Unset means kind "none", which is the library's default, so no default is stated.
        assert "default" not in flow_catalog.SETTINGS[name]
    assert BackendConfig.model_fields["kind"].default == "none"


def test_model_names_have_no_default_because_the_library_has_none():
    assert BackendConfig.model_fields["model"].default is None
    for name in ("embedding_model", "chat_model"):
        assert "default" not in flow_catalog.SETTINGS[name]


def test_advanced_settings_are_the_rarely_changed_ones():
    advanced = {n for n, spec in flow_catalog.SETTINGS.items() if spec.get("x-advanced")}
    assert advanced == {
        "output_uri", "unmapped_groups", "max_files", "min_chars", "segment_words",
        "embedding_kind", "embedding_model", "chat_kind", "chat_model", "corpus_terms", "corpus_excerpts",
    }


def test_a_setting_two_pieces_share_is_identical_in_both():
    seen: dict[str, dict] = {}
    for _, name, spec in _all_settings():
        assert seen.setdefault(name, spec) == spec
    users = {name: [slug for slug in SLUGS if name in _properties(slug)] for name in seen}
    assert len(users["match_mode"]) == 2 and len(users["chat_kind"]) == 2 and len(users["output_uri"]) == len(SLUGS)


@pytest.mark.parametrize("slug", SLUGS)
def test_each_piece_takes_only_settings_that_are_defined(slug):
    assert set(flow_catalog.PIECES[slug][5]) <= set(flow_catalog.SETTINGS)
    assert set(_properties(slug)) == set(flow_catalog.PIECES[slug][5])


@pytest.mark.parametrize("slug", SLUGS)
def test_each_setting_reaches_the_piece_as_its_upper_case_name(slug, pin_unreleased):
    runtime = flow_catalog.registration(slug)["runtime_json"]
    assert runtime["parameters_schema_json"] == flow_catalog.parameters_schema(slug)
    assert {n for n in runtime["env_from_args"] if n != "TAPIS_TOKEN"} == {n.upper() for n in _properties(slug)}


def test_every_piece_has_a_revision_and_only_the_new_piece_is_on_its_first():
    assert set(flow_catalog.REVISION) == set(flow_catalog.PIECES)
    assert [s for s, r in flow_catalog.REVISION.items() if r == 1] == ["map-and-project-embedding", "compare-frames"]


@pytest.mark.parametrize("name", ["embedding_kind", "chat_kind"])
def test_the_model_server_choice_is_titled_tejas_and_keeps_the_value_the_code_reads(name):
    choice = next(c for c in flow_catalog.SETTINGS[name]["oneOf"] if c["const"] == "openai_compatible")
    assert choice["title"] == "Tejas"
    assert "model_server" in choice["description"] and "OpenAI-compatible" in choice["description"]


# ── the pieces that call an embedding model ─────────────────────────────────

KEYWORD_ONLY = ["ingest-corpus", "score-lexicon", "map-and-project", "render-report", "render-frames-report"]


def _secret_env(slug):
    return flow_catalog.registration(slug)["runtime_json"]["secrets"][0]["env"]


@pytest.mark.parametrize("slug", KEYWORD_ONLY)
def test_a_piece_that_only_counts_or_maps_by_words_declares_no_credential(slug):
    runtime = flow_catalog.registration(slug)["runtime_json"]
    assert "secrets" not in runtime and "sends_data_to" not in runtime


def test_map_and_project_no_longer_offers_embedding_and_cannot_be_asked_for_it():
    props = _properties("map-and-project")
    assert [c["const"] for c in props["mapping_method"]["oneOf"]] == ["legacy", "subdiscipline_aware"]
    assert not {"embedding_kind", "embedding_model"} & set(props)
    assert "FIXED" not in flow_catalog.source("map-and-project") and "_FIXED" not in flow_catalog.source("map-and-project")


def test_the_embedding_piece_has_the_same_contract_as_map_and_project_and_fixes_the_method():
    plain = flow_catalog.registration("map-and-project")
    embed = flow_catalog.registration("map-and-project-embedding")
    assert embed["contracts"] == plain["contracts"]
    props = _properties("map-and-project-embedding")
    assert set(props) == {"output_uri", "taxonomy_uri", "unmapped_groups", "embedding_kind", "embedding_model"}
    assert "mapping_method" not in props
    assert flow_catalog.FIXED["map-and-project-embedding"] == {"MAPPING_METHOD": "embedding"}
    assert "given.update(_FIXED)" in flow_catalog.source("map-and-project-embedding")
    assert embed["id"].endswith("-r1")


def test_the_embedding_piece_declares_the_model_server_credential_and_what_it_sends():
    row = flow_catalog.registration("map-and-project-embedding")["runtime_json"]
    assert row["secrets"][0]["name"] == "model_server"
    assert row["secrets"][0]["env"] == {"MODEL_API_KEY": "api_key", "EMBEDDING_BASE_URL": "embedding_base_url"}
    sent = row["sends_data_to"][0]["what"]
    assert "group names and terms" in sent and "domain and subdiscipline names" in sent


def test_the_fixed_method_reaches_the_library_function(monkeypatch):
    seen = {}
    scope: dict = {}
    exec(compile(flow_catalog.source("map-and-project-embedding"), "piece", "exec"), scope)
    scope["_load_library"] = lambda: None

    def fake(piece, given):
        seen.update(piece=piece, given=given)
        return json.dumps({"domain_weights_uri": "a", "domain_assignment_uri": "b", "taxonomy_uri": "c"})

    import semantic_sensemaking.pieces as pieces
    monkeypatch.setattr(pieces, "run_piece", fake)
    scope["transform"]({"SOURCE_0": "t.csv", "SOURCE_1": "l.json", "OUTPUT_URI": "out", "MAPPING_METHOD": "legacy"})
    assert seen["piece"] == "map_and_project" and seen["given"]["MAPPING_METHOD"] == "embedding"


def test_draft_lexicon_can_build_an_embedding_backend_for_semantic_grounding(pin_unreleased):
    props = _properties("draft-lexicon")
    assert {"embedding_kind", "embedding_model"} <= set(props)
    assert _secret_env("draft-lexicon")["EMBEDDING_BASE_URL"] == "embedding_base_url"
    assert "cannot" not in json.dumps(props["grounding"]) and "stops with an error" not in json.dumps(props["grounding"])
    semantic = next(c for c in props["grounding"]["oneOf"] if c["const"] == "semantic")
    assert "model_server" in semantic["description"]
    assert "embedding_base_url" in semantic["description"]
    # Only keyword grounding can run without the embedding address; the pieces that
    # always embed keep it required.
    assert flow_catalog.SECRETS["draft-lexicon"][0]["optional"] == ["embedding_base_url"]
    assert "optional" not in flow_catalog.SECRETS["discover-frames"][0]
    assert "optional" not in flow_catalog.SECRETS["map-and-project-embedding"][0]
    assert flow_catalog.REVISION["draft-lexicon"] == 5
    assert flow_catalog.registration("draft-lexicon")["id"].endswith("-r5")
    sent = flow_catalog.registration("draft-lexicon")["runtime_json"]["sends_data_to"][0]["what"]
    assert "semantic grounding" in sent and "passages" in sent


def test_draft_lexicon_says_the_model_reads_the_documents_and_how_much():
    props = _properties("draft-lexicon")
    assert {"corpus_terms", "corpus_excerpts"} <= set(props)
    assert props["corpus_terms"]["default"] == FormulationConfig().corpus_terms
    assert props["corpus_excerpts"]["default"] == FormulationConfig().corpus_excerpts
    assert all("0 shows none" in props[n]["description"] for n in ("corpus_terms", "corpus_excerpts"))
    sent = flow_catalog.SENDS_DATA_TO["draft-lexicon"][0]["what"]
    assert "distinctive words and phrases" in sent and "short passages" in sent
    # Only drafting reads the corpus this way.
    assert [s for s in SLUGS if "corpus_terms" in _properties(s)] == ["draft-lexicon"]


def test_draft_lexicon_requires_its_question_and_a_chat_model():
    # Without them formulate() refuses mid-run; declared, the run is refused before it starts.
    schema = flow_catalog.parameters_schema("draft-lexicon")
    assert schema["required"] == ["output_uri", "problem_statement", "chat_kind"]
    assert set(schema["required"]) <= set(schema["properties"])
    for slug in RELEASED:
        if slug != "draft-lexicon":
            required = flow_catalog.registration(slug)["runtime_json"]["parameters_schema_json"]["required"]
            assert required == ["output_uri"], slug



def _ingest_transform(monkeypatch, result):
    scope: dict = {}
    exec(compile(flow_catalog.source("ingest-corpus"), "piece", "exec"), scope)
    scope["_load_library"] = lambda: None
    import semantic_sensemaking.pieces as pieces
    monkeypatch.setattr(pieces, "run_piece", lambda piece, given: json.dumps(result))
    return scope["transform"]


def test_ingest_fails_when_it_keeps_no_documents(monkeypatch):
    # A run that read nothing must not be reported as completed with an empty report.
    transform = _ingest_transform(monkeypatch, {"corpus_uri": "c.json", "documents": 0, "skipped_files": 3})
    with pytest.raises(RuntimeError) as caught:
        transform({"SOURCE_0": "docs/", "OUTPUT_URI": "out", "MIN_CHARS": "200"})
    message = str(caught.value)
    assert "no documents were kept" in message and "3 skipped" in message
    assert "200 characters" in message and "skipped_files.csv" in message


def test_ingest_passes_when_it_keeps_documents(monkeypatch):
    transform = _ingest_transform(monkeypatch, {"corpus_uri": "c.json", "documents": 2, "skipped_files": 1})
    assert transform({"SOURCE_0": "docs/", "OUTPUT_URI": "out"}) == {"svo_flow": {"outputs": {"0": "c.json"}}}


def test_only_ingest_carries_the_found_nothing_check():
    for slug in RELEASED:
        has = "no documents were kept" in flow_catalog.source(slug)
        assert has == (slug in flow_catalog.MUST_FIND), slug


# ── compare lexicon with frames ─────────────────────────────────────────────


@pytest.mark.parametrize("slug", ["compare-frames", "draft-lexicon"])
def test_an_unreleased_piece_has_no_source_and_cannot_be_registered(slug):
    assert slug in UNRELEASED and flow_catalog.PINS[slug] is None
    for build in (flow_catalog.source, flow_catalog.registration, flow_catalog.piece_id):
        with pytest.raises(LookupError, match="no released commit"):
            build(slug)
    assert not os.path.exists(flow_catalog.source_path(slug))


def test_a_pinned_piece_runs_its_own_commit_and_leaves_the_others_alone(monkeypatch):
    ref, digest = "a" * 40, "b" * 64
    monkeypatch.setitem(flow_catalog.PINS, "compare-frames", (ref, digest))
    source = flow_catalog.source("compare-frames")
    assert ref in source and digest in source and flow_catalog.REF not in source
    row = flow_catalog.registration("compare-frames")
    assert row["id"].endswith("sensemaking-compare-frames-aaaaaaa-r1") and row["version"] == "aaaaaaa"
    assert flow_catalog.REF in flow_catalog.source("score-lexicon")
    assert flow_catalog.piece_id("score-lexicon").endswith(f"-{flow_catalog.SHORT}-r2")


def test_compare_frames_declares_its_inputs_outputs_and_calls_no_model(monkeypatch):
    monkeypatch.setitem(flow_catalog.PINS, "compare-frames", ("a" * 40, "b" * 64))
    row = flow_catalog.registration("compare-frames")
    data = row["contracts"]["data"]
    short = [(c["role"], c["position"], c["standard_variable_uri"].rsplit("/", 1)[-1], c["format"]) for c in data]
    assert short == [
        ("input", 0, "lexicon__term_set", "json"),
        ("input", 1, "document_lexicon_group__term_count", "csv"),
        ("input", 2, "document_collection_narrative_frame__description", "csv"),
        ("input", 3, "document_lexicon_group__term_count", "csv"),
        ("output", 0, "lexicon_group_narrative_frame__association", "csv"),
        ("output", 1, "document_collection__sensemaking_report", "md"),
    ]
    runtime = row["runtime_json"]
    assert "secrets" not in runtime and "sends_data_to" not in runtime
    props = runtime["parameters_schema_json"]["properties"]
    assert set(props) == {"output_uri", "min_association"}
    assert runtime["parameters_schema_json"]["required"] == ["output_uri"]


def test_min_association_is_the_librarys_default_and_bounds():
    from semantic_sensemaking.workflows.narrative.compare import DEFAULT_MIN_ASSOCIATION

    spec = flow_catalog.SETTINGS["min_association"]
    assert spec["type"] == "number" and spec["default"] == DEFAULT_MIN_ASSOCIATION
    assert (spec["minimum"], spec["maximum"]) == (0, 1)
    assert spec["title"][0].isupper() and spec["description"].strip()


def test_compare_frames_maps_each_linked_input_to_the_librarys_name(monkeypatch):
    monkeypatch.setitem(flow_catalog.PINS, "compare-frames", ("a" * 40, "b" * 64))
    seen = {}
    scope: dict = {}
    exec(compile(flow_catalog.source("compare-frames"), "piece", "exec"), scope)
    scope["_load_library"] = lambda: None

    def fake(piece, given):
        seen.update(piece=piece, given=given)
        return json.dumps({"concept_frame_match_uri": "m.csv", "comparison_report_uri": "r.md"})

    import semantic_sensemaking.pieces as pieces
    monkeypatch.setattr(pieces, "run_piece", fake)
    result = scope["transform"]({"SOURCE_0": "l.json", "SOURCE_1": "t.csv", "SOURCE_2": "f.csv",
                                 "SOURCE_3": "fc.csv", "OUTPUT_URI": "out"})
    assert seen["piece"] == "compare_frames"
    assert {k: seen["given"][k] for k in ("LEXICON_URI", "TERM_COUNTS_URI", "FRAMES_URI", "FRAME_COUNTS_URI")} == {
        "LEXICON_URI": "l.json", "TERM_COUNTS_URI": "t.csv", "FRAMES_URI": "f.csv", "FRAME_COUNTS_URI": "fc.csv"}
    assert result == {"svo_flow": {"outputs": {"0": "m.csv", "1": "r.md"}}}


def test_a_piece_can_be_tried_from_a_fork_without_changing_the_others(monkeypatch):
    ref, digest = "c" * 40, "d" * 64
    monkeypatch.setitem(flow_catalog.PINS, "compare-frames", (ref, digest, "wmobley/Semantic-Sensemaking"))
    source = flow_catalog.source("compare-frames")
    assert '"https://github.com/wmobley/Semantic-Sensemaking/archive/"' in source
    assert "helpfultangent" not in source.split('"""', 2)[2]
    assert "github.com/helpfultangent/Semantic-Sensemaking/archive/" in flow_catalog.source("score-lexicon")
    for bad in (("c" * 40, digest, "evil.example/x/y"), ("c" * 40, digest, "someone/Other"),
                ("main", digest), ("c" * 40, "short")):
        monkeypatch.setitem(flow_catalog.PINS, "compare-frames", bad)
        with pytest.raises(ValueError):
            flow_catalog.source("compare-frames")
