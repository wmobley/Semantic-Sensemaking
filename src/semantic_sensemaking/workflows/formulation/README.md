# Problem formulation workflow

**Goal:** help a team turn a problem statement ("How does groundwater policy
interact with coastal subsidence research?") into the two inputs the dictionary
workflow needs — a **lexicon** of concept groups and a **taxonomy** to project
onto — instead of hand-building them in separate notebooks.

This is the inverse of the dictionary workflow: dictionary *reads* a lexicon and
taxonomy; formulation *writes* them. It replaces the SUBSIDE setup and backbone
notebooks that produced `keyword_groups_*.json` and `science_backbone.json`.

```bash
semantic-sensemaking formulation --config configs/formulation-example.yaml --corpus path/to/seed_docs
# offline, no chat model: check an existing lexicon against a corpus
semantic-sensemaking formulation --sample-corpus --lexicon my_lexicon.csv
```

## Pipeline

| Step | What it does | Code |
|---|---|---|
| Read the corpus | The seed corpus's most distinctive words and phrases (TF-IDF summed over documents; words every document uses score zero, and a term must occur in two documents once there are three) and a few excerpts, each from another document, chosen to show those terms | `corpus_context.describe_corpus` |
| Propose groups | Chat model drafts concept groups and their terms for `formulation.problem_statement`, as structured output, with the backbone's domain names and what it read of the corpus as context. Skipped when `inputs.lexicon` is given — the existing lexicon is checked instead | `propose.propose_lexicon` → `ChatBackend.complete_json` |
| Ground | Keep terms that occur at least `min_term_count` times in the seed corpus (`grounding: keyword`), or that also match a passage by meaning (`grounding: semantic`). Groups left with fewer than `min_terms_per_group` terms are dropped | `grounding.py` → `lexicon.TermMatcher` |
| Choose backbone | A built-in or supplied taxonomy | `taxonomy.load_taxonomy` |
| Check coverage | Map surviving groups onto the backbone; groups that land in `Uncategorized` are flagged | `taxonomy.map_lexicon_to_taxonomy` |
| Propose domains | Optional (`propose_domains: true`): the chat model suggests new domains for uncovered groups, which are added to the draft taxonomy | `propose.propose_domains` |
| Write | Schema-valid draft files for human review | `lexicon.save_lexicon`, `taxonomy.save_taxonomy` |

## Outputs

| File | Contents |
|---|---|
| `lexicon_draft.json`, `lexicon_draft.csv` | The grounded lexicon — edit either, then pass it to the dictionary workflow with `--lexicon` |
| `taxonomy_draft.json` | The backbone plus any proposed domains — pass with `--taxonomy` |
| `proposed_groups.csv` | The model's draft before grounding |
| `term_grounding.csv` | Every proposed term: keyword count, documents containing it, best passage similarity (semantic only), kept or not |
| `corpus_terms.csv`, `corpus_excerpts.csv` | What the model read of the corpus before drafting. Written whenever it drafted with a corpus, so they are empty when both settings are 0; absent when there was no corpus or an existing lexicon was checked |
| `group_coverage.csv` | Per group: terms proposed vs kept, primary domain, and `needs_review` (dropped or uncovered) |
| `summary.md`, `manifest.json`, `resolved_config.yaml` | Run record, including the problem statement |

## Configuration

`RunConfig.formulation`: `problem_statement`, `max_groups`, `max_terms_per_group`,
`grounding` (`keyword` | `semantic` | `none`), `min_term_count`,
`min_terms_per_group`, `corpus_terms` (default 60, up to 200) and `corpus_excerpts`
(default 6, up to 20; about 120 words each) for how much of the corpus the model
reads before drafting, 0 for none, `propose_domains`, `lexicon_name`. When drafting,
the corpus is loaded whenever one is given, even with `grounding: none` (so a corpus
that fails to load now fails that run), and `--sample-corpus` counts as given: a
demo run with it drafts from the synthetic sample text. Set both to 0 to draft from
the problem statement alone, as before. `chat` is required to
draft groups or propose domains; `embedding` is needed for semantic grounding or
`scoring.mapping_method: embedding`. Matching and mapping reuse the `scoring`
section, so grounding counts terms exactly the way the dictionary workflow will.

## Limits

- The model reads only a summary of the corpus (its distinctive terms and a few
  excerpts), not every document, so a topic few documents share can still be
  missing from the draft. Each document counts the same in the term scores, whatever
  its length, so in a corpus that mixes long transcripts with short notes the short
  ones weigh more per word; the prompt shows how many documents use each term. Grounding then confirms that a term occurs in the corpus;
  it cannot tell whether a term is *missing*. Run the narrative workflow to find gaps.
- Because the draft follows the corpus, comparing it with narrative frames found
  in the same corpus (`compare_frames`) shows more agreement and fewer gaps than a
  draft from the problem statement alone would. Set `corpus_terms: 0` and
  `corpus_excerpts: 0` for that sharper contrast.
- A small seed corpus will drop real but rare terms. Lower `min_term_count`,
  use `grounding: semantic`, or set `grounding: none` and review by hand.
- Model drafts vary between runs; the manifest records the model and settings,
  not a seed.
