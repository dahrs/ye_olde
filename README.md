# ye_olde
A language translator using highly modern tools where the focus is on old and ancient languages.

Translates `(sentence, lang_code, year) → (sentence, lang_code, year)` — between any two points in a language's own history — using retrieval over a corpus partitioned by `(lang_code, year)`, not fine-tuning. Full design: [docs/diachronic-translation-pipeline-plan.md](docs/diachronic-translation-pipeline-plan.md).

## Status

Translation pipeline (`src/ye_olde/`): `resolver/`, `retrieval/`, `classify/`, `fallback/`,
`generation/`, and `translate()` itself are all implemented — see `api.py`'s own docstring for the
one real limitation: `fallback` only has data behind its *native* rung (loan/constructed-compound
resolution raise `NotImplementedError`, §3a relational data isn't ingested yet), so a token with no
native attested form falls through to `anachronism-passthrough` rather than a genuine loanword
resolution.
Search API (`search_api/`): deployed and serving real data — `/lookup` and `/search` both work
against three indexed language-code pairs now: `enm_eng` (*Sir Gawayne and the Green Knight*, enm
1400 ↔ eng 1999, 557 aligned pairs — see the note below on why this isn't 704 anymore), `ang_eng`
(*Beowulf*'s two modern translations + *The Old English Physiologus*'s two, 1,164 pairs, merged
into one shard since both works share the same `ang`/`eng` codes), and `eng_eng` (the four
works' own `eng`↔`eng` modernization-vs-modernization pairs, 1,256 pairs). Both endpoints also
serve `classify/`'s UD tags (`upos`/`ner`) for tag-aware matching. `/attest` has no data yet
(spec §3a — community contributions aren't ingested yet). See spec §13e for the current state of
each endpoint, and §7 for the next build-order step.

**`translate()` has now been run against real `ang` data for the first time** (previously only
`enm`/`eng` had ever been exercised end-to-end) — see spec §9's newly-added open-decision entry
for a real, reproducible gap it surfaced: `fallback.resolve` can end up preferring a *fuzzy*
`/lookup` match that happens to carry a word-alignment span over an *exact* match that doesn't,
because a result with no `highlighted_span` is skipped outright regardless of how confident the
exact match itself was.
Since 2026-12-26, `resolve` ranks exact spellings first and rejects a fuzzy match whose lemma is
known and differs from the query's; an exact match with no span still can't supply a form.
Between two different languages (`lat`→`eng`), a word with no attestation is marked `unattested`
and translated freely by the generation step instead of being left in the source language: a
stopgap while the pipeline is tested end to end (see the plan doc's §9 retest entry).

Tests write logs to a throwaway directory (`tests/conftest.py` sets `YE_OLDE_LOG_DIR`;
`search_api` uses `SEARCH_API_LOG_DIR`), so `logs/` only holds real runs.

**Sir Gawayne's pair count dropped from the original 704 to 557** — not a regression introduced by
indexing, but something that had already happened in the committed `data/processed/` bitext file
(commit `b54e32a`) before this round of indexing/pushing ever ran: the project tried several
alignment re-runs for this work (`eval/reports/.../run1-imperfect-vs-run2.md` and friends — run1
704 pairs via the Claude API, run2 752, run3 877 via the Claude CLI backend, run4 557 via Gemini),
and the committed file is run4's output. Production had simply never been re-pushed since the
original run1 build until now, so today's push also brought Sir Gawayne's *own* served data back
in sync with what's actually been committed, not just added the two new pairs.

## Project layout

```
src/ye_olde/
├── api.py          # translate() — the public entrypoint (spec §1)
├── config.py       # settings: embedding model, generation LLM, Search API URL
├── resolver/       # (lang_code, year) -> adaptive temporal-decay rate λ (§2, §9)
├── classify/       # name vs. common-word vs. anachronism token classification (§2)
├── retrieval/      # thin HTTP client for the Search API (§10) + λ-based temporal rerank
├── fallback/       # native -> loan -> constructed -> temporal-loan chain (§2, §3a)
├── generation/      # grounded LLM generation + self-check (§2)
├── ingest/         # corpus ingestion into the queryable index (§3a, §5, §6)
└── schema/         # JSON Schema for community contributions (§3b)

search_api/         # standalone service (spec §10) — deployed to Google Cloud Run,
                     # separately from the pipeline above; see search_api/README.md
contributions/      # community-submitted JSON entries (§3b), validated by CI on PR
data/               # corpora/index artifacts (raw/processed/index); data/bible, data/perseus_sections, data/splits, data/training are gitignored
scripts/            # CLI entrypoints (ingestion runner, translate demo)
eval/               # manual evaluation: alignment benchmarks, translation scoring (eval/README.md)
training/           # cloud fine-tuning script and Kaggle notebook (training/README.md)
tests/              # unit/ and integration/
```

## Setup

```
uv sync
cp .env.example .env   # fill in EMBEDDING_MODEL / LITELLM_MODEL / SEARCH_API_URL
```

## Switching between multiple LLM backends

`LITELLM_API_KEY` is the credential for whatever `LITELLM_MODEL` is currently set to (the
default backend). A second, independent `AWS_BEARER_TOKEN_BEDROCK` can also be set in `.env` at
the same time, without disturbing `LITELLM_API_KEY` — this lets both a Claude key and an AWS
Bedrock key stay configured at once, switched between purely by which provider the model string
resolves to. Bedrock's Mantle endpoint is how OpenAI's own frontier models (GPT-6 Sol/Luna/Astra,
GPT-5.6, ...) are served on AWS — `AWS_BEARER_TOKEN_BEDROCK` is AWS's own long-term Bedrock API
key (a bearer token), not the classic `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY` SigV4 pair:

```
LITELLM_MODEL=anthropic/claude-sonnet-5    # uses LITELLM_API_KEY
LITELLM_API_KEY=sk-ant-...
AWS_BEARER_TOKEN_BEDROCK=ABSK...           # used automatically once LITELLM_MODEL (or --model) is bedrock_mantle/openai.<model>
```

No `.env` edit is needed to switch — either change `LITELLM_MODEL` to
`bedrock_mantle/openai.gpt-6-sol` (or another Mantle-hosted model), or pass
`--model bedrock_mantle/openai.gpt-6-sol` on a one-off `scripts/*.py` call, and
`ye_olde.common.llm_client._resolve_api_key` picks `AWS_BEARER_TOKEN_BEDROCK` automatically.
Unlike the "openai" provider name (ambiguous with a local llama-server's own OpenAI-compatible
masquerade — see below), litellm's "bedrock_mantle" provider only ever means the real AWS-hosted
endpoint, so no loopback/local disambiguation is needed for it.

**Before this will actually work**, the AWS account also needs "model access" explicitly granted
for the target model in the Bedrock console (per-model, per-region) — a valid API key alone
doesn't grant that; an `AccessDenied`-style error on first use almost always means this step, not
the key, is missing.

## Using Google's Gemini API

A third, independent credential, alongside the hosted Anthropic key and Bedrock's: litellm's
"gemini" provider talks to Google's own hosted API directly (not Vertex AI — no GCP project/service
account involved). `GEMINI_API_KEY` sits in `.env` next to `LITELLM_API_KEY`/
`AWS_BEARER_TOKEN_BEDROCK`, and `ye_olde.common.llm_client._resolve_api_key` picks it automatically
once `LITELLM_MODEL` (or a `--model` override) resolves to the `gemini/` provider — no other `.env`
edit needed to switch:

```
LITELLM_MODEL=gemini/gemini-3.8-flash
GEMINI_API_KEY=...                       # from aistudio.google.com/apikey, not a Vertex AI service account
```

Use the full model name, same reasoning as the Claude CLI backend above — litellm resolves
`gemini/<anything>` to provider "gemini" without validating the model name against Google's actual
catalog, so a typo'd or since-renamed model surfaces as a runtime error on first call, not at
startup.

## Using your Claude Code subscription instead of an API key

A third, independent backend, alongside a hosted API key and Bedrock:
`ye_olde.common.claude_cli_client.complete_via_claude_cli` shells out to the real `claude` CLI's
`-p`/print mode instead of `litellm.completion` — see that module's docstring for exactly how and
why. It's a standalone function any script can import and call directly; `LITELLM_MODEL=
claude_code_cli/<alias-or-full-name>` is just `ye_olde.common.llm_client`'s own convention for
routing `call_llm_json` to it. The practical effect: if you're logged into Claude Code
(`claude login`) with a Pro/Max subscription and don't set `ANTHROPIC_API_KEY`, calls draw on that
subscription instead of a separate pay-per-token key — useful for a contributor's own
small/dev-scale runs, since it needs no key of its own to get started.

```
LITELLM_MODEL=claude_code_cli/claude-sonnet-5   # no LITELLM_API_KEY needed — uses `claude login`'s session
```

Use a full model name (`claude-sonnet-5`, `claude-opus-5-5`, ...), not a bare alias like `sonnet`
or `opus` — the CLI accepts both (`claude -p --model <alias-or-full-name>`), but an alias tracks
whatever Claude Code currently calls "sonnet," which can silently point at a different model later;
a full name pins it exactly, the same guarantee `anthropic/claude-sonnet-5` gives the hosted-API
backend. Newer models can require a newer CLI: if every call fails with "does not support this
model", run `claude update`. `complete_via_claude_cli`'s own default (used only if `LITELLM_MODEL` is the bare
`claude_code_cli/` prefix with nothing after it) is `claude-sonnet-5` for the same reason.

This is a genuine tradeoff, not a strictly-better option — see `claude_cli_client.py`'s docstring
for the full list, but the headline one: it draws on the *same* usage quota as your interactive
Claude Code sessions, so a large ingestion run competes with your own coding work for it. Meant for
occasional runs, not the project's production ingestion path.

`CLAUDE_CLI_EFFORT` (optional, e.g. `medium`) is this backend's one extra knob — passed straight to
`claude -p --effort` (`low`, `medium`, `high`, `xhigh`, `max`; see `claude -p --help`). Left unset,
the CLI's own default applies. Ignored by every other backend — a hosted-API/local-server call has
no CLI session to set an effort level on.

## Local LLM (llama.cpp)

The generation LLM (`LITELLM_MODEL`) doesn't have to be a hosted API — this repo is public, and
anyone cloning it can point it at their own local model instead. This section documents a real,
tested setup (built and run on the reference Pi 5), not just a suggestion.

llama.cpp's own server is one way to do this, not the only one — e.g. Ollama works too, with its
own native `LITELLM_MODEL=ollama/<name>` prefix instead of an OpenAI-compatible endpoint (litellm
resolves that prefix to a genuinely different code path, not just a naming choice). This section
documents llama.cpp specifically because that's the setup actually built and benchmarked here;
`ye_olde.common.llm_client.is_local_model()` recognizes both patterns (and others — see that
function's docstring) when deciding whether a call is free to re-check with a second pass.

**1. Build `llama-server`** (llama.cpp's own OpenAI-compatible server), into a shared location
outside any repo so other projects can reuse the same binary/models:
```
mkdir -p ~/tools && cd ~/tools
git clone --depth 1 https://github.com/ggerganov/llama.cpp.git
cd llama.cpp
pip install cmake   # only if your system's package manager isn't available (e.g. no sudo) —
                     # PyPI ships a prebuilt cmake binary for common platforms including aarch64
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON
cmake --build build --config Release --target llama-server -j$(nproc)
```

**2. Download a GGUF model** into a shared directory (also outside any repo, e.g. an external
drive if local storage is tight):
```
python3 -c "
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id='unsloth/Qwen3.5-9B-GGUF', filename='Qwen3.5-9B-Q4_K_M.gguf',
                 local_dir='/path/to/shared/models/qwen3.5-9b-gguf')
"
```
Pick a size/quantization your machine can actually hold **with real headroom to spare, not just
barely fit** — check `free -h`'s `available` column against the file size before assuming it'll
work, and be aware other things already running (a full desktop environment, in the reference
case) can permanently claim several GB. A model that technically fits but leaves no margin will
get its memory-mapped pages evicted and re-read from disk during inference, which is far slower
than compute-bound generation and easy to mistake for "this hardware is just slow." If a model
you download turns out to be split into several `-00001-of-000NN.gguf` shards, `llama-server`
loads them natively by pointing `-m` at the first shard — no merge step needed.

**3. Run the server:**
```
~/tools/llama.cpp/build/bin/llama-server -m /path/to/shared/models/.../<file>.gguf \
  --port 8080 --host 127.0.0.1 -c 4096
```

**4. Point `.env` at it:**
```
LITELLM_MODEL=openai/<any-name>            # llama-server ignores the exact string, but litellm needs the openai/ prefix
LITELLM_API_BASE=http://localhost:8080/v1
LITELLM_API_KEY=sk-local                   # llama-server doesn't check it, litellm just needs something non-empty
LITELLM_TIMEOUT_SECONDS=6000               # litellm's own implicit default is far too short for a slow local reasoning call
LITELLM_NO_THINKING_EXTRA_BODY={"chat_template_kwargs": {"enable_thinking": false}}
```
**This does not call the real OpenAI API.** The `openai/` prefix is only litellm's way of picking which wire
protocol to speak — llama-server deliberately implements that same request/response shape so any
OpenAI-compatible client can talk to it, but every request still goes to `LITELLM_API_BASE` above (your own
machine), never to `api.openai.com`. `LITELLM_API_KEY` is a throwaway placeholder for the same reason:
llama-server doesn't check it, litellm just requires the field to be non-empty. If this ever looks
suspicious, two easy ways to confirm you're actually hitting the local server: response latency (real OpenAI
answers in ~1-2s; this setup is ~1.5-1.7 tok/s, so anything more than a couple words takes minutes) and the
fact that a fake API key like `sk-local` works at all (the real API would reject it immediately).
Leave `LITELLM_EXTRA_BODY` itself blank. Qwen3(.5)-family models default to emitting a
"thinking" preamble before the real answer — left alone, deliberately, since reasoning can
genuinely help `common/llm_client.py`'s close-reading/alignment judgment calls. The risk is a
reasoning trace long enough to fill the whole context window before producing an answer, which
comes back as empty `content`. `call_llm_json` handles that itself: one retry of the same call
using `LITELLM_NO_THINKING_EXTRA_BODY` instead, then reasoning is back on for the next call
regardless. Leave that setting blank and a call like that raises instead of being rescued. Other
model families disable their equivalent reasoning mode differently (Anthropic:
`{"thinking": {"type": "disabled"}}`; OpenAI reasoning models: `{"reasoning_effort": "low"}`) —
both extra-body settings are deliberately raw passthroughs rather than code guessing at one
provider's convention.

**Honest performance note**: on the reference Pi 5 (16GB, CPU-only, desktop environment already
using ~7.5GB), Qwen3.5-9B-Q4_K_M generates at roughly **1.5–1.7 tokens/second** once properly
cached in RAM — and with reasoning left on, that's tokens spent thinking *and* answering. A real
test of a single one-sentence chunk took **~15 minutes** (1,472 tokens, entirely on the primary
reasoning-enabled call). Reasoning length isn't fixed either: the same prompt exhausted the full
4096-token context and came back empty in one run, then finished fine within budget on the next
attempt — which is exactly the scenario the empty-content fallback above exists for. Given
`clean.py`'s real chunks run up to 6000 characters, expect real calls to take considerably
longer than 15 minutes — this is overnight-batch-job territory, not something to expect
chat-speed responsiveness from, and worth raising `-c` above 4096 if reasoning is regularly
getting cut off. This number is specific to that one machine, not a property of the model: it's
entirely gated by whatever hardware you're actually running it on, and anyone cloning this repo
with a stronger machine (more free RAM, an SSD instead of a spinning disk, more CPU cores)
should expect meaningfully better throughput. Benchmark your own setup before assuming either
way.

## Corpus ingestion & indexing scripts

Seven Python CLI scripts, plus one shell script that batches step 1; four of them run in order to go from a URL to what `search_api/` serves. All
seven Python ones are plain `argparse` scripts — `--help` on any of them lists the full flag set; this section
covers the common path. The other three, `survey_catalog.py`, `acquire_structured_catalog.py`, and
`split_mixed_source.py`, are **not** part of that normal sequence — each is a standalone,
occasional-use tool for one specific situation (see below), never run as a routine step and never
called by any of the other scripts.

**Survey a catalog for candidates (`scripts/survey_catalog.py`)** — occasional-use, run *before*
`acquire_corpus.py` when you don't already have a specific URL: given any index-of-works page on
any digitization site (a Project Gutenberg language-browse page, an author index, or an
equivalent page elsewhere), recursively follows promising links until it finds actual document
URLs worth investigating, without downloading any book content itself. How it works, stage by
stage:

1. **Fetch** the page it's given.
2. **Extract links** — pull out every real link on the page, throwing away site navigation like
   "Donate" or "Help".
3. **Classify each link** — ask the LLM whether it looks like an old-language text worth
   chasing, a dictionary/grammar, irrelevant, or unclear — without auto-following an author's
   full bibliography page or any other unusually wide listing page (both too costly to expand
   automatically).
4. **Resolve candidates** — for anything worth chasing, follow it one more hop to find the
   actual downloadable file, using the site's own "download formats" section when there is one.
5. **Save results** — merge everything found into three running files: real candidates,
   dictionary/grammar-type references, and anything unclear that needs a human look.

```
python scripts/survey_catalog.py https://www.gutenberg.org/browse/languages/ang
```
Merges results into three accumulating YAML files under `data/catalog/`:
`acquisition_candidates.yaml` (old-language primary-text candidates — the ones worth checking
against `data/raw/` and queuing into `data/sources.yaml`), `bilingual_references.yaml`
(dictionaries/grammars/glossaries — useful, but not corpus material), and
`needs_manual_review.yaml` (genuinely unclear from the page alone — meant to be resolved by hand,
including a live web search, not re-run). Resumable by default, same convention as every other
script here.

**Acquire from a structured-catalog source (`scripts/acquire_structured_catalog.py`)** —
occasional-use, an alternative to `survey_catalog.py` + `acquire_corpus.py` for a source that
publishes its own machine-readable catalog metadata rather than needing an LLM to guess at it. So
far this means Perseus Digital Library's CTS-format GitHub repos
(`PerseusDL/canonical-<lang>Lit`), where each work's `__cts__.xml`/TEI headers already state
author, edition-vs-translation, language, and publication year explicitly — no `sources.yaml`
entry or `acquisition_candidates.yaml` triage needed, every work in the repo is discovered and
acquired straight into `data/raw/`:
```
python scripts/acquire_structured_catalog.py --repo PerseusDL/canonical-latinLit
python scripts/acquire_structured_catalog.py --repo PerseusDL/canonical-latinLit \
    --repo PerseusDL/canonical-greekLit --limit 5
```
`--limit` caps how many works are acquired per repo — useful for a small validation run first.
One classical-edition wrinkle: a scholarly edition's own `<date>` is the *edition's* publication
year (e.g. 1881), not the work's actual composition date, which this corpus's `year` field means —
Perseus doesn't carry that anywhere in its own metadata, so the configured LLM is asked for it
specifically (the one LLM call this path still makes). Resumable by default, same as
`acquire_corpus.py`; one work's failure is logged and reported without stopping the rest of the
batch.

Perseus sometimes publishes several files for the same language of one work, without saying whether
they are alternate editions or separate parts (Diodorus's Greek is split into Books 1–5, 11–17 and
18–20). The files' own wording decides: parts are joined in book order into one `data/raw/` file,
and of several alternates only the most complete one is kept, or the last one listed if they are
equally complete. `logs/ye_olde.log` records which files were used.

**Acquire source texts (`scripts/acquire_corpus.py`)** — fetches every URL listed in
`data/sources.yaml` (a Project Gutenberg `.txt` link, a PDF, or an HTML "read online" page),
infers its `data/raw/` filename (`lang_code`/`year`/`title`/`author`/`source`) from the actual
fetched content via the configured LLM, and saves it:
```
python scripts/acquire_corpus.py
```
Edit `data/sources.yaml` to queue up new books — see that file's own comments for its format.
Each entry is independent: one bad URL is reported (and logged to `logs/ye_olde.log`) without
stopping the rest of the batch. Resumable by default, same as step 1 below — re-running only
(re-)fetches entries that aren't already saved; `--no-cache` forces every entry to be redone.

Adding a work's **first** file (no sibling translations yet) needs nothing beyond its URL in
`data/sources.yaml` — it becomes that work's folder, named after itself. Adding **another**
translation of a work that already has a `data/raw/` folder needs that entry's `folder:` field
set to the existing folder's exact name (a `data/raw/<work>/` folder is always named after its
*oldest* file — copy the name from `data/raw/`, or bootstrap-then-check-then-add-the-sibling in
two runs if you're starting a brand-new multi-translation work from scratch). If the new file
turns out to be older than everything already there, the folder is renamed to match it
automatically — existing files inside are never overwritten or touched, only the folder moves.
Never overwrites an existing file on a filename collision either; it refuses and reports it.

**Split a mixed-edition download (`scripts/split_mixed_source.py`)** — occasional-use, only
needed when a single acquired file actually bundles several distinct editions together (e.g. a
Gutenberg compilation containing the original-language text plus one or more later translations
in one `.txt`). Write a small manifest describing each bundled edition (name, year, language, a
few disambiguating clues) and run:
```
python scripts/split_mixed_source.py data/raw/<work>/<mixed-file>.txt --manifest <manifest.yaml>
```
Asks an LLM to assign each paragraph-chunk of the file to the edition it belongs to, then writes
one correctly-named `data/raw/` file per edition in the same folder. Uses the project's usual
`LITELLM_MODEL` by default, same as every other script here — pass `--model` to use a different
backend for this one step. The
original mixed file is deleted once its content has been fully split out (unlike every other file
this project writes, it's never collision-protected — it's expected to be overwritten/removed).

**1. Align a corpus (`scripts/align_corpus.py`)** — cleans and sentence/word-aligns a
`data/raw/<work>/` folder of 2+ parallel-translation files into one `.jsonl` bitext file per
language pair under `data/processed/<work>/`:
```
python scripts/align_corpus.py data/raw/enm-1400-Sir_Gawayne_and_the_Green_Knight-Richard_Morris-Project_Gutenberg
```
Prints total LLM cost/token usage to stderr on exit (even on failure). Resumable by default —
re-running after an interrupted run (e.g. an API billing error) only pays for calls it hadn't
already made; `--no-cache` starts fresh. `--mode llm|hybrid|algorithmic` trades cost/speed for how
much the LLM is involved — see `align.py`'s own module docstring for the full tradeoff. Also
builds the WordNet sense-id index first (step 3 below) if it's missing or incomplete, before any
real alignment work starts — no separate manual step needed, though running step 3 standalone
ahead of time (e.g. overnight) avoids that wait blocking your first real run.

To align the whole Perseus corpus, `scripts/align_perseus_batch.sh` runs this script on every
`data/raw/*Perseus_Digital_Library` folder that isn't finished yet:
```
setsid nohup scripts/align_perseus_batch.sh >/dev/null 2>&1 < /dev/null &   # keeps running after you log out
tail -f logs/perseus_batch.log                                              # progress
```
It uses the Claude Code subscription (the model is set at the top of the script), waits out usage
limits, and stops after 3 failures in a row. It can be stopped and restarted at any time; run only
one copy at once.

**Per-language tagging: tool-first (Stanza), LLM elsewhere (spec §3d)** — `ye_olde.ingest.annotators`
registers every language Stanza has a full pos+lemma+depparse pipeline for (87, as of Stanza's
`resources_1.14.0.json` — sourced programmatically from Stanza's own published resource manifest
and resolved to this project's ISO 639-3 convention via `pycountry`, not hand-picked one language
at a time). For a linked span in one of those languages, `align_corpus.py` uses that model's own
lemma/UPOS/FEATS/DEPREL instead of trusting the LLM's guess for it — real treebank output beats an
LLM guess where one exists. Every language without a registered tool (including this project's own
`ang`/`enm` v1 focus — no Stanza model covers those) falls back to the LLM's proposal exactly as
before. Either source's tags are normalized through the same closed UD vocabularies
(`ye_olde.common.ud_tags`) before being used anywhere, so a `lat` link's UPOS and an `enm` link's
UPOS are guaranteed the same notation, never two different standards for the two languages just
because they came from different sources. Stanza models auto-download to
`~/.cache/stanza` on first use of a registered language (~150-200MB per language) — redirect that
cache the same way `.venv` was moved in this reference setup if disk is tight (symlink
`~/.cache/stanza` elsewhere).

**2. Build the Search API index (`scripts/build_index.py`)** — reads every
`data/processed/<work>/*.bitext.jsonl` and writes the Parquet/FAISS/n-gram/BM25 shards
`search_api/` reads, under `data/index/`:
```
python scripts/build_index.py
```
This is a local build only — see step 4 to push the result to where `search_api` actually reads
from.

**3. Build (or rebuild) the WordNet sense-id index (`scripts/build_wordnet_sense_index.py`)** —
a one-time (or rerun-when-`EMBEDDING_MODEL`-changes) precompute that embeds every open-class
WordNet synset's own definition, so `ye_olde.ingest.sense.resolve_sense_id` (used by
`align_corpus.py`, step 1) can match an LLM-proposed gloss against real WordNet senses by meaning
instead of by lemma spelling — see that module's docstring for why. Output goes to
`data/sense_index/` by default (gitignored — large, ~500MB+, and fully regenerable from this
script, never committed). Not a required manual step anymore (step 1 builds it automatically if
missing) — running it standalone is still worthwhile to avoid that wait blocking a real run's
first invocation:
```
python scripts/build_wordnet_sense_index.py
python scripts/build_wordnet_sense_index.py --output-dir /path/to/external/drive/ye_olde-sense-index
```
This embeds ~118,000 WordNet definitions — genuinely slow on constrained hardware (took on the
order of half a day on the reference Pi 5; benchmark your own setup, no number is promised here).
**Safe to interrupt and resume**: progress is flushed to disk after every batch (a
`.progress.json` sidecar tracks how far it got), and `--min-free-gb` (default 2) stops it cleanly
before the destination volume actually fills rather than crashing mid-write — just rerun the same
command later and it picks up where it left off.

**4. Push the index to Hugging Face (`scripts/push_index_to_hf.py`)** — uploads everything under
`data/index/` (step 2's output) to the Dataset repo `search_api` serves from:
```
python scripts/push_index_to_hf.py --dry-run   # see what would be pushed first
python scripts/push_index_to_hf.py
```
Needs `HF_DATASET_REPO_ID`/`HF_TOKEN` (write-scoped) in `.env`. **Deliberately a separate, manual
step, not run automatically at the end of step 1/2** — this pushes straight to a live, public
dataset a real deployed service reads from; a bad local build reaching production with no human
check in between is the exact failure mode keeping this manual avoids. `search_api` won't see a
push until its next cold start or a manual redeploy (spec §13c/§13d) — its file listing is cached
per-process with no live-refresh endpoint.

**5. Build verse-aligned Bible pairs (`scripts/build_bible_pairs.py`)** — training data for the
translation model (spec §14), aligned by verse number with no LLM and no embeddings. Downloads
the public-domain eBible.org editions listed in `data/catalog/bible_editions.yaml` (Clementine
Vulgate, Textus Receptus, Septuagint, and dated English editions from Wycliffe 1395 to the World
English Bible) and writes `bitext.jsonl` files in the same format as step 1:
```
python scripts/build_bible_pairs.py              # all pairs in the catalogue (~17 s on the Pi)
python scripts/build_bible_pairs.py --only grctr # only pairs whose source is that edition
```
Output goes to `data/bible/` (`raw/` downloads, `processed/` pairs, ~240MB), which on the reference
Pi is a symlink to `/media/dahrs/My_passport/ye_olde-bible` and is gitignored. Old Testament verses
are only paired within one numbering family (the Vulgate and Septuagint number the Psalms
differently from Protestant editions); see `ye_olde.ingest.bible`. The pairs can be indexed with
step 2 (`--processed-dir data/bible/processed`), but embedding ~290k pairs on the Pi's CPU would
take days: do that on a GPU.

**6. Build Perseus passage pairs (`scripts/build_perseus_sections.py`)** — more training data
(spec §14), with no LLM: every PerseusDL work with an English translation, its original and
translation paired passage by passage wherever they share a TEI citation number (book, chapter,
section). Only works already acquired under `data/raw/` are paired (their folder gives the
composition year). Resumable (`data/perseus_sections/progress.json`):
```
python scripts/build_perseus_sections.py              # both canonical-greekLit and -latinLit
python scripts/build_perseus_sections.py --only tlg0032 --limit 5
```
Output goes to `data/perseus_sections/processed/`, a gitignored symlink to the external drive.
Passages over 3,000 characters on either side are dropped; see `ye_olde.ingest.perseus_sections`.

**7. Split Perseus passages into sentences (`scripts/split_perseus_sentences.py`)** — aligns the
sentences inside each step-6 passage by length (Gale-Church, `ye_olde.ingest.length_align`), no
LLM, ~75 s for all of them; writes `data/perseus_sections/sentences/`:
```
python scripts/split_perseus_sentences.py
```

**8. Build the train/dev/test split (`scripts/build_splits.py`)** — writes
`data/splits/{train,dev,test}.jsonl` (gitignored symlink to the external drive) from steps 1, 5,
6 and 7, holding out whole Bible books and whole works as `data/catalog/eval_split.yaml` lists:
```
python scripts/build_splits.py
```
Scoring a system on the test split is in `eval/README.md` ("Translation quality").

**9. Export training data for a cloud GPU (`scripts/export_training_data.py`)** — writes
`data/training/<name>/` and `<name>.zip` (gitignored symlink to the external drive): training
and dev examples tagged with both languages and years, the evaluation samples, and the training
script. Uploading it to Kaggle and training are in `training/README.md`:
```
python scripts/export_training_data.py --name ye-olde-train
```

## Search API (spec §10)

```
cd search_api
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in HF_DATASET_REPO_ID once a dataset repo exists
uvicorn app.main:app --reload --port 8000
```

Deploys automatically to Google Cloud Run on push to `main` — see
`.github/workflows/deploy-search-api.yml`. Data (Parquet/FAISS shards) stays on a free
Hugging Face Dataset repo regardless; only compute runs on Cloud Run.

### Reference deployment

The maintainer's own instance, so third-party deployers have a working example to compare
against — none of this is secret, all of it is safe to be public (Workload Identity Federation,
below, means knowing these values alone doesn't grant access to anything):

| | |
|---|---|
| Search API URL | `https://ye-olde-search-api-say7jittea-uc.a.run.app` |
| GCP project | `ye-olde-search-api` |
| Cloud Run service | `ye-olde-search-api`, region `us-central1` |
| HF Dataset repo | [`dahrs/ye_olde_data-index`](https://huggingface.co/datasets/dahrs/ye_olde_data-index) (public) |

Smoke test:
```
curl "https://ye-olde-search-api-say7jittea-uc.a.run.app/health"
curl "https://ye-olde-search-api-say7jittea-uc.a.run.app/lookup?text=gladly&lang=enm&year=1400&target_lang=eng&target_year=1999"
curl "https://ye-olde-search-api-say7jittea-uc.a.run.app/search?text=greetings,%20sir&lang=enm&top_k=3"
```
`/search` embeds the query with `sentence-transformers` at request time, so the first call after the
service scales to zero re-downloads the ~2.2GB model (~60–80s measured); warm calls are ~1–2s. This is
also why the service runs at `--memory=4Gi --cpu=2` rather than the Cloud Run default.

### Setting up your own deployment

Two accounts, both free tier: a Google Cloud project for compute, a Hugging Face account for
data storage. High level (a coding assistant with shell access can follow the fuller version of
this in the project's spec doc/artifact §13, which has exact commands):

1. **Hugging Face**: create a Dataset repo (public) to hold the Parquet/FAISS shards — this is
   `HF_DATASET_REPO_ID` below. Create a write-scoped access token (huggingface.co/settings/tokens)
   — needed even for a public repo, since Hugging Face rate-limits fully anonymous API reads (see
   spec §10).
2. **Google Cloud**: create a project, link billing (Cloud Run's free tier needs billing enabled
   even though it won't be charged at this scale — see spec §10 for the actual numbers), enable
   `run.googleapis.com`, `artifactregistry.googleapis.com`, `cloudbuild.googleapis.com`,
   `iamcredentials.googleapis.com`, `secretmanager.googleapis.com`.
3. **Store the HF token in Secret Manager** (`gcloud secrets create hf-token --data-file=...`),
   never as a GitHub secret or a plain env var — see spec §10 for why.
4. **Create a deploy service account** and grant it `roles/run.admin`,
   `roles/artifactregistry.admin`, `roles/cloudbuild.builds.editor`, `roles/iam.serviceAccountUser`,
   `roles/storage.admin`, plus `roles/secretmanager.secretAccessor` on the `hf-token` secret.
5. **Set up Workload Identity Federation** between GitHub Actions and that service account,
   scoped to your fork's `owner/repo` — this is what lets `.github/workflows/deploy-search-api.yml`
   deploy without a downloadable, leakable GCP key ever existing.
6. **Add to your fork's GitHub Actions secrets/variables**:

   | Name | Kind | Value |
   |---|---|---|
   | `GCP_WORKLOAD_IDENTITY_PROVIDER` | secret | full WIF provider resource name from step 5 |
   | `GCP_SERVICE_ACCOUNT` | secret | the deploy service account's email from step 4 |
   | `GCP_PROJECT_ID` | variable | your GCP project ID |
   | `GCP_REGION` | variable | a Cloud Run region, e.g. `us-central1` |
   | `HF_DATASET_REPO_ID` | variable | your HF dataset repo ID from step 1 |

   `HF_TOKEN` is deliberately not in this table — the workflow references the Secret Manager
   secret from step 3 directly (`hf-token:latest`), so the raw token value never touches GitHub
   at all.
7. Push to `main` — the workflow builds and deploys. First deploy takes a few minutes.

The full version of these steps, with exact `gcloud` commands, is in the project's spec
doc/artifact — see its §13.
