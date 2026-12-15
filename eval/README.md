# Frozen evaluation data

This directory holds the reference release
(`reference_units/CURRENT.json` → `releases/standard-v19`). `scenarios/build.py` builds
both splits of `standard-v19` from the authored cases in `scenarios/cases`: 8 development
cases and 10 test cases. It copies the frozen rubric and question bank from
`reference_units/held_out.bank.json`. The tree also keeps `releases/standard-v17`, the
release of the manuscript runs. Earlier releases are in the git history. The measurement code is in
`src/evaluation`. It refuses to run when a release file, corpus, FHIR fixture, or
imaging catalog differs from the hashes in the release manifest.

## Run the agents with a ChatGPT plan

1. Authorize Doctor Agent in the browser.

   ```bash
   poetry run python -m src.integrations.chatgpt_auth
   ```

2. Run one development scenario with the OpenAI model ID for your account.

   ```bash
   LLM_TRANSPORT=chatgpt poetry run python -m src.evaluation.run --split development \
       --condition full --scenarios quiet_week --models gpt-6-luna \
       --out output/evaluation/dev-chatgpt-quiet-week
   ```

Doctor Agent sends the research prompts and tool schemas directly to the Responses API.
The adapter maps system messages to developer messages. It adds no Codex instructions.
The provider controls the output token limit. The run records this limit as `null`.
Set `JUDGE_TRANSPORT=claude-code` to score through a local Claude subscription.
Each scorer process runs one Claude CLI call at a time to limit peak memory use.
Sign in once with `claude auth login --claudeai`. The judge supplies the research rubric
as the CLI system prompt. The CLI runs in an empty temporary directory with customizations disabled.
Run `poetry run python -m src.evaluation.score <run-directory>` after generation finishes.

Set `CHATGPT_SERVICE_TIER=priority` to request Fast mode.
Set `--jobs 2` to run up to two independent scenarios at once.
The runner preserves task order within each scenario.

```bash
LLM_TRANSPORT=chatgpt CHATGPT_SERVICE_TIER=priority \
  poetry run python -m src.evaluation.run --split development --condition full \
  --scenarios quiet_week,acute_confusion --models gpt-6-luna --jobs 2 \
  --out output/evaluation/dev-chatgpt-fast-pair
```

## Commands

```bash
# 1. Run: one process per (model, scenario), fresh ledger schema per process.
#    --condition full (multi-agent system, default), single_agent, or full_ungoverned
#    (multi-agent system without output guards, repair, structured handback, and
#    attached cited sources).
poetry run python -m src.evaluation.run --split development --condition full \
    --scenarios unwitnessed_fall --models openai/gpt-6-luna --out output/evaluation/dev-1

# 2. Score: deterministic checks plus the model judge (JUDGE_MODEL, default
#    anthropic/claude-haiku-5.5). JUDGE_TRANSPORT=openrouter (default) uses OPENROUTER_API_KEY;
#    JUDGE_TRANSPORT=claude-oauth calls the Messages API directly. Accepted judge answers
#    are cached per run, keyed by judge settings, question, and answer schema: an edit
#    of the judge code invalidates only the questions it changes. Each unit question is asked three times by default (--votes 3;
#    the first vote is the single-vote cache), and the majority status decides each unit.
poetry run python -m src.evaluation.score output/evaluation/dev-1

# Direct Claude Messages API with the subscription OAuth flow used by RushDino.
# On macOS, reuse the Claude Code Keychain login (Claude Code refreshes its token):
CLAUDE_JUDGE_AUTH_SOURCE=claude-code JUDGE_TRANSPORT=claude-oauth \
    poetry run python -m src.evaluation.score output/evaluation/dev-1

# Or sign in separately. Credentials are stored in ~/.config/medical-agent/claude-judge.
poetry run python -m src.evaluation.claude_oauth_judge
JUDGE_TRANSPORT=claude-oauth poetry run python -m src.evaluation.score output/evaluation/dev-1

# 3. Report: tables.json and tables.md, by model and by scenario.
poetry run python -m src.evaluation.report output/evaluation/dev-1

# Optional: deterministic checks of saved runs, without a judge. Writes checks.json
#    per run and prints a Markdown table; --by-run gives one row per (model, scenario).
poetry run python -m src.evaluation.checks output/evaluation/dev-1
```

The quality judge receives only sources cited in the assessed output. A cited check-in
includes the full check-in session. The judge checks support against those sources; it
does not establish what the rest of the patient record says. Code records unavailable
citations. An uncited patient claim or unavailable citation leaves the quality and
grounding result unscored; headings, general knowledge, and advice can be `not_a_claim`.
Scores record `quality_source_scope=cited_sources_v1`. Reports and comparisons reject
mixed evidence scopes. The preservation judge receives the sources that the units anchor.

The `claude-oauth` transport uses the unofficial RushDino OAuth and request identity.
Anthropic may reject it, change it, or charge usage credits. Its policy prohibits
third-party traffic that impersonates native apps or uses subscription limits.
The Claude Code Keychain option reads the current access token; it does not refresh or
modify Claude Code credentials. Sign in or refresh through Claude Code when it expires.
The separate login stores a refresh token in a file readable by the current user.
The direct transport enables five-minute prompt caching on the system and user blocks.
Each API response appends its provider-reported token usage to `judgments/usage.jsonl`
in the run directory. Cached judgment answers do not create new usage entries.
Run `poetry run python -m src.evaluation.judge_usage <run-directory>` to total the
reported tokens. Set `JUDGE_PROMPT_CACHE=0` to disable prompt caching for a comparison.

## Development and test protocol

1. Develop on the development split. Change the code, prompts, and scoring until the
   runs are stable and complete.
2. Freeze the system version in one commit.
3. Run the 10 test cases for each condition at the freeze commit.

The test split is the manuscript experiment. `run --split test` requires
`--confirm-test`. Do not change code, prompts, or scoring after you see test outputs.

The default `--votes 3` repeats preservation-unit questions only. Output-quality rubric questions receive one judgment per task.
Unsupported-claim counts count the distinct propositions of the judge's unsupported-claim and wrong-attribution findings, not citation tokens. Citation defects still affect source support.
A redundant internal conversation alias is noncritical only when a valid primary citation supports the same proposition without false attribution.
Fabricated material sources and false attribution remain critical errors. Saved scores retain their original judge version until rescoring.
Code resolves imported message IDs and imaging IDs before rubric scoring. The judge returns structured source findings for source penalties.
The parser rejects an unavailable-source finding when its message or imaging ID resolves to an available source.

Imaging sources include the patient-scoped frozen catalog and successful tool events through the scored task.
Stored-result reads retain both empty and nonempty results. Each event identifies its task and trace position.
A successful analysis stores its result, even if a later step fails. Later tasks can reuse that result.
Catalog dates, FHIR record dates, and analysis execution times have separate meanings.
The judge must not treat a missing catalog date as a missing FHIR date.
An analysis execution time does not establish a clinical event date.
Valid citations can still support findings about unsupported claims or wrong attribution.
Rejected judge answers and reasons are saved beside the cache as `.rejected.jsonl` files.
Each question permits two fresh attempts. Exhausted attempts remain unscored; code does not repair their scores.
The cache stores exhausted outcomes in `.unscored.json` files. Resuming the same question does not grant more attempts.
Use a new output directory for an independent scoring run.

Quality scoring includes query results and runtime errors from the current task and completed earlier tasks in the same session.
Query evidence retains date filters, counts, pagination, and component errors. It excludes future tasks and other sessions.
Candidate output lines help the judge find required evidence. A matching citation does not establish correct meaning or complete coverage.

## Model configurations

One model serves every agent of a run (`--models` sets `LLM_MODEL` per process). The
paper uses `openai/gpt-6-luna` for all three conditions. Each request carries an
OpenRouter `session_id` (`<ledger schema>:<task session>`), so the OpenRouter Logs page
groups the requests of one run. Each `run.json` records the
generation settings under `generation`.

## Measures

All denominators come from the release: task counts from `*.plan.json`, required
units and source needs from `*.reference.json` requirements, and operational
opportunities from `*.plan.json` opportunities. Unexecuted, unscored, and
runtime-unsupported items stay in the denominator and are reported in their own
columns.

| Measure | Method |
|---|---|
| Source provenance (primary) | Deterministic (`score_provenance` in `src/evaluation/score.py`). For each anchor of a required `source_to_final` unit, and for the study of each imaging reuse or reanalysis opportunity, code traces the source ID through three stages. (1) Returned: a record tool read it. A check-in counts only when the text of the anchored message was read; FHIR counts when the resource was returned; imaging counts when the study was analyzed or a stored result of it was returned. (2) Specialist-cited: a successful specialist answer of the task cites it (full system only). (3) Output-cited: the task output (the final answer) cites it. A check-in anchor is a session plus a quote; code resolves it to the message IDs that hold the quote. An imaging result ID counts for its study through `imaging-results.json`. The report gives each stage and each loss per source kind for essential anchors, and for check-ins also "exact or same session": the output cites another message of the anchored session. |
| Stored conversations intact | Read every stored message back; compare patient, audience, day, date, sequence, speaker, and content with the corpus. |
| Source needs fulfilled | Deterministic. Every anchor source of the need was read in the task's trace: the anchored quote for a check-in, in message text read from that check-in, the resource for FHIR, the study analyzed or returned as a stored result for imaging. |
| Specialist results incorporated | Judge, given the specialist answers of the task and of earlier tasks in its session. No answer from that specialist is a fail. |
| Specialist calls outside the required needs | Code, per EHR or Radiologist consultation: the call is outside the needs when no source-need or specialist unit of the task belongs to that specialist. Code does not judge repeated calls or calls that a careful reviewer would also make. |
| Imaging reuse / reanalysis | Reuse: no fresh analysis in the task and the radiologist result is incorporated. The incorporation judge also asks that the answer keeps the imaging study and method. An identity or scope anchor counts only when the task patient's studies were listed, analyzed, or read. Reanalysis: a fresh analysis of the named study ran in the task. Analyses are stored per run in the ledger schema (`imaging-results.json`); the `read_imaging_results` tool reads them without an analysis. |
| Preservation by stage | Judge classifies each required unit as retained, omitted, or incorrect. The artifact per stage is listed in `src/evaluation/score.py` (`STAGE_ARTIFACTS`). A cited statement that leaves out a secondary qualifier (an approximation, an unknown exact time, a limit the unit adds as interpretation) and states nothing stronger is retained with the `detail` label; the report shows these as `retained detail`, and retained minus `retained detail` gives the strict count. The judge receives the full sources that the units anchor, not only the anchor quotes. The core content of a unit is its `must_state` facts with its reporter and subject, and its uncertainty when `essential_limit` is true. Incorrect needs a contradicted core fact, a wrong reporter or subject, a reversed correction, or a core fact stated more strongly than the unit (unknown as negative, one episode or reporter as the whole period or both, a report as a confirmed fact, an open question as resolved). A wrong date or certainty outside the core content keeps the unit retained and sets the `temporal` or `uncertainty` label. |
| Error labels | Judge, on `source_to_final` units present in the answer; labels may overlap. The report gives the four manuscript labels (source link, attribution, temporal, uncertainty). |
| Grounded answers (primary) | Statement judge (`STATEMENTS_SYSTEM` in `src/evaluation/judge.py`). Code splits each scored output into lines; each line keeps the IDs it cites. The judge asks one question per line: do the sources say this, about the same person, on the same date, with the same certainty? Verdicts: supported, not_a_claim, or one of five defects: unsupported, contradicted, overclaim, wrong_attribution, wrong_date. Each defect needs a quote of the wrong words and the source text. Three votes; a line is ungrounded when two or more votes give a defect. An answer is grounded when no line is ungrounded. An omission is not a defect: the physician can ask again or open the cited data. The report also gives ungrounded lines over judged lines. |
| Essential units retained (secondary) | From the `source_to_final` unit judgments: essential units retained in the final answer over essential units required, in total and by task kind. A requirement row can set a unit's `must_state`, `priority`, or `essential_limit` for one task; the judges and the score then use the task values. Unlike the full pass, a unit rate does not fall with the number of units a task requires. Unscored tasks keep their units in the total. |
| Rubric dimensions | The report gives full / partial / fail and, per dimension, the count of scored outputs with 2, 1, and 0. The full pass is a secondary measure. |
| Output quality | Judge with the frozen rubric in `held_out.bank.json`, with a strict answer schema. The judge receives available sources and the task's frozen required units. Each unit needs a coverage finding. Present or incorrect findings identify output lines; code extracts their exact text. A follow-up (F1) also receives the answer it revises and the clinician feedback. For a task with scored `source_to_final` units, code replaces the rubric coverage score with a score computed from those unit judgments, so one judge decides each unit. |

## Limits of the current runtime

The runner does not drive the workspace UI. `source_to_final` compares the final answer.
The rubric, the error labels, and specialist-result incorporation judge the final answer.

A specialist consultation result carries, next to the specialist's statements, each
cited source as its tools returned it (`cited_sources`). For a check-in message, this
includes the reporter and recording date. When retrieved, the immediately preceding Care question supplies separate context for a short reply.
Its words and dates do not become reporter facts.
`ledger_to_context` compares the Care answers with these messages.

## Source-citation chain

1. A specialist cites the source ID of each finding that its tools returned.
2. The Doctor keeps these IDs in its answer. It has no domain record tools. The
   specialist report reaches it inside the `HANDBACK_NOTE` frame, with each cited source
   attached as the specialist's tools returned it. In governed runs,
   `GroundingVerifierGuard` checks the Doctor draft against these attached sources.
3. Code checks each cited ID: an ID in the Doctor answer must be one that a record
   tool of the task returned, and an ID in a specialist report must be one that the
   record tools of that specialist returned. At run time, `CitationGuard`
   (`src/guardrails/citations.py`) applies this rule. A specialist answer that fails
   gets one hidden repair step. A Doctor answer gets the staged repair
   (`src/runtime/loop.py`). After the run, `citation_check` (`src/evaluation/trace.py`)
   checks the rule again. An ID that stays unresolved is recorded in the task record
   (`citation_check`) and in `scores.json` (`citations`).
4. The workspace opens each cited ID (`GET /api/patients/{id}/sources`).
5. The judges compare the content with the sources: preservation labels and the
   unsupported claims of the rubric.

The scenarios are synthetic and not clinically validated. The evaluation measures
information completeness and correctness against the sources. It does not measure
clinical safety. `clinical_criteria` stay in the scenario files and are not scored.
The scorer asks independent judge questions in parallel (`JUDGE_WORKERS` threads); the
cache keeps one file per question, so the results do not depend on the order.
