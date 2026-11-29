# Proposal

## Why

The dashboard only collects results from `DocTest.VisualTest` and `DocTest.PdfTest`. Results from web baselines and print jobs never reach it, so they can't be reviewed, accepted or gated:
- web baseline keywords write sidecars, but the dashboard never collects them;
- print-job keywords write no sidecar at all;
- a missing web baseline passes with a warning and writes no result.

A typo in a baseline name therefore turns green in CI without anyone seeing the capture. The library's newest capabilities are exactly the ones a reviewer can't see.

## What Changes

**Collection and opt-in**
- The dashboard collects every DocTest comparison keyword: web baseline comparisons, print-job comparisons, and keywords from libraries imported under another name.
- A run-wide switch `${DOCTEST_RESULT_JSON}` turns sidecars on for every DocTest library. The existing `result_json` import argument and `Set Result Json` still take precedence.
- Robot variables used as switches are parsed with Robot's truth rules. Today `--variable REFERENCE_RUN:False` enables reference runs, because any non-empty string counts as true.

**Print-job results**
- `Compare Print Jobs`, `Compare Print Job Tickets`, `Compare Print Job Text` and `Compare Print Job Ink Coverage` write document-level sidecars. Findings are grouped per page as facets. Each document descriptor records its format detected from the content, and the original URL when the input was downloaded.
- The dashboard reviews these results by their findings, without the image viewer. Accept promotes the candidate job only when reference and candidate are files of the same format. Recompare is refused for comparisons that are not visual.

**Web baselines**
- `on_missing_baseline=create|fail` chooses whether a missing web baseline is created (default, as today) or fails the keyword. It can be set as an import argument, per call, or with `${DOCTEST_ON_MISSING_BASELINE}`.
  - In `fail` mode nothing is stored. Accepting the result in the dashboard creates the baseline.
- Every created or updated web baseline writes a sidecar marked as a new or updated baseline. The dashboard shows it with a badge and a filter.
- A web comparison with retries logs one result. Superseded attempts leave no files behind, and the result records the number of attempts and the keyword that produced it.
- Accepting a web comparison also updates its stored DOM snapshot.

**Assessments**
- The dashboard shows the LLM assessment and the DOM verdict stored in a sidecar, with filters for rendering-only differences and new baselines.
- Comparisons that passed only because the difference was rendering-only can still be accepted.
- PdfTest sidecars include the LLM assessment. All LLM assessments keep confidence and notes.

No change is breaking. Defaults keep today's behaviour, and the sidecar schema stays at version 1 with additive fields only.

## Capabilities

### New Capabilities
None.

### Modified Capabilities
- `result-sidecar`:
  - the opt-in covers all DocTest libraries and a run-wide variable;
  - print-job sidecars are added;
  - document descriptors gain an optional path, a source URL and a format;
  - baseline results carry only the capture rendering;
  - LLM assessment content is completed;
  - reference-run variable parsing is corrected.
- `dashboard-ingest`:
  - which keywords are collected (owner prefix, aliases, own result message);
  - rendering-only outcomes stay reviewable.
- `dashboard-review`:
  - review of non-visual results, including accept rules and recompare refusal;
  - review of new baselines;
  - the assessment panel and filters;
  - grid thumbnails for results without failing pages.
- `web-visual-testing`:
  - missing-baseline policy;
  - baseline sidecars;
  - one result per call during retries;
  - accepted DOM snapshots.

## Impact

- **Library:**
  - `DocTest/VisualTest.py`: opt-in resolution, variable parsing, LLM payload, deferred result logging used by the web keywords;
  - `DocTest/PdfTest.py`: opt-in resolution, LLM payload;
  - `DocTest/WebVisualTest.py`: baseline policy, baseline sidecars, retry results, candidate DOM file;
  - `DocTest/PrintJobTests.py`: sidecar writing;
  - `DocTest/ResultWriter.py`: optional path and format in descriptors.
- **Dashboard:**
  - `doctest_dashboard/ingest.py`: collection rules, rendering-only flag;
  - `doctest_dashboard/models/sidecar.py`: optional path;
  - `doctest_dashboard/db.py`: filters, thumbnail fallback;
  - `doctest_dashboard/review.py`: format-gated accept, DOM snapshot on accept;
  - `doctest_dashboard/server/routers/engine.py`: recompare refusal;
  - `doctest_dashboard/server/routers/runs.py`: filter parameters;
  - `doctest_dashboard/server/routers/review.py`: run-level accept including rendering-only results;
  - `frontend/src/ComparisonView.tsx`: findings view, single-image view, assessment panel;
  - `frontend/src/MaskEditor.tsx`: recompare hidden where it isn't allowed;
  - `frontend/src/App.tsx`: badges, filters, selection of rendering-only results.
- **Tests:**
  - sidecar contract test;
  - ingest and review unit tests;
  - web and print-job acceptance tests;
  - end-to-end journeys for print-job and new-baseline review.
- **Docs:** README dashboard and web sections, `docs/dashboard.md`, `docs/web-visual-testing.md`, keyword documentation, keyword surface baselines.
- **Out of scope here:** browser login, reviewer identity and deployment, which follow in `dashboard-team-access`. Review hotkeys, an acknowledge decision and undo follow in `dashboard-triage-workflow`. Capture readiness and hygiene follow in `web-capture-stability`.
