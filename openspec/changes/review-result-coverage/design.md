# Design

## Context

The motivation is in proposal.md, under Why. This section covers only the current state that shapes the approach.

**Collection (`doctest_dashboard/ingest.py`)**
- Keywords are collected when their owner is in `{"DocTest.VisualTest", "DocTest.PdfTest"}` and their name starts with "compare".
- Message search is recursive, and the last `DOCTEST_RESULT:` message wins.
- The web keywords call `self.compare_images` in Python, so their result messages sit in the body of a `DocTest.WebVisualTest` keyword, which is never collected.

**Opt-in**
- `result_json` is a `bool = False` import argument on `VisualTest` and `PdfTest`.
- `DocTest.PrintJobTests` is a module library with no import arguments.
- Robot variables are converted with `bool()` (`VisualTest._read_robot_variables`, `PdfTest._read_reference_run_variable`), so the string `False` counts as true.

**Web baselines (`DocTest/WebVisualTest.py:357-371`)**
- Creation and reference-run updates return before any comparison, so no sidecar is written.
- `if self.reference_run and baseline.exists()` sends a reference run with a missing baseline to the "created with warning" branch.

**Retries (`WebVisualTest.py:381-415`)**
- Each attempt calls `compare_images`, which writes a sidecar plus an image folder and logs `DOCTEST_RESULT:`.
- The sidecar is labelled `Compare Images` / `DocTest.VisualTest` whichever keyword called it (`VisualTest.py:429-436`).

**Dashboard**
- The comparison view decides on `detail.pages.length > 0` whether to show the image viewer and page accept (`frontend/src/ComparisonView.tsx:89`).
- The `pages` table has no notes column.
- Grid thumbnails come only from failing pages (`db.py:301-303`).
- Accept copies the candidate over the reference and already allows a reference that doesn't exist yet (`review.py:66-69`).
- Recompare always runs `compare_images` (`engine.py:135`).
- An `accept_rendering_only` pass is stored as status PASS, review state `passed`, so the row can't be selected for accept (`db.py:182`, `App.tsx:412-414`).

**LLM payloads**
- `PdfTest` never passes `llm` to the writer (`PdfTest.py:1235-1270`).
- `VisualTest` keeps only decision and reason (`VisualTest.py:1151-1155`).

## Goals / Non-Goals

**Goals:**
- One collection rule that covers every current and future DocTest comparison keyword, with no per-library list to maintain.
- Print-job results are reviewable as findings, without inventing renderings the keywords don't produce.
- Sidecars stay at schema version 1. Every new field is optional, and older dashboards ignore it.

**Non-Goals:**
- Page renderings or visual diffs for print-job comparisons. `Compare Images` already compares print jobs visually.
- Sidecars for `Compare Pdf Structure`. It stays collected as degraded, as today.
- A decision that marks a result as reviewed without promoting it. Reject already clears the gate, and `dashboard-triage-workflow` will add a general acknowledge state used by both print jobs and flaky results.
- Reference-run modes (all, changed, missing), and deleting a baseline on reject.

## Decisions

The decisions below were drafted, cross-reviewed against the code by a second reviewer, and then settled. "Review changed" marks where the review altered the first draft.

### D1. Collection rule: library prefix, or the keyword's own result message
A keyword is collected when:
- its library name starts with `DocTest.` and its name starts with `Compare`, **or**
- its own body logged `DOCTEST_RESULT:`. Direct messages and messages inside IF/FOR/TRY/WHILE count; messages inside nested keywords don't.

Recursion stops at a collected keyword.

The second rule picks up libraries imported `AS` another name, and any future library, as long as sidecars are on. Limiting it to the keyword's own body (review changed) keeps a user keyword that wraps two `Compare Images` calls from collapsing into one comparison.
- **Alternative: an explicit list of libraries.** It needs maintenance and misses aliases.
- **Alternative: recursive message search, as today.** It would collect the wrapper instead of the comparisons.

### D2. Run-wide switch read at call time; an explicit import argument wins
- `result_json` becomes `Optional[bool] = None` (review changed). `None` means "use `${DOCTEST_RESULT_JSON}`", which is read through BuiltIn whenever a comparison runs. That's the only way `Set Suite Variable` can work, and it is how a module library like PrintJobTests has to work anyway.
- `Set Result Json` sets an explicit value.
- All switch variables go through one helper that uses `robot.utils.is_truthy`, which also fixes `REFERENCE_RUN:False` (review changed).
- A non-`None` `result_json` passes through the same helper. `WebVisualTest` forwards it through untyped `**kwargs`, so Robot hands over the string `"False"`, which `bool()` turns into true (review changed).
- PrintJobTests also reads `${OUTPUT DIR}` and `${PABOTQUEUEINDEX}` at call time.
- **Alternative: turn PrintJobTests into a class library with import arguments.** That changes how it is imported and documented, for no other gain.
- **Alternative: always write print-job sidecars.** That would create unexpected files in every user's output directory.

### D3. Print-job sidecars are document-level; findings are facets grouped by page
- Print-job sidecars have no page records (`pages: []`), as PdfTest sidecars already don't (review changed). Writing image-less page records would bring in the image viewer, page accept and inheritance by content hash, none of which apply.
- The ticket, text and ink helpers keep returning their existing strings (`page N: …`). A small grouping function turns them into facets:
  - lines with a page prefix → one facet per page, with `data: {page, differences}`;
  - other lines → one job-level facet.
- `compare_properties` builds a list of difference dictionaries (`file`, `property`, `value`, and a page inside page-scoped values) and only logs it (review changed). It is refactored to return that list and keep raising the same error. Its own grouping uses the page carried by the value, and puts `page_count` and job-level properties into the job-level facet.
- Facet names: `properties`, `ticket`, `text`, `ink`.
- `settings` records the keyword's options: ignore lists, similarity, tolerance, ocr_language, font_dirs.
- **Alternative: refactor the helpers to return structured objects.** That's a larger change for the same review value. The strings are already the contract that users read in the log.

### D4. Format-gated accept with the detected format recorded
- Each descriptor records `format`, detected from the content. Extensions are unreliable for spool files such as `.prn`, `.spl` and `.pxl` (review changed).
  - Detection checks magic bytes first: `%PDF`, then PNG, JPEG, TIFF, BMP and GIF → `image`.
  - Otherwise it uses the first segment returned by `split_jobs`, which strips UEL and PJL and honours `ENTER LANGUAGE`. `_sniff_language` alone is not enough: it falls back to PCL 5 for any unknown bytes, including PJL-wrapped PCL XL (review changed).
  - Anything else gets no `format`, never a default.
- `DocumentRef.path` becomes optional and is absent for ticket dictionaries. That avoids a sentinel string, which would otherwise reach `Path()` in review code.
- All three libraries download URL inputs to a temporary file before writing the descriptor. Each library therefore remembers the original URL and writes it as `url` (review changed); otherwise the dashboard would promote into a temporary copy.
- Accept refusals keep the existing status codes (review changed):
  - **403** for paths outside the roots, as today (`test_accept_outside_roots_403`);
  - **409** with the reason for a missing path, a recorded `url`, or two recorded formats that differ.
  - A reference that doesn't exist yet has no format, so only the candidate's format matters.
- For a reference that doesn't exist yet, the root check walks up to the nearest existing ancestor (review changed), because `is_within_roots` resolves strictly and a new split directory such as `chromium/1280x720/` doesn't exist. Accept then creates the missing directories.
- **Alternative: compare extensions.** It's wrong for spool files.

### D5. Recompare limited to visual sidecars
- Recompare is allowed only for sidecars that meet all of these:
  - the `library` is `DocTest.VisualTest` or `DocTest.WebVisualTest`;
  - they have page records;
  - they have no `context.baseline` event (review changed);
  - their reference file exists.
- The API returns 409 otherwise, both for single and batch recompare.
- The UI hides the recompare buttons in the comparison view and in the mask editor (`frontend/src/MaskEditor.tsx`, review changed), based on a `recompare_allowed` flag in the comparison detail.
- This prevents a print-job comparison from being silently re-run as an image comparison, and a missing baseline from failing with a misleading 403.

### D6. One result per web call: defer the log, replace superseded files
- For the duration of the web keyword's retry loop, the web keyword sets private instance state on `VisualTest`. Nothing is added to the keyword signatures, so the keyword surface baselines don't change. With that state set, `compare_images`:
  - writes its sidecar under the web keyword's name and library;
  - does not log `DOCTEST_RESULT:`;
  - remembers the sidecar and image folder it wrote.
- Before each retry, the web keyword deletes the previous attempt's sidecar and image folder.
- It sets `context.attempts` before each attempt.
- It logs the single `DOCTEST_RESULT:` line when the loop ends: pass, final failure, or rendering-only accept, from a `finally` block.

Review changed: the first draft deleted files after logging every attempt, which leaves log lines pointing to deleted files.
- **Alternative: buffer the whole result in memory and write once.** It needs a deep refactor of the writer calls inside `compare_images`.

### D7. Missing-baseline policy: `create` or `fail`; reference runs first
- Order of evaluation:
  1. A reference run creates or updates the baseline, whatever the policy (review changed). The sidecar's `context.baseline` is `created` or `updated`.
  2. Otherwise, a missing baseline under `create` behaves as today, plus a `PASS` sidecar with `context.baseline: created`.
  3. Under `fail` it raises, stores nothing, and writes a `FAIL` sidecar with `context.baseline: missing`, with `reference.path` set to the intended baseline path and `candidate.path` set to the capture.
- The policy is an enum, not a truth switch: it is case-insensitive, and an unknown value fails with the allowed values. An invalid import argument fails at import; an invalid variable fails at the first web keyword that reads it (review changed).
- Baseline sidecars have one page record with `candidate` and `thumb` images and no diff regions. The `result-sidecar` rendering requirements gain an explicit exception for them, because they compare nothing (review changed).
- Because accept already creates a missing reference, accepting the result in the dashboard creates the baseline, and rejecting it leaves nothing behind.
- Baseline sidecars record only the capture as page image (`candidate`), so the view shows one image instead of a zero-difference comparison.
- Precedence: per-call argument, then import argument, then `${DOCTEST_ON_MISSING_BASELINE}`, then `create`.
- A third mode, `create_and_fail` (store, then fail), was dropped. After a reject it leaves an unreviewed baseline on disk that passes the next run, and `fail` plus accept or `REFERENCE_RUN` covers the same workflow without that hole.

### D8. Rendering-only passes stay reviewable
- When a collected keyword passed but its sidecar says `FAIL`, ingest stores status PASS, so the gate is unaffected, and sets a `rendering_only` flag.
- The grid lets such rows be selected and accepted.
- Four values are stored as columns at ingest: the flag, the DOM verdict, `llm_decision` (the model's label: `approve`, `reject` or `flag`) and the baseline event. The filters then run in SQL with correct pagination and totals (review changed). The "LLM approved" filter means `llm_decision = approve`, whatever `llm_override` did to the outcome.
- Run-level accept (`POST /api/runs/{id}/accept`) selects unresolved failures plus rendering-only rows that are not yet accepted (review changed). The run toolbar enables the action when either kind exists. The grid's page-only selection is unchanged.

### D9. Capture DOM snapshot beside the capture
- With `dom_analysis`, the web keyword writes the capture's snapshot next to the capture file and records its path, relative to `${OUTPUT DIR}` like every sidecar path, in `context.dom_snapshot`.
- On accept, the dashboard resolves that path against the run's directory, checks it against the roots, and copies it to `reference.with_suffix(".dom.json")` (for example `home.dom.json` next to `home.png`). That is the location the keyword already reads (`WebVisualTest.py:347`, review changed), so an accepted DOM change doesn't come back as `changed` on the next run.

### D10. Complete LLM payloads
- One helper builds the sidecar `llm` object (decision, reason, confidence, notes) from the LLM decision, used by `VisualTest` and `PdfTest`.
- `PdfTest` passes the payload to its writer when an LLM assessment ran.

## Risks / Trade-offs

- **[Rule (b) collects a non-comparison keyword that logs a result message]** → Only DocTest code writes that prefix. The ingest tests include a user keyword that wraps a comparison.
- **[Call-time variable lookups cost a BuiltIn call per comparison]** → Negligible next to rendering. They are skipped when an explicit `result_json` is set.
- **[`result_json=None` changes the default value of a documented argument]** → The behaviour without the variable is unchanged. The import documentation says that an omitted value means "follow the variable". The keyword-signature and keyword-surface baselines cover keywords, not imports, so the import arguments are checked in the libdoc output instead (review changed).
- **[Deleting superseded attempt files could remove files the user expects]** → Only files the same call wrote are removed, tracked by path. Folders are removed only when they match the writer's own uid folder.
- **[Facet grouping depends on the `page N:` prefix of helper messages]** → Unit tests pin the prefix for each helper. Unprefixed lines still land in the job-level facet, so nothing is lost.
- **[Older dashboards reading new sidecars]** → All additions are optional fields. A sidecar without a `path` fails validation on older dashboards. That only happens for ticket-dictionary inputs, which they couldn't review anyway.

## Migration Plan

No migration is needed.
- Defaults keep today's behaviour: sidecars off, baselines created, retries pass on a later attempt.
- Existing dashboard databases gain nullable columns, using the same additive `ALTER TABLE` pattern the database module uses for earlier columns. Runs ingested before the upgrade have no flags until they are re-ingested, and re-ingest is idempotent.
- To roll back, downgrade the package. Sidecars written by the new version remain readable, except for those with ticket-dictionary inputs.
