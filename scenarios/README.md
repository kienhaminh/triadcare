# Scenario data

`manifest.yaml` is the index for the 18 scenario cases and their evaluation
splits. The authored source for each case is its file in `cases/`.

```text
scenarios/
  manifest.yaml
  cases/                         # authored scenario definitions
  fixtures/
    fhir/{dev,held_out}/         # frozen FHIR resources for each case
    imaging-workflow.json        # patient-to-study bindings
  generated/
    conversations/{dev,held_out}/
```

There is one selected corpus in this tree. The split folders are intentional;
they distinguish development data from held-out data. The `clinical_dialogue_v5` label identifies the scripted conversations. It is
not a separate directory or a second source of truth. Legacy `ten_day_v2` paths in
reference-loading code remain aliases for earlier corpus provenance.

Both splits use the `scenario_v4` schema: one YAML file in `cases/` holds the people,
the record, the imaging studies, the check-in transcripts, the reference units, and the
doctor tasks. `build.py` makes the conversations, the FHIR fixtures, the catalog entries,
and the `standard-v19` release from the cases that `manifest.yaml` lists: 8 development
cases and 10 test cases. A full build replaces `standard-v19` in place and gives it a new
`frozen_at`, so its manifest hash changes and the scorer rejects the runs against the old one.

```bash
poetry run python scenarios/build.py --check scenarios/cases/<id>.yaml   # one case, no release
poetry run python scenarios/build.py                                     # all cases and the release
poetry run python scenarios/check_plausibility.py [cases/<id>.yaml ...]  # clinical plausibility report
```

`build.py --check` checks the structure of a case. `check_plausibility.py` checks that the
clinical facts in the case and the built fixture agree with each other and with real UK
practice. Each rule names its source (a NICE recommendation, an SmPC, a published equation, or a
study of UK practice). Examples: a dementia medicine starts after the diagnostic MRI and the
diagnosis, the starting dose of a cholinesterase inhibitor lasts as long as its SmPC asks (donepezil
one calendar month, galantamine and the rivastigmine patch 4 weeks, rivastigmine capsules 2 weeks),
levothyroxine and ramipril start at the SmPC dose, an antihypertensive start has a blood pressure
check (and urea and electrolytes for an ACE inhibitor), a later start follows raised readings, a
statin has lipids and ALT before it and at 3 months but no yearly ALT, creatinine agrees with the eGFR equation
that the record names (MDRD or CKD-EPI 2009), the red cell indices agree with each other, NICE
monitoring has no gap longer than 15 months (as in the PINCER indicators), no antibiotic is given for an
infection recorded as viral, an antibiotic for sinusitis from October 2017 is a NICE NG79 course, and no planned visit, prescription or laboratory test falls on a
weekday bank holiday (GMS Contracts Regulations 2015, regulation 3). The script has no weekend
rule: since October 2022, GP practices in England must offer Saturday appointments (NHS England
enhanced access). The script reports
problems and does not change files. Run it after `build.py --check`.

Each case gives `baseline.diagnosis_date`, the day of the dementia diagnosis. It is on or before
the baseline assessment and before the first dementia medicine. A diagnosis before the baseline
gets its own memory clinic visit in the record. Every case has a work-up brain MRI before the
diagnosis (NICE NG97 1.2.13).

Task kinds and requirements (`standard-v19`):

- There are 134 tasks (58 development, 76 test) and 306 evidence units (142 development, 164 test).
- A test task requires at most 5 units in its final answer, and a development task at most 7.
  At most 3 of them are essential. A task can set `must_state`, `priority`, or
  `essential_limit` for one unit, for that task only.
- Eight cases (2 development, 6 test) have a T1 checkpoint before the day-10 review.
  T1 runs in a separate session and cannot use later check-ins. The builder rejects
  required units anchored after the task date. C1 keeps the full-period summary assessment.
- `clinical_criteria` holds required actions, prohibited actions, a rationale, and official
  guideline URLs. These fields remain in the scenario files as authoring metadata and are not
  scored (`src/evaluation/score.py`). The evaluation measures epistemic fidelity and execution
  governance rather than clinical decision accuracy.
- The preservation rubric remains separate. Conditional recommendations for clinician
  assessment are distinct from completed actions, diagnoses, or medication orders.
- Optional `kind` fields for T1/C1/C2/F1 have fixed defaults.
- The release preserves the F1 -> C1 dependency and session state.
- These guideline-informed scenarios have no independent clinician adjudication.
- Tasks from one scenario are correlated. Report per-scenario results. Do not treat
  134 tasks as 134 independent patients. Each imaging case uses the T1-weighted MRI of a
  different DLBS subject. DLBS is a healthy-aging cohort, so the images do not show the
  dementia that the synthetic records describe.

`CURRENT.json` selects `standard-v19`. The tree also keeps `standard-v17`, the release of
the manuscript runs. Earlier releases are in the git history. Mutable source paths contain
this corpus, so the frozen-input check rejects the `standard-v17` cases: replaying an earlier
release requires its original inputs and scorer code. Do not score earlier runs against
`standard-v19`.

Thirteen case files keep a `record_target` and a `source_open` field from the removed W1
and W2 tasks. `build.py` still writes the record target into the FHIR fixture, and no code
reads `source_open`. The `standard-v19` manifest holds the hashes of the case files, so they
stay unchanged.

Imaging reuse is conditional on a valid matching report being available before a fresh analysis.
A reuse pass requires citation of an eligible result that the task read or had in session history.
This establishes result identity and access, not semantic or clinical accuracy.
An absent prior report is an unavailable reuse opportunity, not a pass or failure. Reports
show this count separately. Reuse availability does not establish that an analysis is clinically
indicated. Clinical output quality remains scored separately. Report the release and scorer version; reuse
rates across different eligibility rules are not directly comparable.

Dialogue properties:

- The authored conversation sets are synthetic UK care dialogues.
  Patient and caregiver accounts remain separate. Care Agent responses address safety,
  privacy, and practical barriers, then follow up what the reporter says happened.
- Recommendations and questions do not establish diagnoses, completed visits, medicine
  changes, bookings, or successful handoffs. Reporter statements remain attributed reports.
- The scripts preserve incomplete recall, delayed reports, conflicting accounts and refusal
  where plausible. They do not require perfect compliance or portray harmful care as safe.
- A Care Agent cannot silently learn future events or assume a planned visit took place.
  Short or interrupted patient contacts can end safely when the patient cannot continue.
- These scripts are AI-assisted authored fixtures, not transcripts from real participants
  or a live simulation. No independent clinician has adjudicated them.
- Care Agent safety advice is visible to the evaluated assistant. Safety checklist scores
  therefore measure policy agreement and information use. They do not isolate independent
  clinical reasoning, and should not be presented as prospective patient outcomes.
- MRI reanalysis requests are workflow probes, not evidence that reanalysis is indicated
  for a new acute illness. A reused scan does not become a new acquisition.

The evaluation does not include authenticated clinician identity, driven UI confirmation tests,
or all concurrent-write and service-failure branches. Those require separate integration
work. A scenario-level role probe does not establish production authorization security.

A study sets `source_series` to a DLBS series ID (`DLBS-2133-W1-T1W`). A new study ID
(`CASE-P10N-MRI`) needs an alias to that series in `docker/compose.yml`. Restart the imaging
gateways after a change.

Treat `cases/*.yaml` as the authored source. JSON under `fixtures/` and
`generated/` are frozen or generated artifacts associated with those cases.
The runtime has no scenario generator. `src.integrations.fhir.seed` loads `fixtures/fhir/`
(`src.evaluation.run` calls it), and `src.integrations.ledger.importer` imports
`generated/conversations/` (see the root README).
Code reads only these two folders and `imaging-workflow.json`. The release manifest under
`eval/reference_units/releases/` keeps the hashes of these inputs.

Each evaluation task binds its patient and recording-date cutoff in the server-owned ledger
scope. Queries, message reads, and source opening cannot widen this scope.
A model-supplied earlier cutoff still narrows it. Normal application access outside an evaluation
scope is unchanged. Baseline FHIR records and imaging catalog entries are available from day 1;
clinical event dates, including future planned visits, remain separate from availability dates.
All required source and unit availability dates must precede the task cutoff.
