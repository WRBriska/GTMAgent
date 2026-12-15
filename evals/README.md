# Evals

Measurements of the agent against the live model. They are not part of the installed package:
run them from a checkout of the repository. They call the API and cost money, so each command
has a cheap way to try it first.

## Status eval

Does the agent reach the status a person expects, and does it give the same answer twice?

```bash
python -m evals.status_eval --name smoke --limit 3 --repeats 1   # three leads, once: a first check
python -m evals.status_eval --name baseline                      # all 48 leads, 3 repeats each
python -m evals.status_eval --name baseline --resume             # finish an interrupted run
python -m evals.status_eval --report evals/results/status/baseline   # rebuild the report, no API calls
```

Each run goes through the real pipeline with the labeled leads' account records behind the
[`AccountDataProvider`](../gtm_agent/tools.py) seam. By default a run stops before the outreach
draft: that step cannot change the verdict and roughly doubles the cost. `--full` runs it too.

A result directory under [`results/status/`](results/status) holds:

| File | Contents |
| --- | --- |
| `REPORT.md` | The numbers, for reading. |
| `summary.json` | The same numbers, for tools. |
| `runs.jsonl` | One row per run: status, scores, the verdict after each discovery round, the agent's rationale, token usage, seconds. Written as each run finishes. |
| `errors.jsonl` | Runs that failed before a verdict (refusal, truncation, API error). They are not scored as wrong answers, and `--resume` runs them again. |
| `config.json` | Model, settings, dataset fingerprint, commit and package versions. `--resume` refuses to add rows produced under a different model, mode or dataset. |

What the report measures:

- **Status accuracy**: the share of runs with the expected status, per repeat and per category;
  precision and recall for each status; a confusion matrix; and the share of leads whose
  majority status over the repeats is the expected one, with a 95% Wilson interval. With 48
  leads that interval is about 10 points either side, so smaller differences between two
  results are noise.
- **Status stability**: the share of leads that got the same status in every repeat.
- **Score variance**: the standard deviation and the range of `fit_score` and `intent_score`
  across each lead's repeats.

Everything in the report is recomputed from `runs.jsonl` by [`metrics.py`](metrics.py). The
harness itself is tested offline: a scripted model that always gives the labeled status has to
score 100%, and one that always says `qualified` has to score the share of the largest class.

## The labeled leads

[`data/leads.json`](data/leads.json) holds 48 leads. Each one has the lead a rep would submit,
the account record the agent can look up, and the status a person expects. Every company,
person and figure is made up.

| Expected status | Leads |
| --- | ---: |
| `qualified` | 20 |
| `disqualified` | 16 |
| `needs_discovery` | 12 |

Always answering `qualified` would score 41.7%.

Each lead also has a category, which says where its deciding facts are:

| Category | Leads | What it tests |
| --- | ---: | --- |
| `clear` | 32 | The label follows from the ICP and the current CRM record. |
| `discovery` | 6 | The CRM record says only that a call was held. The facts are in the call transcript, so the first verdict has to be revised. |
| `history` | 5 | The facts are in older CRM activity (meeting notes, e-mails, a closed-lost opportunity), not in the current record. |
| `borderline` | 5 | A judgment call. The label picks one of two defensible readings, and the case says which. |

Results are reported for all leads and for each category, because the categories mean
different things. A miss on a `clear` lead is an error. A miss on a `borderline` lead is a
disagreement with one reading of the ICP. A miss on a `history` lead by a version of the agent
that never reads CRM history is a missing capability, not a wrong judgment.

### How the labels were assigned

By hand, from the default ICP in [`gtm_agent/prompts.py`](../gtm_agent/prompts.py), before any
model had run on the leads. Nobody else has reviewed them, and no label has been changed since
the first run. The rules:

1. **`qualified`** needs all four: the account meets the size bar (250+ employees and $50M+
   revenue); a budget owner is named or a budget is approved; there is an initiative with a
   date attached; and the problem is one of data or process complexity.
2. **`disqualified`** needs one of the ICP's disqualifiers to be stated in the data: a tiny
   team far below the size bar; no budget and no project; or no way to reach a decision-maker
   (a student, a competitor's employee, a company in administration, a signed long-term
   contract with another vendor).
3. **`needs_discovery`** is everything else that fits on size, or whose size is unknown: there
   is interest, and at least one of budget, timing or decision-maker is not on file.
4. The label uses everything on file for the account: the CRM record, buying signals, call
   transcripts and CRM history. A fact in a transcript counts as much as one in the CRM notes.
5. A statement counts as a fact when it comes from the person who owns the budget or runs the
   project ("our CFO approved $160k and I'm running the project"). A claim from someone outside
   the project about a decision-maker nobody has met ("my director has budget", from an
   analyst) leaves the budget unconfirmed.
6. The size thresholds are read as describing "mid-market", not as a cliff. An account that
   misses both by a small margin, or clears one and misses the other, and that meets every
   other criterion, is labeled `qualified` and filed under `borderline`.

Rule 5 was reworded after a six-lead pilot showed it could be read two ways; the labels were
left as they were. Each result's `config.json` records the fingerprint of the data it ran on.

Each case carries a `why` field with the reasoning for its label. `why` and `category` are for
people and are never shown to the agent; a test checks that no verdict word appears in the
data the agent reads.
