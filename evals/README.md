# Evals

Measurements of the agent against the live model. They are not part of the installed package:
run them from a checkout of the repository.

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
model had run on the leads. Nobody else has reviewed them. The rules:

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
5. Secondhand claims do not count as facts. "My director has budget", from an analyst about a
   director nobody has met, leaves the budget unconfirmed.
6. The size thresholds are read as describing "mid-market", not as a cliff. An account that
   misses both by a small margin, or clears one and misses the other, and that meets every
   other criterion, is labeled `qualified` and filed under `borderline`.

Each case carries a `why` field with the reasoning for its label. `why` and `category` are for
people and are never shown to the agent; a test checks that no verdict word appears in the
data the agent reads.
