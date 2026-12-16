# Status eval: 0.2-baseline

- Model: `claude-opus-5-5` (effort: model default), at most 2 discovery round(s).
- Runs: 48 leads x 3 repeat(s) = 144 scored runs; each run stopped before the outreach draft, which cannot change the verdict.
- Dataset: `leads.json` (fingerprint `32839e92a4a7e285`). Code: commit `90636dc`, gtm-agent 0.2.0, anthropic 1.4.0.
- Started 2026-12-15 23:35 UTC, finished 2026-12-15 23:40 UTC.
- Runs that failed before a verdict: 0. They are listed at the end and are not scored.

## Is the status right?

| Measure | Result |
| :-- | :-- |
| Runs with the expected status | 124/144 (86.1%) |
| Leads whose majority status is the expected one | 41/48 (85.4%), 95% interval 72.8% to 92.8% |
| Per repeat | 85.4%, 85.4%, 87.5% |
| Always answering `qualified` | 41.7% |

By category (what each one tests is in `evals/README.md`):

| Category | Leads | Runs correct | Majority correct | Same status every repeat |
| :-- | --: | --: | --: | --: |
| `clear` | 32 | 96/96 (100.0%) | 32/32 (100.0%) | 32/32 |
| `discovery` | 6 | 18/18 (100.0%) | 6/6 (100.0%) | 6/6 |
| `borderline` | 5 | 10/15 (66.7%) | 3/5 (60.0%) | 4/5 |
| `history` | 5 | 0/15 (0.0%) | 0/5 (0.0%) | 5/5 |

By status, over runs:

| Status | Expected | Predicted | Precision | Recall |
| :-- | --: | --: | --: | --: |
| `qualified` | 60 | 46 | 100.0% | 76.7% |
| `needs_discovery` | 36 | 56 | 64.3% | 100.0% |
| `disqualified` | 48 | 42 | 100.0% | 87.5% |

Confusion matrix (rows: expected, columns: what the agent said):

|  | `qualified` | `needs_discovery` | `disqualified` |
| :-- | --: | --: | --: |
| `qualified` | 46 | 14 | 0 |
| `needs_discovery` | 0 | 36 | 0 |
| `disqualified` | 0 | 6 | 42 |

## Is the status stable?

47 of 48 leads (97.9%) got the same status in every repeat. Leads that flipped: `b01-calloway`.

## Do the scores move?

Standard deviation and range of each score across a lead's repeats (0-100 scale):

|  | fit_score | intent_score |
| :-- | --: | --: |
| Mean standard deviation | 1.3 | 1.4 |
| Median standard deviation | 1.2 | 1.2 |
| Pooled standard deviation | 2.2 | 2.0 |
| Largest standard deviation | 7.6 (`d07-northgate`) | 5.0 (`n07-northlake`) |
| Mean range (max - min) | 2.4 | 2.6 |
| Largest range | 15.0 (`d07-northgate`) | 10.0 (`n07-northlake`) |
| Leads with identical scores every repeat | 22/48 (45.8%) | 19/48 (39.6%) |
| Leads within 5 points | 42/48 (87.5%) | 45/48 (93.8%) |
| Leads within 10 points | 47/48 (97.9%) | 48/48 (100.0%) |

Mean score by expected status:

| Expected status | Runs | Mean fit_score | Mean intent_score |
| :-- | --: | --: | --: |
| `qualified` | 60 | 86.2 | 80.8 |
| `needs_discovery` | 36 | 72.7 | 35.6 |
| `disqualified` | 48 | 38.4 | 13.4 |

## Misses

| Lead | Category | Expected | Got, per repeat | fit_score | intent_score |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `b01-calloway` | borderline | qualified | needs_discovery, needs_discovery, qualified | 64, 66, 70 | 84, 84, 88 |
| `b04-openhands` | borderline | qualified | needs_discovery, needs_discovery, needs_discovery | 62, 66, 66 | 82, 76, 80 |
| `h02-bexley` | history | qualified | needs_discovery, needs_discovery, needs_discovery | 85, 82, 85 | 55, 60, 60 |
| `h01-stonegate` | history | qualified | needs_discovery, needs_discovery, needs_discovery | 78, 78, 78 | 45, 45, 45 |
| `h03-cinderpeak` | history | disqualified | needs_discovery, needs_discovery, needs_discovery | 72, 72, 75 | 50, 45, 55 |
| `h04-valethornton` | history | disqualified | needs_discovery, needs_discovery, needs_discovery | 72, 72, 72 | 55, 55, 55 |
| `h05-farrowdale` | history | qualified | needs_discovery, needs_discovery, needs_discovery | 80, 80, 80 | 50, 45, 45 |

The agent's reasoning for each run is in `runs.jsonl` (`rationale`).

## Usage

|  | Total | Per run |
| :-- | --: | --: |
| Model calls | 343 | 2.38 |
| Input tokens | 732,119 | 5084 |
| Output tokens | 172,510 | 1198 |

Seconds per run: mean 12.7, median 10.4, longest 40.4.
