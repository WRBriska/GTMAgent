# Status eval: 0.3-baseline

- Model: `claude-opus-5-5` (effort: model default), research on `claude-haiku-5-5` (effort: model default), at most 2 discovery round(s).
- Runs: 48 leads x 1 repeat(s) = 48 scored runs; each run the whole pipeline.
- Dataset: `leads.json` (fingerprint `32839e92a4a7e285`). Code: commit `6f702f1`, gtm-agent 0.3.0, anthropic 1.17.0.
- Started 2026-12-16 03:14 UTC, finished 2026-12-16 03:17 UTC.
- Runs that failed before a verdict: 0. They are listed at the end and are not scored.

## Is the status right?

| Measure | Result |
| :-- | :-- |
| Runs with the expected status | 45/48 (93.8%) |
| Leads whose majority status is the expected one | 45/48 (93.8%), 95% interval 83.2% to 97.9% |
| Per repeat | 93.8% |
| Always answering `qualified` | 41.7% |

By category (what each one tests is in `evals/README.md`):

| Category | Leads | Runs correct | Majority correct | Same status every repeat |
| :-- | --: | --: | --: | --: |
| `clear` | 32 | 32/32 (100.0%) | 32/32 (100.0%) | n/a |
| `discovery` | 6 | 6/6 (100.0%) | 6/6 (100.0%) | n/a |
| `borderline` | 5 | 3/5 (60.0%) | 3/5 (60.0%) | n/a |
| `history` | 5 | 4/5 (80.0%) | 4/5 (80.0%) | n/a |

By status, over runs:

| Status | Expected | Predicted | Precision | Recall |
| :-- | --: | --: | --: | --: |
| `qualified` | 20 | 18 | 100.0% | 90.0% |
| `needs_discovery` | 12 | 15 | 80.0% | 100.0% |
| `disqualified` | 16 | 15 | 100.0% | 93.8% |

Confusion matrix (rows: expected, columns: what the agent said):

|  | `qualified` | `needs_discovery` | `disqualified` |
| :-- | --: | --: | --: |
| `qualified` | 18 | 2 | 0 |
| `needs_discovery` | 0 | 12 | 0 |
| `disqualified` | 0 | 1 | 15 |

## Is the status stable?

Not measured: every lead was run once, and this takes at least two runs of a lead (`--repeats 2` or more).

## Do the scores move?

Not measured: every lead was run once, and this takes at least two runs of a lead (`--repeats 2` or more).

Mean score by expected status:

| Expected status | Runs | Mean fit_score | Mean intent_score |
| :-- | --: | --: | --: |
| `qualified` | 20 | 87.5 | 85.5 |
| `needs_discovery` | 12 | 71.1 | 35.0 |
| `disqualified` | 16 | 37.9 | 7.6 |

## Misses

| Lead | Category | Expected | Got, per repeat | fit_score | intent_score |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `b01-calloway` | borderline | qualified | needs_discovery | 64 | 82 |
| `b05-clerestory` | borderline | disqualified | needs_discovery | 62 | 15 |
| `h05-farrowdale` | history | qualified | needs_discovery | 90 | 72 |

The agent's reasoning for each run is in `runs.jsonl` (`rationale`).

## What did discovery look up?

Discovery decides for itself which of its tools to call. 13 of 48 runs made at least one call, 17 calls in all. Runs that used each tool at least once:

| Category | Runs | Any tool | `search_transcripts` | `get_crm_history` |
| :-- | --: | --: | --: | --: |
| `clear` | 32 | 2 | 2 | 0 |
| `discovery` | 6 | 6 | 6 | 0 |
| `borderline` | 5 | 0 | 0 | 0 |
| `history` | 5 | 5 | 0 | 5 |

The calls of each run are in `runs.jsonl` (`lookups`). An eval run has nobody to ask, so the tool that puts a question to a person is never on offer here.

## Usage

|  | Total | Per run |
| :-- | --: | --: |
| Model calls | 174 | 3.62 |
| Input tokens | 433,100 | 9023 |
| &nbsp;&nbsp;of which read from the prompt cache | 281,168 | 5858 |
| &nbsp;&nbsp;of which written to the prompt cache | 19,301 | 402 |
| Output tokens | 116,342 | 2424 |

Seconds per run: mean 21.5, median 19.4, longest 50.7.

## Cost

An estimate at Anthropic's list prices as of 2026-11-03, from the tokens each model attempt reported. It knows nothing of discounts, and `gtm_agent/pricing.py` lists what else it leaves out. Each run here is a whole run of the pipeline, outreach draft included.

| Runs | Total | Mean per run | Median | Lowest | Highest |
| --: | --: | --: | --: | --: | --: |
| 48 | $2.17 | $0.0452 | $0.0381 | $0.0088 | $0.1180 |

| Model | Calls | Input tokens | Cache reads | Cache writes | Output tokens | Cost | Share |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| `claude-opus-5-5` | 126 | 109,883 | 220,064 | 19,301 | 78,370 | $2.15 | 99.0% |
| `claude-haiku-5-5` | 48 | 22,748 | 61,104 | 0 | 37,972 | $0.0219 | 1.0% |

| Runs that ended as | Runs | Mean per run | Lowest | Highest |
| :-- | --: | --: | --: | --: |
| `qualified` | 18 | $0.0587 | $0.0351 | $0.1043 |
| `disqualified` | 15 | $0.0227 | $0.0088 | $0.0598 |
| `needs_discovery` | 15 | $0.0515 | $0.0328 | $0.1180 |

| Discovery rounds | Runs | Mean per run | Lowest | Highest |
| :-- | --: | --: | --: | --: |
| `0` | 23 | $0.0265 | $0.0088 | $0.0537 |
| `1` | 22 | $0.0562 | $0.0328 | $0.1043 |
| `2` | 3 | $0.1075 | $0.1020 | $0.1180 |

| Category | Runs | Mean per run | Lowest | Highest |
| :-- | --: | --: | --: | --: |
| `clear` | 32 | $0.0329 | $0.0088 | $0.1024 |
| `discovery` | 6 | $0.0780 | $0.0514 | $0.0995 |
| `borderline` | 5 | $0.0425 | $0.0369 | $0.0504 |
| `history` | 5 | $0.0873 | $0.0547 | $0.1180 |
