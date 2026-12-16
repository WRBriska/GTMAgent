# Status eval: 0.3-research-on-opus

- Model: `claude-opus-5-5` (effort: model default), at most 2 discovery round(s).
- Runs: 37 leads x 1 repeat(s) = 37 scored runs; each run the whole pipeline.
- Incomplete: 37 of the 48 runs this result set out to make (48 leads x 1 repeat(s)) were scored. Leads with no scored run: 11 of 48. Every figure below is over the scored runs only.
- Dataset: `leads.json` (fingerprint `32839e92a4a7e285`). Code: commit `6f702f1`, gtm-agent 0.3.0, anthropic 1.17.0.
- Started 2026-12-16 03:17 UTC, finished 2026-12-16 03:19 UTC.
- Runs that failed before a verdict: 11. They are listed at the end and are not scored.

## Is the status right?

| Measure | Result |
| :-- | :-- |
| Runs with the expected status | 37/37 (100.0%) |
| Leads whose majority status is the expected one | 37/37 (100.0%), 95% interval 90.6% to 100.0% |
| Per repeat | 100.0% |
| Always answering `qualified` | 40.5% |

By category (what each one tests is in `evals/README.md`):

| Category | Leads | Runs correct | Majority correct | Same status every repeat |
| :-- | --: | --: | --: | --: |
| `clear` | 32 | 32/32 (100.0%) | 32/32 (100.0%) | n/a |
| `discovery` | 5 | 5/5 (100.0%) | 5/5 (100.0%) | n/a |

By status, over runs:

| Status | Expected | Predicted | Precision | Recall |
| :-- | --: | --: | --: | --: |
| `qualified` | 15 | 15 | 100.0% | 100.0% |
| `needs_discovery` | 10 | 10 | 100.0% | 100.0% |
| `disqualified` | 12 | 12 | 100.0% | 100.0% |

Confusion matrix (rows: expected, columns: what the agent said):

|  | `qualified` | `needs_discovery` | `disqualified` |
| :-- | --: | --: | --: |
| `qualified` | 15 | 0 | 0 |
| `needs_discovery` | 0 | 10 | 0 |
| `disqualified` | 0 | 0 | 12 |

## Is the status stable?

Not measured: every lead was run once, and this takes at least two runs of a lead (`--repeats 2` or more).

## Do the scores move?

Not measured: every lead was run once, and this takes at least two runs of a lead (`--repeats 2` or more).

Mean score by expected status:

| Expected status | Runs | Mean fit_score | Mean intent_score |
| :-- | --: | --: | --: |
| `qualified` | 15 | 90.0 | 86.7 |
| `needs_discovery` | 10 | 71.6 | 35.8 |
| `disqualified` | 12 | 31.5 | 8.6 |

## Misses

None: every run matched its label.

## What did discovery look up?

Discovery decides for itself which of its tools to call. 7 of 37 runs made at least one call, 10 calls in all. Runs that used each tool at least once:

| Category | Runs | Any tool | `search_transcripts` | `get_crm_history` |
| :-- | --: | --: | --: | --: |
| `clear` | 32 | 2 | 2 | 0 |
| `discovery` | 5 | 5 | 5 | 0 |

The calls of each run are in `runs.jsonl` (`lookups`). An eval run has nobody to ask, so the tool that puts a question to a person is never on offer here.

## Usage

|  | Total | Per run |
| :-- | --: | --: |
| Model calls | 124 | 3.35 |
| Input tokens | 305,470 | 8256 |
| &nbsp;&nbsp;of which read from the prompt cache | 187,881 | 5078 |
| &nbsp;&nbsp;of which written to the prompt cache | 19,047 | 515 |
| Output tokens | 71,059 | 1921 |

Seconds per run: mean 20.5, median 20.2, longest 45.0.

## Cost

An estimate at Anthropic's list prices as of 2026-11-03, from the tokens each model attempt reported. It knows nothing of discounts, and `gtm_agent/pricing.py` lists what else it leaves out. Each run here is a whole run of the pipeline, outreach draft included.

| Runs | Total | Mean per run | Median | Lowest | Highest |
| --: | --: | --: | --: | --: | --: |
| 37 | $1.95 | $0.0527 | $0.0500 | $0.0180 | $0.1123 |

| Model | Calls | Input tokens | Cache reads | Cache writes | Output tokens | Cost | Share |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| `claude-opus-5-5` | 124 | 98,542 | 187,881 | 19,047 | 71,059 | $1.95 | 100.0% |

| Runs that ended as | Runs | Mean per run | Lowest | Highest |
| :-- | --: | --: | --: | --: |
| `qualified` | 15 | $0.0696 | $0.0509 | $0.1055 |
| `disqualified` | 12 | $0.0259 | $0.0180 | $0.0627 |
| `needs_discovery` | 10 | $0.0593 | $0.0433 | $0.1123 |

| Discovery rounds | Runs | Mean per run | Lowest | Highest |
| :-- | --: | --: | --: | --: |
| `0` | 22 | $0.0403 | $0.0180 | $0.0687 |
| `1` | 13 | $0.0644 | $0.0433 | $0.1055 |
| `2` | 2 | $0.1117 | $0.1111 | $0.1123 |

| Category | Runs | Mean per run | Lowest | Highest |
| :-- | --: | --: | --: | --: |
| `clear` | 32 | $0.0463 | $0.0180 | $0.1123 |
| `discovery` | 5 | $0.0935 | $0.0627 | $0.1055 |

## Runs that failed

| Lead | Repeat | Class | Error |
| :-- | :-- | :-- | :-- |
| `b05-clerestory` | 1 | api_error | Anthropic API error 400 (invalid_request_error) |
| `b01-calloway` | 1 | api_error | Anthropic API error 400 (invalid_request_error) |
| `r06-redwater` | 1 | api_error | Anthropic API error 400 (invalid_request_error) |
| `b02-everline` | 1 | api_error | Anthropic API error 400 (invalid_request_error) |
| `h03-cinderpeak` | 1 | api_error | Anthropic API error 400 (invalid_request_error) |
| `h01-stonegate` | 1 | api_error | Anthropic API error 400 (invalid_request_error) |
| `h02-bexley` | 1 | api_error | Anthropic API error 400 (invalid_request_error) |
| `b04-openhands` | 1 | api_error | Anthropic API error 400 (invalid_request_error) |
| `h04-valethornton` | 1 | api_error | Anthropic API error 400 (invalid_request_error) |
| `b03-marlow` | 1 | api_error | Anthropic API error 400 (invalid_request_error) |
| `h05-farrowdale` | 1 | api_error | Anthropic API error 400 (invalid_request_error) |
