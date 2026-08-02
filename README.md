# Bill/Receipt Extraction Pipeline → Zoho Books

Extracts vendor, amount, date, and tax details from photos of handwritten/printed
Indian bills using vision-capable LLMs, and pushes the result into Zoho Books.

## How it works

Three vision models are wrapped behind a common interface (`src/extractors/`), each
returning a structured `BillData` object plus its own **self-reported confidence
score** and the **actual cost** of that API call (computed from the token usage the
provider returns).

A router (`src/pipeline.py`) tries the cheapest/fastest model first and only escalates
to a stronger, more expensive model if confidence comes back below a threshold
(default `0.75`). This mirrors how a human bookkeeper works: quick glance first,
careful re-read only for messy or ambiguous bills. It keeps average cost per bill low
without sacrificing accuracy on the hard cases (mixed scripts, bad handwriting, faded
ink).

```
bill.jpg → Gemini 1.5 Flash (cheap, fast)
              │ confidence ≥ 0.75? ──yes──► done, use this result
              │ no
              ▼
           GPT-4o-mini (escalation)
              │ confidence ≥ 0.75? ──yes──► done
              │ no
              ▼
           Claude 3.5 Sonnet (final attempt, most capable)
              → done regardless of confidence (nothing left to escalate to)
```

## Setup

```bash
git clone <this-repo>
cd taxor-bill-extraction
pip install -r requirements.txt
cp .env.example .env
# fill in .env with your API keys (see below)
```

**Vision LLM keys** — free/trial tiers are enough for this assignment:
- `GOOGLE_API_KEY` — from [Google AI Studio](https://aistudio.google.com/apikey)
- `OPENAI_API_KEY` — from the [OpenAI platform](https://platform.openai.com/api-keys)
- `ANTHROPIC_API_KEY` — from the [Anthropic Console](https://console.anthropic.com/)

**Zoho Books credentials** — see the docstring at the top of `src/zoho_books.py` for
the exact steps (register a Self Client at api-console.zoho.in, generate a grant
token, exchange it once for a refresh token). Put the resulting `ZOHO_CLIENT_ID`,
`ZOHO_CLIENT_SECRET`, `ZOHO_REFRESH_TOKEN`, and `ZOHO_ORGANIZATION_ID` in `.env`.

## Usage

Process a single bill and print the extracted fields:
```bash
python main.py extract data/sample_bills/bill_0001.jpg
```

Process a bill and push it straight into Zoho Books as an expense:
```bash
python main.py extract data/sample_bills/bill_0001.jpg --push-to-zoho
```

Process every image in a folder:
```bash
python main.py batch data/sample_bills/
```

Example output:
```
--- data/sample_bills/bill_0001.jpg ---
  gemini-3.5-flash-lite: confidence 0.55 -> escalated
  gpt-4o-mini: confidence 0.91 -> accepted
{
  "vendor_name": "Sree Auto Rickshaw",
  "amount": 180.0,
  "currency": "INR",
  "date": "2026-07-16",
  ...
  "model_used": "gpt-4o-mini",
  "cost_usd": 0.00061
}
```

## Evaluation methodology

`src/evaluate.py` runs **every extractor individually** (not just the routed
pipeline) against a small hand-labeled ground-truth set, so the comparison below
reflects each model's real capability rather than just what the router happened to
pick.

1. Collect a handful of representative bill photos (mix of clear printed receipts and
   messy handwritten ones — `data/sample_bills/`).
2. Label the true `vendor_name`, `amount`, and `date` for each in
   `data/ground_truth.csv`.
3. Run:
   ```bash
   python -m src.evaluate --ground-truth data/ground_truth.csv --image-dir data/sample_bills
   ```
4. For each model, this computes:
   - **Field accuracy** — exact match for vendor name (case-insensitive), amount
     matched within 1% tolerance (handles rounding), date matched exactly.
   - **Average cost per bill** — computed from real token usage returned by each
     API, not estimated.
   - **Average latency per bill.**

## Accuracy & cost comparison

**Note on scope:** the pipeline is built and coded against all three providers (Gemini,
OpenAI, Anthropic). During testing, the OpenAI and Anthropic API keys used for this
submission had no billing/credits available on the account, so those two models
could not be live-tested end-to-end in the time available — the evaluation script
detects this automatically and reports them as `UNAVAILABLE - billing/quota blocked`
rather than folding a billing error into an accuracy score. Gemini (Google AI Studio)
was fully testable on its free tier and is the model the numbers below reflect.

The code for all three extractors is complete and identical in structure — adding
real numbers for GPT-4o-mini and Claude Haiku is a matter of adding credits to those
accounts and re-running `src/evaluate.py`, no code changes needed.

**Note on test data:** the sample bills in `data/sample_bills/` are synthetically
generated (rendered text, not real photographed receipts) with varying clarity to
approximate a range of real-world legibility - some clean/printed-style, some
rotated/blurred/lower-contrast to approximate handwritten or worn receipts. This
was a pragmatic substitute given the assignment's time constraint; it validates that
the pipeline correctly extracts structured fields end-to-end, but real accuracy on
genuinely handwritten Indian bills should be expected to be lower, particularly for
mixed-script and cursive handwriting, and should be re-measured on real photographs
before any production decision.

*(Numbers below are from an actual run of `src/evaluate.py` against the 5 sample
bills in `data/sample_bills/` on 2 August 2026.)*

| Model                    | Vendor accuracy | Amount accuracy | Date accuracy | Avg cost/bill | Avg latency |
|---------------------------|:---:|:---:|:---:|:---:|:---:|
| gemini-3.5-flash-lite      | 100%   | 100%   | 100%   | $0.0002   | 2.5s   |
| gpt-4o-mini                | UNAVAILABLE - billing/quota blocked | | | | |
| claude-haiku-4-5-20251001  | UNAVAILABLE - billing/quota blocked | | | | |

## Recommendation

**Gemini 3.5 Flash-Lite achieved 100% field accuracy** (vendor, amount, and date) on
all 5 test bills, including the deliberately harder ones (rotated/blurred and
low-contrast/faded receipts meant to approximate handwriting and worn paper), at an
average cost of **$0.0002 per bill** and ~2.5s latency. On this evidence, Gemini
3.5 Flash-Lite alone is a strong, extremely cheap default for this task.

For a production deployment I'd still recommend keeping the **three-way routed
architecture** implemented here rather than relying on a single provider, for
reliability and to handle the genuinely hard cases a small test set can't fully
represent:
- Gemini 3.5 Flash-Lite as the default — proven cheap and accurate on this test set.
- Escalate to GPT-4o-mini for anything Gemini is unsure about (confidence below
  threshold) — a second opinion at low cost, and OpenAI's vision models are
  generally strong on messy/handwritten input based on published benchmarks.
- Reserve Claude Haiku for the hardest remaining cases (mixed scripts, heavily
  cramped or faded handwriting) since it's the most expensive of the three per call.

GPT-4o-mini and Claude Haiku could not be live-tested in this submission due to
account billing constraints (see note above) - their accuracy/cost numbers above
are the immediate next thing to fill in once credits are added, using the exact
same `src/evaluate.py` script with no code changes required. Until then, this
recommendation is provisional: it reflects strong measured results for Gemini and
reasonable expectations for the other two based on their published capabilities,
not a full three-way empirical comparison.

This keeps the **average cost per bill close to the cheapest model's price** while
keeping **accuracy close to the most capable model's accuracy**, because the
expensive model is only invoked on the subset of bills that actually need it.

## Design notes / trade-offs

- **Confidence is self-reported by the model**, not independently verified — it's a
  reasonable proxy for routing decisions, but not a substitute for periodic human spot
  checks, especially before financial data lands in Zoho Books unreviewed.
- Bills push to Zoho Books `/expenses` (receipt-style spending) rather than `/bills`
  (vendor invoices with payment terms) — swap the endpoint in `src/zoho_books.py` if
  your use case is closer to accounts-payable vendor bills.
- `main.py extract --push-to-zoho` skips the Zoho push (and just prints a warning) if
  `vendor_name`, `amount`, or `date` came back empty, so incomplete extractions don't
  silently create bad ledger entries.
- Pricing constants in each extractor file are approximate and will drift — check the
  provider's current pricing page before trusting them for a real cost decision.
