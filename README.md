# Lift Lab

**How much revenue does each Klaviyo flow really cause?**

Attribution counts every sale a flow *touched*, including sales that would have happened anyway.
Lift Lab randomly holds some shoppers out of a flow, compares the two groups, and uses a model
designed for small brands to say **keep**, **stop**, or **keep testing**.

> Status: the science core works on synthetic data, and the holdout works in live Klaviyo flows. A
> dashboard shows the results and creates new tests. Analyzing those new tests automatically is next.

## Run it locally
Needs Python 3.12 or newer. No Klaviyo account is needed for these commands.

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/liftlab dashboard       # opens in your browser
.venv/bin/liftlab demo            # the same analysis as text
.venv/bin/liftlab benchmark --stores 50
.venv/bin/pytest -q
```

### With a Klaviyo test account
Copy `.env.example` to `.env`, add a private API key, and use an account with no real customers.

```bash
.venv/bin/liftlab seed            # load synthetic shoppers (no email or phone, can't be messaged)
.venv/bin/liftlab analyze         # pull them back and estimate lift
.venv/bin/liftlab probe create    # draft flows, without messages, that test the holdout
# Turn both flows on in Klaviyo, then:
.venv/bin/liftlab probe enter     # send synthetic shoppers through; repeat to test re-entry
.venv/bin/liftlab probe report    # processing can take 10 minutes
```

## How it works
1. **Randomize inside Klaviyo.** `flow_builder.py` copies a flow as a draft with a random split in
   front. Each shopper's group is stamped on their profile, so it stays the same if they re-enter.
2. **Measure everyone assigned**, not only people who opened or clicked.
3. **Estimate with a hierarchical Bayesian model.** Flows with little data borrow strength from the
   store's other flows. Purchase rate and order size are modeled separately, because a coupon can
   raise one and shrink the other.
4. **Decide.** The tool gives a verdict only when it is at least 90% sure of the direction.

## Does it work? (simulated data)
50 random synthetic stores, 300 flows, 12 weeks each, 30% held out. True effects are known.
Reproduce with `liftlab benchmark --stores 50`.

| Method | Typical error, $ per shopper | 90% ranges that contain the truth |
|---|---|---|
| Attribution (5-day, opened) | 3.63 | n/a |
| Simple A/B comparison | 1.10 | 89% |
| **Lift Lab** | **0.86** | 89% |

Lift Lab gave a keep or stop verdict for 37% of flows, and 12% of those verdicts were wrong,
in line with its 90% confidence rule. For the rest it said it wasn't sure.

These results depend on the simulator's assumptions, such as keener shoppers opening more email.

## Limits
- Holding shoppers out can cost sales. The tool reports an estimate of that cost.
- Checking results repeatedly and stopping early has not been tested yet.
- The holdout was tested live with 200 synthetic shoppers and two flows without messages. The split,
  the exclusion of held-out shoppers and stable groups on re-entry all worked. Copying a
  flow with an email was tested as a draft only; no message has been sent.
- The dashboard counts shoppers in new tests but does not analyze their sales yet.

## How AI was used
Claude Code (Anthropic) helped with research, design, code, tests and documentation.

## Third-party materials
NumPy, pandas, SciPy, PyMC, nutpie, HTTPX, Streamlit, Plotly, ArviZ (installed with PyMC); pytest and Ruff for development.
Klaviyo's public [OpenAPI specification](https://github.com/klaviyo/openapi) was used as reference.
All shopper data is synthetic.
