# Lift Lab

**How much revenue does each Klaviyo flow really cause?**

Attribution counts every sale a flow *touched*, including sales that would have happened anyway.
Lift Lab randomly holds some shoppers out of a flow, compares the two groups, and uses a model
designed for small brands to say **keep**, **stop**, or **keep testing**.

> Status: works end to end with a Klaviyo test account. The dashboard creates tests, analyzes them
> from Klaviyo events, and saves each verdict back to Klaviyo as a tag on the flow.

## Run it locally
Needs Python 3.12 or newer. No Klaviyo account is needed for these commands.

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/liftlab dashboard       # opens in your browser
.venv/bin/liftlab demo            # the same analysis as text
.venv/bin/liftlab benchmark --stores 50
.venv/bin/liftlab peeking --stores 50
.venv/bin/pytest -q
```

### With a Klaviyo test account
Copy `.env.example` to `.env`, add a private API key, and use an account with no real customers.

```bash
.venv/bin/liftlab seed            # load synthetic shoppers (no email or phone, can't be messaged)
.venv/bin/liftlab analyze         # analyze every Lift Lab test in the account
.venv/bin/liftlab probe create    # draft flows, without messages, that test the holdout
# Turn both flows on in Klaviyo, then:
.venv/bin/liftlab probe enter     # send synthetic shoppers through; repeat to test re-entry
.venv/bin/liftlab probe report    # processing can take 10 minutes
.venv/bin/liftlab probe purchases # add synthetic orders with a known effect, to analyze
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

### Don't stop at the first verdict
The same 300 flows, analyzed every two weeks. Reproduce with `liftlab peeking --stores 50`.

| | Wait 12 weeks | Act on the first verdict |
|---|---|---|
| Flows with a keep or stop verdict | 37% | 49% |
| Wrong verdicts, among those | 12% | 19% |
| False alarms on flows that do nothing | 13% | 25% |

Looking early gives more answers, but more of them are wrong. Choose a test length and stick to it.

## Limits
- Holding shoppers out can cost sales. The tool reports an estimate of that cost.
- The tool warns about stopping early but does not correct for it or prevent it.
- The holdout was tested live with 200 synthetic shoppers and two flows without messages. The split,
  the exclusion of held-out shoppers and stable groups on re-entry all worked. Copying a
  flow with an email was tested as a draft only; no message has been sent.
- The live analysis used synthetic orders. Klaviyo chose the groups; we then generated orders with a
  known effect. One flow had a real effect and one had none, and Lift Lab got both right. That shows
  the pipeline works, not how accurate it is; the simulations above measure accuracy.

## How AI was used
Claude Code (Anthropic) helped with research, design, code, tests and documentation.

## Third-party materials
NumPy, pandas, SciPy, PyMC, nutpie, HTTPX, FastAPI, Uvicorn, ArviZ (installed with PyMC); pytest and Ruff for development.
Klaviyo's public [OpenAPI specification](https://github.com/klaviyo/openapi) was used as reference.
All shopper data is synthetic.
