# Lift Lab

Entry for the **Klaviyo Winter 2027 Hackathon** ("Level Up Klaviyo"). Solo project by an
undergraduate data science major, who must be able to explain every modeling choice.

**The question:** "Klaviyo says this flow made $10,000. How much would we have made anyway?"

**The pitch:** attribution counts sales a flow *touched*. Lift Lab estimates sales a flow *caused*,
using a randomized holdout per flow and a Bayesian model built for small brands. It then says
keep, stop, or wait, and puts the answer back into Klaviyo.

## Hard rules (breaking one can disqualify the entry)
- **Synthetic shoppers only.** No real customer or personal data in code, tests, screenshots,
  video or the Klaviyo account. Shoppers in Klaviyo
  have only an `external_id` starting `liftlab-synthetic-`, never an email or phone.
- **Never send messages.** Create flows as **draft**. Turning a flow live is the user's action.
- **Never commit or print a key.** Read `KLAVIYO_API_KEY` from the environment or `.env`.
- **Original work.** List third-party libraries, datasets and AI tools in README.md as they are added.
- No GPL/AGPL dependencies: Klaviyo gets broad rights to the submission, and full ownership if it wins.
- Don't commit the Hillstrom dataset. Link to it, and check its usage terms before using it.
- Never report a number that a script in this repo did not produce. Label simulated results as simulated.

## Deadlines (11:59 PM EST)
- **Jan 3, 2027:** RSVP form. **Jan 17, 2027:** submission.
- Submit: GitHub repo, video of 5 minutes or less, and a README covering the problem, how it works,
  AI use, how to run it locally, and third-party materials.

## Judging: 25 points each
| Criterion | How we earn it |
|---|---|
| Creativity | Small-data causal inference. Holdouts themselves are not new, so don't claim they are. |
| Klaviyo use | Randomization runs *inside* the flow; events come from the API; results go back to Klaviyo |
| Technical execution | Tests, calibration against known truth, safe API client |
| Impact and completeness | One clear verdict per flow; works end to end from a clean clone |

From the official site (winter-hackathon.klaviyo.com), read Dec 31, 2026:
- Tie-breaker: Technical execution score, then **README clarity**.
- "AI is neither required nor penalized"; a bolt-on AI feature earns no extra credit.
- "Is Klaviyo central, with the right API for each job?" Expected effort: about 10-20 hours.
- They link a sample README template on Google Drive. Follow it for the final README.
- Sample data: Klaviyo's built-in generator makes only 10 profiles, once, with no holdout groups. Too
  small to test lift, so we use our simulator.

A finished small project beats an unfinished big one. Protect the last 3 days for README and video.

## Architecture
```
simulate.py  synthetic store with KNOWN true lift  -> events + assignments (same shape as Klaviyo)
klaviyo/     flow_builder.py: adds a holdout to a flow definition
             client.py: API reads and guarded writes. sync.py: tables <-> Klaviyo
             probe.py: live check that Klaviyo runs the holdout as designed
measure.py   events + assignments -> per-flow, per-arm counts, and a check on the random split
model.py     hierarchical Bayesian model -> posterior of incremental $ per shopper
decide.py    posterior -> KEEP / STOP / KEEP_TESTING / NO_CLEAR_EFFECT
benchmark.py many random stores -> is the model accurate and calibrated?
report.py    everything the dashboard shows, with no UI code
web/         server.py: FastAPI JSON API on 127.0.0.1 only. static/: plain HTML, CSS and JS, no build
cli.py       dashboard, demo, benchmark, peeking, seed, analyze, probe create|enter|report|purchases
```
`measure`, `model` and `decide` must not know whether data is simulated or from Klaviyo.

## Statistical contract (don't change casually; rerun the benchmark if you do)
- **Estimand:** incremental revenue per *eligible* shopper within `window_days` of first flow entry.
- **Intent to treat:** compare everyone assigned. Never condition on opens, clicks or delivery,
  because those happen after assignment and bias the result.
- **Randomization unit:** profile, per flow. Assignment is sticky on re-entry; analyze first entry only.
- **Complete windows only:** drop shoppers whose window hasn't finished as of the analysis date.
- **Sample ratio check:** if the observed split is wildly off (p < 0.001), refuse to give a verdict.
- **Model:** purchase = Binomial with logit(base_f + lift_f * treated). Log order value = Normal, with
  its own treatment effect because coupons can shrink orders. Flow effects are partially pooled.
- **Repeated looks:** acting on the first verdict raised wrong verdicts from 12% to 19%, and false
  alarms on useless flows from 13% to 25% (`liftlab peeking --stores 50`, simulated). Never claim the
  tool is safe to monitor continuously. A stricter early threshold is a possible fix, not built.
- Report the holdout's cost as well as its findings.

## Klaviyo API facts
Source: official OpenAPI spec on GitHub (`klaviyo/openapi`, `openapi/stable/apis/*.json`),
revision `2026-10-15`, read Dec 31, 2026. `developers.klaviyo.com` was blocked in the cloud session.
- Base `https://a.klaviyo.com/api`; headers `Authorization: Klaviyo-API-Key <key>` and `revision: 2026-10-15`.
- `POST /flows`: full definition, new actions use `temporary_id`. Limits 1/s, 15/min, **100/day**.
- `profile-sample` is a native random-split condition. `update-profile` can stamp a property.
- `POST /flow-actions` can insert into an existing flow, but **not** conditional splits. So we create
  a draft copy of the flow with the holdout in front, and never touch the original.
- `GET /events`: filter by `metric_id` and `datetime`, up to 1000 per page.
- Bulk event creation: 1000 per request. **`backfill: true` records events without triggering flows**;
  always set it when seeding.
- **Klaviyo silently discards `@example.com` profiles and events** (returns success, stores nothing).
  Tested live Dec 31, 2026. `external_id`-only shoppers work and appear within seconds.
- Flow definitions: custom properties must be written `properties['name']` everywhere, and
  `update-profile` must use operator `create` when the property doesn't exist yet (`update` is
  rejected). The published schema does not mention either; found live.
- A draft flow with our holdout was accepted and read back unchanged (probe flows X9N7N3, U7k94i).
- **Older events load slowly.** Events up to 5 hours old were readable within seconds. The 554 seeded
  events (weeks old) took roughly half an hour. All arrived, and the pulled counts matched the
  originals exactly. Seed well before a demo.
- Flow definitions include the account owner's sender email. Never display, log or commit it.
- Free plan (from search summaries, unconfirmed): 250 active profiles, 500 emails/month. Large-sample
  evidence therefore comes from the simulator; the live account proves the integration.

- Tests are found by reading flow definitions, so Klaviyo is the only record of them.
- `flow-values-reports` (Klaviyo's own attribution) is wired in but has never returned real values here.

### Design assumptions, tested live Dec 31, 2026 (`liftlab probe`, 200 synthetic shoppers, 2 flows)
1. VERIFIED: conditions inside one `condition_group` are OR. The holdout depends on this.
2. VERIFIED: a null link ends the path. No held-out shopper reached the original flow.
3. VERIFIED: no sign that `profile-sample` draws are related across flows (77 and 81 of 200 held out,
   target 80).
4. VERIFIED: copied emails keep their template, subject and sender (tested on a draft). The email's
   old message `id` must be removed first or the API rejects the flow.
5. VERIFIED: groups are sticky. All 242 treated entries went through again; nobody changed group.

Flow processing is queued: 200 shoppers took between about 3 and 10 minutes. Don't run it live on video.

## Commands
```bash
python -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/liftlab demo                 # one synthetic store, truth vs attribution vs Lift Lab
.venv/bin/liftlab benchmark --stores 40
.venv/bin/pytest -q && .venv/bin/ruff check .
```

## Roadmap
- [x] M1 Science core: simulator, measurement, model, decisions, benchmark, holdout flow builder
- [x] M2 Klaviyo client; seed synthetic shoppers; round trip; holdout verified live
- [x] M3a Dashboard; create the draft test from the UI
- [x] M3b Analyze every test in the account; save verdicts to Klaviyo as flow tags (both tested live)
- [x] M4a Early-stopping study
- [ ] M4b (by Jan 12) Hillstrom validation. Stretch: uplift modeling
- [ ] M5 (by Jan 14) Feature freeze, clean-clone test, README
- [ ] M6 (by Jan 16) Video and submission, a day early

## Working style
- Plain words in the UI: "sales caused by this flow", not "posterior mean ITT".
- Prefer small, typed, tested functions. Add a test with every behavior.
- Report results that look bad. If the benchmark misses its target, say so and fix the model.
