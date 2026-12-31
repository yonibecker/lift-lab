from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from liftlab.benchmark import analyze, experiments_for, run_benchmark, score
from liftlab.decide import decide
from liftlab.klaviyo import probe
from liftlab.klaviyo.client import Klaviyo, load_key
from liftlab.klaviyo.sync import (
    SEED_AS_OF,
    SEED_FLOWS,
    SEED_HOLDOUT,
    SEED_WEEKS,
    pull_assignments,
    pull_events,
    push_store,
    seed_store,
)
from liftlab.measure import summarize
from liftlab.model import LiftModel
from liftlab.simulate import DEMO_FLOWS, ORDER, START, simulate_store

SNAPSHOT = Path("data/probe_before.json")
ROUND = Path("data/probe_round.txt")


def main() -> None:
    parser = argparse.ArgumentParser(prog="liftlab", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="analyze one synthetic store")
    demo.add_argument("--weeks", type=int, default=12)
    demo.add_argument("--holdout", type=float, default=0.3)
    demo.add_argument("--seed", type=int, default=0)
    bench = commands.add_parser("benchmark", help="check accuracy over many synthetic stores")
    bench.add_argument("--stores", type=int, default=40)
    bench.add_argument("--weeks", type=int, default=12)
    bench.add_argument("--seed", type=int, default=1)
    commands.add_parser("seed", help="load 200 synthetic shoppers into a Klaviyo test account")
    commands.add_parser("analyze", help="pull the seeded flows from Klaviyo and analyze them")
    commands.add_parser("dashboard", help="open the dashboard in your browser")
    probe_cmd = commands.add_parser("probe", help="check our holdout live (no messages)")
    probe_cmd.add_argument("step", choices=["create", "enter", "report"])
    args = parser.parse_args()
    if args.command == "demo":
        _demo(args)
    elif args.command == "seed":
        shoppers = push_store(_client(), seed_store())
        print(f"Sent {shoppers} synthetic shoppers. Older events can take 30+ minutes to appear.")
    elif args.command == "dashboard":
        app = Path(__file__).with_name("dashboard.py")
        raise SystemExit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(app)]))
    elif args.command == "analyze":
        _analyze()
    elif args.command == "probe":
        _probe(args.step)
    else:
        for name, value in score(
            run_benchmark(args.stores, weeks=args.weeks, seed=args.seed)
        ).items():
            print(f"{name:26} {value:8.3f}" if isinstance(value, float) else f"{name:26} {value:8}")


def _demo(args: argparse.Namespace) -> None:
    store = simulate_store(weeks=args.weeks, holdout=args.holdout, seed=args.seed)
    result = analyze(
        store, DEMO_FLOWS, LiftModel(len(DEMO_FLOWS)), weeks=args.weeks, holdout=args.holdout
    )
    print(f"SIMULATED store, {args.weeks} weeks. Revenue from shoppers who got each flow:\n")
    print(f"{'Flow':20}{'Attributed':>11}{'True':>9}{'Lift Lab (90% range)':>28}  Verdict")
    for flow, r in result.iterrows():
        n = r.treated
        span = f"{_usd(r.estimate * n)} ({_usd(r.low * n)} to {_usd(r.high * n)})"
        note = f", about {r.extra_weeks:.0f} more weeks" if r.verdict == "KEEP_TESTING" else ""
        print(
            f"{flow:20}{_usd(r.attributed_per_shopper * n):>11}{_usd(r.true_per_shopper * n):>9}"
            f"{span:>28}  {r.verdict}{note}"
        )
    print(f"\nSales given up by holding shoppers out: "
          f"about {_usd(result.holdout_cost_per_week.sum())} per week")


def _client() -> Klaviyo:
    return Klaviyo(load_key())


def _analyze() -> None:
    client = _client()
    metrics = [f.trigger for f in SEED_FLOWS] + [ORDER]
    events = pull_events(client, metrics, START)
    groups = pull_assignments(client, [f.name for f in SEED_FLOWS])
    summary = summarize(events, groups, experiments_for(SEED_FLOWS, SEED_HOLDOUT), SEED_AS_OF)
    result = decide(LiftModel(len(SEED_FLOWS)).fit(summary), summary, SEED_WEEKS)
    print(f"From Klaviyo: {len(events)} events, {len(groups)} assignments (synthetic shoppers)\n")
    for flow, r in result.iterrows():
        span = f"(${r.low:.2f} to ${r.high:.2f})"
        print(f"{flow:20} ${r.estimate:6.2f} per shopper {span}  {r.verdict}")


def _probe(step: str) -> None:
    client, now = _client(), pd.Timestamp.now(tz="UTC").floor("s")
    if step == "create":
        ids = client.metric_ids()
        if probe.TRIGGER not in ids:
            client.record_events(probe.shoppers("setup", now)[:1], backfill=True)
            print("Created the trigger metric. Run this again in a minute.")
            return
        for key in probe.KEYS:
            definition = probe.probe_definition(ids[probe.TRIGGER], key)
            flow_id = client.create_draft_flow(f"Lift Lab {key} (no messages)", definition)
            print(f"Created draft flow {flow_id}: https://www.klaviyo.com/flow/{flow_id}/edit")
        return
    SNAPSHOT.parent.mkdir(exist_ok=True)
    last_round = ROUND.read_text() if ROUND.exists() else None
    if step == "enter":
        snapshot = probe.snapshot(client)
        if len(snapshot) and not probe.finished(snapshot, last_round):
            print("The last round is still being processed. Try again in a few minutes.")
            return
        if len(snapshot):
            snapshot.to_json(SNAPSHOT)
        round_name = f"round-{now.isoformat()}"
        client.record_events(probe.shoppers(round_name, now), backfill=False)
        ROUND.write_text(round_name)
        print(f"Sent {probe.N_SHOPPERS} synthetic shoppers into the probe flows.")
        return
    before = pd.read_json(SNAPSHOT) if SNAPSHOT.exists() else None
    current = probe.snapshot(client)
    print(f"{len(current)} of {probe.N_SHOPPERS} shoppers have been through a probe flow")
    if not probe.finished(current, last_round):
        print("NOT FINISHED: some shoppers are still being processed, or a step isn't working.")
    for name, ok in probe.report(current, before).items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")


def _usd(x: float) -> str:
    return f"-${-x:,.0f}" if round(x) < 0 else f"${abs(x):,.0f}"


if __name__ == "__main__":
    main()
