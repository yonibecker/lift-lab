from __future__ import annotations

import argparse
import threading
import time
import webbrowser
from pathlib import Path

import pandas as pd

from liftlab.benchmark import (
    analyze,
    run_benchmark,
    run_peeking_study,
    score,
    score_peeking,
)
from liftlab.klaviyo import probe
from liftlab.klaviyo.client import Klaviyo, load_key
from liftlab.klaviyo.sync import (
    SEED_FLOWS,
    create_seed_tests,
    list_flows,
    push_store,
    seed_store,
)
from liftlab.model import LiftModel
from liftlab.report import live_tests
from liftlab.simulate import DEMO_FLOWS, simulate_store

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
    peek = commands.add_parser("peeking", help="does stopping early cause more mistakes?")
    peek.add_argument("--stores", type=int, default=40)
    peek.add_argument("--seed", type=int, default=1)
    seed = commands.add_parser("seed", help="load examples into a test account")
    seed.add_argument("--tests-only", action="store_true", help="skip shoppers loaded earlier")
    live = commands.add_parser("analyze", help="analyze every Lift Lab test in Klaviyo")
    live.add_argument("--window-days", type=int, default=14)
    dashboard = commands.add_parser("dashboard", help="open the dashboard")
    dashboard.add_argument("--port", type=int, default=8600)
    probe_cmd = commands.add_parser("probe", help="check our holdout live (no messages)")
    probe_cmd.add_argument("step", choices=["create", "enter", "report", "purchases"])
    args = parser.parse_args()
    if args.command == "demo":
        _demo(args)
    elif args.command == "seed":
        client = _client()
        if not args.tests_only:
            _seed_history(client)
        created = create_seed_tests(client)
        print(f"Created {len(created)} draft example tests.")
    elif args.command == "dashboard":
        _dashboard(args.port)
    elif args.command == "analyze":
        _analyze(args.window_days)
    elif args.command == "probe":
        _probe(args.step)
    elif args.command == "peeking":
        _print_scores(score_peeking(run_peeking_study(args.stores, seed=args.seed)))
    else:
        _print_scores(score(run_benchmark(args.stores, weeks=args.weeks, seed=args.seed)))


def _print_scores(scores: dict[str, float]) -> None:
    for name, value in scores.items():
        print(f"{name:36} {value:8.3f}" if isinstance(value, float) else f"{name:36} {value:8}")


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


def _seed_history(client: Klaviyo) -> None:
    shoppers = push_store(client, seed_store())
    print(f"Sent {shoppers} synthetic shoppers. Older events can take 30+ minutes to appear.")
    wanted = {f.trigger for f in SEED_FLOWS}
    for _ in range(12):  # the draft tests need these metrics to exist
        if wanted <= client.metric_ids().keys():
            return
        time.sleep(5)


def _dashboard(port: int) -> None:
    import uvicorn

    url = f"http://127.0.0.1:{port}"
    print(f"Lift Lab is running at {url} (press Ctrl+C to stop)")
    threading.Timer(1.5, webbrowser.open, [url]).start()
    # Only this computer can connect, because the server can create flows with your key.
    uvicorn.run("liftlab.web.server:app", host="127.0.0.1", port=port, log_level="warning")


def _client() -> Klaviyo:
    return Klaviyo(load_key())


def _analyze(window_days: int) -> None:
    client = _client()
    now = pd.Timestamp.now(tz="UTC")
    for test in live_tests(LiftModel, client, list_flows(client), window_days=window_days, now=now):
        print(f"\n{test.name}: {test.treatment} got it, {test.control} held out")
        if r := test.result:
            print(f"  Caused {_usd(r.caused)} ({_usd(r.low)} to {_usd(r.high)})  {r.advice}")
        else:
            print(f"  No finished sales windows yet. First: {test.first_result or 'no shoppers'}")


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
    if step == "purchases":
        orders = probe.purchases(client)
        client.record_events(orders, backfill=True)
        print(f"Recorded synthetic orders for {len(orders)} shoppers.")
        return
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
