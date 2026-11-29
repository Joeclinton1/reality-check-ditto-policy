#!/usr/bin/env python
"""Devin dev harness: run candidate policies on fixed panels and compare paired results.

Usage (from project root /workspace/rc-ditto-63112833, with .venv/bin/python):
  devin/bin/devrun.py run --candidate DIR --name NAME [--panels public128,priority144,broad392] [--jobs 32]
  devin/bin/devrun.py compare BASE_NAME CAND_NAME [--panels ...] [--verbose]
  devin/bin/devrun.py one --candidate DIR --panel broad392 --task TASK_ID --block BLOCK [--frames OUTDIR --every 10]
  devin/bin/devrun.py list-panel PANEL
Results go to devin/results/NAME/PANEL/cases/*.json (+ summary.json). Exact paired comparisons are valid
because simulation is deterministic for the same seed and actions.
"""
import argparse, contextlib, io, json, multiprocessing, os, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace
from pathlib import Path
from statistics import mean

ROOT = Path("/workspace/rc-ditto-63112833")
SEL = ROOT / "selector-work"
SRC = SEL / "strict-v3-source"
D = SEL / "prospective-confirmation-v3"
WEIGHTS = ROOT / "practice-image/v13/rootfs/candidates/combined/weights"
RESULTS = ROOT / "devin/results"
sys.path.insert(0, str(SEL)); sys.path.insert(0, str(SRC))
for k, v in dict(MUJOCO_GL="egl", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                 OPENCV_FOR_THREADS_NUM="1", PYTHONDONTWRITEBYTECODE="1", RC_RENDER_OFFSAMPLES="0",
                 RC_SAFETY_STOP="enforce", PYTHONUTF8="1").items():
    os.environ.setdefault(k, v)

PANELS = ("public128", "priority144", "broad392", "freshpub128", "holdout392", "priority_holdout144")
DEFAULT = "public128,priority144,broad392,freshpub128,holdout392,priority_holdout144"


def jread(p):
    return json.loads(Path(p).read_text())


def panel_items(name):
    """Return list of (case, block, seed, profile)."""
    items = []
    if name in ("public128", "freshpub128"):
        p = jread(D / "strict-public-128-panel.json")
        for case in p["cases"]:
            for draw, seed in case["keys"]:
                if name == "freshpub128":
                    seed = seed + 120_000  # 159_400_000.. fresh public starts
                items.append((case, draw, seed, {}))
    elif name in ("priority144", "priority_holdout144"):
        p = jread(D / "priority-proxy-panel.json")
        for case in p["cases"]:
            for block, seed in case["keys"]:
                if name == "priority_holdout144":
                    seed = seed + 200_000
                items.append((case, block, seed, p["public_profile"]))
    elif name in ("broad392", "holdout392"):
        p = jread(D / "ablation-manifest.json")
        cases = {c["task_id"]: c for c in p["cases"]}
        for task, block, seed in sorted(map(tuple, p["seed_keys"])):
            if name == "holdout392":
                seed = seed + 1_000_000  # 972_xxx namespace, unseen starts
                block = block + 10
            items.append((cases[task], block, seed, p["proxy_profile"]))
    else:
        raise SystemExit(f"unknown panel {name}")
    return items


def worker(case, block, seed, profile, repo, weights, out_file, frames=None, every=10, log_file=None):
    from evaluation.quick import ImageReader, policy_factory, rollout
    from rc_engine.tasks import variation
    from rc_engine.tasks.tabletop import TableTask, TabletopEnv
    previous = variation.PUBLIC
    entry = case["entry"]
    if entry is not None:
        variation.PUBLIC = replace(previous, **profile)
    start = time.monotonic()
    env = None
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            env = TabletopEnv(TableTask.from_json(entry) if entry else case["task_id"])
            env.render = False
            if frames:
                import cv2
                Path(frames).mkdir(parents=True, exist_ok=True)
                orig = env.step
                def step(action, _orig=orig):
                    r = _orig(action)
                    if env.step_count % every == 0 or r.done:
                        imgs = [env._grab(env.data, cam.name, (cam.width, cam.height)) for cam in env.spec.cameras]
                        import numpy as np
                        cv2.imwrite(str(Path(frames) / f"{env.step_count:04d}.jpg"),
                                    cv2.cvtColor(np.concatenate(imgs, axis=1), cv2.COLOR_RGB2BGR))
                    return r
                env.step = step
            with policy_factory(repo, weights) as build:
                policy = build()
                initial = env.reset(0)
                reader = ImageReader(env)
                for _ in range(3):
                    policy.act(reader.envelope("warmup-breadth", initial))
                row = rollout(env, policy, seed, 1200, act_budget_seconds=60.0)
            row["instruction"] = env.spec.sentence()
    except Exception as exc:  # record harness failures as rows
        row = {"seed": seed, "steps": 1200, "score": 0.0, "success": False, "quality": 0.0, "end_reason": "harness_error",
               "exception": f"{type(exc).__name__}: {exc}", "protective_stop": None, "goals": [], "action_sha256": "",
               "policy_compute_seconds": 0.0, "instruction": ""}
    finally:
        if env is not None:
            env.close()
        variation.PUBLIC = previous
    row.update(task_id=case["task_id"], family=case["family"], block=block, public=entry is None,
               number_of_goals=case["number_of_goals"], ordered=case["ordered"],
               wall_seconds=round(time.monotonic() - start, 3))
    if log_file:
        Path(log_file).write_text(buf.getvalue())
    if out_file:
        Path(out_file).write_text(json.dumps(row, indent=1) + "\n")
    return row


def key(row):
    return f"{row['task_id']}-{row['block']}"


def summarize(rows):
    if not rows:
        return {}
    out = {"n": len(rows), "holds": sum(r["success"] for r in rows), "points": mean(r["score"] for r in rows),
           "stops": sum(r["end_reason"] == "protective_stop" for r in rows),
           "budget": sum(r["end_reason"] == "act_budget_exceeded" for r in rows),
           "errors": sum(r["end_reason"] in ("policy_error", "harness_error") for r in rows),
           "max_policy_s": max(r.get("policy_compute_seconds", 0) for r in rows)}
    pub = [r for r in rows if r["public"]]
    prox = [r for r in rows if not r["public"]]
    if pub and prox:  # contest-weighted: public 25%, family-balanced proxies 75%
        fam = defaultdict(list)
        for r in prox:
            fam[r["family"]].append(r["score"])
        out["public_mean"] = mean(r["score"] for r in pub)
        out["family_proxy_mean"] = mean(mean(v) for v in fam.values())
        out["weighted"] = 0.25 * out["public_mean"] + 0.75 * out["family_proxy_mean"]
    elif prox:
        fam = defaultdict(list)
        for r in prox:
            fam[r["family"]].append(r["score"])
        out["family_proxy_mean"] = mean(mean(v) for v in fam.values())
    return out


def load(name, panel):
    d = RESULTS / name / panel / "cases"
    return {p.stem: json.loads(p.read_text()) for p in d.glob("*.json")} if d.exists() else {}


def cmd_run(args):
    repo, weights = Path(args.candidate).resolve(), Path(args.weights).resolve()
    args.jobs = min(args.jobs, int(os.environ.get("DEVRUN_MAX_JOBS", "8")))  # ~3 GB RSS per worker; shared box
    if not (repo / "manifest.json").exists():
        raise SystemExit("candidate must contain manifest.json")
    for panel in args.panels.split(","):
        out = RESULTS / args.name / panel
        (out / "cases").mkdir(parents=True, exist_ok=True)
        items = panel_items(panel)
        if args.only:
            only = set(args.only.split(","))
            items = [it for it in items if f"{it[0]['task_id']}-{it[1]}" in only or it[0]["family"] in only
                     or it[0]["task_id"] in only]
        todo = [it for it in items if args.force or not (out / "cases" / f"{it[0]['task_id']}-{it[1]}.json").exists()]
        t0 = time.monotonic()
        print(f"[{args.name}] {panel}: {len(todo)}/{len(items)} to run, jobs={args.jobs}", flush=True)
        (out / "run.json").write_text(json.dumps({"candidate": str(repo), "weights": str(weights),
                                                  "started": time.time()}, indent=1))
        for attempt in range(3):
            if attempt:
                todo = [it for it in todo if not (out / "cases" / f"{it[0]['task_id']}-{it[1]}.json").exists()]
            if not todo:
                break
            try:
                with ProcessPoolExecutor(max_workers=args.jobs, mp_context=multiprocessing.get_context("fork")) as pool:
                    futs = [pool.submit(worker, c, b, s, prof, repo, weights, out / "cases" / f"{c['task_id']}-{b}.json")
                            for c, b, s, prof in todo]
                    for f in as_completed(futs):
                        f.result()
            except BrokenProcessPool:
                print(f"[{args.name}] {panel}: worker died abruptly; retrying unfinished cases", flush=True)
        rows = list(load(args.name, panel).values())
        s = summarize(rows)
        s["wall_seconds"] = round(time.monotonic() - t0, 1)
        (out / "summary.json").write_text(json.dumps(s, indent=1))
        print(f"[{args.name}] {panel}: " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}), flush=True)


def cmd_compare(args):
    tot = Counter()
    for panel in args.panels.split(","):
        a, b = load(args.base, panel), load(args.cand, panel)
        ks = sorted(a.keys() & b.keys())
        if not ks:
            continue
        ra, rb = [a[k] for k in ks], [b[k] for k in ks]
        sa, sb = summarize(ra), summarize(rb)
        gained = [k for k in ks if not a[k]["success"] and b[k]["success"]]
        lost = [k for k in ks if a[k]["success"] and not b[k]["success"]]
        changed = [k for k in ks if a[k].get("action_sha256") != b[k].get("action_sha256")]
        both = [k for k in ks if a[k]["success"] and b[k]["success"]]
        dsteps = sum(b[k]["steps"] - a[k]["steps"] for k in both)
        line = (f"{panel:20s} n={len(ks):3d} holds {sa['holds']}->{sb['holds']} (+{len(gained)}/-{len(lost)}) "
                f"pts {sa['points']:.3f}->{sb['points']:.3f} ({sb['points']-sa['points']:+.3f}) "
                f"stops {sa['stops']}->{sb['stops']} changed={len(changed)} dsteps(both-held)={dsteps:+d}")
        if "weighted" in sa:
            line += f" weighted {sa['weighted']:.3f}->{sb['weighted']:.3f}"
        print(line)
        if args.verbose or gained or lost:
            for k in gained:
                print(f"   + {k} {a[k]['score']:.1f}->{b[k]['score']:.1f}")
            for k in lost:
                print(f"   - {k} {a[k]['score']:.1f}->{b[k]['score']:.1f} {b[k]['end_reason']}")
        if args.verbose:
            for k in changed:
                if k not in gained and k not in lost:
                    print(f"   ~ {k} {a[k]['score']:.2f}->{b[k]['score']:.2f} steps {a[k]['steps']}->{b[k]['steps']}")
        missing = len(a) - len(ks), len(b) - len(ks)
        if any(missing):
            print(f"   (unmatched: base-only {missing[0]}, cand-only {missing[1]})")


def cmd_one(args):
    items = [it for it in panel_items(args.panel) if it[0]["task_id"] == args.task and str(it[1]) == str(args.block)]
    if not items:
        raise SystemExit("no such case; use list-panel")
    c, b, s, prof = items[0]
    out = Path(args.out or (ROOT / "devin/scratch" / f"one-{args.panel}-{args.task}-{b}"))
    out.mkdir(parents=True, exist_ok=True)
    row = worker(c, b, s, prof, Path(args.candidate).resolve(), Path(args.weights).resolve(), out / "row.json",
                 frames=(out / "frames") if args.frames else None, every=args.every, log_file=out / "policy.log")
    print(json.dumps({k: row.get(k) for k in ("seed", "score", "success", "steps", "end_reason", "quality_limit",
                                               "goals", "instruction", "policy_compute_seconds", "exception")}, indent=1))
    print("output:", out)


def cmd_list(args):
    for c, b, s, prof in panel_items(args.panel):
        print(f"{c['task_id']}-{b}\tseed={s}\tfamily={c['family']}\t{(c['entry'] or {}).get('instruction', '')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--candidate", required=True); r.add_argument("--name", required=True)
    r.add_argument("--panels", default=DEFAULT); r.add_argument("--jobs", type=int, default=6)
    r.add_argument("--weights", default=str(WEIGHTS)); r.add_argument("--only", default="")
    r.add_argument("--force", action="store_true")
    c = sub.add_parser("compare"); c.add_argument("base"); c.add_argument("cand")
    c.add_argument("--panels", default=DEFAULT); c.add_argument("--verbose", "-v", action="store_true")
    o = sub.add_parser("one"); o.add_argument("--candidate", required=True); o.add_argument("--panel", required=True)
    o.add_argument("--task", required=True); o.add_argument("--block", required=True)
    o.add_argument("--weights", default=str(WEIGHTS)); o.add_argument("--frames", action="store_true")
    o.add_argument("--every", type=int, default=10); o.add_argument("--out")
    l = sub.add_parser("list-panel"); l.add_argument("panel")
    a = ap.parse_args()
    {"run": cmd_run, "compare": cmd_compare, "one": cmd_one, "list-panel": cmd_list}[a.cmd](a)


if __name__ == "__main__":
    main()
