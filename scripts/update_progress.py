#!/usr/bin/env python3
"""Publish compact incremental progress for collected and running prime searches.

Usage: python3 scripts/update_progress.py [OUTPUT_ROOT ...] [--live]
OUTPUT_ROOT contains output_* folders with results_proth*.json.
New collected runs need a COLLECTED.txt marker; its contents are never published.
Does not commit, push, change Kaggle kernels or datasets, or edit proven primes.
"""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNELS = {k: f"pkapkaorg/cerebrum-proth-checkpointed-{k.lower()}" for k in ("CPU", "GPU")}
DEFAULT_TIERS = (2500, 5000, 10000, 20000, 35000, 50000, 75000, 100000, 150000)
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
TIMEOUT = re.compile(r"^(?:CPU )?PRST timeout on k=(\d+) n=(\d+):", re.M)
HEADER = re.compile(r"^=== (?:CPU )?(?:PRST )?tier (\d+) digits \(n=(\d+)\)", re.M | re.I)
FIELDS = ("candidates_tested", "composite", "proven", "unproven_candidates", "timeouts")
FENCE = chr(96) * 3


def num(v, default=0):
    return default if isinstance(v, bool) or not isinstance(v, (int, float)) else v


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(data):
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def tiers_sorted(values):
    return sorted(values, key=int)


def decode_log(text):
    text = ANSI.sub("", text)
    if text.strip().startswith("["):
        try:
            data = json.loads(text)
            if isinstance(data, list):
                return ANSI.sub("", "".join(str(x.get("data", "")) for x in data if isinstance(x, dict)))
        except ValueError:
            pass
    return text


def identify(data, path):
    if not isinstance(data, dict) or type(data.get("run")) is not int:
        return None
    name = Path(path).name.lower()
    if "cpu" in name or data.get("kernel") == "cpu":
        return "CPU", data["run"]
    if "gpu" in name or data.get("kernel") == "gpu" or "device" in data:
        return "GPU", data["run"]
    return None


def label(i):
    return f"{i[0]} {i[1]}"


def collection_time(directory):
    marker = directory / "COLLECTED.txt"
    if marker.is_file():
        lines = marker.read_text(encoding="utf-8", errors="replace").splitlines()
        if lines:
            m = re.match(r"Collected (\w{3} \d{1,2}, \d{4})(?: at (?:about )?(\d{1,2}):(\d{2}))?", lines[0])
            if m:
                try:
                    dt = datetime.strptime(m.group(1), "%b %d, %Y")
                    return dt.replace(hour=int(m.group(2) or 0), minute=int(m.group(3) or 0))
                except ValueError:
                    pass
    return None


def empty():
    return {f: 0 for f in FIELDS}


def build_progress(data, directory):
    finished = data.get("finished_proofs_this_run")
    if not isinstance(finished, list):
        raise ValueError("finished proof list is missing")
    snapshots = {}
    for k, t in (data.get("tiers_all") or {}).items():
        if not str(k).isdigit() or not isinstance(t, dict):
            continue
        gen = int(num(t.get("candidates_generated")))
        rejected = int(num(t.get("stensil_skips"))) + int(num(t.get("sieve_rejected", t.get("gpu_sieve_rejected"))))
        snap = {
            "n": int(num(t.get("n"))),
            "candidates_filtered": gen,
            "rejected_by_filters": rejected,
            "sieve_rejection_pct": round(100 * rejected / gen, 3) if gen else None,
            "cumulative_composite": int(num(t.get("composite"))),
        }
        if type(t.get("sieve_limit")) is int:
            snap["sieve_limit"] = t["sieve_limit"]
        snapshots[str(int(k))] = snap

    def read_group(pattern):
        paths = sorted(directory.glob(pattern))
        return "\n".join(decode_log(p.read_text(encoding="utf-8", errors="replace")) for p in paths) if paths else None

    # Summary files repeat log events; count timeouts from one source only.
    summary = read_group("summary_proth*.txt")
    log = read_group("*.log")
    if log is None:
        log = summary

    tiers, reports = {}, {}
    by_n = {v["n"]: k for k, v in snapshots.items() if v["n"]}

    def tier(tid):
        return tiers.setdefault(str(int(tid)), empty())

    for t in data.get("tiers_this_run") or data.get("tier_reports") or []:
        if isinstance(t, dict) and type(t.get("tier_target_digits")) is int:
            tier(t["tier_target_digits"])
    for m in HEADER.finditer((log or "") + "\n" + (summary or "")):
        tier(m.group(1))
        by_n.setdefault(int(m.group(2)), str(int(m.group(1))))

    for f in finished:
        tid = f.get("tier_target_digits", f.get("tier"))
        if tid is None and f.get("n") in by_n:
            tid = by_n[f["n"]]
        if tid is None:
            raise ValueError("a finished test has no tier")
        c = tier(tid)
        c["candidates_tested"] += 1
        result, lab = str(f.get("result", "")).lower(), str(f.get("label", "")).lower()
        if result == "composite" or lab.startswith("composite"):
            c["composite"] += 1
        else:
            c["unproven_candidates"] += 1
            if result in ("prime", "proven prime") or lab.startswith("proven prime"):
                st = str(int(tid))
                rec = {"k": int(f["k"]), "n": int(f.get("n", snapshots.get(st, {}).get("n")))}
                for field in ("witness_a", "digits"):
                    if type(f.get(field)) is int:
                        rec[field] = f[field]
                reports.setdefault(st, []).append(rec)

    timeouts = None
    if log is not None:
        matches = list(TIMEOUT.finditer(log))
        timeouts = len(matches)
        for m in matches:
            if int(m.group(2)) in by_n:
                tier(by_n[int(m.group(2))])["timeouts"] += 1

    totals = empty()
    for tid, c in tiers.items():
        c["sieve_rejection_pct"] = snapshots.get(tid, {}).get("sieve_rejection_pct")
        for field in FIELDS:
            totals[field] += c[field]
        if timeouts is None:
            c["timeouts"] = None
    totals["timeouts"] = timeouts

    active = data.get("active_checkpoints")
    if active is None:
        active = data.get("active_checkpoint")
    progress = {
        "schema": 1,
        "note": "Test counts cover this run only. Sieve percentages are cumulative at the end of the run. "
                "Timed-out tests and sieve survivors are unproven.",
        "runtime_seconds": num(data.get("total_seconds"), None),
        **totals,
        "errors": len(data["errors"]) if isinstance(data.get("errors"), list) else None,
        "saved_unfinished_tests": 1 if isinstance(active, dict) else len(active) if isinstance(active, list) else 0,
        "reported_prime_candidates": reports,
        "tiers": {k: tiers[k] for k in tiers_sorted(tiers)},
        "cumulative_tiers": {k: snapshots[k] for k in tiers_sorted(snapshots)},
    }
    ll = data.get("part2_ll_probe")
    if isinstance(ll, dict) and type(ll.get("iteration_now")) is int:
        progress["lucas_lehmer_probe"] = {
            "p": int(num(ll.get("p"))), "iteration": ll["iteration_now"],
            "total_iterations": int(num(ll.get("total_iterations"))),
            "label": "Lucas-Lehmer probe progress; not itself a primality result",
        }
    p3 = data.get("part3_sharded_prefilter")
    if isinstance(p3, dict) and isinstance(p3.get("scales"), dict):
        scales = {}
        for scale, v in p3["scales"].items():
            if str(scale).isdigit() and isinstance(v, dict):
                rounds = [r for r in v.get("rounds", []) if isinstance(r, dict)]
                if rounds:
                    scales[str(scale)] = {
                        "rounds_completed": int(num(v.get("rounds_completed"), len(rounds))),
                        "last_round_survivors": int(num(rounds[-1].get("survivors"))),
                        "label": "pre-filter survivors; unproven",
                    }
        if scales:
            progress["nested_prefilter"] = scales
    return progress


def reconcile(progress, proven):
    """Only values in the published proven-prime list count as proven."""
    for c in [progress] + list(progress["tiers"].values()):
        c["unproven_candidates"] += c["proven"]
        c["proven"] = 0
    for tid, records in progress.get("reported_prime_candidates", {}).items():
        count = sum((r["k"], r["n"]) in proven for r in records)
        for c in (progress, progress["tiers"][tid]):
            c["proven"] += count
            c["unproven_candidates"] -= count
    return progress


def discover(inputs):
    result, seen = [], set()
    for base in map(Path, inputs):
        if not base.is_dir():
            continue
        candidates = [base] if any(base.glob("results_proth*.json")) else []
        candidates += [p for p in sorted(base.glob("output_*")) if p.is_dir()]
        if base.name.startswith("collected-"):
            candidates += [p for p in sorted(base.iterdir()) if p.is_dir() and p.name.lower() in ("cpu", "gpu")]
        for p in candidates:
            if p.resolve() not in seen:
                seen.add(p.resolve())
                result.append(p)
    return result


def kaggle_env():
    env = os.environ.copy()
    if not env.get("KAGGLE_API_TOKEN"):
        path = Path.home() / ".kaggle" / "access_token"
        if path.is_file():
            token = path.read_text(encoding="utf-8").strip()
            if token:
                env["KAGGLE_API_TOKEN"] = token
    return env


def kaggle_read(args, env, seconds=15, streaming=False):
    exe = shutil.which("kaggle")
    if not exe:
        raise RuntimeError("Kaggle CLI unavailable")
    with tempfile.TemporaryFile() as out:
        proc = subprocess.Popen([exe, "kernels"] + args, stdin=subprocess.DEVNULL,
                                stdout=out, stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)
        start = last_change = time.monotonic()
        size, interrupted = 0, False
        try:
            while proc.poll() is None:
                now = time.monotonic()
                current = os.fstat(out.fileno()).st_size
                if current != size:
                    size, last_change = current, now
                if current > 8_000_000 or now - start >= seconds:
                    interrupted = True
                    break
                if streaming and now - last_change >= 5:
                    out.seek(0)
                    text = out.read().decode("utf-8", errors="replace")
                    if re.search(r"CPU kernel \||Run #\d+: loaded|=== Part 1:", text):
                        interrupted = True
                        break
                time.sleep(0.25)
        finally:
            if proc.poll() is None:
                for sig in (signal.SIGTERM, signal.SIGKILL):
                    try:
                        os.killpg(proc.pid, sig)
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=1)
                        break
                    except subprocess.TimeoutExpired:
                        pass
        out.seek(0)
        text = out.read(8_000_000).decode("utf-8", errors="replace")
    if (not interrupted and proc.returncode != 0) or (interrupted and not streaming):
        raise RuntimeError("Kaggle read failed")
    return decode_log(text)


def kernel_status(kernel, env):
    text = kaggle_read(["status", KERNELS[kernel]], env)
    m = re.search(r'has status\s+"?(?:KernelWorkerStatus\.)?([A-Za-z_]+)', text, re.I)
    if not m:
        raise RuntimeError("Kaggle status unrecognized")
    status = m.group(1).upper()
    if status.startswith("CANCEL"):
        return "cancelled"
    return {"RUNNING": "running", "QUEUED": "queued", "NEW_SCRIPT": "queued",
            "COMPLETE": "completed", "ERROR": "error"}.get(status, "unknown")


def parse_live(kernel, text):
    text = decode_log(text)
    run = None
    if kernel == "CPU":
        m = re.search(r"^Loaded CPU checkpoint .*: run_count=(\d+)", text, re.M)
        if m:
            run = int(m.group(1)) + 1
        elif "No checkpoint_state_cpu.json found" in text:
            run = 1
    else:
        m = re.search(r"^Run #(\d+): loaded", text, re.M)
        if m:
            run = int(m.group(1))
    tiers, by_n = {}, {}

    def tier(tid):
        return tiers.setdefault(str(int(tid)), {
            "cumulative_composite_reported": None, "timeouts": 0,
            "unproven_prime_candidates": []})

    def composite(tid, value):
        c = tier(tid)
        c["cumulative_composite_reported"] = max(int(value), c["cumulative_composite_reported"] or 0)

    for raw in text.splitlines():
        line = raw.strip()
        try:
            m = HEADER.match(line)
            if m:
                tier(m.group(1))
                by_n[int(m.group(2))] = str(int(m.group(1)))
                continue
            m = re.match(r"(?:CPU_)?PRST_PROGRESS tier=(\d+) composite=(\d+)\b", line)
            if not m:
                m = re.match(r"Tier (\d+): .*\bcomposite=(\d+)\b", line)
            if m:
                composite(m.group(1), m.group(2))
                continue
            m = TIMEOUT.match(line)
            if m:
                if int(m.group(2)) in by_n:
                    tier(by_n[int(m.group(2))])["timeouts"] += 1
                continue
            if line.startswith("TIER {"):
                t = json.loads(line[5:])
                if type(t.get("composite")) is int:
                    composite(t["tier_target_digits"], t["composite"])
            elif line.startswith("PROVEN {"):
                p = json.loads(line[7:])
                rec = {"k": int(p["k"]), "n": int(p["n"])}
                if type(p.get("digits")) is int:
                    rec["digits"] = p["digits"]
                rec["label"] = "live candidate; unproven pending independent verification"
                candidates = tier(p["tier_target_digits"])["unproven_prime_candidates"]
                if rec not in candidates:
                    candidates.append(rec)
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    if not tiers and run is None:
        raise RuntimeError("No recognized live progress")
    return {"status": "running", "label": "live; unverified", "run": run,
            "tiers": {k: tiers[k] for k in tiers_sorted(tiers)}}


def capture_live():
    try:
        env = kaggle_env()

        def one(kernel):
            try:
                status = kernel_status(kernel, env)
                if status != "running":
                    return kernel, {"status": status}, None
                text = kaggle_read(["logs", "-f", KERNELS[kernel]], env, seconds=20, streaming=True)
                snap = parse_live(kernel, text)
                if kernel_status(kernel, env) != "running":
                    raise RuntimeError("Kernel status changed")
                return kernel, snap, None
            except Exception:
                return kernel, None, f"Live capture unavailable for {kernel}; previous snapshot retained."

        with ThreadPoolExecutor(max_workers=2) as pool:
            return list(pool.map(one, KERNELS))
    except Exception:
        return [(k, None, f"Live capture unavailable for {k}; previous snapshot retained.") for k in KERNELS]


def fmt(v):
    if v is None:
        return "not recorded"
    return f"{v:,}" if isinstance(v, int) else f"{v:,.2f}"


def pct(v):
    return "—" if v is None else f"{v:.2f}%"


def duration(seconds):
    if seconds is None:
        return "not recorded"
    h, rem = divmod(int(round(seconds)), 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s" if m else f"{s}s"


def render(runs, extras, primes, live):
    proven = {(int(p["k"]), int(p["n"])): p for p in primes}
    early = extras.get("02_push_beyond.json", {})
    early_tiers = (early.get("partA_proth") or {}).get("tiers") or []
    ids = sorted(runs, key=lambda i: runs[i]["path"].name)
    available = [(i, runs[i]["data"]["progress"]) for i in ids
                 if isinstance(runs[i]["data"].get("progress"), dict)]

    def link(i):
        return f"[{label(i)}](runs/{runs[i]['path'].name})"

    def total(field):
        return sum(num(p.get(field)) for _, p in available)

    early_tested = sum(int(num(t.get("proth_tests"))) for t in early_tiers)
    early_comp = sum(int(num(t.get("proth_composite"))) for t in early_tiers)
    recorded = {(r["k"], r["n"]) for _, p in available
                for records in p.get("reported_prime_candidates", {}).values() for r in records}
    early_keys = set()
    if early_tiers:
        first_n = int(early_tiers[0]["n"])
        early_keys = {key for key in proven if key[1] == first_n and key not in recorded}

    lines = [
        "# Incremental progress", "",
        "This page records progress from every collected checkpointed run, including runs that found no new prime.", "",
        "Only the numbers in [proven primes](proven_primes.json) are listed as proven primes. "
        "Sieve survivors, timed-out tests, unfinished tests and candidates awaiting independent verification are **unproven**.", "",
        "## Totals", "",
        f"- **{len(proven):,}** deterministically proven Proth primes are published.",
        f"- **{total('candidates_tested') + early_tested:,}** primality tests completed: "
        f"**{total('composite') + early_comp:,}** composite and **{total('proven') + len(early_keys):,}** published proven primes.",
        f"- Of these, **{total('candidates_tested'):,}** tests completed in {len(available)} checkpointed runs, "
        f"and **{early_tested:,}** in the earlier [push-beyond run](runs/02_push_beyond.json).",
        f"- Checkpointed runs recorded **{total('timeouts'):,}** test timeouts and used "
        f"**{duration(total('runtime_seconds'))}** of combined CPU-session and GPU-session time.",
    ]
    unproven = total("unproven_candidates") + max(0, early_tested - early_comp - len(early_keys))
    if unproven:
        lines.append(f"- **{unproven:,}** collected test results are unproven.")
    missing = [i for i in ids if not isinstance(runs[i]["data"].get("progress"), dict)]
    if missing:
        lines.append("- Detailed progress is not yet available for: " + ", ".join(link(i) for i in missing) + ".")
    lines += [
        "", "Live snapshots are excluded from these totals. The GPU kernel searches k below 1,000,001; "
        "the CPU kernel searches k from 1,000,001 upward.", "",
        "## Progress by tier", "",
        "A tier is named by its approximate number of decimal digits. The search stops a tier after finding a prime "
        "and can skip a tier solved by the other kernel. It does not enumerate every prime in a tier.", "",
        "Filter counts are the latest cumulative counts for each kernel and tier. "
        "\"Filtered out\" includes the Stensil filter and the sieve, including later re-sieving.",
    ]
    tier_n = {}
    for _, p in available:
        for tid, snap in p.get("cumulative_tiers", {}).items():
            if snap.get("n"):
                tier_n[int(tid)] = snap["n"]
    for t in early_tiers:
        tier_n.setdefault(int(t["tier_target_digits"]), int(t["n"]))

    def tier_primes(tid):
        n = tier_n.get(int(tid))
        return [p for p in primes if n is not None and int(p["n"]) == n]

    for kernel in KERNELS:
        kr = sorted(((i, p) for i, p in available if i[0] == kernel), key=lambda x: x[0][1])
        latest, counts = {}, {}
        for _, p in kr:
            latest.update(p.get("cumulative_tiers", {}))
            for tid, c in p["tiers"].items():
                agg = counts.setdefault(tid, empty())
                for f in FIELDS:
                    agg[f] += int(num(c.get(f)))
        lines += ["", f"### {kernel}", ""]
        if kr:
            lines += [f"Latest collected run: {link(kr[-1][0])}.", ""]
        lines += [
            "| Tier (digits) | Status | Tests completed | Composite | Proven by this kernel | Timeouts | Candidates filtered | Filtered out |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        live_tiers = live.get(kernel, {}).get("tiers") or {}
        sums, filtered, rejected = empty(), 0, 0
        for ti in sorted(set(DEFAULT_TIERS) | {int(t) for t in latest} | {int(t) for t in counts} | {int(t) for t in live_tiers}):
            tid = str(ti)
            c, s = counts.get(tid, empty()), latest.get(tid, {})
            found = tier_primes(ti)
            if found:
                status = "Proven prime found (" + ", ".join(f"{int(p['digits']):,}" for p in found) + " digits)"
            elif c["candidates_tested"] or s.get("candidates_filtered") or c["timeouts"]:
                status = "Still searching; no proven prime yet"
                if tid in live_tiers:
                    status += "; see live snapshot"
            elif tid in live_tiers:
                status = "Live search reported; no proven prime yet"
            else:
                status = "No collected test yet; no proven prime"
            lines.append(f"| {ti:,} | {status} | {c['candidates_tested']:,} | {c['composite']:,} | "
                         f"{c['proven']:,} | {c['timeouts']:,} | {int(num(s.get('candidates_filtered'))):,} | "
                         f"{pct(s.get('sieve_rejection_pct'))} |")
            for f in FIELDS:
                sums[f] += c[f]
            filtered += int(num(s.get("candidates_filtered")))
            rejected += int(num(s.get("rejected_by_filters")))
        lines.append(f"| **Total** | | **{sums['candidates_tested']:,}** | **{sums['composite']:,}** | "
                     f"**{sums['proven']:,}** | **{sums['timeouts']:,}** | **{filtered:,}** | "
                     f"**{pct(100 * rejected / filtered if filtered else None)}** |")

    lines += [
        "", "## Live snapshots — unverified", "",
        "These snapshots are read from Kaggle logs. They are excluded from the collected totals and the published "
        "proven-prime list. A snapshot may be retained if a later capture fails or until a finished run is collected. "
        "Composite progress is logged periodically, so additional composite counts are lower bounds."]
    if not live:
        lines += ["", "No live snapshot is currently recorded."]
    for kernel in KERNELS:
        snap = live.get(kernel)
        if not snap:
            continue
        lines += ["", f"### {kernel} live status", ""]
        status = snap.get("status", "unknown")
        if status != "running" and not snap.get("tiers"):
            lines.append({
                "queued": "Queued on Kaggle; no live progress captured.",
                "completed": "Completed on Kaggle. Collected results appear in the tables above.",
                "error": "Kaggle reported an error; no live progress is shown.",
                "cancelled": "Cancelled on Kaggle; no live progress is shown.",
            }.get(status, "Kaggle status unavailable; no live progress is shown."))
            continue
        run = snap.get("run")
        name = f"{kernel} {run}" if type(run) is int else kernel
        desc = "running" if status == "running" else f"{status}; last captured snapshot"
        lines += [f"**{name}: {desc}. Live data below is unverified.**", ""]
        baseline = None
        if type(run) is int:
            prev = runs.get((kernel, run - 1), {}).get("data", {}).get("progress")
            if prev:
                baseline = prev.get("cumulative_tiers", {})
            elif run == 1:
                baseline = {}
        tiers = snap.get("tiers") or {}
        if not tiers:
            lines.append("The captured log contains no tier progress yet.")
            continue
        lines += [
            "| Tier (digits) | Cumulative composite count reported | Additional composites since previous run (at least) | Logged timeouts | Live prime candidates (unproven) |",
            "| ---: | ---: | ---: | ---: | --- |"]
        for tid in tiers_sorted(tiers):
            c = tiers[tid]
            reported = c.get("cumulative_composite_reported")
            delta = "—"
            if reported is not None and baseline is not None:
                before = int(num(baseline.get(tid, {}).get("cumulative_composite")))
                if reported >= before:
                    delta = f"{reported - before:,}"
            candidates = []
            for p in c.get("unproven_prime_candidates", []):
                size = f", {p['digits']:,} digits" if "digits" in p else ""
                candidates.append(f"{p['k']} × 2^{p['n']} + 1{size} (unproven)")
            lines.append(f"| {int(tid):,} | {'—' if reported is None else fmt(reported)} | {delta} | "
                         f"{int(num(c.get('timeouts'))):,} | {'; '.join(candidates) if candidates else '—'} |")

    lines += ["", "## Collected runs", "",
              "| Run | Tests completed | Composite | Proven | Unproven test results | Timeouts | Runtime |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    if early_tiers:
        lines.append(f"| [Earlier push-beyond run](runs/02_push_beyond.json) | {early_tested:,} | {early_comp:,} | "
                     f"{len(early_keys):,} | {max(0, early_tested - early_comp - len(early_keys)):,} | not recorded | "
                     f"{duration(early.get('total_seconds'))} |")
    for i in ids:
        p = runs[i]["data"].get("progress")
        if not isinstance(p, dict):
            lines.append(f"| {link(i)} | not recorded | — | — | — | — | "
                         f"{duration(num(runs[i]['data'].get('total_seconds'), None))} |")
            continue
        lines.append(f"| {link(i)} | {p['candidates_tested']:,} | {p['composite']:,} | {p['proven']:,} | "
                     f"{p['unproven_candidates']:,} | {fmt(p['timeouts'])} | {duration(p['runtime_seconds'])} |")

    lines += ["", "### Collected runs by tier", "",
              "Each row shows one run's completed tests at that tier. The filter percentage is cumulative at the end of that run."]
    for i, p in available:
        tt = f"{p['timeouts']} timeouts" if p["timeouts"] is not None else "timeouts not recorded"
        lines += ["", "<details>",
                  f"<summary>{label(i)} — {p['candidates_tested']:,} tests completed, {tt}</summary>", "",
                  "| Tier (digits) | Tests completed | Composite | Proven | Unproven test results | Timeouts | Filtered out |",
                  "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for tid in tiers_sorted(p["tiers"]):
            c = p["tiers"][tid]
            lines.append(f"| {int(tid):,} | {c['candidates_tested']:,} | {c['composite']:,} | {c['proven']:,} | "
                         f"{c['unproven_candidates']:,} | {fmt(c['timeouts'])} | {pct(c.get('sieve_rejection_pct'))} |")
        lines += ["", "</details>"]

    lines += ["", "## Milestone history", ""]
    if "01_initial_experiments.json" in extras:
        lines.append("- Initial experiments and the nested-scale stress test were run ([results](runs/01_initial_experiments.json)).")
    located = set()
    largest = 0

    def milestone(source, found):
        nonlocal largest
        fresh = []
        for key in found:
            if key in proven and key not in located:
                located.add(key)
                fresh.append(proven[key])
        if not fresh:
            return
        fresh.sort(key=lambda p: int(p["digits"]))
        top = max(int(p["digits"]) for p in fresh)
        record = ""
        if top > largest:
            largest, record = top, "; new largest size"
        sizes = ", ".join(f"{int(p['digits']):,}" for p in fresh)
        lines.append(f"- {source}: proved {len(fresh)} {'prime' if len(fresh) == 1 else 'primes'} with **{sizes} digits**{record}.")

    milestone("[Earlier push-beyond run](runs/02_push_beyond.json)", sorted(early_keys))
    for i, p in available:
        records = p.get("reported_prime_candidates", {})
        milestone(link(i), [(r["k"], r["n"]) for tid in tiers_sorted(records) for r in records[tid]])
    milestone("Other published results", [k for k in proven if k not in located])
    for frontier in (100000, 150000):
        count = sum(int(num(p["tiers"].get(str(frontier), {}).get("candidates_tested"))) for _, p in available)
        if count and not tier_primes(frontier):
            lines.append(f"- {frontier:,}-digit tier: {count:,} collected primality tests completed; no proven prime yet.")

    latest_ll = latest_pref = None
    for i, p in sorted((x for x in available if x[0][0] == "GPU"), key=lambda x: x[0][1]):
        if "lucas_lehmer_probe" in p:
            latest_ll = i, p["lucas_lehmer_probe"]
        if "nested_prefilter" in p:
            latest_pref = i, p["nested_prefilter"]
    if latest_ll or latest_pref:
        lines += ["", "## Other experiments", ""]
    if latest_ll:
        i, ll = latest_ll
        lines.append(f"- Lucas-Lehmer probe of 2<sup>{ll['p']:,}</sup> − 1: {ll['iteration']:,} of "
                     f"{ll['total_iterations']:,} iterations recorded in {link(i)}. This progress record is not a primality result.")
    if latest_pref:
        i, scales = latest_pref
        for scale in tiers_sorted(scales):
            s = scales[scale]
            lines.append(f"- Nested pre-filter at {int(scale):,} digits in {link(i)}: "
                         f"{s['last_round_survivors']:,} survivors in the last recorded round. These survivors are **unproven**.")
    lines += ["", "## Updating this page", "", FENCE + "bash",
              "python3 scripts/update_progress.py --live", FENCE, "",
              "Optionally pass folders containing collected output directories. By default, the script looks in a sibling "
              "prime-experiments folder. It uses only the Python standard library, keeps existing run paths, and writes "
              "files only when their contents change. It does not commit or push. Omit the live option to rebuild from "
              "saved data while retaining the previous live snapshot.", ""]
    return "\n".join(lines)


def update_readme(text):
    if "**Incremental progress:**" not in text:
        block = ("**Incremental progress:** [Progress by tier and run](results/PROGRESS.md) shows CPU and GPU results "
                 "from every collected run, including tiers where no prime has been proven yet, plus any live snapshots (unverified).")
        if "## Proven Primes" in text:
            text = text.replace("## Proven Primes", block + "\n\n## Proven Primes", 1)
        else:
            text = text.rstrip() + "\n\n" + block + "\n"
    row = "| [results/PROGRESS.md](results/PROGRESS.md) | Incremental CPU and GPU progress by tier and run |"
    anchor = "| [scripts/update_results.py](scripts/update_results.py) |"
    if row not in text and anchor in text:
        text = text.replace(anchor, row + "\n" + anchor, 1)
    marker = "## Updating Results"
    if "python3 scripts/update_progress.py" not in text and marker in text:
        pos = text.index(marker) + len(marker)
        usage = ("\n\nTo publish incremental progress, including runs without new primes, run:\n\n"
                 + FENCE + "bash\npython3 scripts/update_progress.py /path/to/collected-outputs --live\n" + FENCE
                 + "\n\nThis backfills compact summaries in results/runs and updates "
                 "[incremental progress](results/PROGRESS.md). It does not commit or push.\n")
        text = text[:pos] + usage + text[pos:]
    return text


def atomic_write(path, text):
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.chmod(tmp, path.stat().st_mode & 0o777 if path.exists() else 0o644)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def update(repo, inputs, live_capture=False):
    run_dir = repo / "results" / "runs"
    primes = load(repo / "results" / "proven_primes.json")["proth_proven"]
    proven = {(int(p["k"]), int(p["n"])) for p in primes}
    runs, extras, original = {}, {}, {}
    max_index = 0
    for path in sorted(run_dir.glob("*.json")):
        data = load(path)
        original[path] = path.read_text(encoding="utf-8")
        m = re.match(r"(\d+)_", path.name)
        if m:
            max_index = max(max_index, int(m.group(1)))
        if "_checkpointed_" in path.name:
            i = identify(data, path)
            if i is None:
                raise ValueError("Cannot identify published run")
            if i in runs:
                raise ValueError("Duplicate published run")
            runs[i] = {"path": path, "data": data}
        else:
            extras[path.name] = data

    collected, warnings = {}, []
    for directory in discover(inputs):
        for path in sorted(directory.glob("results_proth*.json")):
            try:
                data = load(path)
                i = identify(data, path)
                if i is None or data.get("smoke"):
                    continue
                if not (directory / "COLLECTED.txt").is_file() and i not in runs:
                    warnings.append("Skipped an output folder that has not been marked as collected.")
                    continue
                old = collected.get(i)
                if old and len(data.get("finished_proofs_this_run") or []) <= len(old[1].get("finished_proofs_this_run") or []):
                    continue
                collected[i] = path, data
            except (OSError, ValueError, TypeError):
                warnings.append("Skipped an unreadable collected result.")

    pending = []
    for i, (path, data) in collected.items():
        existing = runs.get(i)
        if existing and isinstance(existing["data"].get("progress"), dict):
            continue
        try:
            progress = reconcile(build_progress(data, path.parent), proven)
        except (OSError, ValueError, TypeError, KeyError):
            warnings.append(f"Could not summarize {label(i)}; existing data retained.")
            continue
        if existing:
            existing["data"]["progress"] = progress
        else:
            dt = collection_time(path.parent)
            pending.append((dt.timestamp() if dt else path.stat().st_mtime, i, progress, dt))

    for _, i, progress, dt in sorted(pending, key=lambda x: (x[0], x[1])):
        suffix = "_" + dt.strftime("%Y-%m-%d") if dt else ""
        max_index += 1
        path = run_dir / f"{max_index:02d}_checkpointed_{i[0].lower()}{suffix}_v{i[1]}.json"
        while path.exists():
            max_index += 1
            path = run_dir / f"{max_index:02d}_checkpointed_{i[0].lower()}{suffix}_v{i[1]}.json"
        runs[i] = {"path": path, "data": {
            "run": i[1], "kernel": i[0].lower(),
            "total_seconds": progress["runtime_seconds"], "progress": progress}}

    for entry in runs.values():
        p = entry["data"].get("progress")
        if isinstance(p, dict):
            reconcile(p, proven)

    live_path = repo / "results" / "live_progress.json"
    live = load(live_path) if live_path.exists() else {}
    if live_capture:
        for kernel, snap, warning in capture_live():
            if warning:
                warnings.append(warning)
            elif snap is not None:
                previous = live.get(kernel, {})
                if (snap.get("status") != "running" and previous.get("tiers")
                        and type(previous.get("run")) is int
                        and (kernel, previous["run"]) not in runs):
                    snap = dict(previous, status=snap["status"])
                live[kernel] = snap
    cleaned = {}
    for kernel in KERNELS:
        snap = live.get(kernel)
        if not isinstance(snap, dict):
            continue
        run = snap.get("run")
        if type(run) is int and any(k == kernel and r >= run for k, r in runs):
            continue
        cleaned[kernel] = snap
    live = cleaned

    writes = {}
    for entry in runs.values():
        path = entry["path"]
        if path not in original or json.loads(original[path]) != entry["data"]:
            writes[path] = dump(entry["data"])
    if live or live_path.exists():
        writes[live_path] = dump(live)
    writes[repo / "results" / "PROGRESS.md"] = render(runs, extras, primes, live)
    readme = repo / "README.md"
    writes[readme] = update_readme(readme.read_text(encoding="utf-8"))

    secrets = []
    try:
        env = kaggle_env()
        secrets.append(env.get("KAGGLE_API_TOKEN", ""))
        token_path = Path.home() / ".kaggle" / "access_token"
        if token_path.is_file():
            secrets.append(token_path.read_text(encoding="utf-8").strip())
    except OSError:
        pass
    secrets = [s for s in secrets if s]
    for path, text in writes.items():
        check = text
        if path == readme:
            old = set(path.read_text(encoding="utf-8").splitlines())
            check = "\n".join(l for l in text.splitlines() if l not in old)
        elif path.parent == run_dir:
            check = dump(json.loads(text).get("progress", {}))
        if any(s in check for s in secrets) or re.search(
                r"/(?:workspace|home|Users|kaggle|tmp)/|KGAT_[A-Za-z0-9]+|COLLECTED\.txt", check):
            raise ValueError("Refusing to write potentially private information")

    changed = []
    for path, text in writes.items():
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            atomic_write(path, text)
            changed.append(path.relative_to(repo).as_posix())
    for warning in warnings:
        print("warning: " + warning, file=sys.stderr)
    print("Updated: " + ", ".join(changed) if changed else "No changes.")
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="*", type=Path, help="folders containing collected output_* runs")
    parser.add_argument("--live", action="store_true", help="read live logs from running Kaggle kernels (read-only)")
    args = parser.parse_args()
    inputs = args.inputs
    if not inputs:
        base = ROOT.parent / "prime-experiments"
        inputs = [base / "proth_checkpointed"] + sorted(base.glob("collected-*"))
    else:
        for path in inputs:
            if not path.is_dir():
                parser.error("an input folder does not exist")
    try:
        update(ROOT, inputs, live_capture=args.live)
    except (OSError, ValueError, TypeError, KeyError) as e:
        print(f"error: progress update failed ({type(e).__name__})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
