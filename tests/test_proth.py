#!/usr/bin/env python3
"""Tests for the Proth search kernels in src/ and for scripts/update_results.py.

Run from the repository root:
    python3 -m unittest discover -s tests -v

Only numpy is required beyond the standard library (the kernels fall back to
numpy sieves and Python pow when torch / libgmp are missing).
"""
import importlib.util
import json
import math
import os
import shutil
import signal
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
_TMP = tempfile.mkdtemp(prefix="proth-tests-")
os.environ["PROTH_OUT"] = _TMP


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GPU = _load("proth_checkpointed_gpu", SRC / "proth_checkpointed_gpu.py")
CPU = _load("proth_checkpointed_cpu", SRC / "proth_checkpointed_cpu.py")
PB = _load("prime_push_beyond_gpu", SRC / "prime_push_beyond_gpu.py")
UPD = _load("update_results", SCRIPTS / "update_results.py")


def is_prime(m):
    """Deterministic Miller-Rabin for m < 3.3e24 (more than enough for n <= 16)."""
    if m < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if m % p == 0:
            return m == p
    d, s = m - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in small:
        x = pow(a, d, m)
        if x in (1, m - 1):
            continue
        for _ in range(s - 1):
            x = x * x % m
            if x == m - 1:
                break
        else:
            return False
    return True


def is_square(m):
    r = math.isqrt(m)
    return r * r == m


class _Timeout(Exception):
    pass


def call_with_timeout(fn, seconds, *args, **kwargs):
    def handler(*_):
        raise _Timeout()
    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(seconds)
    try:
        return fn(*args, **kwargs)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def gpu_proof(k, n):
    """Run the GPU kernel's checkpointed chain from scratch; classify like finish_active."""
    N = (k << n) + 1
    if GPU.is_perfect_square(N):
        return False
    st = {"active": None}
    runner = GPU.ProofRunner(st, lambda force=False: None, None)
    runner.start(k, n, tier=0)
    assert runner.run_until() == "done"
    act = st["active"]
    b = int(act["b_hex"], 16)
    return (b == N - 1 and act["jacobi_a_N"] == -1 and act["gcd_a_N"] == 1
            and k % 2 == 1 and k < (1 << n))


def cpu_proof(k, n):
    """Run the CPU kernel's worker chain from scratch; classify like classify."""
    job = CPU.init_job(k, n, 0)
    if job is None:
        return False
    job = CPU.run_slice(job, 1e9)
    assert job.get("status") == "done"
    return bool(job.get("final_is_minus_one")) and job["jacobi_a_N"] == -1 and job["gcd_a_N"] == 1


def pb_proof(k, n):
    return bool(call_with_timeout(PB.proth_prove, 5, k, n)["proven"])


class BruteForceSmallProth(unittest.TestCase):
    """Every odd k < 2^n for n = 1..16: kernel verdicts must equal trial primality."""

    def test_proofs_match_brute_force(self):
        checked = primes = 0
        for n in range(1, 17):
            for k in range(1, 1 << n, 2):
                truth = is_prime((k << n) + 1)
                primes += truth
                checked += 1
                for name, fn in (("gpu", gpu_proof), ("cpu", cpu_proof), ("push_beyond", pb_proof)):
                    self.assertEqual(fn(k, n), truth, f"{name}: k={k} n={n}")
        self.assertEqual(checked, sum(1 << (n - 1) for n in range(1, 17)))
        self.assertGreater(primes, 0)

    def test_sieves_never_reject_a_prime_except_the_sieve_prime_itself(self):
        sieves = (
            ("gpu", GPU.gpu_sieve_proth, GPU.first_odd_primes(8000)),
            ("cpu", CPU.numpy_sieve_proth, CPU.first_odd_primes(8000)),
            ("push_beyond", PB.gpu_sieve_proth, PB.first_odd_primes(300)),
        )
        for n in range(1, 17):
            ks = list(range(1, 1 << n, 2))
            K = np.array(ks, dtype=np.int64)
            for name, fn, sp in sieves:
                alive, killer = fn(K, n, sp)
                for k, al, kp in zip(ks, alive.tolist(), killer.tolist()):
                    N = (k << n) + 1
                    if al:
                        continue
                    if is_prime(N):
                        # Only possible when N itself is one of the sieve primes; irrelevant for N >> 81817.
                        self.assertEqual(kp, N, f"{name}: prime rejected k={k} n={n}")
                    else:
                        self.assertTrue(1 < kp < N and N % kp == 0,
                                        f"{name}: bad killer {kp} for k={k} n={n}")


class CheckpointResume(unittest.TestCase):
    """After a^k, exactly n-1 squarings happen in total across a pause and a resume."""

    def _counter(self, mod):
        cnt = {"sq": 0}
        orig = mod.ModSquareChain.squares

        def wrapped(self, m):
            cnt["sq"] += m
            return orig(self, m)
        mod.ModSquareChain.squares = wrapped
        self.addCleanup(setattr, mod.ModSquareChain, "squares", orig)
        return cnt

    def test_gpu_resume_squaring_count(self):
        cnt = self._counter(GPU)
        for n in range(2, 14):
            for k in range(1, 1 << n, 2):
                N = (k << n) + 1
                if is_square(N):
                    continue
                mid = (n - 1) // 2
                st = {"active": None}
                r = GPU.ProofRunner(st, lambda force=False: None, None)
                r.start(k, n, tier=0)
                cnt["sq"] = 0
                r.run_until(stop_at_step=mid)
                first = cnt["sq"]
                saved = json.loads(json.dumps(st["active"]))  # checkpoint round trip
                self.assertEqual(int(saved["b_hex"], 16),
                                 pow(saved["witness_a"], k << mid, N))
                r2 = GPU.ProofRunner({"active": saved}, lambda force=False: None, None)
                cnt["sq"] = 0
                self.assertEqual(r2.run_until(), "done")
                second = cnt["sq"]
                b = int(saved["b_hex"], 16)
                self.assertEqual(first, mid)
                self.assertEqual(first + second, n - 1)
                self.assertEqual(saved["step_i"], n - 1)
                self.assertEqual(saved["total_steps"], n - 1)
                self.assertEqual(b, pow(saved["witness_a"], (N - 1) // 2, N))
                self.assertEqual(b == N - 1, is_prime(N))

    def test_cpu_resume_squaring_count(self):
        cnt = self._counter(CPU)
        for n in range(2, 14):
            for k in range(1, 1 << n, 2):
                N = (k << n) + 1
                if is_square(N):
                    continue
                mid = (n - 1) // 2
                job = CPU.init_job(k, n, 0)
                cnt["sq"] = 0
                job = CPU.run_slice(job, 1e9, stop_at_step=mid)
                first = cnt["sq"]
                self.assertNotEqual(job.get("status"), "done")
                job = json.loads(json.dumps(job))
                cnt["sq"] = 0
                job = CPU.run_slice(job, 1e9)
                second = cnt["sq"]
                b = int(job["b_hex"], 16)
                self.assertEqual(first, mid)
                self.assertEqual(first + second, n - 1)
                self.assertEqual(job["step_i"], n - 1)
                self.assertEqual(job["status"], "done")
                self.assertEqual(b, pow(job["witness_a"], (N - 1) // 2, N))
                self.assertEqual(bool(job["final_is_minus_one"]), is_prime(N))
                self.assertEqual(b == N - 1, bool(job["final_is_minus_one"]))


class PerfectSquares(unittest.TestCase):
    SQUARES = [(1, 3), (3, 3), (3, 4), (5, 4), (7, 5), (9, 5)]

    def test_squares_are_squares(self):
        for k, n in self.SQUARES:
            self.assertTrue(is_square((k << n) + 1))

    def test_checkpointed_kernels_return_no_witness(self):
        for k, n in self.SQUARES:
            N = (k << n) + 1
            self.assertIsNone(GPU.find_witness(N))
            self.assertIsNone(CPU.find_witness(N))
            self.assertIsNone(CPU.init_job(k, n, 0))

    def test_push_beyond_square_does_not_hang(self):
        for k, n in self.SQUARES:
            res = call_with_timeout(PB.proth_prove, 5, k, n)
            self.assertFalse(res["proven"])
            self.assertTrue(res.get("perfect_square"))


class LargestSelection(unittest.TestCase):
    TIE = [{"k": 8349, "n": 3319, "digits": 1004}, {"k": 13091, "n": 3319, "digits": 1004}]

    def test_checkpointed_kernels_use_exact_value(self):
        for mod in (GPU, CPU):
            self.assertEqual(mod.largest_proven(self.TIE)["k"], 13091)
            self.assertEqual(mod.largest_proven(list(reversed(self.TIE)))["k"], 13091)

    def test_push_beyond_summary_uses_exact_value(self):
        src = (SRC / "prime_push_beyond_gpu.py").read_text()
        self.assertNotIn('max(proven, key=lambda r: r["digits"])', src)
        big = max(self.TIE, key=lambda r: (int(r["k"]) << int(r["n"])) + 1)
        self.assertEqual(big["k"], 13091)
        # the old rule picked the smaller prime on this tie
        self.assertEqual(max(self.TIE, key=lambda r: r["digits"])["k"], 8349)


class GpuKRange(unittest.TestCase):
    """The GPU kernel must not generate or keep k >= 1,000,001 (CPU kernel territory)."""

    def test_limit_constant_matches_cpu_start(self):
        self.assertEqual(GPU.GPU_K_LIMIT, 1000001)
        self.assertEqual(CPU.K_START, 1000001)

    def _run_gpu_main(self, k_next, pending):
        inp = tempfile.mkdtemp(prefix="proth-in-", dir=_TMP)
        out = tempfile.mkdtemp(prefix="proth-out-", dir=_TMP)
        n = GPU.n_for_digits(2500)
        tiers = {str(D): {"tier_target_digits": D, "n": GPU.n_for_digits(D), "k_next": 1,
                          "candidates_generated": 0, "stensil_skips": 0, "gpu_sieve_rejected": 0,
                          "sieve_survivors": 0, "proofs_started": 0, "proven": 1,
                          "composite": 0, "proof_seconds": 0.0, "status": "proven_climbing"}
                 for D in GPU.TIERS}
        tiers["2500"].update({"k_next": k_next, "proven": 0, "status": "budget_reached"})
        ck = {"schema": "cerebrum-proth-checkpoint-v1", "status": "idle", "active": None,
              "run_count": 0, "current_tier_index": 0, "tiers": tiers,
              "pending_survivors": {"2500": pending}, "history": []}
        Path(inp, "checkpoint_state.json").write_text(json.dumps(ck))
        env = {"PROTH_INPUT": inp, "PROTH_OUT": out, "PROTH_TOTAL_BUDGET_S": "25",
               "PROTH_PART1_BUDGET_S": "15", "PROTH_PART2_BUDGET_S": "0", "PROTH_PART3_BUDGET_S": "0"}
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        # Budgets, T0 and OUT are read at import time, so set them on the module directly.
        import time as _time
        attrs = {"TOTAL_BUDGET_S": 25.0, "PART1_BUDGET_S": 15.0, "PART2_BUDGET_S": 0.0,
                 "PART2_SQUARING_S": 0.0, "PART3_BUDGET_S": 0.0, "SAFETY_MARGIN_S": 0.0,
                 "T0": _time.perf_counter(), "OUT": out}
        saved = {a: getattr(GPU, a) for a in attrs if hasattr(GPU, a)}
        for a, v in attrs.items():
            setattr(GPU, a, v)
        try:
            GPU.main()
        finally:
            for a, v in saved.items():
                setattr(GPU, a, v)
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        state = json.loads(Path(out, "checkpoint_state.json").read_text())
        avoid = json.loads(Path(out, "avoid_boundaries.json").read_text())
        proven = json.loads(Path(out, "proven_primes.json").read_text())
        tested = [int(c["k"]) for c in avoid.get("tested_composites", []) if int(c["n"]) == n]
        tested += [int(p["k"]) for p in proven.get("proth_proven", []) if int(p["n"]) == n]
        if state.get("active"):
            tested.append(int(state["active"]["k"]))
        return state, tested

    def test_generation_stops_before_cpu_range(self):
        state, tested = self._run_gpu_main(k_next=999001, pending=[])
        ts = state["tiers"]["2500"]
        self.assertLessEqual(int(ts["k_next"]), GPU.GPU_K_LIMIT + 1)
        self.assertTrue(all(k < GPU.GPU_K_LIMIT for k in tested), tested[:5])
        self.assertTrue(all(int(k) < GPU.GPU_K_LIMIT for k in state["pending_survivors"].get("2500", [])))
        self.assertGreater(len(tested) + len(state["pending_survivors"].get("2500", [])), 0)

    def test_pending_survivors_in_cpu_range_are_dropped(self):
        state, tested = self._run_gpu_main(k_next=1400001, pending=[1000003, 1000033, 999999])
        self.assertNotIn(1000003, tested)
        self.assertNotIn(1000033, tested)
        left = [int(k) for k in state["pending_survivors"].get("2500", [])]
        self.assertTrue(all(k < GPU.GPU_K_LIMIT for k in left), left)


class UpdateResults(unittest.TestCase):
    def _repo(self):
        repo = Path(tempfile.mkdtemp(prefix="proth-repo-", dir=_TMP))
        (repo / "results").mkdir()
        (repo / "README.md").write_text("x\n<!-- PRIMES START -->\n<!-- PRIMES END -->\ny\n")
        ds = Path(tempfile.mkdtemp(prefix="proth-ds-", dir=_TMP))
        return repo, ds

    def test_merge_dedup_and_largest_on_digit_tie(self):
        repo, ds = self._repo()
        (ds / "proven_primes.json").write_text(json.dumps({"proth_proven": [
            {"k": 13091, "n": 3319, "witness_a": 3}, {"k": 8349, "n": 3319, "witness_a": 5}]}))
        (ds / "proven_primes_cpu.json").write_text(json.dumps({"proth_proven_cpu": [
            {"k": 8349, "n": 3319, "witness_a": 5}, {"k": 3673, "n": 8302, "witness_a": 3}]}))
        UPD.update(ds, repo=repo)
        doc = json.loads((repo / "results" / "proven_primes.json").read_text())
        keys = [(p["k"], p["n"]) for p in doc["proth_proven"]]
        self.assertEqual(keys, [(8349, 3319), (13091, 3319), (3673, 8302)])
        self.assertEqual(doc["count"], 3)
        self.assertEqual(doc["largest_proven"]["k"], 3673)
        # running again adds nothing
        UPD.update(ds, repo=repo)
        doc2 = json.loads((repo / "results" / "proven_primes.json").read_text())
        self.assertEqual(doc2["count"], 3)

    def test_composite_claim_is_rejected(self):
        repo, ds = self._repo()
        # k=1, n=3 -> N=9, composite
        (ds / "proven_primes.json").write_text(json.dumps({"proth_proven": [
            {"k": 1, "n": 3, "witness_a": 3}]}))
        with self.assertRaises(ValueError):
            UPD.update(ds, repo=repo)
        self.assertFalse((repo / "results" / "proven_primes.json").exists())

    def test_k_not_below_2_to_n_is_rejected(self):
        repo, ds = self._repo()
        # 3*2^1+1 = 7 prime, but k=3 >= 2^1 violates the Proth condition
        (ds / "proven_primes.json").write_text(json.dumps({"proth_proven": [
            {"k": 3, "n": 1, "witness_a": 3}]}))
        with self.assertRaises(ValueError):
            UPD.update(ds, repo=repo)



class DeepStrideSieve(unittest.TestCase):
    """Verify stride_sieve_proth and resieve_pending_proth never reject a prime (including p == N)."""

    def test_stride_sieve_exact_small_n(self):
        primes = GPU.odd_primes_up_to(500)
        for mod in (GPU, CPU):
            for n in range(1, 15):
                count = max(1, (1 << n) // 2)
                alive, _ = mod.stride_sieve_proth(1, count, n, primes)
                for i in range(count):
                    k = 1 + 2 * i
                    N = (k << n) + 1
                    if not alive[i]:
                        self.assertFalse(is_prime(N), f"{mod.__name__} rejected prime k={k} n={n} N={N}")
                        # Must be divisible by some p in primes with p < N
                        self.assertTrue(any(int(p) < N and N % int(p) == 0 for p in primes),
                                        f"No killer p < N for k={k} n={n} N={N}")
                    else:
                        # Must NOT be divisible by any p in primes with p < N
                        self.assertFalse(any(int(p) < N and N % int(p) == 0 for p in primes),
                                         f"Missed killer p < N for k={k} n={n} N={N}")

    def test_resieve_pending_matches_direct(self):
        primes = GPU.odd_primes_up_to(1000)
        n = 12
        pend = [k for k in range(1, 4096, 2) if k % 3 != 0]
        kept = GPU.resieve_pending_proth(pend, n, primes)
        expected = [k for k in pend if not any(int(p) < ((k << n) + 1) and ((k << n) + 1) % int(p) == 0 for p in primes)]
        self.assertEqual(kept, expected)


class PrstEngine(unittest.TestCase):
    """Verify PRST wrapper + mandatory GMP re-verification when binary is present."""

    @classmethod
    def setUpClass(cls):
        cand = Path("/workspace/prime-experiments/prst-test/prst_14.0.1888_260731_3106b01")
        cls.prst_bin = str(cand) if cand.is_file() else GPU.find_prst_binary()

    def test_prst_known_prime_and_gmp_reverify(self):
        if not self.prst_bin:
            self.skipTest("PRST binary not available locally")
        res = GPU.run_prst_proth(self.prst_bin, 1008961, 33216, threads=1, timeout_s=30)
        self.assertEqual(res["status"], "prime", res)
        gv = GPU.gmp_proth_verify(1008961, 33216)
        self.assertTrue(gv["passed"], gv)
        self.assertEqual(gv["jacobi_a_N"], -1)
        self.assertEqual(gv["gcd_a_N"], 1)

    def test_prst_composites(self):
        if not self.prst_bin:
            self.skipTest("PRST binary not available locally")
        r1 = GPU.run_prst_proth(self.prst_bin, 1008963, 33216, threads=1, timeout_s=30)
        self.assertEqual(r1["status"], "composite", r1)
        self.assertIsNotNone(r1["res64"])
        r2 = GPU.run_prst_proth(self.prst_bin, 1000005, 66438, threads=1, timeout_s=30)
        self.assertEqual(r2["status"], "composite", r2)
        self.assertEqual(r2["factor"], 7)

    def test_gpu_main_with_prst_parallel(self):
        if not self.prst_bin:
            self.skipTest("PRST binary not available locally")
        old_env = os.environ.get("PROTH_PRST_BIN")
        os.environ["PROTH_PRST_BIN"] = self.prst_bin
        try:
            helper = GpuKRange()
            state, tested = helper._run_gpu_main(k_next=999001, pending=[])
            self.assertTrue(all(k < GPU.GPU_K_LIMIT for k in tested))
            self.assertGreater(len(tested), 0)
        finally:
            if old_env is None:
                os.environ.pop("PROTH_PRST_BIN", None)
            else:
                os.environ["PROTH_PRST_BIN"] = old_env

    def test_cpu_main_with_prst_parallel(self):
        if not self.prst_bin:
            self.skipTest("PRST binary not available locally")
        inp = tempfile.mkdtemp(prefix="proth-cpu-in-", dir=_TMP)
        out = tempfile.mkdtemp(prefix="proth-cpu-out-", dir=_TMP)
        tiers = {str(D): {"tier_target_digits": D, "n": CPU.n_for_digits(D), "k_next": CPU.K_START,
                          "candidates_generated": 0, "stensil_skips": 0, "sieve_rejected": 0,
                          "sieve_survivors": 0, "proofs_started": 0, "proven": 1,
                          "composite": 0, "proof_seconds": 0.0, "status": "proven_climbing"}
                 for D in CPU.TIERS}
        tiers["5000"].update({"k_next": CPU.K_START, "proven": 0, "status": "pending"})
        ck = {"schema": "cerebrum-proth-cpu-checkpoint-v1", "status": "idle", "active": [],
              "run_count": 0, "tiers": tiers, "pending_survivors": {}, "history": []}
        Path(inp, "checkpoint_state_cpu.json").write_text(json.dumps(ck))
        old_env = {k: os.environ.get(k) for k in ("PROTH_PRST_BIN", "PROTH_INPUT", "PROTH_OUT")}
        os.environ["PROTH_PRST_BIN"] = self.prst_bin
        os.environ["PROTH_INPUT"] = inp
        os.environ["PROTH_OUT"] = out
        import time as _time
        attrs = {"TOTAL_BUDGET_S": 10.0, "SAFETY_MARGIN_S": 0.0, "TIER_BUDGET_S": 8.0,
                 "T0": _time.perf_counter(), "OUT": out}
        saved = {a: getattr(CPU, a) for a in attrs if hasattr(CPU, a)}
        for a, v in attrs.items():
            setattr(CPU, a, v)
        try:
            CPU.main()
        finally:
            for a, v in saved.items():
                setattr(CPU, a, v)
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        avoid = json.loads(Path(out, "avoid_boundaries_cpu.json").read_text())
        comps = avoid.get("tested_composites_cpu", [])
        self.assertGreater(len(comps), 0)
        self.assertTrue(all(int(c["k"]) >= CPU.K_START for c in comps))
        self.assertTrue(all(c.get("engine") == "prst" for c in comps))


if __name__ == "__main__":
    unittest.main()
