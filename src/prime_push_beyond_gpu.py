#!/usr/bin/env python3
"""
Cerebrum prime push-beyond (Ray):
  Part A - real deterministic primality proofs: Lucas-Lehmer (Mersenne) + Stensil-guided Proth hunter
           N = k*2^n + 1 (k odd, k < 2^n), GPU batch sieve + Stensil negative-boundary bank.
  Part B - Stensil-guided nested-scale block-residue pre-filter stress test at 10M / 25M / 50M digits
           (past the 41,024,320-digit Mersenne world-record scale). Pre-filter survivors are NOT primes.

Honesty: a number is labelled "proven prime" only if it passed Lucas-Lehmer or Proth's theorem
(both deterministic). Part B survivors are labelled "giant_prefilter_survivor (NOT proven prime)".

Big-int backend: gmpy2 if importable, else GMP via ctypes (libgmp), else pure-Python pow.
Self-contained: numpy + matplotlib (+ torch/CUDA when available).
PRIME_SMOKE=1 -> tiny scales for a local syntax/logic smoke test.
Outputs: /kaggle/working on Kaggle, else ./out_local next to this file.
"""
import os, sys, json, time, math, platform, ctypes
from math import gcd
import numpy as np

SMOKE = os.environ.get("PRIME_SMOKE", "0") == "1"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_local")
os.makedirs(OUT, exist_ok=True)

try:
    import torch
    HAVE_TORCH = True
except Exception:
    torch = None
    HAVE_TORCH = False
USE_GPU = bool(HAVE_TORCH and torch.cuda.is_available())
DEV = torch.device("cuda") if USE_GPU else (torch.device("cpu") if HAVE_TORCH else None)

def gpu_name():
    if USE_GPU:
        return torch.cuda.get_device_name(0)
    return "none (CPU fallback" + ("" if HAVE_TORCH else ", torch missing") + ")"

def sync():
    if USE_GPU:
        torch.cuda.synchronize()

LOG = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)

RESULTS = {"smoke": SMOKE, "device": gpu_name(), "torch": (torch.__version__ if HAVE_TORCH else None),
           "numpy": np.__version__, "python": platform.python_version(), "cpu_count": os.cpu_count()}

# ================================================================ big-int backend
class _GMP:
    """Minimal ctypes wrapper over libgmp (mpz_powm, mpz_mul, Mersenne reduction)."""
    def __init__(self):
        lib = None
        for name in ("libgmp.so.10", "libgmp.so", "libgmp.dylib", "gmp.dll", "libgmp-10.dll"):
            try:
                lib = ctypes.CDLL(name)
                break
            except Exception:
                continue
        if lib is None:
            raise RuntimeError("libgmp not found")
        self.lib = lib
        class mpz(ctypes.Structure):
            _fields_ = [("_mp_alloc", ctypes.c_int), ("_mp_size", ctypes.c_int), ("_mp_d", ctypes.c_void_p)]
        self.mpz = mpz
        P = ctypes.POINTER(mpz)
        pre = "__gmpz_" if hasattr(lib, "__gmpz_init") else "mpz_"
        def f(n, args, res=None):
            fn = getattr(lib, pre + n)
            fn.argtypes = args
            if res is not None:
                fn.restype = res
            return fn
        self.init = f("init", [P])
        self.clear = f("clear", [P])
        self.imp = f("import", [P, ctypes.c_size_t, ctypes.c_int, ctypes.c_size_t, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p])
        self.exp = f("export", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_int, ctypes.c_size_t, ctypes.c_int, ctypes.c_size_t, P])
        self.sizeinbase = f("sizeinbase", [P, ctypes.c_int], ctypes.c_size_t)
        self.powm = f("powm", [P, P, P, P])
        self.mul = f("mul", [P, P, P])
        self.sub_ui = f("sub_ui", [P, P, ctypes.c_ulong])
        self.add = f("add", [P, P, P])
        self.r2 = f("fdiv_r_2exp", [P, P, ctypes.c_ulong])
        self.q2 = f("tdiv_q_2exp", [P, P, ctypes.c_ulong])
        self.cmp_ui = f("cmp_ui", [P, ctypes.c_ulong], ctypes.c_int)
        self.set_ui = f("set_ui", [P, ctypes.c_ulong])
        try:
            self.version = ctypes.c_char_p.in_dll(lib, "__gmp_version").value.decode()
        except Exception:
            self.version = "unknown"

    def z(self, x=0):
        z = self.mpz()
        self.init(ctypes.byref(z))
        if x:
            b = int(x).to_bytes((int(x).bit_length() + 7) // 8, "little")
            buf = (ctypes.c_ubyte * len(b)).from_buffer_copy(b)
            self.imp(ctypes.byref(z), len(b), -1, 1, 0, 0, buf)
        return z

    def to_int(self, z):
        n = (self.sizeinbase(ctypes.byref(z), 2) + 7) // 8
        buf = (ctypes.c_ubyte * max(n, 1))()
        cnt = ctypes.c_size_t()
        self.exp(buf, ctypes.byref(cnt), -1, 1, 0, 0, ctypes.byref(z))
        return int.from_bytes(bytes(buf[:cnt.value]), "little")

GMP = None
GMPY2 = None
try:
    import gmpy2 as _g
    GMPY2 = _g
except Exception:
    GMPY2 = None
if GMPY2 is None:
    try:
        GMP = _GMP()
    except Exception:
        GMP = None

if GMPY2 is not None:
    BACKEND = "gmpy2"
elif GMP is not None:
    BACKEND = "libgmp via ctypes (gmpy2 not installed)"
else:
    BACKEND = "python pow (no gmpy2, no libgmp)"
RESULTS["bigint_backend"] = BACKEND
RESULTS["gmpy2_available"] = GMPY2 is not None
RESULTS["gmpy2_version"] = (GMPY2.version() if GMPY2 is not None else None)
RESULTS["libgmp_version"] = (GMP.version if GMP is not None else None)

def big_powmod(a, e, m):
    a, e, m = int(a), int(e), int(m)
    if GMPY2 is not None:
        return int(GMPY2.powmod(a, e, m))
    if GMP is not None:
        A, E, M = GMP.z(a), GMP.z(e), GMP.z(m)
        R = GMP.z()
        GMP.powm(ctypes.byref(R), ctypes.byref(A), ctypes.byref(E), ctypes.byref(M))
        r = GMP.to_int(R)
        for z in (A, E, M, R):
            GMP.clear(ctypes.byref(z))
        return r
    return pow(a, e, m)

def lucas_lehmer(p):
    """Deterministic Lucas-Lehmer test for M_p = 2^p - 1 (p odd prime). Returns (is_prime, iterations)."""
    if p == 2:
        return True, 0
    if GMP is not None and GMPY2 is None:
        g = GMP
        s = g.z(4); t = g.z(); lo = g.z(); hi = g.z()
        for _ in range(p - 2):
            g.mul(ctypes.byref(t), ctypes.byref(s), ctypes.byref(s))
            g.sub_ui(ctypes.byref(t), ctypes.byref(t), 2)
            # Mersenne reduction: t mod (2^p - 1) = (t & mask) + (t >> p)
            while g.sizeinbase(ctypes.byref(t), 2) > p:
                g.r2(ctypes.byref(lo), ctypes.byref(t), p)
                g.q2(ctypes.byref(hi), ctypes.byref(t), p)
                g.add(ctypes.byref(t), ctypes.byref(lo), ctypes.byref(hi))
            # t <= 2*(2^p - 1): fold once more
            g.r2(ctypes.byref(lo), ctypes.byref(t), p)
            g.q2(ctypes.byref(hi), ctypes.byref(t), p)
            g.add(ctypes.byref(s), ctypes.byref(lo), ctypes.byref(hi))
            if g.cmp_ui(ctypes.byref(s), 0) >= 0 and _geq_mersenne(g, s, p):
                _sub_mersenne(g, s, p)
        res = g.to_int(s) == 0
        for z in (s, t, lo, hi):
            g.clear(ctypes.byref(z))
        return res, p - 2
    M = (1 << p) - 1
    if GMPY2 is not None:
        s = GMPY2.mpz(4); Mz = GMPY2.mpz(M)
        for _ in range(p - 2):
            s = (s * s - 2) % Mz
        return int(s) == 0, p - 2
    s = 4
    for _ in range(p - 2):
        s = (s * s - 2) % M
    return s == 0, p - 2

def _geq_mersenne(g, s, p):
    return g.to_int(s) >= (1 << p) - 1

def _sub_mersenne(g, s, p):
    v = g.to_int(s) - ((1 << p) - 1)
    ns = g.z(v) if v else g.z()
    ctypes.memmove(ctypes.byref(s), ctypes.byref(ns), ctypes.sizeof(g.mpz))

# ================================================================ small helpers
def simple_sieve(n):
    s = np.ones(n + 1, dtype=bool)
    s[:2] = False
    for i in range(2, int(math.isqrt(n)) + 1):
        if s[i]:
            s[i * i:: i] = False
    return s

def base_primes(n):
    return np.flatnonzero(simple_sieve(int(n))).astype(np.int64)

def first_odd_primes(count):
    lim = 200
    while True:
        ps = base_primes(lim)
        if len(ps) - 1 >= count:
            return ps[1:count + 1]
        lim *= 2

def is_prime_small(n):
    if n < 2:
        return False
    for q in range(2, int(math.isqrt(n)) + 1):
        if n % q == 0:
            return False
    return True

def jacobi(a, n):
    a %= n
    result = 1
    while a != 0:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                result = -result
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            result = -result
        a %= n
    return result if n == 1 else 0

def proth_digits(k, n):
    return ((k << n) + 1).bit_length() and len(str((k << n) + 1))

def short_repr(k, n, head=30, tail=30):
    s = str((k << n) + 1)
    if len(s) <= head + tail + 3:
        return s
    return s[:head] + "..." + s[-tail:]

# ================================================================ Stensil (Cerebrum-style)
class Stensil:
    """Mini Cerebrum Stensil(S, delta, X): stiffness X grows on repeated verified dead hits."""
    def __init__(self, key):
        self.key = key; self.S = 0.0; self.delta = 0.5; self.X = 0.15; self.hits = 0
    def hit(self):
        self.hits += 1
        self.X = min(1.0, self.X + 0.15 * self.hits)
        self.S = min(1.0, self.S + 0.25)
    def route(self):
        if self.hits >= 3 and self.X >= 0.9:
            return "cheap"
        if self.hits >= 1:
            return "medium"
        return "expensive"

class BoundaryBank:
    def __init__(self):
        self.b = {}
    def lookup(self, sig):
        return self.b.get(sig)
    def record_dead(self, sig):
        st = self.b.get(sig)
        if st is None:
            st = Stensil(sig); self.b[sig] = st
        st.hit()
        return st

# ================================================================ Part A
def part_a_lucas_lehmer():
    log("\n=== Part A1: Lucas-Lehmer deterministic verification of known Mersenne primes ===")
    exps = [1279, 4423, 9689, 19937] if not SMOKE else [1279]
    if not SMOKE and (GMPY2 is not None or GMP is not None):
        exps.append(44497)
    out = {"backend": BACKEND, "tests": []}
    for p in exps:
        assert is_prime_small(p)
        t0 = time.perf_counter()
        ok, iters = lucas_lehmer(p)
        dt = time.perf_counter() - t0
        rec = {"exponent": p, "digits": int(p * math.log10(2)) + 1, "lucas_lehmer_prime": bool(ok),
               "expected": "prime", "correct": bool(ok), "iterations": iters, "seconds": round(dt, 4),
               "label": "proven prime (Lucas-Lehmer, deterministic)" if ok else "FAILED verification"}
        out["tests"].append(rec)
        log(json.dumps(rec))
    # composite check
    t0 = time.perf_counter()
    ok, _ = lucas_lehmer(11)
    rec = {"exponent": 11, "value": 2047, "factorisation": "23 x 89", "lucas_lehmer_prime": bool(ok),
           "expected": "composite", "correct": not ok, "seconds": round(time.perf_counter() - t0, 6)}
    out["composite_check"] = rec
    out["false_positives"] = int(bool(ok))
    log(json.dumps(rec))
    out["all_correct"] = all(t["correct"] for t in out["tests"]) and rec["correct"]
    RESULTS["partA_lucas_lehmer"] = out
    return out

def multiplicative_order_2(p, primes_factor_cache={}):
    """Order of 2 modulo odd prime p."""
    m = p - 1
    fac = []
    x = m
    d = 2
    while d * d <= x:
        if x % d == 0:
            fac.append(d)
            while x % d == 0:
                x //= d
        d += 1
    if x > 1:
        fac.append(x)
    o = m
    for q in fac:
        while o % q == 0 and pow(2, o // q, p) == 1:
            o //= q
    return o

class ProthStensilBank:
    """Negative-boundary bank on dead-nest signatures (p, k mod p, n mod ord_p(2)).
    A signature is dead iff k == -2^{-n} (mod p), i.e. p divides k*2^n+1. Sound by construction."""
    def __init__(self, primes):
        self.primes = [int(p) for p in primes]
        self.ord = {p: multiplicative_order_2(p) for p in self.primes}
        self.bank = BoundaryBank()
        self.veto = {}   # p -> set of dead residue classes r = n mod ord_p(2) whose signature reached cheap veto
    @staticmethod
    def sig(p, kmod, nmod):
        return f"p{p}|kmod{kmod}|nmod{nmod}"
    def forbidden(self, p, n):
        return (-pow(pow(2, n % (p - 1), p), -1, p)) % p
    def record(self, p, n):
        f = self.forbidden(p, n)
        r = n % self.ord[p]
        st = self.bank.record_dead(self.sig(p, f, r))
        if st.route() == "cheap":
            self.veto.setdefault(p, set()).add(r)
        return st

def gpu_sieve_proth(K, n, primes, chunk=192):
    """Batch-sieve candidate k values (N = k*2^n+1) against primes on the torch device.
    Returns boolean numpy array alive (True = no small prime divisor found), and for dead ones the first killing prime."""
    K = np.asarray(K, dtype=np.int64)
    if HAVE_TORCH:
        kt = torch.from_numpy(K).to(DEV)
        alive = torch.ones(len(K), dtype=torch.bool, device=DEV)
        killer = torch.zeros(len(K), dtype=torch.int64, device=DEV)
        for c0 in range(0, len(primes), chunk):
            ps = primes[c0:c0 + chunk]
            pt = torch.tensor([int(p) for p in ps], dtype=torch.int64, device=DEV)
            ft = torch.tensor([(-pow(pow(2, n % (int(p) - 1), int(p)), -1, int(p))) % int(p) for p in ps],
                              dtype=torch.int64, device=DEV)
            hit = (kt[:, None] % pt[None, :]) == ft[None, :]
            anyhit = hit.any(1)
            first = hit.to(torch.int8).argmax(1)
            newkill = anyhit & alive & (killer == 0)
            killer = torch.where(newkill, pt[first], killer)
            alive &= ~anyhit
        sync()
        return alive.cpu().numpy(), killer.cpu().numpy()
    alive = np.ones(len(K), dtype=bool)
    killer = np.zeros(len(K), dtype=np.int64)
    for p in primes:
        p = int(p)
        f = (-pow(pow(2, n % (p - 1), p), -1, p)) % p
        hit = (K % p) == f
        killer[hit & alive] = p
        alive &= ~hit
    return alive, killer

def proth_prove(k, n, deadline=None):
    """Proth's theorem: N = k*2^n+1, k odd, k < 2^n. If some a has a^((N-1)/2) == -1 (mod N) and gcd(a,N)=1
    then N is prime. Returns dict."""
    assert k % 2 == 1 and k < (1 << n)
    N = (k << n) + 1
    r = math.isqrt(N)
    if r * r == N:
        # Jacobi(a, N) is never -1 for a perfect square, so the witness search below would never end.
        # A square > 1 is composite.
        return {"proven": False, "witnesses_tried": [], "perfect_square": True}
    tried = []
    witnesses = []
    a = 3
    while len(witnesses) < 12:
        if is_prime_small(a) and jacobi(a, N) == -1:
            witnesses.append(a)
        a += 1
    for a in witnesses:
        if deadline is not None and time.perf_counter() > deadline:
            return {"proven": False, "timeout": True, "witnesses_tried": tried}
        t0 = time.perf_counter()
        g = gcd(a, N)
        r = big_powmod(a, (N - 1) // 2, N) if g == 1 else None
        dt = time.perf_counter() - t0
        tried.append(a)
        if g == 1 and r == N - 1:
            # independent re-check with Python built-in pow (different code path)
            ok2 = pow(a, (N - 1) // 2, N) == N - 1 and gcd(a, N) == 1
            return {"proven": bool(ok2), "witness_a": a, "gcd_a_N": g, "jacobi": -1,
                    "witnesses_tried": tried, "proof_seconds": round(dt, 4), "python_pow_recheck": bool(ok2)}
    return {"proven": False, "witnesses_tried": tried}

def part_a_proth(budget_s):
    log("\n=== Part A2: Stensil-guided Proth prime hunter (N = k*2^n + 1) ===")
    t_start = time.perf_counter()
    deadline = t_start + budget_s
    tiers = [50, 100, 200] if SMOKE else [1000, 2500, 5000, 10000, 20000, 35000, 50000]
    n_sieve_primes = 300 if SMOKE else 8000
    sieve_primes = first_odd_primes(n_sieve_primes)
    stensil_primes = [int(p) for p in sieve_primes[:12]]   # small primes tracked as Stensil dead-nest signatures
    bank = ProthStensilBank(stensil_primes)
    batch = 2000 if SMOKE else 200000
    proven = []
    tier_recs = []
    log(f"sieve primes: first {len(sieve_primes)} odd primes (up to {int(sieve_primes[-1])}); "
        f"Stensil bank tracks dead signatures for primes {stensil_primes}; sieve device: {gpu_name() if HAVE_TORCH else 'numpy CPU'}")
    for ti, D in enumerate(tiers):
        tiers_left = len(tiers) - ti
        tier_deadline = min(deadline, time.perf_counter() + max(1.0, (deadline - time.perf_counter()) / tiers_left))
        n = int(math.ceil((D - 1) / math.log10(2)))
        target_found = 1 if SMOKE else 2
        stats = {"candidates_generated": 0, "stensil_skips": 0, "gpu_sieve_rejected": 0, "sieve_survivors": 0,
                 "proth_tests": 0, "proth_composite": 0, "proven": 0, "sieve_seconds": 0.0, "stensil_seconds": 0.0,
                 "proof_seconds_total": 0.0}
        k_next = 1
        tier_proven = []
        stopped = None
        while len(tier_proven) < target_found:
            if time.perf_counter() > tier_deadline:
                stopped = "tier time budget reached"
                break
            K = np.arange(k_next, k_next + 2 * batch, 2, dtype=np.int64)
            k_next += 2 * batch
            K = K[K < (1 << n)]
            if len(K) == 0:
                stopped = "k range exhausted"
                break
            stats["candidates_generated"] += len(K)
            # 1) cheap Stensil veto: dead-nest signatures (k mod p, n mod ord_p(2)) already vetoed
            t0 = time.perf_counter()
            skip = np.zeros(len(K), dtype=bool)
            for p in stensil_primes:
                rs = bank.veto.get(p)
                if not rs:
                    continue
                if (n % bank.ord[p]) in rs:
                    f = bank.forbidden(p, n)
                    skip |= (K % p) == f
            stats["stensil_skips"] += int(skip.sum())
            stats["stensil_seconds"] += time.perf_counter() - t0
            K2 = K[~skip]
            # 2) GPU batch sieve against all sieve primes
            t0 = time.perf_counter()
            alive, killer = gpu_sieve_proth(K2, n, sieve_primes)
            stats["sieve_seconds"] += time.perf_counter() - t0
            stats["gpu_sieve_rejected"] += int((~alive).sum())
            # record dead-nest signatures for kills by tracked small primes
            for p in stensil_primes:
                cnt = int((killer == p).sum())
                for _ in range(cnt):
                    bank.record(p, n)
            surv = K2[alive]
            stats["sieve_survivors"] += len(surv)
            # 3) Proth theorem on survivors (exact deterministic proof)
            for k in surv.tolist():
                if time.perf_counter() > tier_deadline:
                    stopped = "tier time budget reached"
                    break
                stats["proth_tests"] += 1
                res = proth_prove(int(k), n, deadline=tier_deadline)
                stats["proof_seconds_total"] += res.get("proof_seconds", 0.0)
                if res.get("timeout"):
                    stopped = "tier time budget reached during proof"
                    break
                if res["proven"]:
                    dg = proth_digits(int(k), n)
                    rec = {"tier_target_digits": D, "k": int(k), "n": n, "digits": dg,
                           "witness_a": res["witness_a"], "gcd_a_N": res["gcd_a_N"], "jacobi_a_N": -1,
                           "witnesses_tried": res["witnesses_tried"], "proof_seconds": res["proof_seconds"],
                           "python_pow_recheck": res["python_pow_recheck"],
                           "candidates_sieved": stats["candidates_generated"],
                           "stensil_skip_pct": round(100 * stats["stensil_skips"] / max(1, stats["candidates_generated"]), 3),
                           "label": "proven prime (Proth's theorem, deterministic)",
                           "decimal_prefix_suffix": short_repr(int(k), n),
                           "decimal": str((int(k) << n) + 1) if dg <= 6000 else None}
                    proven.append(rec)
                    tier_proven.append(rec)
                    stats["proven"] += 1
                    log("PROVEN " + json.dumps({kk: v for kk, v in rec.items() if kk != "decimal"}))
                    if len(tier_proven) >= target_found:
                        break
                else:
                    stats["proth_composite"] += 1
        gen = max(1, stats["candidates_generated"])
        trec = {"tier_target_digits": D, "n": n, "target_proven": target_found, "proven_found": len(tier_proven),
                **{kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in stats.items()},
                "stensil_skip_pct": round(100 * stats["stensil_skips"] / gen, 3),
                "gpu_sieve_reject_pct_of_remaining": round(100 * stats["gpu_sieve_rejected"] / max(1, gen - stats["stensil_skips"]), 3),
                "total_rejected_before_proof_pct": round(100 * (stats["stensil_skips"] + stats["gpu_sieve_rejected"]) / gen, 3),
                "stopped_reason": stopped, "elapsed_s": round(time.perf_counter() - t_start, 2)}
        tier_recs.append(trec)
        log("TIER " + json.dumps(trec))
    vetoed = sum(1 for st in bank.bank.b.values() if st.route() == "cheap")
    out = {"tiers": tier_recs, "sieve_primes_count": int(len(sieve_primes)), "sieve_primes_max": int(sieve_primes[-1]),
           "stensil_tracked_primes": stensil_primes, "stensil_boundaries": len(bank.bank.b),
           "stensil_boundaries_vetoed": vetoed, "proven_count": len(proven),
           "seconds": round(time.perf_counter() - t_start, 2), "budget_s": budget_s,
           "sieve_device": gpu_name() if HAVE_TORCH else "numpy CPU", "bigint_backend": BACKEND}
    RESULTS["partA_proth"] = out
    RESULTS["_proth_bank"] = [{"signature": s, "hits": st.hits, "route": st.route()} for s, st in bank.bank.b.items()]
    return proven, out

# ================================================================ Part B (scaled Exp 6)
FILTER_PRIMES = [3, 7, 11, 13, 37, 101, 271, 9901, 9091, 41, 73, 137]

class VerifiedCache:
    def __init__(self):
        self.d = {}
    def stamp(self, key, payload):
        e = self.d.get(key)
        if e is None:
            self.d[key] = {"payload": payload, "stamps": 1}
        else:
            e["stamps"] += 1

def make_nested_blocks(digits, rng):
    nb = (digits + 5) // 6
    blocks = rng.integers(0, 10**6, size=nb, dtype=np.uint32)
    lead_digits = digits - 6 * (nb - 1)
    lo = 10 ** (lead_digits - 1)
    blocks[-1] = rng.integers(lo, 10 ** lead_digits)
    blocks[0] = (blocks[0] // 10) * 10 + rng.choice([1, 3, 7, 9])
    return blocks

def blocks_to_str_prefix(blocks, k=12):
    top = str(int(blocks[-1])) + "".join(f"{int(b):06d}" for b in blocks[-2:-4:-1])
    bot = "".join(f"{int(b):06d}" for b in blocks[2::-1])
    return top[:k] + "..." + bot[-k:]

class NestTree:
    """Nested base-10^6 block tree with cached subtree residues mod each filter prime (blocks stored as uint32)."""
    FANOUT = 32
    def __init__(self, blocks, primes):
        self.blocks = blocks.copy()
        self.primes = primes
        self.nb = len(blocks)
        P = np.array(primes, dtype=np.int64)
        self.w = np.zeros((len(primes), self.nb), dtype=np.int64)
        for j, p in enumerate(primes):
            base = pow(10**6, 1, p)
            w = 1
            for i in range(self.nb):
                self.w[j, i] = w
                w = w * base % p
        self.levels = []
        self.levels.append((self.blocks[None, :].astype(np.int64) % P[:, None]))
        cur_n = self.nb
        self.level_span = [1]
        while cur_n > 1:
            span = self.level_span[-1]
            par_n = (cur_n + self.FANOUT - 1) // self.FANOUT
            self.levels.append(np.zeros((len(primes), par_n), dtype=np.int64))
            self.level_span.append(span * self.FANOUT)
            cur_n = par_n
        self.recompute_all()
    def _combine(self, L):
        P = np.array(self.primes)
        child = self.levels[L - 1]
        cn = child.shape[1]
        parents = np.arange(cn) // self.FANOUT
        par = np.zeros_like(self.levels[L])
        for j in range(len(self.primes)):
            par[j] = np.bincount(parents, weights=child[j].astype(np.float64), minlength=par.shape[1]).astype(np.int64) % P[j]
        self.levels[L] = par
        return cn
    def recompute_all(self):
        P = np.array(self.primes)[:, None]
        self.levels[0] = (self.blocks[None, :].astype(np.int64) % P) * self.w % P
        for L in range(1, len(self.levels)):
            self._combine(L)
    def root(self):
        return self.levels[-1][:, 0].copy()
    def update_block(self, i, newval):
        P = np.array(self.primes)
        self.blocks[i] = newval
        self.levels[0][:, i] = (int(newval) % P) * self.w[:, i] % P
        node = i
        ops = 1
        for L in range(1, len(self.levels)):
            node = node // self.FANOUT
            c0 = node * self.FANOUT
            c1 = min(self.levels[L - 1].shape[1], c0 + self.FANOUT)
            self.levels[L][:, node] = self.levels[L - 1][:, c0:c1].sum(1) % P
            ops += c1 - c0
        return ops
    def flat_root(self):
        P = np.array(self.primes)[:, None]
        return ((self.blocks[None, :].astype(np.int64) % P) * self.w % P).sum(1) % P[:, 0]
    def nbytes(self):
        return int(self.blocks.nbytes + self.w.nbytes + sum(l.nbytes for l in self.levels))

def part_b(budget_s):
    log("\n=== Part B: Stensil-guided nested-scale pre-filter stress test at 10M / 25M / 50M digits ===")
    rng = np.random.default_rng(2026)
    scales = [600, 1200, 3000] if SMOKE else [10_000_000, 25_000_000, 50_000_000]
    rounds = 3 if SMOKE else 8
    per_round = 150 if SMOKE else 1500
    primes = FILTER_PRIMES
    P = np.array(primes)
    bank = BoundaryBank()
    cache = VerifiedCache()
    small_primes = base_primes(10**6).tolist()
    for p in small_primes:
        cache.stamp(f"prime:{p}", {"kind": "verified_prime_by_sieve", "digits": len(str(p))})
    t_start = time.perf_counter()
    out = {"scales": {}, "rounds_planned": rounds, "perturbations_per_round_per_scale": per_round,
           "filter_primes": primes, "device": gpu_name(), "budget_s": budget_s,
           "world_record_digits": 41_024_320, "world_record": "2^136279841 - 1 (Mersenne prime, GIMPS)"}
    plot_data = {}
    for si, D in enumerate(scales):
        scales_left = len(scales) - si
        scale_deadline = min(t_start + budget_s, time.perf_counter() + max(1.0, (t_start + budget_s - time.perf_counter()) * (0.5 if scales_left > 1 else 1.0)))
        tb = time.perf_counter()
        base_blocks = make_nested_blocks(D, rng)
        assert base_blocks.dtype == np.uint32
        tree = NestTree(base_blocks, primes)
        nb = tree.nb
        assert np.array_equal(tree.root(), tree.flat_root()), "nest tree root mismatch"
        pool_n = int(per_round * 1.5)
        pool_idx = rng.integers(0, nb, size=pool_n)
        pool_val = rng.integers(0, 10**6, size=pool_n)
        pool_idx = np.where(pool_idx == nb - 1, nb - 2 if nb > 1 else 0, pool_idx)
        if HAVE_TORCH:
            w_t = torch.from_numpy(tree.w).to(DEV)
            P_t = torch.from_numpy(P).to(DEV)
            bt = torch.from_numpy(tree.blocks.astype(np.int64)).to(DEV)
        rounds_rec = []
        survivors_scale = []
        build_s = time.perf_counter() - tb
        for rd in range(rounds):
            if rd > 0 and time.perf_counter() > scale_deadline:
                log(f"D={D}: stopping after {rd} rounds (time budget)")
                break
            sel = rng.integers(0, pool_n, size=per_round)
            stats = {"known_survivor_cache_hits": 0, "cheap_skips": 0, "medium_checks": 0, "expensive_full": 0,
                     "dead": 0, "survivors": 0, "nest_ops": 0}
            # baseline: full flat recompute of every candidate (GPU if available)
            t0 = time.perf_counter()
            dead_base = 0
            if HAVE_TORCH:
                for s in sel.tolist():
                    i = int(pool_idx[s]); v = int(pool_val[s])
                    old = bt[i].clone()
                    bt[i] = v
                    res = ((bt[None, :] % P_t[:, None]) * w_t % P_t[:, None]).sum(1) % P_t
                    dead_base += int((res == 0).any().item())
                    bt[i] = old
                sync()
            else:
                for s in sel.tolist():
                    i = int(pool_idx[s]); v = int(pool_val[s])
                    old = tree.blocks[i]; tree.blocks[i] = v
                    res = tree.flat_root(); dead_base += int((res == 0).any())
                    tree.blocks[i] = old
            t_base = time.perf_counter() - t0
            # stensil-guided nested evaluation
            t0 = time.perf_counter()
            dead_guided = 0
            for s in sel.tolist():
                i = int(pool_idx[s]); v = int(pool_val[s])
                sig = f"D{D}|blk{i}|val{v}"
                st = bank.lookup(sig)
                route = st.route() if st is not None else "expensive"
                if route == "cheap":
                    stats["cheap_skips"] += 1
                    dead_guided += 1
                    continue
                known = cache.d.get(sig)
                if known is not None and known["payload"]["kind"].startswith("giant_prefilter_survivor"):
                    stats["known_survivor_cache_hits"] += 1
                    known["stamps"] += 1
                    survivors_scale.append(sig)
                    continue
                old = int(tree.blocks[i])
                ops = tree.update_block(i, v)
                stats["nest_ops"] += ops
                res = tree.root()
                if route == "medium":
                    stats["medium_checks"] += 1
                else:
                    stats["expensive_full"] += 1
                if bool((res == 0).any()):
                    dead_guided += 1
                    stats["dead"] += 1
                    bank.record_dead(sig)
                else:
                    stats["survivors"] += 1
                    cache.stamp(sig, {"kind": "giant_prefilter_survivor (NOT proven prime)", "digits": D,
                                      "prefix_suffix": blocks_to_str_prefix(tree.blocks),
                                      "residues": {str(p): int(r) for p, r in zip(primes, res)}})
                    survivors_scale.append(sig)
                tree.update_block(i, old)
            t_guided = time.perf_counter() - t0
            assert np.array_equal(tree.root(), tree.flat_root())
            assert dead_guided == dead_base, f"guided dead count {dead_guided} != baseline {dead_base}"
            rec = {"round": rd + 1, **stats, "dead_total": dead_guided,
                   "skip_rate_pct": round(100 * stats["cheap_skips"] / per_round, 2),
                   "avoided_reeval_pct": round(100 * (stats["cheap_skips"] + stats["known_survivor_cache_hits"]) / per_round, 2),
                   "baseline_full_flat_seconds": round(t_base, 4), "guided_seconds": round(t_guided, 4),
                   "speedup_vs_full_flat": round(t_base / max(t_guided, 1e-9), 2),
                   "guided_candidates_per_s": round(per_round / max(t_guided, 1e-9), 1),
                   "guided_digits_per_s": round(D * per_round / max(t_guided, 1e-9), 1),
                   "boundaries_known": len(bank.b)}
            rounds_rec.append(rec)
            log(f"D={D} " + json.dumps(rec))
        out["scales"][str(D)] = {"blocks_6digit": int(nb), "block_dtype": str(base_blocks.dtype),
                                 "block_array_bytes": int(base_blocks.nbytes), "nest_tree_bytes": tree.nbytes(),
                                 "nest_levels": len(tree.levels) - 1, "build_seconds": round(build_s, 3),
                                 "rounds_completed": len(rounds_rec), "rounds": rounds_rec,
                                 "distinct_survivor_signatures": len(set(survivors_scale)),
                                 "beyond_world_record_scale": bool(D > 41_024_320)}
        plot_data[D] = rounds_rec
        del tree, base_blocks
        if HAVE_TORCH:
            del bt, w_t
            if USE_GPU:
                torch.cuda.empty_cache()
    vetoed = sum(1 for st in bank.b.values() if st.route() == "cheap")
    out["boundaries_total"] = len(bank.b)
    out["boundaries_vetoed_cheap"] = vetoed
    kinds = {}
    for k, e in cache.d.items():
        kinds[e["payload"]["kind"]] = kinds.get(e["payload"]["kind"], 0) + 1
    out["verified_cache_counts"] = kinds
    out["total_seconds"] = round(time.perf_counter() - t_start, 3)
    out["note"] = ("Block-residue pre-filter only proves compositeness. Survivors are NOT proven prime. "
                   "Speedup compares guided nested CPU path against full flat recompute on " +
                   ("GPU" if USE_GPU else "CPU/numpy") + " baseline; it is algorithmic, not a GPU-vs-CPU claim.")
    RESULTS["partB"] = out
    avoid = {"description": "Negative boundaries: nesting perturbation signatures verified composite by small-prime block residues. hits>=3 and X>=0.9 => cheap-tier veto.",
             "count": len(bank.b), "vetoed_cheap": vetoed,
             "boundaries": [{"signature": k, "hits": st.hits, "X": round(st.X, 3), "S": round(st.S, 3), "route": st.route()}
                            for k, st in bank.b.items()]}
    verified = {"description": "Verified/known cache: small primes proven by sieve, and giant nested candidates that survived the block-residue pre-filter. Giant survivors are NOT proven prime.",
                "counts": kinds, "small_verified_primes_count": len(small_primes),
                "entries": [{"key": k, "stamps": e["stamps"], **e["payload"]} for k, e in cache.d.items()
                            if not e["payload"]["kind"].startswith("verified_prime_by_sieve")]}
    with open(os.path.join(OUT, "avoid_boundaries_beyond.json"), "w") as f:
        json.dump(avoid, f, indent=1)
    with open(os.path.join(OUT, "verified_nests_beyond.json"), "w") as f:
        json.dump(verified, f, indent=1)
    return out, plot_data

# ================================================================ plots
def make_plots(ll, proven, proth, partb, plot_data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    llt = [t for t in ll["tests"]]
    if llt:
        axes[0].plot([t["digits"] for t in llt], [max(t["seconds"], 1e-6) for t in llt], "s-", label="Lucas-Lehmer Mersenne (proven)")
    if proven:
        axes[0].plot([r["digits"] for r in proven], [max(r["proof_seconds"], 1e-6) for r in proven], "o", label="Proth k*2^n+1 (proven)")
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("decimal digits"); axes[0].set_ylabel("deterministic proof time (s)")
    axes[0].set_title(f"Part A: exact deterministic proof time ({BACKEND})"); axes[0].grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=8)
    tr = proth["tiers"]
    x = np.arange(len(tr))
    axes[1].bar(x - 0.2, [t["stensil_skip_pct"] for t in tr], width=0.4, label="Stensil cheap-veto skip %")
    axes[1].bar(x + 0.2, [t["total_rejected_before_proof_pct"] for t in tr], width=0.4, label="Stensil + GPU sieve rejected %")
    axes[1].set_xticks(x); axes[1].set_xticklabels([f"{t['tier_target_digits']:,}\n({t['proven_found']} proven)" for t in tr])
    axes[1].set_xlabel("target digit tier"); axes[1].set_ylabel("% of candidates")
    axes[1].set_title(f"Part A: candidate rejection before Proth proof ({proth['sieve_device']})"); axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3, axis="y")
    fig.suptitle("Cerebrum push-beyond Part A: deterministic primality proofs")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "partA_proven_primes.png"), dpi=110); plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for D, rr in plot_data.items():
        if not rr:
            continue
        x = [r["round"] for r in rr]
        axes[0].plot(x, [r["skip_rate_pct"] for r in rr], marker="o", label=f"{D:,} digits")
        axes[1].plot(x, [r["speedup_vs_full_flat"] for r in rr], marker="o", label=f"{D:,} digits")
        axes[2].plot(x, [r["guided_digits_per_s"] for r in rr], marker="o", label=f"{D:,} digits")
    axes[0].set_title("Stensil cheap-tier skip rate per round"); axes[0].set_ylabel("% skipped")
    axes[1].set_title("Speedup: guided nested vs full flat recompute"); axes[1].set_ylabel("x")
    axes[2].set_title("Guided throughput (digits/sec)"); axes[2].set_yscale("log"); axes[2].set_ylabel("digits/s")
    for a in axes:
        a.set_xlabel("round"); a.legend(fontsize=8); a.grid(alpha=0.3)
    fig.suptitle(f"Part B Stensil nested-scale stress test ({gpu_name()}) | world record 41,024,320 digits | "
                 f"boundaries={partb['boundaries_total']}, vetoed={partb['boundaries_vetoed_cheap']} | survivors NOT proven prime")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "partB_50m_stensil_nesting.png"), dpi=110); plt.close()

# ================================================================ main
def main():
    t0 = time.perf_counter()
    log(f"Device: {gpu_name()} | torch={RESULTS['torch']} | smoke={SMOKE} | bigint backend: {BACKEND} | "
        f"gmpy2 available={GMPY2 is not None} | libgmp={RESULTS['libgmp_version']} | cpus={os.cpu_count()}")
    budget_a = 20 if SMOKE else 12 * 60
    budget_b = 5 if SMOKE else 5 * 60
    ll = {"tests": [], "composite_check": {}}
    proven, proth = [], {"tiers": []}
    partb, plot_data = {"boundaries_total": 0, "boundaries_vetoed_cheap": 0, "scales": {}}, {}
    errors = []
    try:
        ll = part_a_lucas_lehmer()
    except Exception:
        import traceback; errors.append("lucas_lehmer"); RESULTS["lucas_lehmer_error"] = traceback.format_exc(); traceback.print_exc()
    try:
        rem = budget_a - (time.perf_counter() - t0)
        proven, proth = part_a_proth(max(2.0, rem))
    except Exception:
        import traceback; errors.append("proth"); RESULTS["proth_error"] = traceback.format_exc(); traceback.print_exc()
    RESULTS["partA_seconds"] = round(time.perf_counter() - t0, 2)
    with open(os.path.join(OUT, "proven_primes.json"), "w") as f:
        json.dump({"description": "Numbers deterministically proven prime by Proth's theorem (N = k*2^n + 1, k odd, k < 2^n, "
                                  "witness a with gcd(a,N)=1 and a^((N-1)/2) == -1 mod N). Lucas-Lehmer Mersenne verifications listed separately.",
                   "bigint_backend": BACKEND, "proth_proven": proven,
                   "lucas_lehmer": ll}, f, indent=1)
    try:
        partb, plot_data = part_b(budget_b)
    except Exception:
        import traceback; errors.append("partB"); RESULTS["partB_error"] = traceback.format_exc(); traceback.print_exc()
    try:
        make_plots(ll, proven, proth, partb, plot_data)
    except Exception:
        import traceback; errors.append("plots"); RESULTS["plots_error"] = traceback.format_exc(); traceback.print_exc()
    bank = RESULTS.pop("_proth_bank", [])
    RESULTS["partA_proth_stensil_bank"] = {"count": len(bank)}
    RESULTS["total_seconds"] = round(time.perf_counter() - t0, 2)
    RESULTS["errors"] = errors
    with open(os.path.join(OUT, "results_beyond.json"), "w") as f:
        json.dump(RESULTS, f, indent=1, default=str)
    # summary
    log("\n=== SUMMARY ===")
    if proven:
        big = max(proven, key=lambda r: (int(r["k"]) << int(r["n"])) + 1)  # exact value; digit counts can tie
        log(f"Largest deterministically proven Proth prime: k={big['k']} n={big['n']} digits={big['digits']} "
            f"witness a={big['witness_a']} proof_seconds={big['proof_seconds']}")
    log(f"Proth primes proven: {len(proven)}")
    for D, s in partb.get("scales", {}).items():
        if s["rounds"]:
            last = s["rounds"][-1]
            log(f"PartB D={D}: rounds={s['rounds_completed']} last-round skip={last['skip_rate_pct']}% "
                f"avoided={last['avoided_reeval_pct']}% speedup={last['speedup_vs_full_flat']}x "
                f"guided_digits_per_s={last['guided_digits_per_s']:.3e}")
    with open(os.path.join(OUT, "summary_beyond.txt"), "w") as f:
        f.write("\n".join(LOG) + "\n")
    log(f"Total seconds: {RESULTS['total_seconds']}")
    if errors:
        log("ERRORS: " + ", ".join(errors))
        sys.exit(1)

if __name__ == "__main__":
    main()
