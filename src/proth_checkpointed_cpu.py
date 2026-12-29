#!/usr/bin/env python3
"""
Cerebrum checkpointed deterministic Proth proofs - Kaggle CPU kernel (4 cores), companion to the GPU kernel.

Proth's theorem (deterministic): N = k*2^n + 1, k odd, k < 2^n. With a witness a, Jacobi(a, N) = -1:
a^((N-1)/2) == -1 (mod N)  =>  N prime; otherwise N is composite.
(N-1)/2 = k*2^(n-1): b = a^k mod N, then n-1 squarings b = b^2 mod N. The chain is checkpointed
(step_i, b_hex) per in-progress candidate, so unfinished proofs resume exactly in the next session.

No overlap with the GPU kernel:
  * works only on odd k >= K_START (default 1,000,001); the GPU kernel scans k upward from 1.
  * reads checkpoint_state.json / proven_primes.json from the dataset read-only (to skip anything already
    decided there and to report the combined largest), never writes them.
  * writes only *_cpu files: checkpoint_state_cpu.json, proven_primes_cpu.json, results_proth_cpu.json,
    summary_proth_cpu.txt, proth_cpu_progress.png, avoid_boundaries_cpu.json.

Parallelism: multiprocessing pool (spawn) with min(4, cpu_count()) workers, each using libgmp via ctypes.
SMOKE_TEST=1 -> local smoke test (< 5 s).
"""
import os, sys, re, json, time, math, glob, hashlib, platform, ctypes, shutil, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor, wait as cf_wait, FIRST_COMPLETED
import multiprocessing as mp
from math import gcd
import numpy as np

sys.set_int_max_str_digits(0)

SMOKE = os.environ.get("SMOKE_TEST", "0") == "1"
HERE = os.path.dirname(os.path.abspath(__file__))
ON_KAGGLE = os.path.isdir("/kaggle/working")
OUT = os.environ.get("PROTH_OUT") or ("/kaggle/working" if ON_KAGGLE else os.path.join(HERE, "out_local"))
os.makedirs(OUT, exist_ok=True)

TOTAL_BUDGET_S = float(os.environ.get("PROTH_CPU_TOTAL_BUDGET_S", 39600))
SAFETY_MARGIN_S = 300.0
TIER_BUDGET_S = float(os.environ.get("PROTH_CPU_TIER_BUDGET_S", 7200))
SLICE_S = float(os.environ.get("PROTH_CPU_SLICE_S", 20))
FLUSH_EVERY_S = 60.0
K_START = int(os.environ.get("PROTH_CPU_K_START", 1000001))
TIERS = [5000, 10000, 20000, 35000, 50000, 75000, 100000, 150000]
DATASET_SLUG = "cerebrum-proth-checkpoints"
WORKERS = max(1, min(4, int(os.environ.get("PROTH_CPU_WORKERS", os.cpu_count() or 1))))
DISABLE_PRST = os.environ.get("PROTH_DISABLE_PRST", "0") == "1"

T0 = time.perf_counter()
LOG = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)

# ================================================================ libgmp ctypes backend
class _GMP:
    def __init__(self):
        lib = None
        names = ["libgmp.so.10", "libgmp.so", "libgmp.dylib", "gmp.dll", "libgmp-10.dll"]
        for pat in ("/usr/lib/*/libgmp.so.10", "/usr/lib/libgmp.so.10", "/usr/local/lib/libgmp.so*"):
            names += sorted(glob.glob(pat))
        for name in names:
            try:
                lib = ctypes.CDLL(name)
                break
            except Exception:
                continue
        if lib is None:
            raise RuntimeError("libgmp not found")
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
        self.mod = f("mod", [P, P, P])
        self.get_str = f("get_str", [ctypes.c_char_p, ctypes.c_int, P], ctypes.c_void_p)
        self.set_str = f("set_str", [P, ctypes.c_char_p, ctypes.c_int], ctypes.c_int)
        try:
            self.version = ctypes.c_char_p.in_dll(lib, "__gmp_version").value.decode()
        except Exception:
            self.version = "unknown"

    def z(self, x=0):
        z = self.mpz()
        self.init(ctypes.byref(z))
        x = int(x)
        if x:
            b = x.to_bytes((x.bit_length() + 7) // 8, "little")
            buf = (ctypes.c_ubyte * len(b)).from_buffer_copy(b)
            self.imp(ctypes.byref(z), len(b), -1, 1, 0, 0, buf)
        return z

    def to_int(self, z):
        n = (self.sizeinbase(ctypes.byref(z), 2) + 7) // 8
        buf = (ctypes.c_ubyte * max(n, 1))()
        cnt = ctypes.c_size_t()
        self.exp(buf, ctypes.byref(cnt), -1, 1, 0, 0, ctypes.byref(z))
        return int.from_bytes(bytes(buf[:cnt.value]), "little")

    def to_str(self, z, base):
        size = int(self.sizeinbase(ctypes.byref(z), abs(base))) + 3
        buf = ctypes.create_string_buffer(size)
        self.get_str(buf, base, ctypes.byref(z))
        return buf.value.decode()

    def from_str(self, s, base):
        z = self.z()
        if self.set_str(ctypes.byref(z), s.encode(), base) != 0:
            raise ValueError("gmp set_str failed")
        return z

GMP = None
GMP_ERR = None
try:
    GMP = _GMP()
except Exception as e:
    GMP_ERR = repr(e)
BACKEND = ("libgmp via ctypes" if GMP is not None else "python int (libgmp missing)")

def big_powmod(a, e, m):
    a, e, m = int(a), int(e), int(m)
    if GMP is None:
        return pow(a, e, m)
    A, E, M, R = GMP.z(a), GMP.z(e), GMP.z(m), GMP.z()
    GMP.powm(ctypes.byref(R), ctypes.byref(A), ctypes.byref(E), ctypes.byref(M))
    r = GMP.to_int(R)
    for z in (A, E, M, R):
        GMP.clear(ctypes.byref(z))
    return r

def hex_to_int(h):
    if GMP is None:
        return int(h, 16)
    z = GMP.from_str(h, 16)
    v = GMP.to_int(z)
    GMP.clear(ctypes.byref(z))
    return v

def dec_str(x):
    x = int(x)
    if GMP is None:
        return str(x)
    z = GMP.z(x)
    s = GMP.to_str(z, 10)
    GMP.clear(ctypes.byref(z))
    return s

class ModSquareChain:
    def __init__(self, N, b):
        self.N_int = int(N)
        self.gmp = GMP is not None
        if self.gmp:
            self.Nz = GMP.z(N); self.bz = GMP.z(b); self.tz = GMP.z()
        else:
            self.b = int(b)
    def squares(self, m):
        if self.gmp:
            bz, tz, Nz = ctypes.byref(self.bz), ctypes.byref(self.tz), ctypes.byref(self.Nz)
            mul, mod = GMP.mul, GMP.mod
            for _ in range(m):
                mul(tz, bz, bz)
                mod(bz, tz, Nz)
        else:
            for _ in range(m):
                self.b = (self.b * self.b) % self.N_int
    def get(self):
        return GMP.to_int(self.bz) if self.gmp else self.b
    def get_hex(self):
        return GMP.to_str(self.bz, 16) if self.gmp else format(self.b, "x")
    def close(self):
        if self.gmp:
            for z in (self.Nz, self.bz, self.tz):
                GMP.clear(ctypes.byref(z))

# ================================================================ helpers
def simple_sieve(n):
    s = np.ones(n + 1, dtype=bool)
    s[:2] = False
    for i in range(2, int(math.isqrt(n)) + 1):
        if s[i]:
            s[i * i:: i] = False
    return s

def first_odd_primes(count):
    lim = 200
    while True:
        ps = np.flatnonzero(simple_sieve(lim)).astype(np.int64)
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

def is_perfect_square(N):
    r = math.isqrt(N)
    return r * r == N

def find_witness(N, start=3):
    if is_perfect_square(N):
        return None
    a = start
    while True:
        if is_prime_small(a) and jacobi(a, N) == -1:
            return a
        a += 1

def n_for_digits(D):
    return int(math.ceil((D - 1) / math.log10(2)))

def short_repr(k, n, head=30, tail=30):
    s = dec_str((k << n) + 1)
    return s if len(s) <= head + tail + 3 else s[:head] + "..." + s[-tail:]

def exact_value(rec):
    return (int(rec["k"]) << int(rec["n"])) + 1

def largest_proven(primes):
    return max(primes, key=exact_value) if primes else None

def atomic_write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

def load_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default

def find_input_dirs():
    env = os.environ.get("PROTH_INPUT")
    if env:
        return [d for d in env.split(os.pathsep) if os.path.isdir(d)]
    found = []
    if os.path.isdir("/kaggle/input"):
        for root, dirs, files in os.walk("/kaggle/input"):
            if any(fn.endswith(".json") for fn in files):
                found.append(root)
    if not found and os.path.isdir(os.path.join(HERE, "dataset")):
        found.append(os.path.join(HERE, "dataset"))
    return sorted(set(found))

# ================================================================ Stensil bank (read from dataset)
def multiplicative_order_2(p):
    m = p - 1
    fac, x, d = [], m, 2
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

STENSIL_PRIMES = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]

class StensilBank:
    def __init__(self, saved=None):
        self.ord = {p: multiplicative_order_2(p) for p in STENSIL_PRIMES}
        self.b = {}
        for e in (saved or []):
            self.b[e["signature"]] = {"hits": int(e["hits"]), "X": float(e.get("X", 0.15)), "S": float(e.get("S", 0.0))}
        self.veto = {}
        for sig, st in self.b.items():
            self._maybe_veto(sig, st)
    @staticmethod
    def cheap(st):
        return st["hits"] >= 3 and st["X"] >= 0.9
    def _maybe_veto(self, sig, st):
        if self.cheap(st):
            p = int(sig.split("|")[0][1:])
            r = int(sig.split("|")[2][4:])
            if p in self.ord:
                self.veto.setdefault(p, set()).add(r)
    def forbidden(self, p, n):
        return (-pow(pow(2, n % (p - 1), p), -1, p)) % p
    def record(self, p, n, count):
        sig = f"p{p}|kmod{self.forbidden(p, n)}|nmod{n % self.ord[p]}"
        st = self.b.setdefault(sig, {"hits": 0, "X": 0.15, "S": 0.0})
        for _ in range(count):
            st["hits"] += 1
            st["X"] = min(1.0, st["X"] + 0.15 * st["hits"])
            st["S"] = min(1.0, st["S"] + 0.25)
        self._maybe_veto(sig, st)
    def dump(self):
        return [{"signature": s, "hits": st["hits"], "X": round(st["X"], 4), "S": round(st["S"], 4),
                 "route": "cheap" if self.cheap(st) else ("medium" if st["hits"] else "expensive")}
                for s, st in sorted(self.b.items())]

def numpy_sieve_proth(K, n, primes):
    alive = np.ones(len(K), dtype=bool)
    killer = np.zeros(len(K), dtype=np.int64)
    for p in primes:
        p = int(p)
        f = (-pow(pow(2, n % (p - 1), p), -1, p)) % p
        hit = (K % p) == f
        killer[hit & alive] = p
        alive &= ~hit
    return alive, killer

# ================================================================ deeper stride sieve + PRST engine
def sieve_limit_for_tier(D):
    if D <= 10000:
        return 1_000_000
    if D <= 50000:
        return 10_000_000
    return 20_000_000

_PRIME_CACHE = {}

def odd_primes_up_to(limit):
    limit = int(limit)
    if limit not in _PRIME_CACHE:
        if limit < 3:
            _PRIME_CACHE[limit] = np.empty(0, dtype=np.int64)
        else:
            a = np.ones(limit + 1, dtype=bool)
            a[:2] = False
            for p in range(2, int(limit ** 0.5) + 1):
                if a[p]:
                    a[p * p::p] = False
            _PRIME_CACHE[limit] = np.flatnonzero(a)[1:].astype(np.int64)
    return _PRIME_CACHE[limit]

def stride_sieve_proth(k_start, count, n, primes, record_stensil=None):
    """Exact stride sieve for contiguous odd k_start, k_start+2, ..., k_start+2*(count-1).
    Only marks k composite when prime p divides N = k*2^n+1 AND p < N.
    Returns (alive_bool_array, stensil_hit_counts_dict)."""
    alive = np.ones(count, dtype=bool)
    if count <= 0:
        return alive, {}
    stensil_set = set(record_stensil) if record_stensil else set()
    stensil_hits = {}
    small_n = (n < 60)
    k0 = int(k_start)
    for p in primes:
        pi = int(p)
        if pi < 3:
            continue
        inv2n = pow(pow(2, n % (pi - 1), pi), -1, pi)
        f = (-inv2n) % pi
        i0 = ((f - k0) % pi) * ((pi + 1) >> 1) % pi
        if i0 < count:
            if small_n:
                k_first = k0 + 2 * i0
                if (k_first << n) + 1 == pi:
                    i0 += pi
                    if i0 >= count:
                        continue
            if pi in stensil_set:
                stensil_hits[pi] = int(alive[i0::pi].sum())
            alive[i0::pi] = False
    return alive, stensil_hits

def resieve_pending_proth(pend, n, primes):
    """Re-sieve an existing list of odd pending k values using stride_sieve_proth."""
    if not pend:
        return []
    k_min = int(min(pend))
    k_max = int(max(pend))
    if (k_min & 1) == 0:
        k_min -= 1
    span = ((k_max - k_min) >> 1) + 1
    if span <= 2_000_000:
        alive, _ = stride_sieve_proth(k_min, span, n, primes)
        return [int(k) for k in pend if (int(k) & 1) == 1 and alive[(int(k) - k_min) >> 1]]
    K = np.asarray(pend, dtype=np.int64)
    small_n = (n < 60)
    alive = np.ones(len(K), dtype=bool)
    for p in primes:
        pi = int(p)
        if pi < 3:
            continue
        f = (-pow(pow(2, n % (pi - 1), pi), -1, pi)) % pi
        hit = (K % pi) == f
        if small_n and hit.any():
            for idx in np.flatnonzero(hit):
                if (int(K[idx]) << n) + 1 == pi:
                    hit[idx] = False
        alive &= ~hit
    return [int(x) for x in K[alive].tolist()]

def find_prst_binary(in_dirs=()):
    if DISABLE_PRST or os.environ.get("PROTH_DISABLE_PRST", "0") == "1":
        return None
    candidates = []
    env_bin = os.environ.get("PROTH_PRST_BIN")
    if env_bin:
        candidates.append(env_bin)
    for d in in_dirs:
        for name in ("prst", "prst_linux64"):
            p = os.path.join(d, name)
            if os.path.isfile(p):
                candidates.append(p)
    which_p = shutil.which("prst")
    if which_p:
        candidates.append(which_p)
    for src in candidates:
        if not os.path.isfile(src):
            continue
        dst = src
        if not os.access(src, os.X_OK) or src.startswith("/kaggle/input"):
            dst = os.path.join(tempfile.gettempdir(), "prst_bin")
            if not (os.path.isfile(dst) and os.path.getsize(dst) == os.path.getsize(src)):
                shutil.copy2(src, dst)
            os.chmod(dst, 0o755)
        try:
            r = subprocess.run([dst, "-v"], capture_output=True, text=True, timeout=15)
            if r.returncode == 0 and "PRST" in (r.stdout + r.stderr):
                return dst
        except Exception:
            continue
    return None

def gmp_proth_verify(k, n, witness_a=None):
    """Deterministic Proth's theorem verification using libgmp/gmpy2."""
    t0 = time.perf_counter()
    if k <= 0 or (k & 1) == 0 or k >= (1 << n):
        return {"passed": False, "witness_a": None, "jacobi_a_N": None, "gcd_a_N": None,
                "elapsed_s": round(time.perf_counter() - t0, 3), "error": "violates Proth k<2^n odd"}
    N = (k << n) + 1
    if is_perfect_square(N):
        return {"passed": False, "witness_a": None, "jacobi_a_N": None, "gcd_a_N": None,
                "elapsed_s": round(time.perf_counter() - t0, 3), "error": "perfect square"}
    a = witness_a if witness_a is not None else find_witness(N)
    j = jacobi(a, N)
    g = math.gcd(a, N)
    if j != -1 or g != 1:
        a = find_witness(N)
        j = jacobi(a, N)
        g = math.gcd(a, N)
    b = big_powmod(a, k << (n - 1), N)
    passed = (b == N - 1) and (j == -1) and (g == 1)
    return {"passed": bool(passed), "witness_a": int(a), "jacobi_a_N": int(j),
            "gcd_a_N": int(g), "elapsed_s": round(time.perf_counter() - t0, 3)}

def run_prst_proth(prst_bin, k, n, threads=1, timeout_s=None):
    """Run PRST on k*2^n+1 in an isolated temp dir.
    Caller MUST run gmp_proth_verify whenever status == 'prime'."""
    expr = f"{k}*2^{n}+1"
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="prst_") as tmpd:
        cmd = [prst_bin, expr, "-t", str(int(threads)), "-log", "info"]
        try:
            r = subprocess.run(cmd, cwd=tmpd, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "elapsed_s": round(time.perf_counter() - t0, 3),
                    "res64": None, "factor": None, "output": "timeout"}
        except Exception as e:
            return {"status": "error", "elapsed_s": round(time.perf_counter() - t0, 3),
                    "res64": None, "factor": None, "output": str(e)}
    dt = round(time.perf_counter() - t0, 3)
    out = (r.stdout or "") + "\n" + (r.stderr or "")
    if r.returncode == 2 and "is prime!" in out:
        return {"status": "prime", "elapsed_s": dt, "res64": None, "factor": None, "output": out.strip()}
    if r.returncode == 0 and "is not prime" in out:
        res64 = None
        factor = None
        m_res = re.search(r"RES64:\s*([0-9A-Fa-f]+)", out)
        if m_res:
            res64 = m_res.group(1)
        m_fac = re.search(r"divisible by\s+(\d+)", out)
        if m_fac:
            factor = int(m_fac.group(1))
        return {"status": "composite", "elapsed_s": dt, "res64": res64, "factor": factor, "output": out.strip()}
    return {"status": "error", "elapsed_s": dt, "res64": None, "factor": None,
            "output": f"rc={r.returncode} {out.strip()[:300]}"}

# ================================================================ worker: chunked resumable Proth chain
CHUNK = 256

def init_job(k, n, tier):
    N = (k << n) + 1
    a = find_witness(N)
    if a is None:
        return None
    b0 = big_powmod(a, k, N)
    return {"k": int(k), "n": int(n), "tier": tier, "digits": len(dec_str(N)), "witness_a": int(a),
            "jacobi_a_N": jacobi(a, N), "gcd_a_N": gcd(a, N), "step_i": 0, "total_steps": int(n - 1),
            "b_hex": format(b0, "x"), "elapsed_s": 0.0, "status": "in_progress", "sessions": 1,
            "started_utc": utc_now()}

def run_slice(job, slice_s, stop_at_step=None):
    """Advance job's squaring chain for up to slice_s seconds. Returns job (updated)."""
    k, n = int(job["k"]), int(job["n"])
    N = (k << n) + 1
    total = int(job["total_steps"])
    step = int(job["step_i"])
    chain = ModSquareChain(N, hex_to_int(job["b_hex"]))
    t0 = time.perf_counter()
    try:
        while step < total:
            if stop_at_step is not None and step >= stop_at_step:
                break
            m = min(CHUNK, total - step)
            if stop_at_step is not None:
                m = min(m, stop_at_step - step)
            chain.squares(m)
            step += m
            if time.perf_counter() - t0 >= slice_s:
                break
        job["step_i"] = step
        job["b_hex"] = chain.get_hex()
        job["elapsed_s"] = round(float(job.get("elapsed_s", 0.0)) + time.perf_counter() - t0, 3)
        if step >= total:
            job["status"] = "done"
            job["final_is_minus_one"] = bool(chain.get() == N - 1)
    finally:
        chain.close()
    job["worker_pid"] = os.getpid()
    return job

def worker_entry(args):
    job, slice_s, stop_at_step = args
    if job.get("smoke_hold_s"):
        time.sleep(float(job["smoke_hold_s"]))
    if job.get("b_hex") is None:
        job = init_job(job["k"], job["n"], job["tier"])
        if job is None:
            return {"perfect_square": True}
    return run_slice(job, slice_s, stop_at_step)

# ================================================================ smoke test
def smoke_test():
    t_start = time.perf_counter()
    log(f"SMOKE TEST (CPU kernel) | backend={BACKEND} | libgmp={GMP.version if GMP else None} | cpus={os.cpu_count()}")
    out = os.path.join(HERE, "smoke_cpu")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out, exist_ok=True)
    report = {"backend": BACKEND, "libgmp_version": GMP.version if GMP else None}
    ctx = mp.get_context("spawn")
    k, n, a = 13091, 3319, 3
    N = (k << n) + 1
    with ctx.Pool(2) as pool:
        # parallel: known prime paused at 1500, second known prime paused at 777, two composites
        jobs = [
            ({"k": 13091, "n": 3319, "tier": 1000, "b_hex": None, "smoke_hold_s": 0.3}, 60, 1500),
            ({"k": 8349, "n": 3319, "tier": 1000, "b_hex": None, "smoke_hold_s": 0.3}, 60, 777),
            ({"k": 5, "n": 5, "tier": 0, "b_hex": None, "smoke_hold_s": 0.3}, 60, None),
            ({"k": 27, "n": 3319, "tier": 1000, "b_hex": None, "smoke_hold_s": 0.3}, 60, 1000),
        ]
        res = pool.map(worker_entry, jobs)
        pids = sorted({r["worker_pid"] for r in res})
        paused = res[0]
        ck = {"schema": "cerebrum-proth-cpu-checkpoint-v1", "status": "in_progress", "active": [paused, res[1]]}
        atomic_write_json(os.path.join(out, "checkpoint_state_cpu.json"), ck)
        pause_ok = paused["step_i"] == 1500 and hex_to_int(paused["b_hex"]) == pow(a, k * (1 << 1500), N)
        log(f"2-worker pool: worker pids={pids}; prime k=13091 paused at step {paused['step_i']}/{paused['total_steps']}; "
            f"k=8349 paused at {res[1]['step_i']}")
        # resume from disk in the pool
        loaded = load_json(os.path.join(out, "checkpoint_state_cpu.json"), {})
        resumed = pool.map(worker_entry, [(j, 60, None) for j in loaded["active"]])
        comp_paused = res[3]
        comp_pause_step = comp_paused["step_i"]
        res[3] = pool.map(worker_entry, [(comp_paused, 60, None)])[0]
    b_res = hex_to_int(resumed[0]["b_hex"])
    full = big_powmod(a, (N - 1) // 2, N)
    prime_ok = (pause_ok and resumed[0]["step_i"] == n - 1 and b_res == N - 1 and b_res == full
                and pow(a, (N - 1) // 2, N) == N - 1 and resumed[0].get("final_is_minus_one") is True)
    N2 = (8349 << 3319) + 1
    prime2_ok = hex_to_int(resumed[1]["b_hex"]) == N2 - 1 and resumed[1]["witness_a"] == 5
    log(f"resume from checkpoint_state_cpu.json: k=13091 finished step {resumed[0]['step_i']}/{n-1}, b == N-1: {b_res == N - 1}, "
        f"equals full powmod: {b_res == full}; k=8349 b == N-1: {prime2_ok}")
    comps = []
    for r in res[2:]:
        comps.append({"k": r["k"], "n": r["n"], "final_is_minus_one": r.get("final_is_minus_one"),
                      "passed": r.get("status") == "done" and r.get("final_is_minus_one") is False})
    log(f"composites rejected: {comps}")
    # square case
    sq = init_job(3, 3, 0) is None
    report.update({
        "workers_used_pids": pids, "parallel_workers_seen": len(pids),
        "prime_case": {"k": k, "n": n, "a": a, "pause_step": paused["step_i"], "paused_b_matches_direct": pause_ok,
                       "resumed_b_eq_N_minus_1": b_res == N - 1, "resumed_b_eq_full_powmod": b_res == full, "passed": bool(prime_ok)},
        "prime_case_2": {"k": 8349, "n": 3319, "passed": bool(prime2_ok)},
        "composite_cases": comps, "perfect_square_detected": sq,
        "largest_selection": {"picked_k": largest_proven([{"k": 8349, "n": 3319}, {"k": 13091, "n": 3319}])["k"]},
    })
    report["composite_pause_step"] = comp_pause_step
    report["all_passed"] = bool(prime_ok and prime2_ok and all(c["passed"] for c in comps) and sq
                                and report["largest_selection"]["picked_k"] == 13091 and len(pids) >= 2)
    report["seconds"] = round(time.perf_counter() - t_start, 3)
    atomic_write_json(os.path.join(out, "smoke_cpu_report.json"), report)
    log(f"SMOKE {'PASSED' if report['all_passed'] else 'FAILED'} in {report['seconds']} s")
    return report["all_passed"]

# ================================================================ main
def main():
    if SMOKE:
        sys.exit(0 if smoke_test() else 1)
    compute_deadline = T0 + TOTAL_BUDGET_S - SAFETY_MARGIN_S
    in_dirs = find_input_dirs()
    log(f"CPU kernel | cpus={os.cpu_count()} workers={WORKERS} | backend={BACKEND} | libgmp={GMP.version if GMP else None} | "
        f"python={platform.python_version()}")
    log(f"Input dirs: {in_dirs} | output: {OUT}")
    log(f"Budget {TOTAL_BUDGET_S:.0f}s, safety {SAFETY_MARGIN_S:.0f}s, per-tier {TIER_BUDGET_S:.0f}s, slice {SLICE_S:.0f}s, k_start {K_START}")

    def find_file(name):
        # prefer the copy with the highest run_count (previous CPU kernel output attached), else any
        best, best_rc = None, -1
        for d in in_dirs:
            p = os.path.join(d, name)
            if os.path.isfile(p):
                rc = 0
                if name == "checkpoint_state_cpu.json":
                    rc = int((load_json(p, {}) or {}).get("run_count", 0) or 0)
                if best is None or rc > best_rc:
                    best, best_rc = p, rc
        return best

    cpu_ck_path = find_file("checkpoint_state_cpu.json")
    ck = load_json(cpu_ck_path, None) if cpu_ck_path else None
    if not ck:
        ck = {"schema": "cerebrum-proth-cpu-checkpoint-v1", "status": "idle", "active": [], "run_count": 0,
              "current_tier_index": 0, "tiers": {}, "pending_survivors": {}, "history": [], "k_start": K_START}
        log("No checkpoint_state_cpu.json found: starting fresh CPU search at k >= %d" % K_START)
    else:
        log(f"Loaded CPU checkpoint {cpu_ck_path}: run_count={ck.get('run_count')} active={len(ck.get('active') or [])}")
    gpu_ck = {}
    gpu_proven = []
    gpu_comp = set()
    saved_sigs = []
    for d in in_dirs:
        g = load_json(os.path.join(d, "checkpoint_state.json"), None)
        if g and int(g.get("run_count", 0) or 0) >= int(gpu_ck.get("run_count", 0) or 0):
            gpu_ck = g
        gp = load_json(os.path.join(d, "proven_primes.json"), None)
        if gp:
            gpu_proven += gp.get("proth_proven", [])
        av = load_json(os.path.join(d, "avoid_boundaries.json"), None)
        if av:
            saved_sigs += (av.get("proth_stensil_bank") or {}).get("boundaries", [])
            gpu_comp |= {(int(c["k"]), int(c["n"])) for c in av.get("tested_composites", [])}
    cpu_prev = find_file("proven_primes_cpu.json")
    cpu_proven_doc = load_json(cpu_prev, None) if cpu_prev else None
    proven = list((cpu_proven_doc or {}).get("proth_proven_cpu", []))
    av_cpu_prev = find_file("avoid_boundaries_cpu.json")
    av_cpu = (load_json(av_cpu_prev, None) if av_cpu_prev else None) or {}
    tested_comp = list(av_cpu.get("tested_composites_cpu", []))
    saved_sigs += (av_cpu.get("proth_stensil_bank_cpu") or {}).get("boundaries", [])
    bank = StensilBank(saved_sigs)
    sieve_primes = first_odd_primes(8000)

    proven_keys = {(int(p["k"]), int(p["n"])) for p in proven} | {(int(p["k"]), int(p["n"])) for p in gpu_proven}
    comp_keys = {(int(c["k"]), int(c["n"])) for c in tested_comp} | gpu_comp
    gpu_ranges = {t: int(v.get("k_next", 1)) for t, v in (gpu_ck.get("tiers") or {}).items()}
    log(f"GPU state (read-only): run_count={gpu_ck.get('run_count')} k_next per tier={gpu_ranges}; "
        f"known proven={len(proven_keys)} known composites={len(comp_keys)}; Stensil signatures loaded={len(bank.b)}")

    ck["run_count"] = int(ck.get("run_count", 0)) + 1
    run_id = ck["run_count"]
    ck.setdefault("tiers", {}); ck.setdefault("pending_survivors", {}); ck.setdefault("history", [])
    ck.setdefault("active", [])
    for D in TIERS:
        ck["tiers"].setdefault(str(D), {"tier_target_digits": D, "n": n_for_digits(D), "k_next": max(K_START, 1) | 1,
                                        "candidates_generated": 0, "stensil_skips": 0, "sieve_rejected": 0,
                                        "sieve_survivors": 0, "proofs_started": 0, "proven": 0, "composite": 0,
                                        "proof_seconds": 0.0, "status": "pending"})
    # Skip tiers already solved by the GPU kernel, after checking the proof.
    for p in gpu_proven:
        try:
            k_gpu, n_gpu, a_gpu = int(p["k"]), int(p["n"]), int(p["witness_a"])
        except (KeyError, TypeError, ValueError):
            continue
        for D in TIERS:
            ts_gpu = ck["tiers"][str(D)]
            if int(ts_gpu["n"]) != n_gpu or ts_gpu.get("proven", 0) >= 1:
                continue
            if k_gpu < 1 or k_gpu % 2 != 1 or n_gpu < 1 or k_gpu >= (1 << n_gpu):
                continue
            N_gpu = (k_gpu << n_gpu) + 1
            if gcd(a_gpu, N_gpu) != 1:
                continue
            if big_powmod(a_gpu, k_gpu << (n_gpu - 1), N_gpu) == N_gpu - 1:
                ts_gpu["proven"] = 1
                ts_gpu["status"] = "proven_climbing"
                ts_gpu["proven_by_gpu"] = {"k": k_gpu, "n": n_gpu, "witness_a": a_gpu}
                log(f"Tier {D}: verified GPU-found prime k={k_gpu} n={n_gpu}; skipping this tier")

    for act in ck["active"]:
        act["sessions"] = int(act.get("sessions", 1)) + 1
    if ck["active"]:
        log("Resuming in-progress CPU proofs: " + ", ".join(
            f"k={a['k']} n={a['n']} step {a['step_i']}/{a['total_steps']}" for a in ck["active"]))
        ck["history"].append({"run": run_id, "event": "resumed", "count": len(ck["active"]), "utc": utc_now()})

    finished = []
    progress_log = []

    def save_all():
        ck["updated_utc"] = utc_now()
        ck["status"] = "in_progress" if ck["active"] else "idle"
        atomic_write_json(os.path.join(OUT, "checkpoint_state_cpu.json"), ck)
        allp = proven + [p for p in gpu_proven if (int(p["k"]), int(p["n"])) not in {(int(q["k"]), int(q["n"])) for q in proven}]
        big_cpu = largest_proven(proven)
        big_all = largest_proven(allp)
        doc = {"description": "Proth primes deterministically proven by the CPU kernel (N = k*2^n + 1, k odd, k < 2^n, Jacobi(a,N) = -1, a^((N-1)/2) == -1 mod N).",
               "largest_selection_rule": "largest = max by exact value N = k*2^n + 1",
               "count_cpu": len(proven),
               "largest_proven_cpu": ({kk: big_cpu.get(kk) for kk in ("k", "n", "digits", "witness_a", "decimal_prefix_suffix")} if big_cpu else None),
               "largest_proven_cpu_plus_gpu_dataset": ({kk: big_all.get(kk) for kk in ("k", "n", "digits", "witness_a", "decimal_prefix_suffix")} if big_all else None),
               "proth_proven_cpu": sorted(proven, key=exact_value)}
        atomic_write_json(os.path.join(OUT, "proven_primes_cpu.json"), doc)
        atomic_write_json(os.path.join(OUT, "avoid_boundaries_cpu.json"),
                          {"proth_stensil_bank_cpu": {"count": len(bank.b), "boundaries": bank.dump()},
                           "tested_composites_cpu": tested_comp})
        progress_log.append({"t_s": round(time.perf_counter() - T0, 1),
                             "active": [(a["k"], a["n"], a["step_i"], a["total_steps"]) for a in ck["active"]]})

    def classify(job):
        k, n, a = int(job["k"]), int(job["n"]), int(job["witness_a"])
        N = (k << n) + 1
        passed = bool(job.get("final_is_minus_one")) and job.get("jacobi_a_N") == -1 and job.get("gcd_a_N") == 1 \
            and k % 2 == 1 and k < (1 << n)
        ds = dec_str(N)
        rec = {"k": k, "n": n, "digits": len(ds), "witness_a": a, "tier_target_digits": job.get("tier"),
               "total_proof_s": job.get("elapsed_s"), "sessions": job.get("sessions", 1),
               "decimal_prefix_suffix": short_repr(k, n), "decimal_sha256": hashlib.sha256(ds.encode()).hexdigest(),
               "found_by": "cpu kernel", "run": run_id}
        if len(ds) <= 20000:
            rec["decimal"] = ds
        if passed and len(ds) <= 6000:
            rec["python_pow_recheck"] = bool(pow(a, (N - 1) // 2, N) == N - 1)
            passed = passed and rec["python_pow_recheck"]
        ts = ck["tiers"].get(str(job.get("tier")))
        if passed:
            rec["label"] = "proven prime (Proth's theorem, deterministic)"
            if (k, n) not in {(int(p["k"]), int(p["n"])) for p in proven}:
                proven.append(rec)
            proven_keys.add((k, n))
            if ts is not None:
                ts["proven"] += 1
            log("PROVEN " + json.dumps({kk: v for kk, v in rec.items() if kk != "decimal"}))
        else:
            rec["label"] = "composite (Proth witness with Jacobi -1 failed)"
            if (k, n) not in comp_keys:
                tested_comp.append({"k": k, "n": n, "digits": len(ds), "witness_a": a, "tier": job.get("tier"),
                                    "proof_s": job.get("elapsed_s")})
            comp_keys.add((k, n))
            if ts is not None:
                ts["composite"] += 1
        if ts is not None:
            ts["proof_seconds"] = round(float(ts.get("proof_seconds", 0.0)) + float(job.get("elapsed_s") or 0), 3)
        finished.append({**{kk: v for kk, v in rec.items() if kk != "decimal"}, "result": "proven prime" if passed else "composite"})
        ck["history"].append({"run": run_id, "event": "proof_finished", "k": k, "n": n, "tier": job.get("tier"),
                              "result": "prime" if passed else "composite", "utc": utc_now()})
        return passed

    def refill(D):
        ts = ck["tiers"][str(D)]
        n = int(ts["n"])
        slim = sieve_limit_for_tier(D)
        pend = [int(x) for x in ck["pending_survivors"].get(str(D), []) if int(x) >= K_START]
        if pend and int(ts.get("sieve_limit", 0)) < slim:
            deep_primes = odd_primes_up_to(slim)
            before_cnt = len(pend)
            pend = resieve_pending_proth(pend, n, deep_primes)
            dropped = before_cnt - len(pend)
            ts["sieve_rejected"] += dropped
            ts["sieve_limit"] = slim
            log(f"Re-sieved CPU tier {D} pending up to {slim:,}: {before_cnt} -> {len(pend)} (-{dropped})")
        ck["pending_survivors"][str(D)] = pend
        if pend:
            return pend
        batch = 200000
        start = max(K_START, int(ts["k_next"]))
        if start % 2 == 0:
            start += 1
        max_k = 1 << n
        if start >= max_k:
            ts["status"] = "exhausted"
            return []
        count = min(batch, (max_k - start + 1) // 2)
        if count <= 0:
            ts["status"] = "exhausted"
            return []
        K = np.arange(start, start + 2 * count, 2, dtype=np.int64)
        ts["k_next"] = int(K[-1]) + 2
        ts["candidates_generated"] += len(K)
        skip = np.zeros(len(K), dtype=bool)
        for p in STENSIL_PRIMES:
            rs = bank.veto.get(p)
            if rs and (n % bank.ord[p]) in rs:
                skip |= (K % p) == bank.forbidden(p, n)
        ts["stensil_skips"] += int(skip.sum())
        deep_primes = odd_primes_up_to(slim)
        alive, st_hits = stride_sieve_proth(start, len(K), n, deep_primes, record_stensil=STENSIL_PRIMES)
        alive &= ~skip
        ts["sieve_rejected"] += int((~alive & ~skip).sum())
        ts["sieve_limit"] = slim
        for p, cnt in st_hits.items():
            if cnt:
                bank.record(p, n, cnt)
        surv = [int(x) for x in K[alive].tolist() if (int(x), n) not in proven_keys and (int(x), n) not in comp_keys]
        ts["sieve_survivors"] += len(surv)
        ck["pending_survivors"][str(D)] = surv
        return surv

    # Recognize verified primes found by the GPU kernel so CPU skips already-solved tiers.
    for p in gpu_proven:
        try:
            k_g, n_g, a_g = int(p["k"]), int(p["n"]), int(p["witness_a"])
        except (KeyError, TypeError, ValueError):
            continue
        for D in TIERS:
            ts_g = ck["tiers"][str(D)]
            if int(ts_g["n"]) != n_g or ts_g.get("proven", 0) >= 1:
                continue
            if k_g < 1 or k_g % 2 != 1 or n_g < 1 or k_g >= (1 << n_g):
                continue
            N_g = (k_g << n_g) + 1
            if math.gcd(a_g, N_g) != 1:
                continue
            if big_powmod(a_g, k_g << (n_g - 1), N_g) == N_g - 1:
                ts_g["proven"] = 1
                ts_g["status"] = "proven_climbing"
                ts_g["proven_by_gpu"] = {"k": k_g, "n": n_g, "witness_a": a_g}
                log(f"Tier {D}: verified GPU-found prime k={k_g} n={n_g}; skipping this tier")

    prst_bin = find_prst_binary(in_dirs)
    last_flush = time.perf_counter()
    tier_reports = []
    errors = []
    if prst_bin:
        log(f"CPU PRST engine READY: {prst_bin} | workers={WORKERS} (primes always re-verified with GMP)")
        if ON_KAGGLE and not SMOKE:
            b10 = run_prst_proth(prst_bin, 1008961, 33216, threads=1, timeout_s=60)
            b50 = run_prst_proth(prst_bin, 1000013, 166094, threads=1, timeout_s=120)
            log("PRST_BENCHMARK " + json.dumps({"d10k_s": b10["elapsed_s"], "d10k_status": b10["status"],
                                                "d50k_s": b50["elapsed_s"], "d50k_status": b50["status"]}))
        resumed_prst = [(int(a["k"]), int(a["n"]), a.get("tier")) for a in ck.get("active", [])]
        ck["active"] = []
        climbed_tiers = set()
        ladder_ti = 0
        def _pick_cpu_tier():
            nonlocal ladder_ti
            while True:
                while ladder_ti < len(TIERS):
                    D = TIERS[ladder_ti]
                    ts = ck["tiers"][str(D)]
                    if ts.get("proven", 0) >= 1 or ts.get("status") == "exhausted" or D in climbed_tiers:
                        ladder_ti += 1
                        continue
                    return D
                avail = [D for D in TIERS if ck["tiers"][str(D)].get("proven", 0) < 1 and ck["tiers"][str(D)].get("status") != "exhausted"]
                if not avail:
                    return None
                climbed_tiers.clear()
                ladder_ti = 0
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            while time.perf_counter() < compute_deadline:
                D = _pick_cpu_tier()
                if D is None:
                    break
                ts = ck["tiers"][str(D)]
                n_tier = int(ts["n"])
                tier_deadline = min(compute_deadline, time.perf_counter() + TIER_BUDGET_S)
                ts["status"] = "in_progress"
                climbed_now = False
                log(f"\n=== CPU PRST tier {D} digits (n={n_tier}), budget until t+{tier_deadline - T0:.0f}s ===")
                in_flight = {}
                while True:
                    now = time.perf_counter()
                    can_submit = (not climbed_now) and (now < compute_deadline) and (now < tier_deadline) and (ts["status"] != "exhausted")
                    while can_submit and len(in_flight) < WORKERS:
                        if resumed_prst:
                            rk, rn, rt = resumed_prst.pop(0)
                            if (rk, rn) in proven_keys or (rk, rn) in comp_keys:
                                continue
                            rem = max(30.0, compute_deadline - time.perf_counter())
                            in_flight[ex.submit(run_prst_proth, prst_bin, rk, rn, 1, rem)] = (rk, rn, rt or D)
                            continue
                        surv = refill(D)
                        if not surv:
                            if ts["status"] == "exhausted":
                                can_submit = False
                            break
                        k = int(surv.pop(0))
                        ck["pending_survivors"][str(D)] = surv
                        if (k, n_tier) in proven_keys or (k, n_tier) in comp_keys:
                            continue
                        Nk = (k << n_tier) + 1
                        if is_perfect_square(Nk):
                            tested_comp.append({"k": k, "n": n_tier, "digits": len(dec_str(Nk)), "witness_a": None,
                                                "tier": D, "engine": "square_check", "reason": "perfect square"})
                            comp_keys.add((k, n_tier))
                            ts["composite"] += 1
                            continue
                        ts["proofs_started"] += 1
                        rem = max(30.0, compute_deadline - time.perf_counter())
                        in_flight[ex.submit(run_prst_proth, prst_bin, k, n_tier, 1, rem)] = (k, n_tier, D)
                    if not in_flight:
                        break
                    done_futs, _ = cf_wait(list(in_flight.keys()), timeout=1.0, return_when=FIRST_COMPLETED)
                    for fut in done_futs:
                        k_done, n_done, d_done = in_flight.pop(fut)
                        pr = fut.result()
                        ts_d = ck["tiers"].get(str(d_done), ts)
                        ts_d["proof_seconds"] = round(float(ts_d.get("proof_seconds", 0.0)) + float(pr["elapsed_s"]), 3)
                        if pr["status"] == "prime":
                            gv = gmp_proth_verify(k_done, n_done)
                            N_done = (k_done << n_done) + 1
                            ds = dec_str(N_done)
                            rec = {"k": k_done, "n": n_done, "digits": len(ds), "witness_a": gv["witness_a"],
                                   "jacobi_a_N": gv["jacobi_a_N"], "gcd_a_N": gv["gcd_a_N"],
                                   "tier_target_digits": d_done, "total_proof_s": pr["elapsed_s"],
                                   "gmp_recheck_s": gv["elapsed_s"], "engine": "prst+gmp_verified",
                                   "sessions": 1, "decimal_prefix_suffix": short_repr(k_done, n_done),
                                   "decimal_sha256": hashlib.sha256(ds.encode()).hexdigest(),
                                   "found_by": "cpu kernel", "run": run_id}
                            if len(ds) <= 20000:
                                rec["decimal"] = ds
                            if gv["passed"]:
                                rec["label"] = "proven prime (Proth's theorem, deterministic; PRST + GMP verified)"
                                if (k_done, n_done) not in proven_keys:
                                    proven.append(rec)
                                proven_keys.add((k_done, n_done))
                                ts_d["proven"] += 1
                                climbed_now = True
                                finished.append({**{kk: v for kk, v in rec.items() if kk != "decimal"}, "result": "proven prime"})
                                ck["history"].append({"run": run_id, "event": "proof_finished", "k": k_done, "n": n_done,
                                                      "tier": d_done, "result": "prime", "engine": "prst+gmp_verified", "utc": utc_now()})
                                log("PROVEN " + json.dumps({kk: v for kk, v in rec.items() if kk != "decimal"}))
                                save_all()
                            else:
                                errors.append(f"prst_gmp_mismatch:{k_done}:{n_done}")
                                log(f"ERROR: PRST claimed prime for k={k_done} n={n_done} but GMP disagreed!")
                        elif pr["status"] == "composite":
                            if (k_done, n_done) not in comp_keys:
                                comp_entry = {"k": k_done, "n": n_done, "digits": int(math.floor(math.log10(k_done) + n_done * math.log10(2))) + 1,
                                              "witness_a": None, "tier": d_done, "proof_s": pr["elapsed_s"], "engine": "prst"}
                                if pr.get("res64"):
                                    comp_entry["res64"] = pr["res64"]
                                if pr.get("factor"):
                                    comp_entry["factor"] = pr["factor"]
                                tested_comp.append(comp_entry)
                                comp_keys.add((k_done, n_done))
                            ts_d["composite"] += 1
                            finished.append({"k": k_done, "n": n_done, "tier_target_digits": d_done,
                                             "total_proof_s": pr["elapsed_s"], "engine": "prst", "result": "composite"})
                            if ts_d["composite"] <= 5 or ts_d["composite"] % 100 == 0:
                                log(f"CPU_PRST_PROGRESS tier={d_done} composite={ts_d['composite']} last_k={k_done} dt={pr['elapsed_s']}s")
                        else:
                            log(f"CPU PRST {pr['status']} on k={k_done} n={n_done}: {pr['output'][:120]}")
                            ck["pending_survivors"].setdefault(str(d_done), []).insert(0, k_done)
                            if pr["status"] == "timeout":
                                can_submit = False
                    if time.perf_counter() - last_flush >= FLUSH_EVERY_S:
                        save_all()
                        last_flush = time.perf_counter()
                if climbed_now:
                    ts["status"] = "proven_climbing"
                elif ts["status"] != "exhausted":
                    ts["status"] = "budget_reached"
                climbed_tiers.add(D)
                save_all()
        pool = None
    else:
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(WORKERS)
    if pool is not None:
      try:
          # resumed jobs keep their tier; new work follows the ladder
          # Each new session starts at the smallest unsolved tier.
          # pick_tier skips every tier that already has a proven prime.
          ti = 0
          resumed_jobs = list(ck["active"])
          ck["active"] = list(resumed_jobs)
          active = {id(j): j for j in resumed_jobs}
          # We manage jobs by key (k, n)
          running = {}   # (k,n) -> (job, AsyncResult)
          queue = list(resumed_jobs)
          current_tier = None

          def tier_index_for(D):
              return TIERS.index(D)

          # ladder state
          ladder_ti = ti
          tier_started = None
          tier_proven_before = None
          climbed_tiers = set()

          def pick_tier():
              nonlocal ladder_ti
              while True:
                  while ladder_ti < len(TIERS):
                      D = TIERS[ladder_ti]
                      ts = ck["tiers"][str(D)]
                      if (ts.get("proven", 0) >= 1 or ts.get("status") == "exhausted"
                              or D in climbed_tiers):
                          ladder_ti += 1
                          continue
                      return D
                  available = [D for D in TIERS
                               if ck["tiers"][str(D)].get("proven", 0) < 1
                               and ck["tiers"][str(D)].get("status") != "exhausted"]
                  if not available:
                      return None
                  # Keep using the remaining session time on unsolved tiers.
                  climbed_tiers.clear()
                  ladder_ti = 0

          current_tier = pick_tier()
          if current_tier is not None:
              tier_started = time.perf_counter()
              tier_proven_before = ck["tiers"][str(current_tier)]["proven"]
              log(f"\n=== CPU tier {current_tier} digits (n={ck['tiers'][str(current_tier)]['n']}) ===")
          tier_climb = False

          while True:
              now = time.perf_counter()
              stopping = now >= compute_deadline
              # collect finished slices
              for key in list(running.keys()):
                  job, ar = running[key]
                  if ar.ready():
                      res = ar.get()
                      del running[key]
                      if res.get("perfect_square"):
                          kk, nn = key
                          if key not in comp_keys:
                              tested_comp.append({"k": kk, "n": nn, "witness_a": None, "reason": "perfect square"})
                          comp_keys.add(key)
                          ck["active"] = [j for j in ck["active"] if (int(j["k"]), int(j["n"])) != key]
                          continue
                      job.update(res)
                      if job.get("status") == "done":
                          ck["active"] = [j for j in ck["active"] if (int(j["k"]), int(j["n"])) != key]
                          passed = classify(job)
                          if passed and current_tier is not None and int(job.get("tier") or 0) == current_tier:
                              tier_climb = True
                          save_all()
                      else:
                          # replace stored copy
                          ck["active"] = [job if (int(j["k"]), int(j["n"])) == key else j for j in ck["active"]]
                          if not stopping:
                              running[key] = (job, pool.apply_async(worker_entry, ((job, SLICE_S, None),)))
              if stopping:
                  if not running:
                      break
                  time.sleep(0.2)
                  continue
              # tier transitions when no climb pending and tier budget over, only when tier's own jobs drain? keep simple:
              if current_tier is not None and not tier_climb:
                  if time.perf_counter() - tier_started >= TIER_BUDGET_S:
                      ts = ck["tiers"][str(current_tier)]
                      ts["status"] = "budget_reached"
                      tier_reports.append({**ts, "stopped_reason": "tier time budget reached"})
                      log(f"Tier {current_tier}: tier budget reached")
                      climbed_tiers.add(current_tier)
                      ladder_ti += 1
                      current_tier = pick_tier()
                      tier_started = time.perf_counter()
                      if current_tier is not None:
                          tier_proven_before = ck["tiers"][str(current_tier)]["proven"]
                          log(f"\n=== CPU tier {current_tier} digits (n={ck['tiers'][str(current_tier)]['n']}) ===")
              if tier_climb and current_tier is not None:
                  ts = ck["tiers"][str(current_tier)]
                  ts["status"] = "proven_climbing"
                  tier_reports.append({**ts, "stopped_reason": "proved >= 1 prime; climbing"})
                  log(f"Tier {current_tier}: proved a prime; climbing")
                  climbed_tiers.add(current_tier)
                  ladder_ti += 1
                  current_tier = pick_tier()
                  tier_started = time.perf_counter()
                  tier_climb = False
                  if current_tier is not None:
                      log(f"\n=== CPU tier {current_tier} digits (n={ck['tiers'][str(current_tier)]['n']}) ===")
              # dispatch
              while len(running) < WORKERS and time.perf_counter() < compute_deadline:
                  job = None
                  if queue:
                      job = queue.pop(0)
                  elif current_tier is not None:
                      D = current_tier
                      ts = ck["tiers"][str(D)]
                      surv = refill(D)
                      if not surv:
                          if ts["status"] == "exhausted":
                              ladder_ti += 1
                              current_tier = pick_tier()
                              tier_started = time.perf_counter()
                              if current_tier is None:
                                  break
                              continue
                          continue
                      k = int(surv.pop(0))
                      ck["pending_survivors"][str(D)] = surv
                      n = int(ts["n"])
                      if (k, n) in proven_keys or (k, n) in comp_keys or any((int(j["k"]), int(j["n"])) == (k, n) for j in ck["active"]):
                          continue
                      job = init_job(k, n, D)
                      if job is None:
                          if (k, n) not in comp_keys:
                              tested_comp.append({"k": k, "n": n, "witness_a": None, "tier": D, "reason": "perfect square"})
                          comp_keys.add((k, n))
                          ts["composite"] += 1
                          continue
                      ts["proofs_started"] += 1
                  else:
                      break
                  key = (int(job["k"]), int(job["n"]))
                  if key in running:
                      continue
                  if not any((int(j["k"]), int(j["n"])) == key for j in ck["active"]):
                      ck["active"].append(job)
                  running[key] = (job, pool.apply_async(worker_entry, ((job, SLICE_S, None),)))
              if current_tier is None and not running and not queue:
                  # resumed jobs may still be running; if nothing left, done
                  if not ck["active"]:
                      log("No tiers left and no active proofs.")
                      break
              if time.perf_counter() - last_flush >= FLUSH_EVERY_S:
                  save_all()
                  last_flush = time.perf_counter()
              ck["current_tier_index"] = min(ladder_ti, len(TIERS) - 1)
              time.sleep(0.05)
      except Exception:
          import traceback
          errors.append(traceback.format_exc())
          traceback.print_exc()
      finally:
          pool.close()
          pool.join()
    # any jobs still marked running cannot happen after join unless error; keep active as checkpointed
    ck["history"].append({"run": run_id, "event": "run_end", "utc": utc_now(), "elapsed_s": round(time.perf_counter() - T0, 1)})
    save_all()

    big_cpu = largest_proven(proven)
    results = {"run": run_id, "kernel": "cpu", "workers": WORKERS, "cpu_count": os.cpu_count(), "bigint_backend": BACKEND,
               "libgmp_version": GMP.version if GMP else None, "k_start": K_START, "input_dirs": in_dirs,
               "gpu_k_next_readonly": gpu_ranges, "finished_proofs_this_run": finished,
               "tier_reports": tier_reports, "tiers_all": ck["tiers"], "active_checkpoints": [
                   {kk: v for kk, v in a.items() if kk != "b_hex"} for a in ck["active"]],
               "proven_count_cpu": len(proven),
               "largest_proven_cpu": ({kk: big_cpu.get(kk) for kk in ("k", "n", "digits", "witness_a", "decimal_prefix_suffix")} if big_cpu else None),
               "largest_selection_rule": "exact value N = k*2^n + 1",
               "honesty": "Only numbers passing deterministic Proth's theorem are labelled proven prime.",
               "errors": errors, "total_seconds": round(time.perf_counter() - T0, 2)}
    atomic_write_json(os.path.join(OUT, "results_proth_cpu.json"), results)
    try:
        make_plot(proven, tested_comp, ck, finished)
    except Exception:
        import traceback
        errors.append("plot")
        traceback.print_exc()
    log("\n=== SUMMARY (CPU kernel) ===")
    if big_cpu:
        log(f"Largest Proth prime proven by CPU kernel: k={big_cpu['k']} n={big_cpu['n']} digits={big_cpu['digits']} a={big_cpu.get('witness_a')}")
    else:
        log("CPU kernel has not proven a new prime yet.")
    newp = [f for f in finished if f["result"] == "proven prime"]
    log(f"Proofs finished this run: {len(finished)} (proven primes: {len(newp)}, composite: {len(finished) - len(newp)})")
    for f in newp:
        log(f"  PROVEN k={f['k']} n={f['n']} digits={f['digits']} a={f['witness_a']}")
    for a in ck["active"]:
        log(f"Checkpointed in progress: k={a['k']} n={a['n']} tier={a.get('tier')} step {a['step_i']}/{a['total_steps']} "
            f"({100 * a['step_i'] / max(1, a['total_steps']):.2f}%)")
    for D in TIERS:
        ts = ck["tiers"][str(D)]
        gen = max(1, ts["candidates_generated"])
        log(f"Tier {D}: n={ts['n']} k_next={ts['k_next']} status={ts['status']} proven={ts['proven']} composite={ts['composite']} "
            f"proofs_started={ts['proofs_started']} rejected_before_proof={100 * (ts['stensil_skips'] + ts['sieve_rejected']) / gen:.2f}%")
    log("Honesty: a number is listed as proven prime only if it passed deterministic Proth's theorem.")
    log(f"Total seconds: {results['total_seconds']}")
    with open(os.path.join(OUT, "summary_proth_cpu.txt"), "w") as f:
        f.write("\n".join(LOG) + "\n")

def make_plot(proven, comps, ck, finished):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6), facecolor="#0d1117")
    for ax in axes:
        ax.set_facecolor("#0d1117"); ax.grid(alpha=0.15)
    ax = axes[0]
    if proven:
        big = largest_proven(proven)
        ax.scatter([p["digits"] for p in proven], [p["k"] for p in proven],
                   c=["#f2c14e" if exact_value(p) == exact_value(big) else "#4cc9f0" for p in proven], s=70)
    else:
        ax.text(0.5, 0.5, "no CPU-proven prime yet", transform=ax.transAxes, ha="center", color="#e6edf3")
    ax.set_xlabel("digits"); ax.set_ylabel("k")
    ax.set_title(f"CPU kernel: proven Proth primes ({len(proven)})", fontsize=11)
    ax = axes[1]
    if comps:
        ax.scatter([c.get("digits") for c in comps if c.get("digits")], [float(c.get("proof_s") or 0) for c in comps if c.get("digits")],
                   s=12, color="#f85149", alpha=0.7, label="composite")
    if proven:
        ax.scatter([p["digits"] for p in proven], [float(p.get("total_proof_s") or 0) for p in proven], s=70, marker="*",
                   color="#3fb950", label="proven prime")
    ax.set_xlabel("digits"); ax.set_ylabel("proof seconds"); ax.legend(fontsize=8)
    ax.set_title("CPU kernel: proof times", fontsize=11)
    ax = axes[2]
    acts = ck.get("active") or []
    if acts:
        labels = [f"k={a['k']}\nn={a['n']}" for a in acts]
        ax.bar(range(len(acts)), [100 * a["step_i"] / max(1, a["total_steps"]) for a in acts], color="#d2a8ff")
        ax.set_xticks(range(len(acts))); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 100); ax.set_ylabel("% of squarings done")
    ax.set_title(f"CPU checkpoint progress ({len(acts)} in progress)", fontsize=11)
    fig.suptitle(f"Cerebrum Proth CPU kernel ({WORKERS} workers, k >= {K_START})", color="#e6edf3", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "proth_cpu_progress.png"), dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)

if __name__ == "__main__":
    main()
