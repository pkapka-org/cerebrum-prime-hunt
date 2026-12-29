#!/usr/bin/env python3
"""
Cerebrum checkpointed deterministic Proth proof kernel (Ray).

Proth's theorem (deterministic): N = k*2^n + 1, k odd, k < 2^n. If some a with gcd(a, N) = 1
satisfies a^((N-1)/2) == -1 (mod N), N is prime. We only pick witnesses a with Jacobi(a, N) = -1,
so if N is prime the test must pass; if it fails, N is proven composite.

(N-1)/2 = k*2^(n-1), so the test is:
    step 0:  b = a^k mod N
    steps 1..n-1: b = b^2 mod N          (n-1 squarings)
    prime iff b == N-1.
The squaring chain is chunked and checkpointed (k, n, witness a, step_i, b in hex), so a proof that
does not finish inside one Kaggle session resumes exactly where it stopped in the next session.

Inputs : /kaggle/input/cerebrum-proth-checkpoints/  (checkpoint_state.json, proven_primes.json, avoid_boundaries.json)
Outputs: /kaggle/working/  (same three files updated, plus results_proth.json, summary_proth.txt, proth_progress.png)
Backend: libgmp via ctypes (gmpy2 if present; pure-Python pow as last resort).
SMOKE_TEST=1 -> local checkpoint pause/resume verification on small numbers (< 5 s).
"""
import shutil
import os, sys, re, json, time, math, glob, hashlib, platform, ctypes, shutil, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor, wait as cf_wait, FIRST_COMPLETED
from math import gcd
import numpy as np

sys.set_int_max_str_digits(0)

SMOKE = os.environ.get("SMOKE_TEST", "0") == "1"
HERE = os.path.dirname(os.path.abspath(__file__))
ON_KAGGLE = os.path.isdir("/kaggle/working")
OUT = os.environ.get("PROTH_OUT") or ("/kaggle/working" if ON_KAGGLE else os.path.join(HERE, "out_local"))
os.makedirs(OUT, exist_ok=True)

TOTAL_BUDGET_S = float(os.environ.get("PROTH_TOTAL_BUDGET_S", 10800))
SAFETY_MARGIN_S = 180.0
PART1_BUDGET_S = float(os.environ.get("PROTH_PART1_BUDGET_S", 10200))
PART2_BUDGET_S = float(os.environ.get("PROTH_PART2_BUDGET_S", 180))
PART2_SQUARING_S = float(os.environ.get("PROTH_PART2_SQUARING_S", 120))
PART3_BUDGET_S = float(os.environ.get("PROTH_PART3_BUDGET_S", 180))
TIER_BUDGETS = {5000: 1200.0, 10000: 1200.0, 20000: 2400.0, 35000: 3600.0, 50000: 4800.0, 75000: 5400.0, 100000: 5400.0}
LADDER_START_TIER = 5000
CKPT_EVERY_S = 30.0
CHUNK = 512
TIERS = [2500, 5000, 10000, 20000, 35000, 50000, 75000, 100000, 150000]
# The CPU kernel owns odd k >= 1,000,001 (its K_START); this kernel stays below that so the two never test the same k.
GPU_K_LIMIT = int(os.environ.get("PROTH_GPU_K_LIMIT", 1000001))
GPU_WORKERS = max(1, min(4, int(os.environ.get("PROTH_GPU_WORKERS", os.cpu_count() or 1))))
DISABLE_PRST = os.environ.get("PROTH_DISABLE_PRST", "0") == "1"
DATASET_SLUG = "cerebrum-proth-checkpoints"

T0 = time.perf_counter()
LOG = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)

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
    return "none (CPU sieve" + ("" if HAVE_TORCH else ", torch missing") + ")"

def sync():
    if USE_GPU:
        torch.cuda.synchronize()

# ================================================================ big-int backend
class _GMP:
    """ctypes wrapper over libgmp."""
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
        self.mod = f("mod", [P, P, P])
        self.cmp = f("cmp", [P, P], ctypes.c_int)
        self.set = f("set", [P, P])
        self.get_str = f("get_str", [ctypes.c_char_p, ctypes.c_int, P], ctypes.c_void_p)
        self.set_str = f("set_str", [P, ctypes.c_char_p, ctypes.c_int], ctypes.c_int)
        self.free_fn = None
        try:
            self.free_fn = ctypes.CDLL(None).free
            self.free_fn.argtypes = [ctypes.c_void_p]
        except Exception:
            self.free_fn = None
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
        rc = self.set_str(ctypes.byref(z), s.encode(), base)
        if rc != 0:
            raise ValueError("gmp set_str failed")
        return z

GMP = None
GMPY2 = None
try:
    import gmpy2 as _g
    GMPY2 = _g
except Exception:
    GMPY2 = None
GMP_ERR = None
if GMPY2 is None:
    try:
        GMP = _GMP()
    except Exception as e:
        GMP = None
        GMP_ERR = repr(e)

if GMP is not None:
    BACKEND = "libgmp via ctypes" + (" (gmpy2 not installed)" if GMPY2 is None else "")
elif GMPY2 is not None:
    BACKEND = "gmpy2"
else:
    BACKEND = "python int (no libgmp, no gmpy2)"

class ModSquareChain:
    """Holds N and b; does b = b^2 mod N repeatedly. GMP objects stay alive (no per-step conversion)."""
    def __init__(self, N, b):
        self.N_int = int(N)
        self.kind = "gmp" if GMP is not None else ("gmpy2" if GMPY2 is not None else "py")
        if self.kind == "gmp":
            self.Nz = GMP.z(N)
            self.bz = GMP.z(b)
            self.tz = GMP.z()
        elif self.kind == "gmpy2":
            self.Nz = GMPY2.mpz(int(N))
            self.bz = GMPY2.mpz(int(b))
        else:
            self.b = int(b)

    def square(self):
        if self.kind == "gmp":
            GMP.mul(ctypes.byref(self.tz), ctypes.byref(self.bz), ctypes.byref(self.bz))
            GMP.mod(ctypes.byref(self.bz), ctypes.byref(self.tz), ctypes.byref(self.Nz))
        elif self.kind == "gmpy2":
            self.bz = (self.bz * self.bz) % self.Nz
        else:
            self.b = (self.b * self.b) % self.N_int

    def squares(self, m):
        if self.kind == "gmp":
            bz, tz, Nz = ctypes.byref(self.bz), ctypes.byref(self.tz), ctypes.byref(self.Nz)
            mul, mod = GMP.mul, GMP.mod
            for _ in range(m):
                mul(tz, bz, bz)
                mod(bz, tz, Nz)
        else:
            for _ in range(m):
                self.square()

    def get(self):
        if self.kind == "gmp":
            return GMP.to_int(self.bz)
        return int(self.bz)

    def get_hex(self):
        if self.kind == "gmp":
            return GMP.to_str(self.bz, 16)
        return format(int(self.bz), "x")

    def is_minus_one(self):
        return self.get() == self.N_int - 1

    def close(self):
        if self.kind == "gmp":
            for z in (self.Nz, self.bz, self.tz):
                GMP.clear(ctypes.byref(z))

def hex_to_int(h):
    if GMP is not None:
        z = GMP.from_str(h, 16)
        v = GMP.to_int(z)
        GMP.clear(ctypes.byref(z))
        return v
    return int(h, 16)

def big_powmod(a, e, m):
    a, e, m = int(a), int(e), int(m)
    if GMP is not None:
        A, E, M, R = GMP.z(a), GMP.z(e), GMP.z(m), GMP.z()
        GMP.powm(ctypes.byref(R), ctypes.byref(A), ctypes.byref(E), ctypes.byref(M))
        r = GMP.to_int(R)
        for z in (A, E, M, R):
            GMP.clear(ctypes.byref(z))
        return r
    if GMPY2 is not None:
        return int(GMPY2.powmod(a, e, m))
    return pow(a, e, m)

def dec_str(x):
    x = int(x)
    if GMP is not None:
        z = GMP.z(x)
        s = GMP.to_str(z, 10)
        GMP.clear(ctypes.byref(z))
        return s
    return str(x)

# ================================================================ helpers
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

def is_perfect_square(N):
    r = math.isqrt(N)
    return r * r == N

def find_witness(N, start=3):
    """Smallest prime a >= start with Jacobi(a, N) = -1, or None if N is a perfect square
    (then Jacobi is never -1, and a square > 1 is composite anyway)."""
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
    if len(s) <= head + tail + 3:
        return s
    return s[:head] + "..." + s[-tail:]

def exact_value(rec):
    return (int(rec["k"]) << int(rec["n"])) + 1

def largest_proven(primes):
    """Largest by exact numerical value N = k*2^n + 1 (digit count ties are not enough)."""
    if not primes:
        return None
    return max(primes, key=exact_value)

def atomic_write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

# ================================================================ input loading
def find_input_dirs():
    """All input dirs holding a checkpoint_state.json: the checkpoint dataset and, if attached,
    this kernel's own previous output (kernel_sources), so a run can resume without re-versioning the dataset."""
    env = os.environ.get("PROTH_INPUT")
    if env:
        return [d for d in env.split(os.pathsep) if os.path.isdir(d)]
    found = []
    if os.path.isdir("/kaggle/input"):
        for root, dirs, files in os.walk("/kaggle/input"):
            if "checkpoint_state.json" in files:
                found.append(root)
    if not found:
        local = os.path.join(HERE, "dataset")
        if os.path.isdir(local):
            found.append(local)
    return sorted(found)

def pick_state_dir(dirs):
    """Choose the most advanced state: highest run_count, then an active proof further along."""
    best, best_key = None, None
    for d in dirs:
        c = load_json(os.path.join(d, "checkpoint_state.json"), None)
        if not isinstance(c, dict):
            continue
        act = c.get("active") or {}
        key = (int(c.get("run_count", 0) or 0), int(act.get("step_i", 0) or 0) if act else 0,
               str(c.get("updated_utc") or ""))
        if best_key is None or key > best_key:
            best, best_key = d, key
    return best

def load_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default

# ================================================================ Stensil bank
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

class ProthStensilBank:
    """Dead-nest signatures (p, k mod p, n mod ord_p(2)); dead iff k == -2^-n (mod p). Sound by construction."""
    def __init__(self, primes, saved=None):
        self.primes = [int(p) for p in primes]
        self.ord = {p: multiplicative_order_2(p) for p in self.primes}
        self.b = {}
        for e in (saved or []):
            self.b[e["signature"]] = {"hits": int(e["hits"]), "X": float(e.get("X", 0.15)), "S": float(e.get("S", 0.0))}
        self.veto = {}
        for sig in self.b:
            self._maybe_veto(sig)

    @staticmethod
    def route(st):
        if st["hits"] >= 3 and st["X"] >= 0.9:
            return "cheap"
        return "medium" if st["hits"] >= 1 else "expensive"

    @staticmethod
    def sig(p, kmod, nmod):
        return f"p{p}|kmod{kmod}|nmod{nmod}"

    def _maybe_veto(self, sig):
        st = self.b[sig]
        if self.route(st) == "cheap":
            p = int(sig.split("|")[0][1:])
            r = int(sig.split("|")[2][4:])
            if p in self.ord:
                self.veto.setdefault(p, set()).add(r)

    def forbidden(self, p, n):
        return (-pow(pow(2, n % (p - 1), p), -1, p)) % p

    def record(self, p, n, count=1):
        f = self.forbidden(p, n)
        r = n % self.ord[p]
        sig = self.sig(p, f, r)
        st = self.b.get(sig)
        if st is None:
            st = {"hits": 0, "X": 0.15, "S": 0.0}
            self.b[sig] = st
        for _ in range(count):
            st["hits"] += 1
            st["X"] = min(1.0, st["X"] + 0.15 * st["hits"])
            st["S"] = min(1.0, st["S"] + 0.25)
        self._maybe_veto(sig)

    def dump(self):
        return [{"signature": s, "hits": st["hits"], "X": round(st["X"], 4), "S": round(st["S"], 4), "route": self.route(st)}
                for s, st in sorted(self.b.items())]

def gpu_sieve_proth(K, n, primes, chunk=192):
    K = np.asarray(K, dtype=np.int64)
    forb = [(-pow(pow(2, n % (int(p) - 1), int(p)), -1, int(p))) % int(p) for p in primes]
    if HAVE_TORCH and len(K):
        kt = torch.from_numpy(K).to(DEV)
        alive = torch.ones(len(K), dtype=torch.bool, device=DEV)
        killer = torch.zeros(len(K), dtype=torch.int64, device=DEV)
        for c0 in range(0, len(primes), chunk):
            pt = torch.tensor([int(p) for p in primes[c0:c0 + chunk]], dtype=torch.int64, device=DEV)
            ft = torch.tensor(forb[c0:c0 + chunk], dtype=torch.int64, device=DEV)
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
    for p, f in zip(primes, forb):
        p = int(p)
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

# ================================================================ checkpointed proof
class ProofRunner:
    def __init__(self, state, save_cb, compute_deadline):
        self.state = state
        self.save_cb = save_cb
        self.compute_deadline = compute_deadline
        self.last_ckpt = time.perf_counter()
        self.checkpoints_written = 0

    def start(self, k, n, tier, witness_a=None):
        N = (k << n) + 1
        a = witness_a if witness_a is not None else find_witness(N)
        b0 = big_powmod(a, k, N)
        self.state["active"] = {"k": int(k), "n": int(n), "digits": len(dec_str(N)), "witness_a": int(a),
                                "jacobi_a_N": jacobi(a, N), "gcd_a_N": gcd(a, N),
                                "step_i": 0, "total_steps": int(n - 1), "b_hex": format(b0, "x"),
                                "elapsed_s": 0.0, "tier": tier, "status": "in_progress",
                                "started_utc": utc_now(), "sessions": 1}
        self.state["status"] = "in_progress"
        self.save_cb(force=True)

    def resume_chain(self):
        act = self.state["active"]
        N = (int(act["k"]) << int(act["n"])) + 1
        return ModSquareChain(N, hex_to_int(act["b_hex"]))

    def run_until(self, stop_at_step=None, deadline=None):
        """Advance the active proof. Returns 'done' | 'paused' | 'stopped_at_step'.
        deadline: perf_counter time at which to checkpoint and pause."""
        act = self.state["active"]
        total = int(act["total_steps"])
        step = int(act["step_i"])
        chain = self.resume_chain()
        t_seg = time.perf_counter()
        base_elapsed = float(act.get("elapsed_s", 0.0))
        result = None
        try:
            while step < total:
                if stop_at_step is not None and step >= stop_at_step:
                    result = "stopped_at_step"
                    break
                m = min(CHUNK, total - step)
                if stop_at_step is not None:
                    m = min(m, stop_at_step - step)
                chain.squares(m)
                step += m
                now = time.perf_counter()
                act["step_i"] = step
                act["b_hex"] = chain.get_hex()
                act["elapsed_s"] = round(base_elapsed + (now - t_seg), 3)
                if deadline is not None and now >= deadline and step < total:
                    result = "paused"
                    break
                if now - self.last_ckpt >= CKPT_EVERY_S:
                    self.save_cb()
                    self.last_ckpt = now
            if result is None:
                result = "done"
            act["step_i"] = step
            act["b_hex"] = chain.get_hex()
            act["elapsed_s"] = round(base_elapsed + (time.perf_counter() - t_seg), 3)
            final_b = chain.get()
        finally:
            chain.close()
        if result == "done":
            N = (int(act["k"]) << int(act["n"])) + 1
            act["final_is_minus_one"] = bool(final_b == N - 1)
        return result

# ================================================================ smoke test
def smoke_test():
    log(f"SMOKE TEST | backend={BACKEND} | libgmp={GMP.version if GMP else None} | gmp err={GMP_ERR}")
    out = os.path.join(HERE, "smoke")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out, exist_ok=True)
    ck_path = os.path.join(out, "checkpoint_state.json")
    report = {"backend": BACKEND, "libgmp_version": GMP.version if GMP else None}

    def save(force=False):
        atomic_write_json(ck_path, state)

    # ---- known Proth prime: n=3319, k=13091, a=3
    k, n, a = 13091, 3319, 3
    N = (k << n) + 1
    assert jacobi(a, N) == -1
    full = big_powmod(a, (N - 1) // 2, N)
    full_py = pow(a, (N - 1) // 2, N)
    state = {"schema": "cerebrum-proth-checkpoint-v1", "status": "idle", "active": None}
    r1 = ProofRunner(state, save, None)
    r1.start(k, n, tier=1000, witness_a=a)
    res1 = r1.run_until(stop_at_step=1500)
    save(force=True)
    paused = json.load(open(ck_path))
    pa = paused["active"]
    log(f"phase 1: {res1} at step_i={pa['step_i']}/{pa['total_steps']} status={pa['status']} b_hex[:16]={pa['b_hex'][:16]}")
    # check paused b equals a^(k * 2^1500) mod N
    b_expect = pow(a, k * (1 << 1500), N)
    pause_ok = (res1 == "stopped_at_step" and pa["step_i"] == 1500 and int(pa["b_hex"], 16) == b_expect)

    # ---- restart from checkpoint (fresh process-like reload from disk)
    state2 = json.load(open(ck_path))
    def save2(force=False):
        atomic_write_json(ck_path, state2)
    r2 = ProofRunner(state2, save2, None)
    resumed_from = state2["active"]["step_i"]
    res2 = r2.run_until()
    act2 = state2["active"]
    b_resumed = int(act2["b_hex"], 16)
    prime_ok = (res2 == "done" and act2["step_i"] == n - 1 and b_resumed == N - 1 and b_resumed == full == full_py)
    log(f"phase 2: resumed from step_i={resumed_from}, {res2} at step_i={act2['step_i']}/{act2['total_steps']}; "
        f"b == N-1: {b_resumed == N - 1}; equals full un-checkpointed powmod: {b_resumed == full}; python pow: {full_py == N - 1}")
    report["prime_case"] = {"k": k, "n": n, "a": a, "digits": len(str(N)), "pause_step": pa["step_i"],
                            "paused_b_matches_direct": pause_ok, "resumed_from_step": resumed_from,
                            "final_step": act2["step_i"], "total_steps": n - 1,
                            "resumed_b_eq_N_minus_1": b_resumed == N - 1,
                            "resumed_b_eq_full_powmod": b_resumed == full,
                            "passed": bool(pause_ok and prime_ok)}
    state2["active"] = None
    state2["status"] = "idle"
    save2(force=True)

    # ---- second known prime from previous run: k=8349, a=5, pause at a different point
    k2, n2, a2 = 8349, 3319, 5
    N2 = (k2 << n2) + 1
    state = {"schema": "cerebrum-proth-checkpoint-v1", "status": "idle", "active": None}
    rr = ProofRunner(state, save, None)
    rr.start(k2, n2, tier=1000, witness_a=a2)
    rr.run_until(stop_at_step=777)
    state = json.load(open(ck_path))
    rr = ProofRunner(state, save, None)
    rr.run_until()
    b2 = int(state["active"]["b_hex"], 16)
    ok2 = b2 == N2 - 1 == pow(a2, (N2 - 1) // 2, N2)
    report["prime_case_2"] = {"k": k2, "n": n2, "a": a2, "pause_step": 777, "passed": bool(ok2)}
    log(f"second prime k=8349 a=5: pause@777 resume -> b == N-1: {b2 == N2 - 1}")

    # ---- composite candidate: N = 25 = 3*2^3 + 1 (Proth form, composite). Also a sieved-survivor style composite.
    comp_results = []
    for kc, nc in [(3, 3), (5, 5), (27, 3319)]:
        Nc = (kc << nc) + 1
        ac = find_witness(Nc)
        if ac is None:
            sq = math.isqrt(Nc)
            comp_results.append({"k": kc, "n": nc, "N": Nc, "witness_a": None,
                                 "reason": f"N = {sq}^2 is a perfect square, composite; no Jacobi -1 witness exists",
                                 "checkpoint_cleared": True, "passed": sq * sq == Nc and Nc > 1})
            log(f"composite k={kc} n={nc}: N={Nc} is a perfect square -> composite, skipped")
            continue
        state = {"schema": "cerebrum-proth-checkpoint-v1", "status": "idle", "active": None}
        rc = ProofRunner(state, save, None)
        rc.start(kc, nc, tier=0, witness_a=ac)
        if nc > 100:
            rc.run_until(stop_at_step=1000)
            state = json.load(open(ck_path))
            rc = ProofRunner(state, save, None)
        rc.run_until()
        bc = int(state["active"]["b_hex"], 16)
        is_prime_claim = bc == Nc - 1
        direct = pow(ac, (Nc - 1) // 2, Nc)
        # reject and clear
        cleared = False
        if not is_prime_claim:
            state["active"] = None
            state["status"] = "idle"
            atomic_write_json(ck_path, state)
            cleared = json.load(open(ck_path))["active"] is None
        comp_results.append({"k": kc, "n": nc, "witness_a": ac, "N_digits": len(str(Nc)),
                             "really_composite": not _is_probable_prime(Nc),
                             "final_b_eq_N_minus_1": is_prime_claim, "matches_direct_pow": bc == direct,
                             "checkpoint_cleared": cleared,
                             "passed": (not is_prime_claim) and bc == direct and cleared})
        log(f"composite k={kc} n={nc} a={ac}: b == N-1 -> {is_prime_claim} (expect False), cleared={cleared}")
    report["composite_cases"] = comp_results

    # ---- largest selection fix
    primes = [{"k": 8349, "n": 3319}, {"k": 13091, "n": 3319}]
    big = largest_proven(primes)
    report["largest_selection"] = {"picked_k": big["k"], "passed": big["k"] == 13091}
    log(f"largest selection among k=8349 and k=13091 (same n=3319): k={big['k']}")

    # ---- v2 Part 1: resume the real saved 50,001-digit checkpoint for a few squarings (no full proof locally)
    v1 = os.path.join(HERE, "output_v1", "checkpoint_state.json")
    if os.path.isfile(v1):
        st = json.load(open(v1))
        act = st.get("active") or {}
        if act:
            r_ = ProofRunner(st, lambda force=False: None, None)
            s_from = act["step_i"]
            r_.run_until(stop_at_step=s_from + 64)
            b_now = int(st["active"]["b_hex"], 16)
            N_ = (int(act["k"]) << int(act["n"])) + 1
            report["part1_v1_checkpoint"] = {"k": act["k"], "n": act["n"], "digits": act["digits"], "witness_a": act["witness_a"],
                                             "loaded_step": s_from, "advanced_to": st["active"]["step_i"],
                                             "b_below_N": b_now < N_, "total_steps": act["total_steps"],
                                             "passed": st["active"]["step_i"] == s_from + 64 and 0 < b_now < N_}
            log(f"Part 1 v1 checkpoint: k={act['k']} n={act['n']} loaded step {s_from}, advanced 64 squarings to {st['active']['step_i']}")
    # ---- v2 Part 2: LL shift reduction vs known Mersenne primes, pause/resume via binary checkpoint
    global OUT
    out_save = OUT
    OUT = out
    try:
        p2 = part2_ll_probe(60, 60, [], smoke=True)
    finally:
        OUT = out_save
    p2_ok = bool(p2.get("verification_all_ok")) and bool(p2.get("smoke_resume_matches_full"))
    report["part2_ll"] = {"verification": p2.get("verification"), "verification_all_ok": p2.get("verification_all_ok"),
                          "smoke_p": p2.get("p"), "paused_at": p2.get("smoke_paused_at"),
                          "resume_matches_full": p2.get("smoke_resume_matches_full"),
                          "full_residue": p2.get("smoke_full_residue"), "passed": p2_ok}
    # known Mersenne primes M_127 and M_1279 explicitly
    extra = []
    for pp in (127, 1279):
        stt = LLState(pp); stt.steps(pp - 2)
        extra.append({"p": pp, "residue_zero": stt.is_zero(), "matches_python": stt.residue_int() == ll_python_reference(pp)})
    report["part2_known_mersenne"] = extra
    p2_ok = p2_ok and all(e["residue_zero"] and e["matches_python"] for e in extra)
    report["part2_ll"]["passed"] = p2_ok
    log(f"Part 2 LL: verification_all_ok={p2.get('verification_all_ok')} known M127/M1279={extra} resume_matches_full={p2.get('smoke_resume_matches_full')}")
    # ---- v2 Part 3: tiny disk-sharded nested pre-filter
    av = {}
    OUT = out
    try:
        p3, _ = part3_sharded_prefilter(30, av, smoke=True)
    finally:
        OUT = out_save
    p3_ok = True
    for D, sc in p3.get("scales", {}).items():
        ok_s = (not sc.get("skipped")) and sc.get("root_matches_flat_at_build") and sc.get("root_matches_flat_at_end") \
               and all(r["guided_matches_baseline_on_sample"] for r in sc.get("rounds", []))
        p3_ok = p3_ok and bool(ok_s)
        log(f"Part 3 smoke D={D}: rounds={sc.get('rounds_completed')} root_ok={sc.get('root_matches_flat_at_end')} "
            f"guided_matches_baseline={all(r['guided_matches_baseline_on_sample'] for r in sc.get('rounds', []))}")
    p3_ok = p3_ok and bool(p3.get("shards_cleaned_up"))
    report["part3_sharded"] = {"scales": {D: {k: v for k, v in sc.items() if k != "rounds"} for D, sc in p3.get("scales", {}).items()},
                               "shards_cleaned_up": p3.get("shards_cleaned_up"), "passed": bool(p3_ok)}
    report["all_passed"] = bool(report["prime_case"]["passed"] and ok2 and all(c["passed"] for c in comp_results)
                                and big["k"] == 13091 and p2_ok and p3_ok
                                and report.get("part1_v1_checkpoint", {}).get("passed", True))
    report["seconds"] = round(time.perf_counter() - T0, 3)
    atomic_write_json(os.path.join(out, "smoke_report.json"), report)
    log(f"SMOKE {'PASSED' if report['all_passed'] else 'FAILED'} in {report['seconds']} s")
    return report["all_passed"]

def _is_probable_prime(N):
    if N < 2:
        return False
    for p in [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]:
        if N % p == 0:
            return N == p
    d, s = N - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]:
        x = pow(a, d, N)
        if x in (1, N - 1):
            continue
        for _ in range(s - 1):
            x = x * x % N
            if x == N - 1:
                break
        else:
            return False
    return True

# ================================================================ main run
def main():
    if SMOKE:
        ok = smoke_test()
        sys.exit(0 if ok else 1)

    overall_deadline = T0 + TOTAL_BUDGET_S - SAFETY_MARGIN_S
    compute_deadline = min(overall_deadline, T0 + PART1_BUDGET_S)
    log(f"v2 budgets: total {TOTAL_BUDGET_S:.0f}s, safety {SAFETY_MARGIN_S:.0f}s, Part1 Proth {PART1_BUDGET_S:.0f}s, "
        f"Part2 LL probe {PART2_BUDGET_S:.0f}s (squaring {PART2_SQUARING_S:.0f}s), Part3 sharded pre-filter {PART3_BUDGET_S:.0f}s")
    log("\n=== Part 1: resume & climb deterministic Proth proofs ===")
    in_dirs = find_input_dirs()
    in_dir = pick_state_dir(in_dirs)
    log(f"Device: {gpu_name()} | torch={torch.__version__ if HAVE_TORCH else None} | backend={BACKEND} | "
        f"libgmp={GMP.version if GMP else None} | python={platform.python_version()} | cpus={os.cpu_count()}")
    log(f"Input dirs found: {in_dirs} | chosen state dir: {in_dir} | output dir: {OUT}")
    if in_dir and os.path.isdir("/kaggle/input"):
        for root, dirs, files in os.walk("/kaggle/input"):
            log(f"  input listing {root}: {files[:10]}")

    ck = load_json(os.path.join(in_dir, "checkpoint_state.json"), None) if in_dir else None
    if not ck:
        ck = {"schema": "cerebrum-proth-checkpoint-v1", "status": "idle", "active": None, "run_count": 0,
              "current_tier_index": 0, "tiers": {}, "pending_survivors": {}, "history": []}
    proven_doc = load_json(os.path.join(in_dir, "proven_primes.json"), None) if in_dir else None
    if not proven_doc:
        proven_doc = {"proth_proven": []}
    avoid = load_json(os.path.join(in_dir, "avoid_boundaries.json"), None) if in_dir else None
    if not avoid:
        avoid = {"proth_stensil_bank": {"boundaries": []}, "tested_composites": []}
    # Merge proven primes and banks from every input dir (dataset + previous kernel output).
    for d in in_dirs:
        if d == in_dir:
            continue
        other = load_json(os.path.join(d, "proven_primes.json"), None)
        if other:
            have = {(int(p["k"]), int(p["n"])) for p in proven_doc.get("proth_proven", [])}
            for p in other.get("proth_proven", []):
                if (int(p["k"]), int(p["n"])) not in have:
                    proven_doc.setdefault("proth_proven", []).append(p)
        oa = load_json(os.path.join(d, "avoid_boundaries.json"), None)
        if oa:
            ob = (oa.get("proth_stensil_bank") or {}).get("boundaries", [])
            cur = avoid.setdefault("proth_stensil_bank", {}).setdefault("boundaries", [])
            known = {e["signature"]: e for e in cur}
            for e in ob:
                if e["signature"] not in known or int(e["hits"]) > int(known[e["signature"]]["hits"]):
                    known[e["signature"]] = e
            avoid["proth_stensil_bank"]["boundaries"] = list(known.values())
            tc = avoid.setdefault("tested_composites", [])
            tk = {(int(c["k"]), int(c["n"])) for c in tc}
            for c in oa.get("tested_composites", []):
                if (int(c["k"]), int(c["n"])) not in tk:
                    tc.append(c)
            if "carried_nested_scale_boundaries" not in avoid and "carried_nested_scale_boundaries" in oa:
                avoid["carried_nested_scale_boundaries"] = oa["carried_nested_scale_boundaries"]

    proven = list(proven_doc.get("proth_proven", []))
    proven_keys = {(int(p["k"]), int(p["n"])) for p in proven}
    tested_comp = list(avoid.get("tested_composites", []))
    comp_keys = {(int(c["k"]), int(c["n"])) for c in tested_comp}
    psb = avoid.get("proth_stensil_bank", {}) or {}
    stensil_primes = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]
    bank = ProthStensilBank(stensil_primes, psb.get("boundaries", []))
    sieve_primes = first_odd_primes(8000)

    ck["run_count"] = int(ck.get("run_count", 0)) + 1
    ck.setdefault("tiers", {})
    ck.setdefault("pending_survivors", {})
    ck.setdefault("history", [])
    run_id = ck["run_count"]
    for D in TIERS:
        key = str(D)
        if key not in ck["tiers"]:
            ck["tiers"][key] = {"tier_target_digits": D, "n": n_for_digits(D), "k_next": 1, "candidates_generated": 0,
                                "stensil_skips": 0, "gpu_sieve_rejected": 0, "sieve_survivors": 0, "proofs_started": 0,
                                "proven": 0, "composite": 0, "proof_seconds": 0.0, "status": "pending"}
    # Recognize verified primes found by the separate CPU kernel so this run
    # does not spend time again on tiers that are already solved.
    for d in in_dirs:
        cpu_doc = load_json(os.path.join(d, "proven_primes_cpu.json"), None)
        if not isinstance(cpu_doc, dict):
            continue
        for p in cpu_doc.get("proth_proven_cpu", []):
            try:
                k_cpu, n_cpu, a_cpu = int(p["k"]), int(p["n"]), int(p["witness_a"])
            except (KeyError, TypeError, ValueError):
                continue
            for D in TIERS:
                ts_cpu = ck["tiers"][str(D)]
                if int(ts_cpu["n"]) != n_cpu or ts_cpu.get("proven", 0) >= 1:
                    continue
                if k_cpu < 1 or k_cpu % 2 != 1 or n_cpu < 1 or k_cpu >= (1 << n_cpu):
                    continue
                N_cpu = (k_cpu << n_cpu) + 1
                if math.gcd(a_cpu, N_cpu) != 1:
                    continue
                if big_powmod(a_cpu, k_cpu << (n_cpu - 1), N_cpu) == N_cpu - 1:
                    ts_cpu["proven"] = 1
                    ts_cpu["status"] = "proven_climbing"
                    ts_cpu["proven_by_cpu"] = {"k": k_cpu, "n": n_cpu, "witness_a": a_cpu}
                    log(f"Tier {D}: verified CPU-found prime k={k_cpu} n={n_cpu}; skipping this tier")

    prst_bin = find_prst_binary(in_dirs)
    prst_benchmark = None
    if prst_bin:
        log(f"PRST engine READY: {prst_bin} | workers={GPU_WORKERS} (primes always re-verified with GMP)")
        if ON_KAGGLE and not SMOKE:
            b10 = run_prst_proth(prst_bin, 1008961, 33216, threads=1, timeout_s=60)
            b50 = run_prst_proth(prst_bin, 1000013, 166094, threads=1, timeout_s=120)
            prst_benchmark = {"d10k_s": b10["elapsed_s"], "d10k_status": b10["status"],
                              "d50k_s": b50["elapsed_s"], "d50k_status": b50["status"]}
            log("PRST_BENCHMARK " + json.dumps(prst_benchmark))
    else:
        log(f"PRST engine not found; using GMP ProofRunner ({BACKEND})")
    log(f"Run #{run_id}: loaded {len(proven)} proven primes, {len(tested_comp)} known composites, "
        f"{len(bank.b)} Proth Stensil signatures; checkpoint status={ck.get('status')} active={'yes' if ck.get('active') else 'no'}")

    errors = []
    ckpt_log = []

    def save_all(force=False, final=False):
        ck["updated_utc"] = utc_now()
        atomic_write_json(os.path.join(OUT, "checkpoint_state.json"), ck)
        big = largest_proven(proven)
        proven_doc_out = dict(proven_doc)
        proven_doc_out["largest_selection_rule"] = "largest = max by exact value N = k*2^n + 1 (not by digit count, which ties)"
        proven_doc_out["largest_proven"] = ({"k": big["k"], "n": big["n"], "digits": big["digits"],
                                             "witness_a": big.get("witness_a"),
                                             "decimal_prefix_suffix": big.get("decimal_prefix_suffix")} if big else None)
        proven_doc_out["count"] = len(proven)
        proven_doc_out["proth_proven"] = sorted(proven, key=exact_value)
        atomic_write_json(os.path.join(OUT, "proven_primes.json"), proven_doc_out)
        avoid_out = dict(avoid)
        avoid_out["proth_stensil_bank"] = {"description": psb.get("description", "Proth dead-nest signatures"),
                                          "tracked_primes": stensil_primes, "count": len(bank.b),
                                          "vetoed_cheap": sum(1 for s in bank.b.values() if bank.route(s) == "cheap"),
                                          "boundaries": bank.dump()}
        avoid_out["tested_composites"] = tested_comp
        atomic_write_json(os.path.join(OUT, "avoid_boundaries.json"), avoid_out)
        act = ck.get("active")
        ckpt_log.append({"t_s": round(time.perf_counter() - T0, 1), "run": run_id,
                         "k": act["k"] if act else None, "n": act["n"] if act else None,
                         "tier": act["tier"] if act else None,
                         "step_i": act["step_i"] if act else None, "total_steps": act["total_steps"] if act else None})

    runner = ProofRunner(ck, save_all, compute_deadline)
    tier_reports = []
    finished_proofs = []

    def tier_stats(D):
        return ck["tiers"][str(D)]

    def finish_active():
        """Active proof reached step n-1. Classify, record, clear."""
        act = ck["active"]
        k, n, a = int(act["k"]), int(act["n"]), int(act["witness_a"])
        N = (k << n) + 1
        b = hex_to_int(act["b_hex"])
        passed = (b == N - 1) and act.get("jacobi_a_N") == -1 and act.get("gcd_a_N") == 1 and k % 2 == 1 and k < (1 << n)
        ds = dec_str(N)
        rec = {"k": k, "n": n, "digits": len(ds), "witness_a": a, "tier_target_digits": act.get("tier"),
               "total_proof_s": act.get("elapsed_s"), "sessions": act.get("sessions", 1),
               "decimal_prefix_suffix": short_repr(k, n), "decimal_sha256": hashlib.sha256(ds.encode()).hexdigest()}
        if len(ds) <= 20000:
            rec["decimal"] = ds
        if passed:
            # independent recheck with a different code path when the number is small enough to be cheap
            if len(ds) <= 6000:
                rec["python_pow_recheck"] = bool(pow(a, (N - 1) // 2, N) == N - 1)
                passed = passed and rec["python_pow_recheck"]
        if passed:
            rec["label"] = "proven prime (Proth's theorem, deterministic)"
            rec["gcd_a_N"] = act.get("gcd_a_N")
            rec["jacobi_a_N"] = act.get("jacobi_a_N")
            rec["run"] = run_id
            if (k, n) not in proven_keys:
                proven.append(rec)
                proven_keys.add((k, n))
            ts = tier_stats(act["tier"]) if str(act.get("tier")) in ck["tiers"] else None
            if ts is not None:
                ts["proven"] += 1
            log("PROVEN " + json.dumps({kk: v for kk, v in rec.items() if kk != "decimal"}))
            finished_proofs.append({**{kk: v for kk, v in rec.items() if kk != "decimal"}, "result": "proven prime"})
        else:
            rec["label"] = "composite (Proth witness with Jacobi -1 failed)"
            rec["run"] = run_id
            if (k, n) not in comp_keys:
                tested_comp.append({"k": k, "n": n, "digits": len(ds), "witness_a": a, "tier": act.get("tier"),
                                    "proof_s": act.get("elapsed_s")})
                comp_keys.add((k, n))
            ts = ck["tiers"].get(str(act.get("tier")))
            if ts is not None:
                ts["composite"] += 1
            # Stensil avoidance stats: count this composite against the tier
            avoid.setdefault("proth_composite_stats", {})
            st = avoid["proth_composite_stats"]
            st[str(act.get("tier"))] = int(st.get(str(act.get("tier")), 0)) + 1
            log("COMPOSITE " + json.dumps({kk: v for kk, v in rec.items() if kk != "decimal"}))
            finished_proofs.append({**{kk: v for kk, v in rec.items() if kk != "decimal"}, "result": "composite"})
        ts = ck["tiers"].get(str(act.get("tier")))
        if ts is not None:
            ts["proof_seconds"] = round(float(ts.get("proof_seconds", 0.0)) + float(act.get("elapsed_s") or 0.0), 3)
        ck["history"].append({"run": run_id, "event": "proof_finished", "k": k, "n": n, "tier": act.get("tier"),
                              "result": "prime" if passed else "composite", "proof_s": act.get("elapsed_s"),
                              "utc": utc_now()})
        ck["active"] = None
        ck["status"] = "idle"
        save_all(force=True)
        return passed

    # ---------------- resume active checkpoint first
    resumed_info = None
    if ck.get("active") and ck["active"].get("status") == "in_progress":
        act = ck["active"]
        act["sessions"] = int(act.get("sessions", 1)) + 1
        resumed_info = {"k": act["k"], "n": act["n"], "tier": act.get("tier"), "from_step": act["step_i"],
                        "total_steps": act["total_steps"]}
        log(f"RESUMING checkpoint: k={act['k']} n={act['n']} tier={act.get('tier')} step {act['step_i']}/{act['total_steps']}")
        ck["history"].append({"run": run_id, "event": "resumed", **resumed_info, "utc": utc_now()})
        res = runner.run_until(deadline=compute_deadline)
        if res == "done":
            finish_active()
            resumed_info["finished_this_run"] = True
        else:
            resumed_info["finished_this_run"] = False
            save_all(force=True)
            log(f"Paused resumed proof at step {ck['active']['step_i']}/{ck['active']['total_steps']} (budget)")
    else:
        ck["active"] = None

    # ---------------- tier ladder
    def next_survivors(D):
        """Return list of survivors to test for tier D, refilling via deep stride sieve when pending empty."""
        ts = tier_stats(D)
        n = int(ts["n"])
        slim = sieve_limit_for_tier(D)
        pend = [int(x) for x in ck["pending_survivors"].get(str(D), []) if int(x) < GPU_K_LIMIT]
        if pend and int(ts.get("sieve_limit", 0)) < slim:
            deep_primes = odd_primes_up_to(slim)
            before_cnt = len(pend)
            pend = resieve_pending_proth(pend, n, deep_primes)
            dropped = before_cnt - len(pend)
            ts["gpu_sieve_rejected"] += dropped
            ts["sieve_limit"] = slim
            log(f"Re-sieved tier {D} pending up to {slim:,}: {before_cnt} -> {len(pend)} (-{dropped})")
        ck["pending_survivors"][str(D)] = pend
        if pend:
            return pend
        batch = 200000
        start = int(ts["k_next"])
        if start % 2 == 0:
            start += 1
        if start >= GPU_K_LIMIT:
            ts["status"] = "exhausted"
            return []
        max_k = min(GPU_K_LIMIT, 1 << n)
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
        for p in stensil_primes:
            rs = bank.veto.get(p)
            if rs and (n % bank.ord[p]) in rs:
                skip |= (K % p) == bank.forbidden(p, n)
        ts["stensil_skips"] += int(skip.sum())
        deep_primes = odd_primes_up_to(slim)
        alive, st_hits = stride_sieve_proth(start, len(K), n, deep_primes, record_stensil=stensil_primes)
        alive &= ~skip
        ts["gpu_sieve_rejected"] += int((~alive & ~skip).sum())
        ts["sieve_limit"] = slim
        for p, cnt in st_hits.items():
            if cnt:
                bank.record(p, n, cnt)
        surv = [int(x) for x in K[alive].tolist() if (int(x), n) not in proven_keys and (int(x), n) not in comp_keys]
        ts["sieve_survivors"] += len(surv)
        ck["pending_survivors"][str(D)] = surv
        return surv

    ti = int(ck.get("current_tier_index", 0))
    if ck.get("active") is None and TIERS[min(ti, len(TIERS) - 1)] > LADDER_START_TIER:
        # After finishing the resumed high-tier checkpoint, go back to the 5k tier and climb from there.
        lower = [i for i, D in enumerate(TIERS) if D >= LADDER_START_TIER and ck["tiers"][str(D)].get("proven", 0) == 0
                 and ck["tiers"][str(D)].get("status") != "exhausted"]
        if lower and lower[0] < ti:
            log(f"Ladder: moving from tier {TIERS[ti]} back to tier {TIERS[lower[0]]} to spend generous budgets on 5k-20k digits")
            ti = lower[0]
            ck["current_tier_index"] = ti
    while ti < len(TIERS) and ck.get("active") is None and time.perf_counter() < compute_deadline:
        D = TIERS[ti]
        ts = tier_stats(D)
        if ts.get("proven", 0) >= 1 and ti < len(TIERS) - 1:
            log(f"Tier {D} already proved {ts['proven']} prime(s); climbing to next tier")
            ts["status"] = "proven_climbing"
            ti += 1
            ck["current_tier_index"] = ti
            continue
        tiers_left = len(TIERS) - ti
        if D in TIER_BUDGETS:
            tier_deadline = min(compute_deadline, time.perf_counter() + TIER_BUDGETS[D])
        else:
            tier_deadline = min(compute_deadline, time.perf_counter() + max(30.0, (compute_deadline - time.perf_counter()) / tiers_left))
        proven_before = ts["proven"]
        ts["status"] = "in_progress"
        stop_reason = None
        climbed = False
        log(f"\n=== Tier {D} digits (n={ts['n']}), tier budget until t+{tier_deadline - T0:.0f}s ===")
        if prst_bin:
            n_tier = int(ts["n"])
            last_save = time.perf_counter()
            in_flight = {}
            with ThreadPoolExecutor(max_workers=GPU_WORKERS) as ex:
                while True:
                    now = time.perf_counter()
                    can_submit = (not climbed) and (now < compute_deadline) and (now < tier_deadline) and (ts["status"] != "exhausted")
                    while can_submit and len(in_flight) < GPU_WORKERS:
                        surv = next_survivors(D)
                        if not surv:
                            if ts["status"] == "exhausted":
                                stop_reason = "k range exhausted"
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
                        fut = ex.submit(run_prst_proth, prst_bin, k, n_tier, 1, rem)
                        in_flight[fut] = k
                    if not in_flight:
                        if climbed:
                            stop_reason = "proved >= 1 prime; climbing to next tier"
                        elif now >= compute_deadline:
                            stop_reason = "global compute budget reached"
                        elif now >= tier_deadline:
                            stop_reason = "tier time budget reached"
                        elif ts["status"] == "exhausted":
                            stop_reason = "k range exhausted"
                        break
                    done_futs, _ = cf_wait(list(in_flight.keys()), timeout=1.0, return_when=FIRST_COMPLETED)
                    for fut in done_futs:
                        k_done = in_flight.pop(fut)
                        pr = fut.result()
                        ts["proof_seconds"] = round(float(ts.get("proof_seconds", 0.0)) + float(pr["elapsed_s"]), 3)
                        if pr["status"] == "prime":
                            gv = gmp_proth_verify(k_done, n_tier)
                            N_done = (k_done << n_tier) + 1
                            ds = dec_str(N_done)
                            rec = {"k": k_done, "n": n_tier, "digits": len(ds), "witness_a": gv["witness_a"],
                                   "jacobi_a_N": gv["jacobi_a_N"], "gcd_a_N": gv["gcd_a_N"],
                                   "tier_target_digits": D, "total_proof_s": pr["elapsed_s"],
                                   "gmp_recheck_s": gv["elapsed_s"], "engine": "prst+gmp_verified",
                                   "sessions": 1, "decimal_prefix_suffix": short_repr(k_done, n_tier),
                                   "decimal_sha256": hashlib.sha256(ds.encode()).hexdigest(), "run": run_id}
                            if len(ds) <= 20000:
                                rec["decimal"] = ds
                            if gv["passed"]:
                                rec["label"] = "proven prime (Proth's theorem, deterministic; PRST + GMP verified)"
                                if (k_done, n_tier) not in proven_keys:
                                    proven.append(rec)
                                proven_keys.add((k_done, n_tier))
                                ts["proven"] += 1
                                climbed = True
                                finished_proofs.append({**{kk: v for kk, v in rec.items() if kk != "decimal"}, "result": "proven prime"})
                                ck["history"].append({"run": run_id, "event": "proof_finished", "k": k_done, "n": n_tier,
                                                      "tier": D, "result": "prime", "engine": "prst+gmp_verified", "utc": utc_now()})
                                log("PROVEN " + json.dumps({kk: v for kk, v in rec.items() if kk != "decimal"}))
                                save_all(force=True)
                            else:
                                errors.append(f"prst_gmp_mismatch:{k_done}:{n_tier}")
                                log(f"ERROR: PRST claimed prime for k={k_done} n={n_tier} but GMP disagreed! Not recorded as prime.")
                        elif pr["status"] == "composite":
                            if (k_done, n_tier) not in comp_keys:
                                comp_entry = {"k": k_done, "n": n_tier, "digits": int(math.floor(math.log10(k_done) + n_tier * math.log10(2))) + 1,
                                              "witness_a": None, "tier": D, "proof_s": pr["elapsed_s"], "engine": "prst"}
                                if pr.get("res64"):
                                    comp_entry["res64"] = pr["res64"]
                                if pr.get("factor"):
                                    comp_entry["factor"] = pr["factor"]
                                tested_comp.append(comp_entry)
                                comp_keys.add((k_done, n_tier))
                            ts["composite"] += 1
                            finished_proofs.append({"k": k_done, "n": n_tier, "tier_target_digits": D,
                                                    "total_proof_s": pr["elapsed_s"], "engine": "prst", "result": "composite"})
                            if ts["composite"] <= 5 or ts["composite"] % 100 == 0:
                                log(f"PRST_PROGRESS tier={D} composite={ts['composite']} last_k={k_done} dt={pr['elapsed_s']}s")
                        else:
                            log(f"PRST {pr['status']} on k={k_done} n={n_tier}: {pr['output'][:120]}")
                            ck["pending_survivors"][str(D)].insert(0, k_done)
                            if pr["status"] == "timeout":
                                stop_reason = "global compute budget reached"
                                can_submit = False
                    if time.perf_counter() - last_save >= CKPT_EVERY_S:
                        save_all(force=True)
                        last_save = time.perf_counter()
                save_all(force=True)
        else:
            while True:
                now = time.perf_counter()
                if now >= compute_deadline:
                    stop_reason = "global compute budget reached"
                    break
                if now >= tier_deadline:
                    stop_reason = "tier time budget reached"
                    break
                if ts["status"] == "exhausted":
                    stop_reason = "k range exhausted"
                    break
                surv = next_survivors(D)
                if not surv:
                    if ts["status"] == "exhausted":
                        stop_reason = "k range exhausted"
                    continue
                k = int(surv.pop(0))
                ck["pending_survivors"][str(D)] = surv
                if (k, int(ts["n"])) in proven_keys or (k, int(ts["n"])) in comp_keys:
                    continue
                Nk = (k << int(ts["n"])) + 1
                if is_perfect_square(Nk):
                    if (k, int(ts["n"])) not in comp_keys:
                        tested_comp.append({"k": k, "n": int(ts["n"]), "digits": len(dec_str(Nk)), "witness_a": None,
                                            "tier": D, "reason": "perfect square"})
                        comp_keys.add((k, int(ts["n"])))
                    ts["composite"] += 1
                    log(f"COMPOSITE k={k} n={ts['n']}: N is a perfect square")
                    continue
                runner.start(k, int(ts["n"]), tier=D)
                ts["proofs_started"] += 1
                # An active proof is allowed to run past the tier deadline up to the global deadline,
                # so a started proof is finished or checkpointed, never thrown away.
                res = runner.run_until(deadline=compute_deadline)
                if res != "done":
                    stop_reason = "global compute budget reached during proof (checkpointed)"
                    save_all(force=True)
                    act = ck["active"]
                    log(f"CHECKPOINTED k={act['k']} n={act['n']} at step {act['step_i']}/{act['total_steps']}")
                    break
                passed = finish_active()
                if passed and ts["proven"] > proven_before:
                    climbed = True
                    stop_reason = "proved >= 1 prime; climbing to next tier"
                    break
        if ck.get("active") is not None:
            ts["status"] = "proof_in_progress_checkpointed"
        elif climbed:
            ts["status"] = "proven_climbing"
        elif ts["status"] != "exhausted":
            ts["status"] = "budget_reached" if stop_reason and "budget" in stop_reason else ts["status"]
        gen = max(1, ts["candidates_generated"])
        rep = {**ts, "stopped_reason": stop_reason,
               "rejected_before_proof_pct": round(100 * (ts["stensil_skips"] + ts["gpu_sieve_rejected"]) / gen, 3)}
        tier_reports.append(rep)
        log("TIER " + json.dumps(rep))
        if ck.get("active") is not None:
            break
        if stop_reason == "global compute budget reached":
            ck["current_tier_index"] = ti
            break
        ti += 1
        ck["current_tier_index"] = ti
    if ck.get("active") is None and ti >= len(TIERS):
        ck["current_tier_index"] = len(TIERS) - 1

    if ck.get("active") is not None:
        ck["status"] = "in_progress"
    else:
        ck["status"] = "idle"
    ck["history"].append({"run": run_id, "event": "run_end", "utc": utc_now(),
                          "elapsed_s": round(time.perf_counter() - T0, 1)})
    save_all(force=True, final=True)
    part1_seconds = round(time.perf_counter() - T0, 2)
    log(f"Part 1 finished at t+{part1_seconds}s")

    # ---------------- Part 2
    part2 = {}
    try:
        p2_budget = min(PART2_BUDGET_S, max(0.0, overall_deadline - time.perf_counter()))
        part2 = part2_ll_probe(p2_budget, min(PART2_SQUARING_S, p2_budget), in_dirs) if p2_budget > 1 else {"skipped": "no budget"}
    except Exception:
        import traceback
        errors.append("part2")
        part2 = {"error": traceback.format_exc()}
        traceback.print_exc()

    # ---------------- Part 3
    part3, part3_plot = {}, {}
    try:
        p3_budget = min(PART3_BUDGET_S, max(0.0, overall_deadline - time.perf_counter()))
        if p3_budget > 1:
            part3, part3_plot = part3_sharded_prefilter(p3_budget, avoid)
        else:
            part3 = {"skipped": "no budget"}
    except Exception:
        import traceback
        errors.append("part3")
        part3 = {"error": traceback.format_exc()}
        traceback.print_exc()
        shutil.rmtree(os.path.join(OUT, "shards"), ignore_errors=True)
    save_all(force=True, final=True)

    # ---------------- results + summary
    big = largest_proven(proven)
    results = {
        "run": run_id, "device": gpu_name(), "bigint_backend": BACKEND,
        "libgmp_version": GMP.version if GMP else None, "input_dir": in_dir,
        "total_budget_s": TOTAL_BUDGET_S, "safety_margin_s": SAFETY_MARGIN_S,
        "resumed_checkpoint": resumed_info,
        "finished_proofs_this_run": finished_proofs,
        "tiers_this_run": tier_reports,
        "tiers_all": ck["tiers"],
        "active_checkpoint": ck.get("active"),
        "proven_count": len(proven),
        "largest_proven": ({"k": big["k"], "n": big["n"], "digits": big["digits"], "witness_a": big.get("witness_a"),
                            "decimal_prefix_suffix": big.get("decimal_prefix_suffix")} if big else None),
        "largest_selection_rule": "exact value N = k*2^n + 1",
        "known_composites": len(tested_comp),
        "proth_stensil_signatures": len(bank.b),
        "honesty": "Only numbers passing deterministic Proth's theorem are labelled proven prime.",
        "errors": errors,
        "part1_seconds": part1_seconds,
        "part2_ll_probe": part2,
        "part3_sharded_prefilter": part3,
        "budgets": {"total_s": TOTAL_BUDGET_S, "safety_margin_s": SAFETY_MARGIN_S, "part1_s": PART1_BUDGET_S,
                    "part2_s": PART2_BUDGET_S, "part2_squaring_s": PART2_SQUARING_S, "part3_s": PART3_BUDGET_S,
                    "tier_budgets_s": TIER_BUDGETS},
        "total_seconds": round(time.perf_counter() - T0, 2),
    }
    atomic_write_json(os.path.join(OUT, "results_proth.json"), results)

    try:
        make_plot(proven, finished_proofs, ck, ckpt_log, avoid, part2, part3_plot)
    except Exception:
        import traceback
        errors.append("plot")
        traceback.print_exc()

    log("\n=== SUMMARY ===")
    if big:
        log(f"Largest deterministically proven Proth prime: k={big['k']} n={big['n']} digits={big['digits']} "
            f"witness a={big.get('witness_a')} value={big.get('decimal_prefix_suffix')}")
    log(f"Proth primes proven (all runs): {len(proven)}")
    newp = [f for f in finished_proofs if f["result"] == "proven prime"]
    log(f"New proven primes this run: {len(newp)}")
    for f in newp:
        log(f"  k={f['k']} n={f['n']} digits={f['digits']} a={f['witness_a']} proof_s={f['total_proof_s']}")
    log(f"Proofs finished this run: {len(finished_proofs)} (composite: {sum(1 for f in finished_proofs if f['result'] == 'composite')})")
    if resumed_info:
        log(f"Resumed checkpoint at start: {json.dumps(resumed_info)}")
    act = ck.get("active")
    if act:
        log(f"Active checkpoint saved: k={act['k']} n={act['n']} tier={act['tier']} step {act['step_i']}/{act['total_steps']} "
            f"({100 * act['step_i'] / max(1, act['total_steps']):.2f}%), proof elapsed {act['elapsed_s']} s")
    else:
        log("No active checkpoint (idle).")
    for D in TIERS:
        ts = ck["tiers"][str(D)]
        gen = max(1, ts["candidates_generated"])
        log(f"Tier {D}: n={ts['n']} status={ts['status']} proven={ts['proven']} composite={ts['composite']} "
            f"proofs_started={ts['proofs_started']} rejected_before_proof={100 * (ts['stensil_skips'] + ts['gpu_sieve_rejected']) / gen:.2f}%")
    if part2:
        if part2.get("error"):
            log("Part 2 error: " + str(part2.get("error"))[:300])
        else:
            log(f"Part 2 LL probe: p={part2.get('p')} digits={part2.get('digits')} iteration {part2.get('iteration_now')}/{part2.get('total_iterations')} "
                f"({part2.get('fraction_done_pct')}%), {part2.get('seconds_per_squaring')} s/squaring, "
                f"full-proof ETA {part2.get('full_proof_eta_days')} days. {part2.get('label')}")
    if part3:
        if part3.get("error"):
            log("Part 3 error: " + str(part3.get("error"))[:300])
        else:
            for D, sc in part3.get("scales", {}).items():
                if sc.get("skipped"):
                    log(f"Part 3 D={D}: skipped ({sc['skipped']})")
                elif sc.get("rounds"):
                    last = sc["rounds"][-1]
                    log(f"Part 3 D={D}: rounds={sc['rounds_completed']} last skip={last['skip_rate_pct']}% "
                        f"speedup={last['speedup_vs_full_flat']}x root_ok={sc['root_matches_flat_at_end']} -- pre-filter survivors (NOT proven primes)")
            log(f"Part 3 boundaries={part3.get('boundaries_total')} shards_cleaned_up={part3.get('shards_cleaned_up')}")
    log("Honesty: a number is listed as proven prime only if it passed deterministic Proth's theorem (or completed Lucas-Lehmer).")
    log(f"Total seconds: {results['total_seconds']}")
    with open(os.path.join(OUT, "summary_proth.txt"), "w") as f:
        f.write("\n".join(LOG) + "\n")
    if errors:
        log("ERRORS: " + ", ".join(errors))

def make_plot(proven, finished, ck, ckpt_log, avoid, part2=None, part3_plot=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 3, figsize=(18, 10.5), facecolor="#0d1117")
    axes = list(axes[0]) + list(axes[1])
    for ax in axes:
        ax.set_facecolor("#0d1117")
        ax.grid(alpha=0.15)
    # 1 proven primes by digit tier
    ax = axes[0]
    ds = [p["digits"] for p in proven]
    ks = [p["k"] for p in proven]
    cols = ["#f2c14e" if exact_value(p) == exact_value(largest_proven(proven)) else "#4cc9f0" for p in proven]
    ax.scatter(ds, ks, c=cols, s=70, zorder=3)
    for p in proven:
        ax.annotate(f"k={p['k']}", (p["digits"], p["k"]), textcoords="offset points", xytext=(6, 4), fontsize=8, color="#e6edf3")
    for D in TIERS:
        ax.axvline(D, color="#30363d", ls="--", lw=0.8)
    ax.set_xlabel("digits")
    ax.set_ylabel("k")
    ax.set_title(f"Deterministically proven Proth primes ({len(proven)})\ngold = largest by exact value", fontsize=11)
    # 2 proof times vs digits (scatter; composites from the persisted tested list)
    ax = axes[1]
    comps = list(avoid.get("tested_composites", []))
    if comps:
        ax.scatter([c.get("digits") for c in comps], [float(c.get("proof_s") or 0) for c in comps],
                   s=14, color="#f85149", alpha=0.7, label=f"composite ({len(comps)})")
    if proven:
        ax.scatter([p["digits"] for p in proven],
                   [float(p.get("total_proof_s", p.get("proof_seconds", 0)) or 0) for p in proven],
                   s=70, color="#3fb950", marker="*", zorder=3, label=f"proven prime ({len(proven)})")
    act = ck.get("active")
    if act:
        ax.scatter([act["digits"]], [float(act.get("elapsed_s") or 0)], s=70, color="#d2a8ff", marker="D",
                   zorder=3, label="in progress (checkpointed)")
    ax.set_xlabel("digits")
    ax.set_ylabel("proof seconds (cumulative across sessions)")
    ax.set_yscale("symlog", linthresh=0.01)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Proof time per candidate", fontsize=11)
    # 3 checkpoint progress
    ax = axes[2]
    pts = [c for c in ckpt_log if c["step_i"] is not None]
    if pts:
        ax.plot([c["t_s"] for c in pts], [100 * c["step_i"] / max(1, c["total_steps"]) for c in pts],
                marker="o", ms=3, color="#d2a8ff", lw=1.2)
    act = ck.get("active")
    if act:
        ax.axhline(100 * act["step_i"] / max(1, act["total_steps"]), color="#f2c14e", ls=":", lw=1)
        ax.set_title(f"Checkpoint progress: k={act['k']} n={act['n']}\nstep {act['step_i']}/{act['total_steps']} saved", fontsize=11)
    else:
        ax.set_title("Checkpoint progress (no active proof at end)", fontsize=11)
    ax.set_xlabel("seconds into this run")
    ax.set_ylabel("% of squarings done")
    ax.set_ylim(-2, 102)
    # 4 Part 1 tier progress
    ax = axes[3]
    names = [str(D) for D in TIERS]
    comp = [ck["tiers"][str(D)].get("composite", 0) for D in TIERS]
    prv = [ck["tiers"][str(D)].get("proven", 0) for D in TIERS]
    x = np.arange(len(names))
    ax.bar(x - 0.2, comp, 0.4, color="#f85149", label="composite (Proth test failed)")
    ax.bar(x + 0.2, prv, 0.4, color="#3fb950", label="proven prime")
    ax.set_xticks(x); ax.set_xticklabels([f"{D//1000}k" if D >= 1000 else str(D) for D in TIERS])
    ax.set_xlabel("tier target digits"); ax.set_ylabel("candidates finished (all runs)")
    ax.legend(fontsize=8)
    ax.set_title("Part 1: Proth tiers", fontsize=11)
    # 5 Part 2 LL probe
    ax = axes[4]
    part2 = part2 or {}
    if part2.get("total_iterations"):
        frac = 100 * part2.get("iteration_now", 0) / part2["total_iterations"]
        ax.barh([0], [frac], color="#d2a8ff")
        ax.barh([0], [100 - frac], left=[frac], color="#21262d")
        ax.set_xlim(0, 100)
        ax.set_yticks([])
        txt = (f"p = {part2.get('p')}\nM_p digits = {part2.get('digits'):,}\n"
               f"iterations {part2.get('iteration_now'):,} / {part2.get('total_iterations'):,} ({frac:.5f}%)\n"
               f"{part2.get('seconds_per_squaring', 0):.4f} s/squaring\n"
               f"full-proof ETA {part2.get('full_proof_eta_days', 0):,.1f} days\n"
               f"{part2.get('label')}")
        ax.text(0.02, 0.55, txt, transform=ax.transAxes, color="#e6edf3", fontsize=10, va="top")
        ax.set_xlabel("% of Lucas-Lehmer iterations done")
    else:
        ax.text(0.5, 0.5, "Part 2 not run", ha="center", color="#e6edf3", transform=ax.transAxes)
    ax.set_title("Part 2: record-scale LL probe (partial, NOT a primality result)", fontsize=11)
    # 6 Part 3
    ax = axes[5]
    part3_plot = part3_plot or {}
    for D, recs in part3_plot.items():
        if recs:
            ax.plot([r["round"] for r in recs], [r["speedup_vs_full_flat"] for r in recs], marker="o",
                    label=f"{D/1e6:.0f}M digits" if D >= 1e6 else f"{D} digits")
    ax.set_xlabel("round"); ax.set_ylabel("speedup vs full flat recompute")
    ax.legend(fontsize=8)
    ax.set_title("Part 3: disk-sharded nested pre-filter\nsurvivors are NOT proven primes", fontsize=11)
    fig.suptitle("Cerebrum checkpointed proofs v2: Part 1 Proth ladder, Part 2 LL probe, Part 3 sharded pre-filter",
                 color="#e6edf3", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "proth_progress.png"), dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)

def ck_done_composites(ck):
    return []


class Stensil:
    """Mini Cerebrum Stensil: stiffness X grows on repeated verified dead hits."""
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

# ================================================================ v2 Part 2: record-scale Lucas-Lehmer probe
def _bind_ll_syms():
    if GMP is None:
        return False
    P = ctypes.POINTER(GMP.mpz)
    lib = GMP.lib
    pre = "__gmpz_" if hasattr(lib, "__gmpz_init") else "mpz_"
    GMP.tr = getattr(lib, pre + "tdiv_r_2exp"); GMP.tr.argtypes = [P, P, ctypes.c_ulong]
    GMP.tq = getattr(lib, pre + "tdiv_q_2exp"); GMP.tq.argtypes = [P, P, ctypes.c_ulong]
    GMP.sgn_cmp = GMP.cmp
    if not hasattr(GMP, "sub_ui"):
        GMP.sub_ui = getattr(lib, pre + "sub_ui"); GMP.sub_ui.argtypes = [P, P, ctypes.c_ulong]
    for nm, args in (("add", [P, P, P]), ("cmp", [P, P]), ("cmp_ui", [P, ctypes.c_ulong]), ("mul", [P, P, P])):
        if not hasattr(GMP, nm):
            fn = getattr(lib, pre + nm); fn.argtypes = args
            if nm in ("cmp", "cmp_ui"):
                fn.restype = ctypes.c_int
            setattr(GMP, nm, fn)
    if not hasattr(GMP, "set"):
        GMP.set = getattr(lib, pre + "set"); GMP.set.argtypes = [P, P]
    return True

HAVE_LL_SYMS = _bind_ll_syms()

class LLState:
    """Lucas-Lehmer for M_p = 2^p - 1 with Mersenne reduction by shifts only (libgmp ctypes).
    s_{j+1} = s_j^2 - 2 mod (2^p - 1); s_0 = 4; M_p prime iff s_{p-2} == 0."""
    def __init__(self, p, s=4, iteration=0):
        self.p = int(p)
        self.iteration = int(iteration)
        self.total = self.p - 2
        g = GMP
        self.s = g.z(s); self.t = g.z(); self.lo = g.z(); self.hi = g.z()
        self.M = g.z((1 << self.p) - 1)

    def step(self):
        g = GMP
        p = self.p
        g.mul(ctypes.byref(self.t), ctypes.byref(self.s), ctypes.byref(self.s))
        g.sub_ui(ctypes.byref(self.t), ctypes.byref(self.t), 2)
        while g.sizeinbase(ctypes.byref(self.t), 2) > p:
            g.tr(ctypes.byref(self.lo), ctypes.byref(self.t), p)
            g.tq(ctypes.byref(self.hi), ctypes.byref(self.t), p)
            g.add(ctypes.byref(self.t), ctypes.byref(self.lo), ctypes.byref(self.hi))
        # t < 2^p + 2^p = 2^(p+1) possible; fold once more, then at most one subtraction
        g.tr(ctypes.byref(self.lo), ctypes.byref(self.t), p)
        g.tq(ctypes.byref(self.hi), ctypes.byref(self.t), p)
        g.add(ctypes.byref(self.t), ctypes.byref(self.lo), ctypes.byref(self.hi))
        if g.cmp(ctypes.byref(self.t), ctypes.byref(self.M)) >= 0:
            # t -= M  (t - (2^p - 1))
            lib = g.lib
            pre = "__gmpz_" if hasattr(lib, "__gmpz_sub") else "mpz_"
            if not hasattr(g, "_sub"):
                g._sub = getattr(lib, pre + "sub"); g._sub.argtypes = [ctypes.POINTER(g.mpz)] * 3
            g._sub(ctypes.byref(self.t), ctypes.byref(self.t), ctypes.byref(self.M))
        g.set(ctypes.byref(self.s), ctypes.byref(self.t))
        self.iteration += 1

    def steps(self, m):
        for _ in range(m):
            self.step()

    def residue_bytes(self):
        g = GMP
        n = (g.sizeinbase(ctypes.byref(self.s), 2) + 7) // 8
        buf = (ctypes.c_ubyte * max(n, 1))()
        cnt = ctypes.c_size_t()
        g.exp(buf, ctypes.byref(cnt), -1, 1, 0, 0, ctypes.byref(self.s))
        return bytes(buf[:cnt.value])

    def residue_int(self):
        return int.from_bytes(self.residue_bytes(), "little")

    def is_zero(self):
        return GMP.cmp_ui(ctypes.byref(self.s), 0) == 0

def ll_python_reference(p):
    M = (1 << p) - 1
    s = 4
    for _ in range(p - 2):
        s = (s * s - 2) % M
    return s

def next_prime_above(x):
    c = int(x) + 1
    if c % 2 == 0:
        c += 1
    while not _is_probable_prime(c):
        c += 2
    return c

def mersenne_trial_factor(p, limit):
    """Any prime factor of 2^p - 1 (p prime) has the form q = 2*k*p + 1 with q = +-1 mod 8.
    Returns (factor or None, candidates_tested)."""
    tested = 0
    k = 1
    while True:
        q = 2 * k * p + 1
        if q > limit:
            return None, tested
        k += 1
        if q % 8 not in (1, 7):
            continue
        tested += 1
        if not _is_probable_prime(q):
            continue
        if pow(2, p, q) == 1:
            return q, tested
    return None, tested

def find_ll_checkpoint_inputs(in_dirs):
    for d in list(in_dirs) + [OUT]:
        mp = os.path.join(d, "checkpoint_42m_meta.json")
        bp = os.path.join(d, "checkpoint_42m.bin")
        if os.path.isfile(mp) and os.path.isfile(bp):
            return mp, bp
    return None, None

def part2_ll_probe(budget_s, squaring_budget_s, in_dirs, smoke=False):
    log("\n=== Part 2: record-scale Lucas-Lehmer probe (partial, checkpointed; NOT a primality proof unless completed) ===")
    t_start = time.perf_counter()
    out = {"backend": BACKEND, "libgmp": GMP.version if GMP else None}
    if GMP is None or not HAVE_LL_SYMS:
        out["error"] = "libgmp ctypes backend unavailable; Part 2 skipped"
        log(out["error"])
        return out
    # verification of the shift-reduction LL against known Mersenne primes and Python reference
    ver = []
    for p in ([127, 1279] if not smoke else [127, 521]):
        st = LLState(p)
        st.steps(p - 2)
        r = st.residue_int()
        ref = ll_python_reference(p)
        ver.append({"p": p, "digits": int(p * math.log10(2)) + 1, "final_residue_is_zero": r == 0,
                    "matches_python_reference": r == ref, "expected": "prime"})
    st = LLState(11); st.steps(9)
    ver.append({"p": 11, "final_residue_is_zero": st.is_zero(), "expected": "composite (2047 = 23 x 89)",
                "correct": not st.is_zero()})
    out["verification"] = ver
    out["verification_all_ok"] = all(v.get("matches_python_reference", True) and
                                     (v["final_residue_is_zero"] if v["expected"] == "prime" else not v["final_residue_is_zero"])
                                     for v in ver)
    log("LL verification: " + json.dumps(ver))

    mp, bp = find_ll_checkpoint_inputs(in_dirs)
    resumed = None
    if mp and not smoke:
        meta = load_json(mp, {})
        raw = open(bp, "rb").read()
        if hashlib.sha256(raw).hexdigest() == meta.get("residue_sha256"):
            p = int(meta["p"])
            st = LLState(p, int.from_bytes(raw, "little"), int(meta["iteration"]))
            resumed = {"p": p, "iteration": st.iteration, "from": mp}
            log(f"Resuming LL checkpoint: p={p} iteration {st.iteration}/{st.total}")
        else:
            log("LL checkpoint hash mismatch; starting fresh")
    if resumed is None:
        if smoke:
            p = 1279
        else:
            p = next_prime_above(140_000_000)
        st = LLState(p)
    p = st.p
    digits = int(p * math.log10(2)) + 1
    fac, tested = mersenne_trial_factor(p, 10**6)
    out.update({"p": p, "p_is_prime": bool(_is_probable_prime(p)), "M_p": f"2^{p} - 1", "digits": digits,
                "world_record_digits": 41_024_320, "world_record": "2^136279841 - 1 (GIMPS)",
                "beyond_world_record_digits": bool(digits > 41_024_320),
                "trial_factor_limit": 10**6, "small_factor_found": fac, "trial_candidates_tested": tested,
                "trial_factor_note": "Every prime factor of 2^p-1 is of the form 2kp+1 >= 2p+1 = %d, which is above 10^6, so no factor <= 10^6 can exist." % (2 * p + 1),
                "resumed_from": resumed, "start_iteration": st.iteration})
    log(f"p={p} (prime={out['p_is_prime']}), M_p digits={digits}, small factor <=1e6: {fac} (candidates tested {tested})")
    if fac is not None:
        out["label"] = f"composite (factor {fac})"
        return out

    deadline = t_start + min(budget_s, squaring_budget_s + (t_start and 0) + max(0.0, budget_s - squaring_budget_s))
    sq_deadline = time.perf_counter() + squaring_budget_s
    hard_deadline = t_start + budget_s
    it0 = st.iteration
    t_sq = time.perf_counter()
    chunk = 1 if smoke else 4
    smoke_stop = 300 if smoke else None
    while st.iteration < st.total:
        st.steps(min(chunk, st.total - st.iteration))
        now = time.perf_counter()
        if smoke_stop is not None and st.iteration - it0 >= smoke_stop:
            break
        if now >= sq_deadline or now >= hard_deadline:
            break
    sq_seconds = time.perf_counter() - t_sq
    done_steps = st.iteration - it0
    per = sq_seconds / max(1, done_steps)
    completed = st.iteration >= st.total
    raw = st.residue_bytes()
    bin_path = os.path.join(OUT, "checkpoint_42m.bin")
    tmp = bin_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(raw); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, bin_path)
    remaining = st.total - st.iteration
    eta_s = remaining * per
    if completed:
        label = ("proven prime (Lucas-Lehmer, deterministic)" if st.is_zero()
                 else "composite (Lucas-Lehmer residue nonzero)")
    else:
        label = "partial Lucas-Lehmer run, checkpointed; NOT a primality result"
    meta = {"p": p, "M_p": f"2^{p} - 1", "digits": digits, "iteration": st.iteration, "total_iterations": st.total,
            "fraction_done": st.iteration / st.total, "residue_bytes": len(raw),
            "residue_sha256": hashlib.sha256(raw).hexdigest(), "residue_format": "little-endian bytes of s_iteration",
            "completed": completed, "label": label, "updated_utc": utc_now()}
    atomic_write_json(os.path.join(OUT, "checkpoint_42m_meta.json"), meta)
    out.update({"iterations_done_this_run": done_steps, "iteration_now": st.iteration, "total_iterations": st.total,
                "fraction_done_pct": round(100 * st.iteration / st.total, 6),
                "squaring_seconds": round(sq_seconds, 3), "seconds_per_squaring": per,
                "remaining_iterations": remaining,
                "full_proof_eta_seconds": eta_s, "full_proof_eta_hours": eta_s / 3600, "full_proof_eta_days": eta_s / 86400,
                "eta_note": "ETA assumes the measured seconds/squaring stays constant; one Kaggle GPU session is capped at 12 h, so a full proof needs many checkpointed sessions.",
                "completed": completed, "label": label, "checkpoint_files": ["checkpoint_42m.bin", "checkpoint_42m_meta.json"],
                "checkpoint_bytes": len(raw), "seconds": round(time.perf_counter() - t_start, 2)})
    if smoke:
        # pause/resume check: reload binary and finish, compare with uninterrupted run
        raw2 = open(bin_path, "rb").read()
        st2 = LLState(p, int.from_bytes(raw2, "little"), meta["iteration"])
        st2.steps(st2.total - st2.iteration)
        full = LLState(p); full.steps(full.total)
        out["smoke_resume_matches_full"] = st2.residue_int() == full.residue_int()
        out["smoke_full_residue"] = full.residue_int()
        out["smoke_paused_at"] = meta["iteration"]
    log(f"LL probe: iterations {st.iteration}/{st.total} ({out['fraction_done_pct']}%), {done_steps} squarings in "
        f"{sq_seconds:.2f}s -> {per:.4f} s/squaring; full-proof ETA {eta_s/86400:.2f} days. Label: {label}")
    return out

# ================================================================ v2 Part 3: disk-sharded nested pre-filter
FILTER_PRIMES_V2 = [3, 7, 11, 13, 37, 101, 271, 9901, 9091, 41, 73, 137]

class ShardedNest:
    """Nested base-10^6 blocks stored on disk (numpy.memmap shards). Level-0 weighted residues live on disk too;
    parent levels (fanout 32) stay in RAM. Updating one block touches only its 32-block group."""
    FANOUT = 32
    SHARD = 1 << 20  # blocks per shard file
    def __init__(self, digits, primes, shard_dir, rng):
        self.digits = digits
        self.primes = [int(p) for p in primes]
        self.P = np.array(self.primes, dtype=np.int64)
        self.nb = (digits + 5) // 6
        self.dir = shard_dir
        os.makedirs(shard_dir, exist_ok=True)
        self.nshards = (self.nb + self.SHARD - 1) // self.SHARD
        self.blocks = []
        self.l0 = []
        for s in range(self.nshards):
            a = s * self.SHARD
            b = min(self.nb, a + self.SHARD)
            bm = np.memmap(os.path.join(shard_dir, f"blocks_{s:04d}.dat"), dtype=np.uint32, mode="w+", shape=(b - a,))
            blk = rng.integers(0, 10**6, size=b - a, dtype=np.uint32)
            if a == 0:
                blk[0] = (blk[0] // 10) * 10 + rng.choice([1, 3, 7, 9])
            if b == self.nb:
                lead = digits - 6 * (self.nb - 1)
                lo = 10 ** (lead - 1)
                if self.nb - 1 >= a:
                    blk[self.nb - 1 - a] = rng.integers(lo, 10 ** lead)
            bm[:] = blk
            self.blocks.append(bm)
            self.l0.append(np.memmap(os.path.join(shard_dir, f"l0_{s:04d}.dat"), dtype=np.int64, mode="w+",
                                     shape=(len(self.primes), b - a)))
        # weights w_i = (10^6)^i mod p, generated shard by shard
        self.w = []
        cur = np.ones(len(self.primes), dtype=np.int64)
        base = np.array([pow(10**6, 1, p) for p in self.primes], dtype=np.int64)
        for s in range(self.nshards):
            a = s * self.SHARD
            b = min(self.nb, a + self.SHARD)
            wm = np.memmap(os.path.join(shard_dir, f"w_{s:04d}.dat"), dtype=np.int64, mode="w+",
                           shape=(len(self.primes), b - a))
            # vectorised within shard: w_{a+j} = cur * base^j
            n = b - a
            pw = np.empty((len(self.primes), n), dtype=np.int64)
            # compute powers by repeated squaring-free sequential multiply in chunks via python loop over n is slow;
            # use exponentiation by blocks: base^j mod p computed with numpy cumulative product modulo p in chunks
            step = 1 << 16
            val = cur.copy()
            for c0 in range(0, n, step):
                c1 = min(n, c0 + step)
                m = c1 - c0
                # sequential: pw[:, j] = val * base^j
                col = val.copy()
                for j in range(m):
                    pw[:, c0 + j] = col
                    col = col * base % self.P
                val = col
            wm[:] = pw
            self.w.append(wm)
            cur = val
        self.disk_bytes = 0
        for s in range(self.nshards):
            for pre, dt in (("blocks", 4), ("l0", 8 * len(self.primes)), ("w", 8 * len(self.primes))):
                self.disk_bytes += os.path.getsize(os.path.join(shard_dir, f"{pre}_{s:04d}.dat"))
        # parent levels
        self.levels = []  # levels[0] = level 1 (parents of 32 blocks)
        cur_n = (self.nb + self.FANOUT - 1) // self.FANOUT
        while True:
            self.levels.append(np.zeros((len(self.primes), cur_n), dtype=np.int64))
            if cur_n == 1:
                break
            cur_n = (cur_n + self.FANOUT - 1) // self.FANOUT
        self.recompute_all()

    def _blk(self, i):
        return self.blocks[i // self.SHARD], i % self.SHARD

    def get_block(self, i):
        m, j = self._blk(i)
        return int(m[j])

    def _l0_group(self, g):
        c0 = g * self.FANOUT
        c1 = min(self.nb, c0 + self.FANOUT)
        s = c0 // self.SHARD
        if c1 - 1 < (s + 1) * self.SHARD or s == self.nshards - 1:
            a = s * self.SHARD
            return self.l0[s][:, c0 - a:c1 - a].sum(1) % self.P
        # group straddles shard boundary
        a = s * self.SHARD
        part1 = self.l0[s][:, c0 - a:]
        a2 = (s + 1) * self.SHARD
        part2 = self.l0[s + 1][:, :c1 - a2]
        return (part1.sum(1) + part2.sum(1)) % self.P

    def _write_l0(self, i, val):
        s = i // self.SHARD
        j = i % self.SHARD
        self.blocks[s][j] = val
        self.l0[s][:, j] = (int(val) % self.P) * self.w[s][:, j] % self.P

    def recompute_all(self):
        for s in range(self.nshards):
            self.l0[s][:] = (self.blocks[s][None, :].astype(np.int64) % self.P[:, None]) * self.w[s] % self.P[:, None]
        n1 = self.levels[0].shape[1]
        for g in range(n1):
            self.levels[0][:, g] = self._l0_group(g)
        for L in range(1, len(self.levels)):
            child = self.levels[L - 1]
            parents = np.arange(child.shape[1]) // self.FANOUT
            for j in range(len(self.primes)):
                self.levels[L][j] = np.bincount(parents, weights=child[j].astype(np.float64),
                                               minlength=self.levels[L].shape[1]).astype(np.int64) % self.P[j]

    def root(self):
        return self.levels[-1][:, 0].copy()

    def update_block(self, i, newval):
        self._write_l0(i, newval)
        g = i // self.FANOUT
        self.levels[0][:, g] = self._l0_group(g)
        ops = 1 + self.FANOUT
        node = g
        for L in range(1, len(self.levels)):
            node = node // self.FANOUT
            c0 = node * self.FANOUT
            c1 = min(self.levels[L - 1].shape[1], c0 + self.FANOUT)
            self.levels[L][:, node] = self.levels[L - 1][:, c0:c1].sum(1) % self.P
            ops += c1 - c0
        return ops

    def flat_root(self):
        acc = np.zeros(len(self.primes), dtype=np.int64)
        for s in range(self.nshards):
            acc = (acc + ((self.blocks[s][None, :].astype(np.int64) % self.P[:, None]) * self.w[s] % self.P[:, None]).sum(1)) % self.P
        return acc

    def prefix_suffix(self, k=12):
        nb = self.nb
        top = str(self.get_block(nb - 1)) + "".join(f"{self.get_block(i):06d}" for i in range(nb - 2, max(-1, nb - 4), -1))
        bot = "".join(f"{self.get_block(i):06d}" for i in range(min(nb, 3) - 1, -1, -1))
        return top[:k] + "..." + bot[-k:]

    def ram_bytes(self):
        return int(sum(l.nbytes for l in self.levels))

    def close_and_delete(self):
        for lst in (self.blocks, self.l0, self.w):
            for m in lst:
                try:
                    m._mmap.close()
                except Exception:
                    pass
            lst.clear()
        shutil.rmtree(self.dir, ignore_errors=True)

def part3_sharded_prefilter(budget_s, avoid, smoke=False):
    log("\n=== Part 3: disk-sharded Stensil nested block-residue pre-filter at 100M (and 150M if time allows) digits ===")
    log("Honesty: this is a pre-filter. It proves compositeness only; survivors are NOT proven primes.")
    t_start = time.perf_counter()
    deadline = t_start + budget_s
    rng = np.random.default_rng(4242)
    scales = [3000, 6000] if smoke else [100_000_000, 150_000_000]
    rounds = 2 if smoke else 6
    per_round = 60 if smoke else 400
    primes = FILTER_PRIMES_V2
    shard_root = os.path.join(OUT, "shards")
    bank = BoundaryBank()
    carried = (avoid.get("carried_nested_scale_boundaries") or {}).get("boundaries", [])
    for e in carried:
        st = Stensil(e["signature"])
        st.hits = int(e["hits"]); st.X = float(e.get("X", 0.15)); st.S = float(e.get("S", 0.0))
        bank.b[e["signature"]] = st
    carried_count = len(bank.b)
    cache = {}
    out = {"scales": {}, "filter_primes": primes, "budget_s": budget_s, "carried_boundaries_loaded": carried_count,
           "label": "pre-filter survivors (NOT proven primes)", "storage": "numpy.memmap shards under shards/ (deleted before exit)"}
    survivors_meta = []
    plot = {}
    for si, D in enumerate(scales):
        if time.perf_counter() > deadline - 5:
            out["scales"][str(D)] = {"skipped": "time budget"}
            log(f"D={D}: skipped (time budget)")
            continue
        free = shutil.disk_usage(OUT).free
        need = int((D / 6) * (4 + 16 * len(primes)) * 1.2)
        if free < need + (2 << 30):
            out["scales"][str(D)] = {"skipped": f"disk free {free} < needed {need}"}
            log(f"D={D}: skipped (disk)")
            continue
        scales_left = len(scales) - si
        scale_deadline = min(deadline, time.perf_counter() + max(1.0, (deadline - time.perf_counter()) * (0.6 if scales_left > 1 else 1.0)))
        tb = time.perf_counter()
        nest = ShardedNest(D, primes, os.path.join(shard_root, f"D{D}"), rng)
        build_s = time.perf_counter() - tb
        root_ok = bool(np.array_equal(nest.root(), nest.flat_root()))
        nb = nest.nb
        pool_n = per_round * 2
        pool_idx = rng.integers(0, max(1, nb - 1), size=pool_n)
        pool_val = rng.integers(0, 10**6, size=pool_n)
        recs = []
        base_n = min(per_round, 40 if not smoke else per_round)
        log(f"D={D}: blocks={nb} shards={nest.nshards} disk={nest.disk_bytes/1e6:.1f} MB parent-levels RAM={nest.ram_bytes()/1e6:.1f} MB "
            f"build={build_s:.2f}s root_matches_flat={root_ok}")
        for rd in range(rounds):
            if rd > 0 and time.perf_counter() > scale_deadline:
                log(f"D={D}: stopping after {rd} rounds (time budget)")
                break
            sel = rng.integers(0, pool_n, size=per_round)
            # baseline: full flat recompute for a sample of candidates
            t0 = time.perf_counter()
            dead_base = []
            for s in sel[:base_n].tolist():
                i = int(pool_idx[s]); v = int(pool_val[s])
                old = nest.get_block(i)
                m, j = nest._blk(i); m[j] = v
                res = nest.flat_root()
                dead_base.append(bool((res == 0).any()))
                m[j] = old
            t_base = (time.perf_counter() - t0) / max(1, base_n)
            stats = {"cheap_skips": 0, "known_survivor_cache_hits": 0, "medium_checks": 0, "expensive_full": 0,
                     "dead": 0, "survivors": 0, "nest_ops": 0}
            guided_dead_sample = []
            t0 = time.perf_counter()
            for si2, s in enumerate(sel.tolist()):
                i = int(pool_idx[s]); v = int(pool_val[s])
                sig = f"D{D}|blk{i}|val{v}"
                st = bank.lookup(sig)
                route = st.route() if st is not None else "expensive"
                if route == "cheap":
                    stats["cheap_skips"] += 1
                    if si2 < base_n:
                        guided_dead_sample.append(True)
                    continue
                if sig in cache:
                    stats["known_survivor_cache_hits"] += 1
                    cache[sig] += 1
                    if si2 < base_n:
                        guided_dead_sample.append(False)
                    continue
                old = nest.get_block(i)
                stats["nest_ops"] += nest.update_block(i, v)
                res = nest.root()
                stats["medium_checks" if route == "medium" else "expensive_full"] += 1
                dead = bool((res == 0).any())
                if si2 < base_n:
                    guided_dead_sample.append(dead)
                if dead:
                    stats["dead"] += 1
                    bank.record_dead(sig)
                else:
                    stats["survivors"] += 1
                    cache[sig] = 1
                    if len(survivors_meta) < 2000:
                        survivors_meta.append({"signature": sig, "digits": D, "prefix_suffix": nest.prefix_suffix(),
                                               "label": "pre-filter survivor (NOT proven prime)"})
                nest.update_block(i, old)
            t_guided = (time.perf_counter() - t0) / per_round
            agree = guided_dead_sample == dead_base
            rec = {"round": rd + 1, **stats, "baseline_sample": base_n,
                   "guided_matches_baseline_on_sample": bool(agree),
                   "skip_rate_pct": round(100 * stats["cheap_skips"] / per_round, 2),
                   "avoided_reeval_pct": round(100 * (stats["cheap_skips"] + stats["known_survivor_cache_hits"]) / per_round, 2),
                   "baseline_full_flat_seconds_per_candidate": round(t_base, 5),
                   "guided_seconds_per_candidate": round(t_guided, 6),
                   "speedup_vs_full_flat": round(t_base / max(t_guided, 1e-9), 2),
                   "boundaries_known": len(bank.b)}
            recs.append(rec)
            log(f"D={D} " + json.dumps(rec))
        restored_ok = bool(np.array_equal(nest.root(), nest.flat_root()))
        out["scales"][str(D)] = {"blocks_6digit": int(nb), "shards": nest.nshards, "disk_shard_bytes": nest.disk_bytes,
                                 "parent_levels_ram_bytes": nest.ram_bytes(), "build_seconds": round(build_s, 3),
                                 "root_matches_flat_at_build": root_ok, "root_matches_flat_at_end": restored_ok,
                                 "rounds_completed": len(recs), "rounds": recs,
                                 "beyond_world_record_scale": bool(D > 41_024_320),
                                 "label": "pre-filter survivors (NOT proven primes)"}
        plot[D] = recs
        nest.close_and_delete()
    shutil.rmtree(shard_root, ignore_errors=True)
    vetoed = sum(1 for st in bank.b.values() if st.route() == "cheap")
    out["boundaries_total"] = len(bank.b)
    out["boundaries_vetoed_cheap"] = vetoed
    out["survivor_signatures_cached"] = len(cache)
    out["shards_cleaned_up"] = not os.path.exists(shard_root)
    out["seconds"] = round(time.perf_counter() - t_start, 2)
    avoid["nested_scale_boundaries_v2"] = {
        "description": "Negative boundaries from the disk-sharded nested pre-filter (includes carried 10M/25M/50M bank). hits>=3 and X>=0.9 => cheap veto. Dead means composite by small-prime block residue.",
        "count": len(bank.b), "vetoed_cheap": vetoed,
        "boundaries": [{"signature": k, "hits": st.hits, "X": round(st.X, 3), "S": round(st.S, 3), "route": st.route()}
                       for k, st in bank.b.items()]}
    avoid["nested_scale_prefilter_survivors_v2"] = {
        "description": "Candidates that passed the small-prime block-residue pre-filter. NOT proven primes.",
        "count": len(survivors_meta), "entries": survivors_meta}
    return out, plot

if __name__ == "__main__":
    main()
