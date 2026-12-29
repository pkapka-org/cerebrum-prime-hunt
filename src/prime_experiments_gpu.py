#!/usr/bin/env python3
"""
Cerebrum prime-structure experiments (Ray's 5 experiments + Exp 6 Stensil-guided nested-scale stress test).
Self-contained: NumPy + PyTorch (CUDA when available) + matplotlib.
PRIME_SMOKE=1 -> tiny sizes for a local syntax/logic smoke test.
Outputs go to /kaggle/working on Kaggle, else ./out_local.
"""
import os, sys, json, time, math, random, platform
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

RESULTS = {"smoke": SMOKE, "device": gpu_name(), "torch": (torch.__version__ if HAVE_TORCH else None),
           "numpy": np.__version__, "python": platform.python_version()}
LOG = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)

# ---------------------------------------------------------------- utilities
def simple_sieve(n):
    """Boolean primality array for 0..n."""
    s = np.ones(n + 1, dtype=bool)
    s[:2] = False
    for i in range(2, int(math.isqrt(n)) + 1):
        if s[i]:
            s[i * i:: i] = False
    return s

def base_primes(n):
    return np.flatnonzero(simple_sieve(int(n))).astype(np.int64)

def seg_count_cpu(lo, hi, bp):
    """Count primes in [lo, hi) with a segmented odd-only sieve (CPU, numpy)."""
    if hi <= 2:
        return 0
    cnt = 1 if lo <= 2 < hi else 0
    lo2 = max(lo, 3)
    if lo2 % 2 == 0:
        lo2 += 1
    if lo2 >= hi:
        return cnt
    n_odd = (hi - lo2 + 1) // 2
    seg = np.ones(n_odd, dtype=bool)
    for p in bp:
        if p == 2:
            continue
        if p * p >= hi:
            break
        start = max(p * p, ((lo2 + p - 1) // p) * p)
        if start % 2 == 0:
            start += p
        if start >= hi:
            continue
        seg[(start - lo2) // 2:: p] = False
    return cnt + int(seg.sum())

def seg_count_gpu(lo, hi, bp):
    """Same segmented odd-only sieve, marking done on the torch device."""
    if not HAVE_TORCH:
        return seg_count_cpu(lo, hi, bp)
    if hi <= 2:
        return 0
    cnt = 1 if lo <= 2 < hi else 0
    lo2 = max(lo, 3)
    if lo2 % 2 == 0:
        lo2 += 1
    if lo2 >= hi:
        return cnt
    n_odd = (hi - lo2 + 1) // 2
    seg = torch.ones(n_odd, dtype=torch.bool, device=DEV)
    for p in bp.tolist():
        if p == 2:
            continue
        if p * p >= hi:
            break
        start = max(p * p, ((lo2 + p - 1) // p) * p)
        if start % 2 == 0:
            start += p
        if start >= hi:
            continue
        seg[(start - lo2) // 2:: p] = False
    sync()
    return cnt + int(seg.sum().item())

def count_range(lo, hi, seg_len, use_gpu):
    bp = base_primes(math.isqrt(hi - 1) + 1)
    total = 0
    a = lo
    while a < hi:
        b = min(hi, a + seg_len)
        total += seg_count_gpu(a, b, bp) if use_gpu else seg_count_cpu(a, b, bp)
        a = b
    return total

KNOWN_PI = {10: 4, 100: 25, 10**4: 1229, 10**6: 78498, 10**7: 664579, 10**8: 5761455,
            10**9: 50847534, 10**10: 455052511}

# ---------------------------------------------------------------- Exp 1
def pack_1379(flags, n_numbers):
    """Pack primality of endings {1,3,7,9} into 4 bits per decade.
    flags: bool array indexed by number (0..n_numbers). Returns packed uint8 array."""
    ndec = (n_numbers + 10) // 10
    bits = np.zeros(ndec * 4, dtype=np.uint8)
    for j, e in enumerate((1, 3, 7, 9)):
        idx = np.arange(e, min(n_numbers + 1, ndec * 10), 10)
        vals = flags[idx].astype(np.uint8)
        bits[np.arange(len(idx)) * 4 + j] = vals
    return np.packbits(bits)

def unpack_1379_count(packed, n_numbers, extra_primes):
    bits = np.unpackbits(packed)
    ndec = (n_numbers + 10) // 10
    bits = bits[: ndec * 4].reshape(ndec, 4)
    cnt = 0
    for j, e in enumerate((1, 3, 7, 9)):
        dec = np.flatnonzero(bits[:, j])
        nums = dec * 10 + e
        cnt += int(np.count_nonzero(nums <= n_numbers))
    return cnt + extra_primes  # 2,3,5,7 are not all in {1,3,7,9} slots -> handle outside

def exp1():
    log("\n=== Exp 1: Bit-packed 10^k window engine ({1,3,7,9}, 4 bits/decade) ===")
    out = {"cases": []}
    limits = [10**5, 10**6] if SMOKE else [10**7, 10**8]
    seg_len = 1 << 20
    for N in limits:
        t0 = time.perf_counter()
        c_cpu = count_range(0, N + 1, seg_len, False)
        t_cpu = time.perf_counter() - t0
        t0 = time.perf_counter()
        c_gpu = count_range(0, N + 1, seg_len, True)
        sync(); t_gpu = time.perf_counter() - t0
        # build flags up to N on CPU for packing/memory comparison
        flags = simple_sieve(N)
        # packed: slots {1,3,7,9}; primes 2,3,5,7 -> 2,5 outside slots stored as header (2 values)
        packed = pack_1379(flags, N)
        # count from packed: endings 1,3,7,9 plus 2,3,5,7 if <= N
        bits = np.unpackbits(packed)
        ndec = (N + 10) // 10
        bits = bits[: ndec * 4].reshape(ndec, 4)
        pc = 0
        for j, e in enumerate((1, 3, 7, 9)):
            nums = np.flatnonzero(bits[:, j]) * 10 + e
            pc += int(np.count_nonzero((nums <= N) & (nums > 7)))
        pc += sum(1 for p in (2, 3, 5, 7) if p <= N)
        dict_bytes = None
        if N <= 10**7 or SMOKE:
            d = {int(n): True for n in np.flatnonzero(flags) if n % 10 in (1, 3, 7, 9)}
            dict_bytes = sys.getsizeof(d) + sum(sys.getsizeof(k) for k in d)
            del d
        bool_bytes = int(flags.nbytes)
        bit_bytes = (N + 1 + 7) // 8
        odd_bit_bytes = (N // 2 + 7) // 8
        rec = {"limit": N, "pi_cpu": c_cpu, "pi_device": c_gpu, "pi_known": KNOWN_PI.get(N),
               "match_known": c_cpu == KNOWN_PI.get(N) and c_gpu == KNOWN_PI.get(N),
               "packed_count": pc, "packed_count_match": pc == c_cpu,
               "cpu_seconds": round(t_cpu, 4), "device_seconds": round(t_gpu, 4),
               "memory_bytes": {"packed_4bit_per_decade": int(packed.nbytes), "bool_array": bool_bytes,
                                "bitarray_all_numbers": bit_bytes, "bitarray_odd_only": odd_bit_bytes,
                                "python_dict_candidates": dict_bytes},
               "compression_vs_bool": round(bool_bytes / packed.nbytes, 2),
               "compression_vs_bitarray_all": round(bit_bytes / packed.nbytes, 2),
               "compression_vs_dict": (round(dict_bytes / packed.nbytes, 2) if dict_bytes else None)}
        out["cases"].append(rec)
        log(json.dumps(rec))
    # big segmented sweep: pi(10^9), and a window slice [10^10, 10^10 + 10^8]
    big = []
    sweeps = [(0, 10**6 + 1, "pi(10^6)")] if SMOKE else [(0, 10**9 + 1, "pi(10^9)"), (10**10, 10**10 + 10**8, "window [10^10, 10^10+10^8]")]
    for lo, hi, name in sweeps:
        t0 = time.perf_counter(); c_cpu = count_range(lo, hi, 1 << 22, False); t_cpu = time.perf_counter() - t0
        t0 = time.perf_counter(); c_dev = count_range(lo, hi, 1 << 22, True); sync(); t_dev = time.perf_counter() - t0
        rec = {"sweep": name, "count_cpu": c_cpu, "count_device": c_dev, "cpu_seconds": round(t_cpu, 3),
               "device_seconds": round(t_dev, 3), "device_speedup_vs_cpu": round(t_cpu / max(t_dev, 1e-9), 2)}
        if name == "pi(10^9)":
            rec["known"] = KNOWN_PI[10**9]; rec["match_known"] = c_cpu == c_dev == KNOWN_PI[10**9]
        if name.startswith("window"):
            rec["known"] = KNOWN_PI[10**10 + 10**8] - KNOWN_PI[10**10] if (10**10 + 10**8) in KNOWN_PI else None
        big.append(rec); log(json.dumps(rec))
    out["big_sweeps"] = big
    RESULTS["exp1"] = out

# ---------------------------------------------------------------- Exp 2
def exp2():
    log("\n=== Exp 2: Decade-type gap & twin-prime hunter ===")
    N = 10**6 if SMOKE else 10**8
    known_twins = {10**6: 8169, 10**8: 440312}
    t0 = time.perf_counter()
    flags = simple_sieve(N)
    primes = np.flatnonzero(flags)
    t_sieve = time.perf_counter() - t0
    # full twin scan: all p with p+2 <= N
    t0 = time.perf_counter()
    cand_all = np.arange(3, N - 1, 2)  # odd starts
    tw_all = cand_all[flags[cand_all] & flags[cand_all + 2]]
    t_all = time.perf_counter() - t0
    # restricted: decade types mod 30
    # decade start d = 10*k. type by d mod 30: 0 -> A, 10 -> B, 20 -> C
    t0 = time.perf_counter()
    starts = []
    # Type B {1,3}: d+1, d=30k+10 -> 30k+11 ; {7,9}: 30k+17
    kmax = N // 30 + 1
    kk = np.arange(0, kmax + 1)
    b13 = 30 * kk + 11
    b79 = 30 * kk + 17
    c9 = 30 * kk + 29  # Type C slot 9 paired with next decade's slot 1 (30k+31)
    starts = np.concatenate([b13, b79, c9])
    starts = np.unique(starts[(starts >= 3) & (starts + 2 <= N)])
    tw_r = starts[flags[starts] & flags[starts + 2]]
    t_r = time.perf_counter() - t0
    # include (3,5),(5,7): 3 is type A slot 3, 5 slot 5 -> special small; (5,7) crosses. handle explicitly
    small_tw = [p for p in (3, 5) if p + 2 <= N and flags[p] and flags[p + 2]]
    tw_r_set = set(tw_r.tolist()) | set(small_tw)
    tw_all_set = set(tw_all.tolist())
    missed = sorted(tw_all_set - tw_r_set)
    extra = sorted(tw_r_set - tw_all_set)
    # GPU version of restricted check
    t_gpu = None
    if HAVE_TORCH:
        f_t = torch.from_numpy(flags).to(DEV)
        s_t = torch.from_numpy(starts).to(DEV)
        sync(); t0 = time.perf_counter()
        m = f_t[s_t] & f_t[s_t + 2]
        cnt_gpu = int(m.sum().item())
        sync(); t_gpu = time.perf_counter() - t0
    else:
        cnt_gpu = None
    # decade type distribution of twin starts
    dist = {}
    for p in sorted(tw_all_set):
        d = (p // 10) * 10
        typ = {0: "A", 10: "B", 20: "C"}[d % 30]
        slot = p - d
        key = f"Type {typ} slot {slot}"
        dist[key] = dist.get(key, 0) + 1
    # allowed-slot search space: candidates ending in 1,3,7,9 anywhere vs restricted
    n_allowed_endings = int(np.count_nonzero(np.isin(np.arange(3, N - 1) % 10, (1, 3, 7, 9))))
    rec = {"N": N, "pi_N": int(flags.sum()), "twin_pairs_full_scan": len(tw_all_set),
           "twin_pairs_restricted": len(tw_r_set), "known_twin_pairs": known_twins.get(N),
           "match_known": len(tw_all_set) == known_twins.get(N) and tw_r_set == tw_all_set,
           "restricted_missed": missed[:10], "restricted_extra": extra[:10],
           "restricted_gpu_count_excl_small": cnt_gpu,
           "candidate_starts_odd": int(len(cand_all)), "candidate_starts_ending_1379": n_allowed_endings,
           "candidate_starts_restricted_slots": int(len(starts)),
           "search_space_reduction_vs_odd_pct": round(100 * (1 - len(starts) / len(cand_all)), 3),
           "search_space_reduction_vs_1379_pct": round(100 * (1 - len(starts) / n_allowed_endings), 3),
           "time_full_scan_s": round(t_all, 4), "time_restricted_cpu_s": round(t_r, 4),
           "time_restricted_device_s": (round(t_gpu, 5) if t_gpu is not None else None),
           "speedup_restricted_vs_full_cpu": round(t_all / max(t_r, 1e-9), 2),
           "twin_start_distribution_by_decade_type": dist, "sieve_seconds": round(t_sieve, 3)}
    RESULTS["exp2"] = rec
    log(json.dumps(rec))

# ---------------------------------------------------------------- Exp 3
def exp3():
    log("\n=== Exp 3: Common-multiplier periodic wave S_k(x) + FFT ===")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = {}
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for row, (M, nxt) in enumerate(((210, 11), (2310, 13))):
        cop = np.array([gcd(r, M) == 1 for r in range(M)])
        res = np.flatnonzero(cop)
        # gaps around the cycle (including wrap from last to first+M)
        cyc = np.concatenate([res, [res[0] + M]])
        gaps = np.diff(cyc)
        pal_internal = bool(np.array_equal(gaps[:-1], gaps[:-1][::-1]))
        pal = pal_internal
        # survivors before ghost p^2: numbers in [2, nxt^2) coprime to M are exactly primes in that range (and none missing)
        ghost = nxt * nxt
        surv = [n for n in range(2, ghost) if gcd(n, M) == 1]
        pr = simple_sieve(ghost)
        primes_before = [n for n in range(2, ghost) if pr[n]]
        wheel_primes = [p for p in base_primes(nxt - 1).tolist()]
        # survivors include the wheel primes themselves (2,3,5,7(,11)) which are not coprime to M
        surv_all = sorted(set(surv) | set(p for p in wheel_primes if p < ghost))
        exact_before_ghost = surv_all == primes_before
        # first ghost composite
        first_ghost = next(n for n in range(2, M * 2) if gcd(n, M) == 1 and not pr[n] if n < len(pr)) if ghost < len(pr) else None
        # signal S(x): 1 at surviving residues, over several periods
        periods = 4
        L = M * periods
        sig = np.array([1.0 if gcd(x, M) == 1 else 0.0 for x in range(L)])
        # gap signal: sequence of gaps
        gsig = np.tile(gaps, periods).astype(np.float64)
        if HAVE_TORCH:
            s_t = torch.from_numpy(sig).to(DEV)
            g_t = torch.from_numpy(gsig - gsig.mean()).to(DEV)
            spec = torch.abs(torch.fft.rfft(s_t)).cpu().numpy()
            gspec = torch.abs(torch.fft.rfft(g_t)).cpu().numpy()
            fft_dev = gpu_name()
        else:
            spec = np.abs(np.fft.rfft(sig))
            gspec = np.abs(np.fft.rfft(gsig - gsig.mean()))
            fft_dev = "numpy"
        freqs = np.arange(len(spec))
        # dominant frequencies excluding DC: expect peaks at multiples of periods (period M residues)
        order = np.argsort(spec[1:])[::-1][:8] + 1
        top = [(int(f), round(float(spec[f]), 2), round(L / f, 3)) for f in order]
        gorder = np.argsort(gspec[1:])[::-1][:6] + 1
        gtop = [(int(f), round(float(gspec[f]), 2)) for f in gorder]
        rec = {"M": M, "phi_M": int(cop.sum()), "next_prime": nxt, "ghost_p2": ghost,
               "residues": res.tolist(), "gaps_cycle": gaps.tolist(), "gap_sequence_palindromic_excluding_wrap_gap": pal_internal, "wrap_gap": int(gaps[-1]), "palindromic_including_wrap_gap": bool(np.array_equal(gaps, gaps[::-1])),
               "survivors_equal_primes_before_ghost": exact_before_ghost,
               "n_survivors_before_ghost": len(surv_all), "n_primes_before_ghost": len(primes_before),
               "fft_device": fft_dev, "top_signal_fft_bins_(bin,mag,period)": top,
               "top_gap_fft_bins": gtop, "mean_gap": round(float(gaps.mean()), 4), "max_gap": int(gaps.max())}
        out[f"M{M}"] = rec
        log(json.dumps({k: v for k, v in rec.items() if k != "residues"}))
        ax = axes[row][0]
        ax.step(np.arange(len(gaps)), gaps, where="mid")
        ax.set_title(f"M={M}: surviving-gap cycle ({len(gaps)} gaps), palindromic={pal_internal}; ghost p^2={ghost}")
        ax.set_xlabel("gap index"); ax.set_ylabel("gap")
        ax = axes[row][1]
        ax.plot(freqs[1: min(len(freqs), M * 2)], spec[1: min(len(freqs), M * 2)], lw=0.8)
        ax.set_title(f"M={M}: |FFT| of survival signal S(x) over {periods} periods ({fft_dev})")
        ax.set_xlabel("frequency bin"); ax.set_ylabel("magnitude")
    plt.tight_layout()
    p = os.path.join(OUT, "exp3_wave_fft.png")
    plt.savefig(p, dpi=110); plt.close()
    out["plot"] = p
    RESULTS["exp3"] = out

# ---------------------------------------------------------------- Exp 4
def sieve_with_base(limit, base):
    """Primes <= limit using only the given base primes (which must include all primes <= sqrt(limit))."""
    s = np.ones(limit + 1, dtype=bool)
    s[:2] = False
    for p in base.tolist():
        if p * p > limit:
            break
        s[p * p:: p] = False
    return np.flatnonzero(s).astype(np.int64)

def exp4():
    log("\n=== Exp 4: Quadratic horizon stepping N -> N^2 ===")
    top = 10**4 if SMOKE else 10**8
    horizons = [10]
    while horizons[-1] < top:
        horizons.append(horizons[-1] ** 2)
    leaps = []
    t0 = time.perf_counter()
    primes = np.array([2, 3, 5, 7], dtype=np.int64)  # primes <= 10 (seed)
    leaps.append({"horizon": 10, "pi": int(len(primes)), "known": 4, "match": len(primes) == 4, "seconds": 0.0, "base_primes_used": None})
    prev = 10
    for H in horizons[1:]:
        assert prev * prev == H
        t1 = time.perf_counter()
        # base = primes <= prev = sqrt(H)
        base = primes[primes <= prev]
        primes = sieve_with_base(H, base)
        dt = time.perf_counter() - t1
        rec = {"horizon": H, "from": prev, "pi": int(len(primes)), "known": KNOWN_PI.get(H),
               "match": int(len(primes)) == KNOWN_PI.get(H), "seconds": round(dt, 4), "base_primes_used": int(len(base))}
        leaps.append(rec); log(json.dumps(rec))
        prev = H
    RESULTS["exp4"] = {"leaps": leaps, "total_seconds": round(time.perf_counter() - t0, 4)}
    log(json.dumps(leaps[0]))

# ---------------------------------------------------------------- big-number helpers
def digits_to_int(digs):
    return int("".join(str(int(d)) for d in digs))

def blocks_from_digits_right(digs, w):
    """Split digit list (MSB first) into width-w blocks from the right; returns list LSB block first."""
    s = [int(d) for d in digs]
    out = []
    i = len(s)
    while i > 0:
        j = max(0, i - w)
        out.append(int("".join(map(str, s[j:i]))))
        i = j
    return out

def mr_probable_prime(n, bases=(2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)):
    if n < 2:
        return False
    for p in bases:
        if n % p == 0:
            return n == p
    d = n - 1; s = 0
    while d % 2 == 0:
        d //= 2; s += 1
    for a in bases:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True

# ---------------------------------------------------------------- Exp 5
def exp5():
    log("\n=== Exp 5: Block-signature pre-filter for 100-digit numbers ===")
    N = 2000 if SMOKE else 500000
    D = 100
    rng = np.random.default_rng(12345)
    digs = rng.integers(0, 10, size=(N, D), dtype=np.int64)
    digs[:, 0] = rng.integers(1, 10, size=N)
    digs[:, -1] = rng.choice(np.array([1, 3, 5, 7, 9]), size=N)
    # right-aligned digit matrix: column 0 = units
    R = digs[:, ::-1]
    def blocks_np(w):
        nb = (D + w - 1) // w
        pad = nb * w - D
        Rp = np.concatenate([R, np.zeros((N, pad), dtype=np.int64)], axis=1) if pad else R
        B = Rp.reshape(N, nb, w)
        powers = (10 ** np.arange(w)).astype(np.int64)
        return (B * powers).sum(axis=2)  # (N, nb) LSB block first
    B2 = blocks_np(2); B3 = blocks_np(3); B6 = blocks_np(6)
    def alt_signs(nb):
        return np.array([1 if i % 2 == 0 else -1 for i in range(nb)], dtype=np.int64)
    rules_np = {
        "last_digit_5 (div by 5)": R[:, 0] == 5,
        "2-digit block SUM %3==0": B2.sum(1) % 3 == 0,
        "2-digit block SUM %11==0 (100==1 mod 11)": B2.sum(1) % 11 == 0,
        "2-digit block ALT %11==0 (sheet variant, unsound)": (B2 * alt_signs(B2.shape[1])).sum(1) % 11 == 0,
        "3-digit block ALT %7==0": (B3 * alt_signs(B3.shape[1])).sum(1) % 7 == 0,
        "3-digit block ALT %13==0": (B3 * alt_signs(B3.shape[1])).sum(1) % 13 == 0,
        "3-digit block ALT %11==0": (B3 * alt_signs(B3.shape[1])).sum(1) % 11 == 0,
        "3-digit block SUM %37==0": B3.sum(1) % 37 == 0,
        "6-digit block SUM %27==0 (=> div by 3)": B6.sum(1) % 27 == 0,
        "6-digit block ALT %101==0": (B6 * alt_signs(B6.shape[1])).sum(1) % 101 == 0,
        "6-digit block ALT %9901==0": (B6 * alt_signs(B6.shape[1])).sum(1) % 9901 == 0,
    }
    # GPU path
    dev_rules = None
    t_gpu = None
    if HAVE_TORCH:
        dg = torch.from_numpy(digs).to(DEV)
        Rg = dg.flip(1)
        def blocks_t(w):
            nb = (D + w - 1) // w
            pad = nb * w - D
            Rp = torch.cat([Rg, torch.zeros((N, pad), dtype=torch.int64, device=DEV)], 1) if pad else Rg
            B = Rp.reshape(N, nb, w)
            powers = (10 ** torch.arange(w, device=DEV)).to(torch.int64)
            return (B * powers).sum(2)
        sync(); t0 = time.perf_counter()
        T2 = blocks_t(2); T3 = blocks_t(3); T6 = blocks_t(6)
        def talt(T):
            s = torch.tensor([1 if i % 2 == 0 else -1 for i in range(T.shape[1])], device=DEV)
            return (T * s).sum(1)
        dr = {
            "last_digit_5 (div by 5)": Rg[:, 0] == 5,
            "2-digit block SUM %3==0": T2.sum(1) % 3 == 0,
            "2-digit block SUM %11==0 (100==1 mod 11)": T2.sum(1) % 11 == 0,
            "2-digit block ALT %11==0 (sheet variant, unsound)": talt(T2) % 11 == 0,
            "3-digit block ALT %7==0": talt(T3) % 7 == 0,
            "3-digit block ALT %13==0": talt(T3) % 13 == 0,
            "3-digit block ALT %11==0": talt(T3) % 11 == 0,
            "3-digit block SUM %37==0": T3.sum(1) % 37 == 0,
            "6-digit block SUM %27==0 (=> div by 3)": T6.sum(1) % 27 == 0,
            "6-digit block ALT %101==0": talt(T6) % 101 == 0,
            "6-digit block ALT %9901==0": talt(T6) % 9901 == 0,
        }
        dev_rules = {k: v.cpu().numpy() for k, v in dr.items()}
        sync(); t_gpu = time.perf_counter() - t0
    t0 = time.perf_counter()
    _ = {k: v.copy() for k, v in rules_np.items()}
    t_np = time.perf_counter() - t0
    use = dev_rules if dev_rules is not None else rules_np
    agree = all(np.array_equal(dev_rules[k], rules_np[k]) for k in rules_np) if dev_rules is not None else None
    sound_keys = [k for k in rules_np if "unsound" not in k]
    sheet_keys = ["last_digit_5 (div by 5)", "2-digit block SUM %3==0", "2-digit block ALT %11==0 (sheet variant, unsound)",
                  "3-digit block ALT %7==0", "3-digit block ALT %13==0", "3-digit block SUM %37==0"]
    rej_sound = np.zeros(N, dtype=bool)
    for k in sound_keys:
        rej_sound |= use[k]
    rej_sheet = np.zeros(N, dtype=bool)
    for k in sheet_keys:
        rej_sheet |= use[k]
    per_rule = {k: round(100 * float(np.mean(use[k])), 3) for k in rules_np}
    # ground truth check on a sample: convert to python ints, test divisibility
    ns = min(N, 3000)
    ints = [digits_to_int(digs[i]) for i in range(ns)]
    small = [3, 5, 7, 11, 13, 37, 101, 9901]
    truth_comp = np.array([any(n % p == 0 for p in small) for n in ints])
    sound_sample = rej_sound[:ns]
    sheet_sample = rej_sheet[:ns]
    # sound filter must never reject a number not divisible by its primes; and rejects exactly those divisible by covered primes
    false_rej_sound = int(np.count_nonzero(sound_sample & ~truth_comp))
    missed_sound = int(np.count_nonzero(~sound_sample & truth_comp))
    false_rej_sheet = int(np.count_nonzero(sheet_sample & ~truth_comp))
    # Miller-Rabin benchmark on a sample
    mr_n = min(N, 300 if SMOKE else 4000)
    sample = ints[:mr_n] if mr_n <= ns else [digits_to_int(digs[i]) for i in range(mr_n)]
    t0 = time.perf_counter()
    mr_all = [mr_probable_prime(n) for n in sample]
    t_mr_all = time.perf_counter() - t0
    surv_idx = np.flatnonzero(~rej_sound[:mr_n])
    t0 = time.perf_counter()
    mr_surv = [mr_probable_prime(sample[i]) for i in surv_idx]
    t_mr_surv = time.perf_counter() - t0
    # any MR-probable prime rejected by sound filter? (would be a bug unless equal to the small prime)
    bad = int(sum(1 for i, ok in enumerate(mr_all) if ok and rej_sound[i]))
    rec = {"candidates": N, "digits": D, "device": gpu_name(),
           "device_rules_seconds": (round(t_gpu, 4) if t_gpu is not None else None),
           "device_matches_numpy": agree,
           "per_rule_reject_pct": per_rule,
           "combined_sound_reject_pct": round(100 * float(rej_sound.mean()), 3),
           "combined_sheet_rules_reject_pct": round(100 * float(rej_sheet.mean()), 3),
           "survivors_after_sound_filter": int(np.count_nonzero(~rej_sound)),
           "truth_check_sample": ns,
           "sound_filter_false_rejections": false_rej_sound, "sound_filter_missed_divisible": missed_sound,
           "sheet_variant_false_rejections_(true primes/non-multiples rejected)": false_rej_sheet,
           "mr_sample": mr_n, "mr_probable_primes_in_sample": int(sum(mr_all)),
           "mr_probable_primes_rejected_by_sound_filter": bad,
           "mr_seconds_all": round(t_mr_all, 4), "mr_seconds_survivors_only": round(t_mr_surv, 4),
           "mr_calls_saved_pct": round(100 * (1 - len(surv_idx) / mr_n), 3),
           "mr_speedup_with_prefilter": round(t_mr_all / max(t_mr_surv, 1e-9), 2),
           "note": "Pre-filter only proves compositeness. Survivors still need Miller-Rabin (probable prime) / proof."}
    RESULTS["exp5"] = rec
    log(json.dumps(rec))

# ---------------------------------------------------------------- Exp 6
FILTER_PRIMES = [3, 7, 11, 13, 37, 101, 271, 9901, 9091, 41, 73, 137]

class Stensil:
    """Faithful mini Cerebrum Stensil(S, delta, X): stiffness X grows on repeated verified dead hits."""
    def __init__(self, key):
        self.key = key; self.S = 0.0; self.delta = 0.5; self.X = 0.15; self.hits = 0
    def hit(self):
        self.hits += 1
        self.X = min(1.0, self.X + 0.15 * self.hits)
        self.S = min(1.0, self.S + 0.25)
    def route(self):
        if self.hits >= 3 and self.X >= 0.9:
            return "cheap"      # veto: instant skip
        if self.hits >= 1:
            return "medium"     # known dead once/twice: skip deep check but re-verify cheap root residue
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

class VerifiedCache:
    """StampedDictionary-like cache of verified / known entries."""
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
    blocks = rng.integers(0, 10**6, size=nb, dtype=np.int64)
    lead_digits = digits - 6 * (nb - 1)
    lo = 10 ** (lead_digits - 1)
    blocks[-1] = rng.integers(lo, 10 ** lead_digits)
    blocks[0] = (blocks[0] // 10) * 10 + rng.choice([1, 3, 7, 9])
    return blocks

def blocks_to_str_prefix(blocks, k=12):
    # never materialise the full giant number: only the top and bottom few blocks
    top = str(int(blocks[-1])) + "".join(f"{int(b):06d}" for b in blocks[-2:-4:-1])
    bot = "".join(f"{int(b):06d}" for b in blocks[2::-1])
    return top[:k] + "..." + bot[-k:]

class NestTree:
    """Nested base-10^6 block tree with cached subtree residues mod each filter prime.
    Level 0 = 6-digit blocks; each higher level groups FANOUT children."""
    FANOUT = 32
    def __init__(self, blocks, primes):
        self.blocks = blocks.copy()
        self.primes = primes
        self.nb = len(blocks)
        idx = np.arange(self.nb)
        # weights w_i = (10^6)^i mod p
        self.w = np.zeros((len(primes), self.nb), dtype=np.int64)
        for j, p in enumerate(primes):
            base = pow(10**6, 1, p)
            w = 1
            for i in range(self.nb):
                self.w[j, i] = w
                w = w * base % p
        # build levels: list of arrays (P, nodes)
        self.levels = []
        leaf = (self.blocks[None, :] % np.array(primes)[:, None])
        self.levels.append(leaf)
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
        """Parent contribution = sum of child contributions (children already carry their place weight)."""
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
        self.levels[0] = (self.blocks[None, :] % P) * self.w % P
        self.full_ops = 0
        for L in range(1, len(self.levels)):
            self.full_ops += self._combine(L)
    def root(self):
        return self.levels[-1][:, 0].copy()
    def update_block(self, i, newval):
        """Diffusion update: change one leaf block, recompute only the nest path up to the root."""
        P = np.array(self.primes)
        self.blocks[i] = newval
        self.levels[0][:, i] = (newval % P) * self.w[:, i] % P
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
        """Full recompute from leaves (no nest caching), for cost comparison / verification."""
        P = np.array(self.primes)[:, None]
        return ((self.blocks[None, :] % P) * self.w % P).sum(1) % P[:, 0]

def exp6():
    log("\n=== Exp 6: Stensil-guided nested-scale block-residue stress test ===")
    rng = np.random.default_rng(2026)
    scales = [600, 1200, 3000] if SMOKE else [100_000, 1_000_000, 10_000_000]
    rounds = 3 if SMOKE else 8
    per_round = 150 if SMOKE else 1500
    primes = FILTER_PRIMES
    P = np.array(primes)
    bank = BoundaryBank()
    cache = VerifiedCache()
    # save known verified primes (small scale, proven by sieve) into the cache
    small_primes = base_primes(10**6).tolist()
    for p in small_primes:
        cache.stamp(f"prime:{p}", {"kind": "verified_prime_by_sieve", "digits": len(str(p))})
    known_mersenne_exponents = [2, 3, 5, 7, 13, 17, 19, 31, 61, 89, 107, 127, 521, 607, 1279, 2203, 2281, 3217,
                                4253, 4423, 9689, 9941, 11213, 19937, 21701, 23209, 44497, 86243, 110503, 132049,
                                216091, 756839, 859433, 1257787, 1398269, 2976221, 3021377, 6972593, 13466917,
                                20996011, 24036583, 25964951, 30402457, 32582657, 37156667, 42643801, 43112609,
                                57885161, 74207281, 77232917, 82589933, 136279841]
    for e in known_mersenne_exponents:
        cache.stamp(f"mersenne:2^{e}-1", {"kind": "known_mersenne_prime_reference (not recomputed)", "exponent": e,
                                          "digits": int(e * math.log10(2)) + 1})
    out = {"scales": {}, "rounds": rounds, "perturbations_per_round_per_scale": per_round, "filter_primes": primes,
           "device": gpu_name()}
    total_digits_processed = 0
    t_total0 = time.perf_counter()
    plot_data = {}
    for D in scales:
        base_blocks = make_nested_blocks(D, rng)
        tree = NestTree(base_blocks, primes)
        nb = tree.nb
        assert np.array_equal(tree.root(), tree.flat_root()), "nest tree root mismatch"
        # pool of perturbations (nest block index, new value) -> signatures repeat across rounds
        pool_size = per_round  # each round draws per_round perturbations from a pool of 1.5x
        pool_n = int(per_round * 1.5)
        pool_idx = rng.integers(0, nb, size=pool_n)
        pool_val = rng.integers(0, 10**6, size=pool_n)
        # keep leading block length / last digit constraints light: perturbations on non-leading blocks mostly
        pool_idx = np.where(pool_idx == nb - 1, nb - 2 if nb > 1 else 0, pool_idx)
        # GPU weights for batch flat evaluation (reference / baseline)
        if HAVE_TORCH:
            w_t = torch.from_numpy(tree.w).to(DEV)
            P_t = torch.from_numpy(P).to(DEV)
        rounds_rec = []
        survivors_scale = []
        nest_depth = len(tree.levels) - 1
        for rd in range(rounds):
            sel = rng.integers(0, pool_n, size=per_round)
            t_round = time.perf_counter()
            stats = {"known_survivor_cache_hits": 0, "cheap_skips": 0, "medium_checks": 0, "expensive_full": 0, "dead": 0, "survivors": 0,
                     "nest_ops": 0}
            # baseline: full flat recompute of every candidate (GPU if available)
            t0 = time.perf_counter()
            if HAVE_TORCH:
                bt = torch.from_numpy(tree.blocks).to(DEV)
                dead_base = 0
                for s in sel.tolist():
                    i = int(pool_idx[s]); v = int(pool_val[s])
                    old = bt[i].clone()
                    bt[i] = v
                    res = ((bt[None, :] % P_t[:, None]) * w_t % P_t[:, None]).sum(1) % P_t
                    dead_base += int((res == 0).any().item())
                    bt[i] = old
                sync()
            else:
                dead_base = 0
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
                    stats["known_survivor_cache_hits"] = stats.get("known_survivor_cache_hits", 0) + 1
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
                is_dead = bool((res == 0).any())
                if is_dead:
                    dead_guided += 1
                    stats["dead"] += 1
                    bank.record_dead(sig)
                else:
                    stats["survivors"] += 1
                    cache.stamp(sig, {"kind": "giant_prefilter_survivor (NOT proven prime)", "digits": D,
                                      "prefix_suffix": blocks_to_str_prefix(tree.blocks),
                                      "residues": {str(p): int(r) for p, r in zip(primes, res)}})
                    survivors_scale.append(sig)
                tree.update_block(i, old)  # revert (diffusion back to base nest)
            t_guided = time.perf_counter() - t0
            assert np.array_equal(tree.root(), tree.flat_root())
            assert dead_guided == dead_base, f"guided dead count {dead_guided} != baseline {dead_base}"
            total_digits_processed += D * per_round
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
        out["scales"][str(D)] = {"blocks_6digit": int(nb), "nest_levels": nest_depth, "rounds": rounds_rec,
                                 "distinct_survivor_signatures": len(set(survivors_scale))}
        plot_data[D] = rounds_rec
    t_total = time.perf_counter() - t_total0
    vetoed = sum(1 for st in bank.b.values() if st.route() == "cheap")
    avoid = {"description": "Negative boundaries: nesting perturbation signatures verified composite by small-prime block residues. hits>=3 and X>=0.9 => cheap-tier veto.",
             "count": len(bank.b), "vetoed_cheap": vetoed,
             "boundaries": [{"signature": k, "hits": st.hits, "X": round(st.X, 3), "S": round(st.S, 3), "route": st.route()}
                            for k, st in bank.b.items()]}
    verified = {"description": "Verified/known cache: small primes proven by sieve, known Mersenne prime references, and giant nested candidates that survived the block-residue pre-filter (survivors are NOT proven prime).",
                "counts": {}, "entries": []}
    kinds = {}
    for k, e in cache.d.items():
        kinds[e["payload"]["kind"]] = kinds.get(e["payload"]["kind"], 0) + 1
    verified["counts"] = kinds
    verified["entries"] = [{"key": k, "stamps": e["stamps"], **e["payload"]} for k, e in cache.d.items()
                           if not e["payload"]["kind"].startswith("verified_prime_by_sieve")]
    verified["small_verified_primes_count"] = len(small_primes)
    with open(os.path.join(OUT, "avoid_boundaries.json"), "w") as f:
        json.dump(avoid, f, indent=1)
    with open(os.path.join(OUT, "verified_nests.json"), "w") as f:
        json.dump(verified, f, indent=1)
    out["boundaries_total"] = len(bank.b)
    out["boundaries_vetoed_cheap"] = vetoed
    out["verified_cache_counts"] = kinds
    out["total_seconds"] = round(t_total, 3)
    out["overall_guided_digits_per_s_note"] = "see per-round guided_digits_per_s"
    RESULTS["exp6"] = out
    # plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for D, rr in plot_data.items():
        x = [r["round"] for r in rr]
        axes[0].plot(x, [r["skip_rate_pct"] for r in rr], marker="o", label=f"{D:,} digits")
        axes[1].plot(x, [r["speedup_vs_full_flat"] for r in rr], marker="o", label=f"{D:,} digits")
        axes[2].plot(x, [r["guided_digits_per_s"] for r in rr], marker="o", label=f"guided {D:,}d")
    axes[0].set_title("Stensil cheap-tier skip rate per round"); axes[0].set_xlabel("round"); axes[0].set_ylabel("% skipped")
    axes[1].set_title("Speedup: guided nested vs full flat recompute"); axes[1].set_xlabel("round"); axes[1].set_ylabel("x")
    axes[2].set_title("Guided throughput (digits/sec)"); axes[2].set_xlabel("round"); axes[2].set_ylabel("digits/s"); axes[2].set_yscale("log")
    for a in axes:
        a.legend(fontsize=8); a.grid(alpha=0.3)
    fig.suptitle(f"Exp 6 Stensil-guided nested-scale stress test ({gpu_name()}) | boundaries={len(bank.b)}, vetoed={vetoed}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "exp6_stensil_nesting.png"), dpi=110); plt.close()

# ---------------------------------------------------------------- main
def main():
    t0 = time.perf_counter()
    log(f"Device: {gpu_name()} | torch={RESULTS['torch']} | smoke={SMOKE}")
    for fn in (exp1, exp2, exp3, exp4, exp5, exp6):
        try:
            fn()
        except Exception as e:
            import traceback
            RESULTS[fn.__name__ + "_error"] = traceback.format_exc()
            log(f"ERROR in {fn.__name__}: {e}")
            traceback.print_exc()
    RESULTS["total_seconds"] = round(time.perf_counter() - t0, 3)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(RESULTS, f, indent=1, default=str)
    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write("\n".join(LOG) + "\n")
    log(f"\nTotal seconds: {RESULTS['total_seconds']}")
    errs = [k for k in RESULTS if k.endswith("_error")]
    if errs:
        log("ERRORS: " + ", ".join(errs))
        sys.exit(1)

if __name__ == "__main__":
    main()
