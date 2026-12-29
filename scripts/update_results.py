#!/usr/bin/env python3
"""Merge, verify and publish Proth prime results to this repository.

Usage:
    python3 scripts/update_results.py [DATASET_DIR]
    python3 scripts/update_results.py --verify-all

Reads proven_primes*.json directly inside DATASET_DIR. Previously published
primes are kept. Only new (k, n) pairs are verified unless --verify-all is set.
If any verification fails, the script exits with an error and writes nothing.
This script does not commit or push.
"""
import argparse
import ctypes
import ctypes.util
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = Path("/workspace/prime-experiments/proth_checkpointed/dataset")
START = "<!-- PRIMES START -->"
END = "<!-- PRIMES END -->"

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)


class GMP:
    def __init__(self):
        lib = None
        names = [ctypes.util.find_library("gmp"), "libgmp.so.10", "libgmp.so",
                 "libgmp.dylib", "gmp.dll", "libgmp-10.dll"]
        for name in names:
            if not name:
                continue
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError("libgmp not found")

        class mpz(ctypes.Structure):
            _fields_ = [("_mp_alloc", ctypes.c_int), ("_mp_size", ctypes.c_int),
                        ("_mp_d", ctypes.c_void_p)]

        self.mpz = mpz
        P = ctypes.POINTER(mpz)
        pre = "__gmpz_" if hasattr(lib, "__gmpz_init") else "mpz_"

        def f(name, args, res=None):
            fn = getattr(lib, pre + name)
            fn.argtypes = args
            if res is not None:
                fn.restype = res
            return fn

        self.init = f("init", [P])
        self.clear = f("clear", [P])
        self.imp = f("import", [P, ctypes.c_size_t, ctypes.c_int, ctypes.c_size_t,
                               ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p])
        self.exp = f("export", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                               ctypes.c_int, ctypes.c_size_t, ctypes.c_int,
                               ctypes.c_size_t, P])
        self.sizeinbase = f("sizeinbase", [P, ctypes.c_int], ctypes.c_size_t)
        self.powm = f("powm", [P, P, P, P])
        self.get_str = f("get_str", [ctypes.c_char_p, ctypes.c_int, P], ctypes.c_void_p)

    def z(self, x=0):
        z = self.mpz()
        self.init(ctypes.byref(z))
        if x:
            b = x.to_bytes((x.bit_length() + 7) // 8, "little")
            buf = (ctypes.c_ubyte * len(b)).from_buffer_copy(b)
            self.imp(ctypes.byref(z), len(b), -1, 1, 0, 0, buf)
        return z

    def clear_all(self, zs):
        for z in zs:
            self.clear(ctypes.byref(z))

    def powmod(self, a, e, m):
        zs = [self.z(a), self.z(e), self.z(m), self.z()]
        try:
            A, E, M, R = zs
            self.powm(ctypes.byref(R), ctypes.byref(A), ctypes.byref(E), ctypes.byref(M))
            size = (self.sizeinbase(ctypes.byref(R), 2) + 7) // 8
            buf = (ctypes.c_ubyte * max(size, 1))()
            count = ctypes.c_size_t()
            self.exp(buf, ctypes.byref(count), -1, 1, 0, 0, ctypes.byref(R))
            return int.from_bytes(bytes(buf[:count.value]), "little")
        finally:
            self.clear_all(zs)

    def decimal(self, x):
        z = self.z(x)
        try:
            buf = ctypes.create_string_buffer(self.sizeinbase(ctypes.byref(z), 10) + 3)
            self.get_str(buf, 10, ctypes.byref(z))
            return buf.value.decode()
        finally:
            self.clear_all([z])


GMPY2 = None
try:
    import gmpy2 as GMPY2
except ImportError:
    pass

if GMPY2 is not None:
    BACKEND = "gmpy2"
    def powmod(a, e, m):
        return int(GMPY2.powmod(a, e, m))
    def decimal(x):
        return GMPY2.mpz(x).digits()
else:
    try:
        _gmp = GMP()
    except RuntimeError:
        _gmp = None
    if _gmp is not None:
        BACKEND = "libgmp via ctypes"
        powmod = _gmp.powmod
        decimal = _gmp.decimal
    else:
        BACKEND = "Python pow"
        powmod = pow
        decimal = str


def integer(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        s = value.strip()
        digits = s[1:] if s.startswith("-") else s
        if digits and digits.isascii() and digits.isdigit():
            return int(s)
    raise ValueError(f"{name} must be an integer")


def key_of(record):
    if not isinstance(record, dict):
        raise ValueError("prime record must be a JSON object")
    if "k" not in record or "n" not in record:
        raise ValueError("prime record is missing k or n")
    return integer(record["k"], "k"), integer(record["n"], "n")


def read_records(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        records = data
    elif isinstance(data, dict):
        keys = [k for k in ("proth_proven", "proth_proven_cpu", "primes") if k in data]
        if not keys:
            raise ValueError(f"{path}: no recognized list of proven primes")
        records = []
        for k in keys:
            if not isinstance(data[k], list):
                raise ValueError(f"{path}: {k} is not a list")
            records.extend(data[k])
    else:
        raise ValueError(f"{path}: unsupported JSON structure")
    for r in records:
        key_of(r)
    return records


def verify(record):
    k, n = key_of(record)
    witness = record.get("witness_a", record.get("a"))
    a = integer(witness, "witness_a")
    label = str(record.get("label", "")).lower()
    if "composite" in label or "not proven" in label or "not a proven" in label:
        raise ValueError(f"k={k}, n={n}: record is not labelled as a proven prime")
    if k <= 0 or k % 2 == 0 or n < 1 or k >= 1 << n:
        raise ValueError(f"k={k}, n={n}: not a Proth number")
    N = (k << n) + 1
    if N <= 2 or powmod(a % N, (N - 1) // 2, N) != N - 1:
        raise ValueError(f"k={k}, n={n}, a={a}: Proth verification failed")
    s = decimal(N)
    digest = hashlib.sha256(s.encode("ascii")).hexdigest()
    if record.get("digits") is not None and integer(record["digits"], "digits") != len(s):
        raise ValueError(f"k={k}, n={n}: recorded digit count does not match")
    if record.get("decimal") is not None and record["decimal"] != s:
        raise ValueError(f"k={k}, n={n}: recorded decimal value does not match")
    if record.get("decimal_sha256") is not None and record["decimal_sha256"] != digest:
        raise ValueError(f"k={k}, n={n}: recorded SHA-256 does not match")
    # Publish a fixed set of fields so unrelated dataset metadata cannot leak.
    return {
        "k": k,
        "n": n,
        "witness_a": a,
        "digits": len(s),
        "decimal_prefix_suffix": s[:30] + "..." + s[-30:] if len(s) > 63 else s,
        "decimal_sha256": digest,
        "label": "proven prime (Proth's theorem, deterministic)",
    }


def table(primes):
    lines = [
        f"{len(primes)} Proth {'prime' if len(primes) == 1 else 'primes'} proven.",
        "",
        "| k | n | Witness a | Digits |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for i, p in enumerate(primes):
        digits = f"{p['digits']:,}"
        if i == len(primes) - 1 and len(primes) > 1:
            digits += " (largest)"
        lines.append(f"| {p['k']} | {p['n']} | {p['witness_a']} | {digits} |")
    return "\n".join(lines)


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(content)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def update(dataset, repo=ROOT, verify_all=False):
    if not dataset.is_dir():
        raise ValueError(f"dataset folder not found: {dataset}")
    inputs = sorted(p for p in dataset.glob("proven_primes*.json") if p.is_file())
    if not inputs:
        raise ValueError(f"no proven_primes*.json files in {dataset}")

    readme_path = repo / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    if (readme.count(START) != 1 or readme.count(END) != 1
            or readme.index(START) > readme.index(END)):
        raise ValueError("README.md must contain one ordered pair of PRIMES markers")

    out_path = repo / "results" / "proven_primes.json"
    merged = {}
    existing = read_records(out_path) if out_path.exists() else []

    def add(record, source, keep_existing=False):
        key = key_of(record)
        if key in merged:
            return
        if keep_existing and not verify_all:
            merged[key] = record
            return
        t = time.perf_counter()
        try:
            merged[key] = verify(record)
        except (ValueError, OverflowError) as e:
            raise ValueError(f"{source}: {e}") from e
        p = merged[key]
        print(f"verified: k={p['k']} n={p['n']} a={p['witness_a']} "
              f"digits={p['digits']} ({time.perf_counter() - t:.2f} s, {BACKEND})",
              flush=True)

    for r in existing:
        add(r, out_path.name, keep_existing=True)
    before = set(merged)
    for path in inputs:
        for r in read_records(path):
            add(r, path.name)

    primes = sorted(merged.values(),
                    key=lambda p: (p["k"] << p["n"]) + 1)
    largest = primes[-1] if primes else None
    doc = {
        "description": "Numbers deterministically proven prime by Proth's theorem: "
                       "N = k*2^n + 1, k odd, 0 < k < 2^n, and "
                       "a^((N-1)/2) == -1 (mod N).",
        "count": len(primes),
        "largest_proven": ({f: largest[f] for f in ("k", "n", "witness_a", "digits")}
                           if largest else None),
        "proth_proven": primes,
    }
    csv = "k,n,witness_a,digits,decimal_sha256\n" + "".join(
        f"{p['k']},{p['n']},{p['witness_a']},{p['digits']},{p['decimal_sha256']}\n"
        for p in primes)
    start = readme.index(START) + len(START)
    end = readme.index(END)
    new_readme = readme[:start] + "\n" + table(primes) + "\n" + readme[end:]

    output = json.dumps(doc, indent=2) + "\n"
    if len(output.encode("utf-8")) > 5_000_000:
        raise ValueError("merged results exceed 5 MB")
    atomic_write(out_path, output)
    atomic_write(repo / "results" / "proven_primes.csv", csv)
    atomic_write(readme_path, new_readme)
    print(f"Total: {len(primes)}; added: {len(set(merged) - before)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", nargs="?", type=Path, default=DEFAULT_DATASET,
                        help=f"folder containing proven_primes*.json (default: {DEFAULT_DATASET})")
    parser.add_argument("--verify-all", action="store_true",
                        help="also re-verify previously published primes")
    args = parser.parse_args()
    try:
        update(args.dataset, verify_all=args.verify_all)
    except (ValueError, OSError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
