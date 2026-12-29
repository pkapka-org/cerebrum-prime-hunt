# Reviewing and contributing

Reviews of the mathematics, the code and the published results are welcome. Start with [the approach](docs/APPROACH.md) if you want an overview.

## Verify a prime yourself

Every published prime is given by three numbers: **k**, **n** and a witness **a**, listed in [results/proven_primes.csv](results/proven_primes.csv). Put any row into this plain Python 3 script:

```python
import csv

with open("results/proven_primes.csv", newline="") as f:
    for row in csv.DictReader(f):
        k = int(row["k"])
        n = int(row["n"])
        a = int(row["witness_a"])
        N = k * 2**n + 1

        assert k > 0 and k % 2 == 1 and n >= 1 and k < 2**n
        assert 1 < a < N
        assert pow(a, (N - 1) // 2, N) == N - 1
        print(f"{k} * 2^{n} + 1 is prime")
```

Run it from the repository root. By [Proth's theorem](docs/APPROACH.md#proths-theorem), the last equality proves that N is prime. To check a single number, assign its k, n and a directly.

You can also use the repository's verifier, which prefers gmpy2, then libgmp, then plain Python:

```bash
python3 scripts/update_results.py results --verify-all
```

## Run the tests

```bash
python3 -m pip install numpy
python3 -m unittest discover -s tests
```

Install system libgmp (for example, `libgmp-dev` on Debian or Ubuntu) to use the GMP backend. The tests are small and run on a CPU.

## Run a kernel locally

```bash
python3 -m pip install numpy matplotlib torch
```

Torch and CUDA are optional. Use smoke mode first:

```bash
PRIME_SMOKE=1 python3 src/prime_experiments_gpu.py
PRIME_SMOKE=1 python3 src/prime_push_beyond_gpu.py
SMOKE_TEST=1 python3 src/proth_checkpointed_gpu.py
SMOKE_TEST=1 python3 src/proth_checkpointed_cpu.py
```

Smoke mode is for checking that the code runs; its output is not a research result. The initial and push-beyond scripts write to `src/out_local/`, relative to the script. The checkpointed scripts also write to `src/out_local/` by default, or to the directory given by `PROTH_OUT`.

A short, non-smoke checkpointed run can be started with explicit time limits:

```bash
PROTH_OUT=/tmp/prime-run PROTH_CPU_TOTAL_BUDGET_S=600 PROTH_CPU_TIER_BUDGET_S=60 \
  python3 src/proth_checkpointed_cpu.py
```

The CPU kernel subtracts a safety margin of 300 seconds from its total budget. Useful settings:

| Variable | Meaning |
| --- | --- |
| `PROTH_OUT` | Output directory for either checkpointed kernel |
| `PROTH_INPUT` | Directory or directories containing previous checkpoints, separated by the platform path separator |
| `PROTH_TOTAL_BUDGET_S`, `PROTH_CPU_TOTAL_BUDGET_S` | Total time budget for the GPU-version or CPU kernel |
| `PROTH_PRST_BIN` | Path to a PRST binary |
| `PROTH_DISABLE_PRST=1` | Use the GMP proof engine only |

To use PRST on Linux x86-64 with 7-Zip installed:

```bash
bash scripts/fetch_prst.sh /tmp/prst
PROTH_PRST_BIN=/tmp/prst/prst SMOKE_TEST=1 python3 src/proth_checkpointed_cpu.py
```

PRST and GWnum have [their own license terms](CONTRIBUTORS.md#tools-and-infrastructure). Without the smoke-mode variables, the scripts run long computations intended for Kaggle.

## What review is wanted

- **Mathematical correctness:** the Proth and Lucas-Lehmer checks, witness selection, special cases, and the divisibility rules.
- **Sieves:** any case where a sieve or Stensil discards a prime, or where the CPU and GPU ranges overlap.
- **Checkpoint logic:** pausing, saving and resuming proofs without losing, repeating or incorrectly recording candidates.
- **Better candidate choice:** ways to choose k and n, or allocate time across tiers, that find proven primes sooner while preserving deterministic proofs.

## Filing an issue

[Open a GitHub issue](https://github.com/pkapka-org/cerebrum-prime-hunt/issues/new). Please include:

- the file and, if relevant, the result file or commit;
- what you expected and what happened;
- the values of k, n or other inputs, and a command that reproduces the problem.

Use [GitHub Discussions](https://github.com/pkapka-org/cerebrum-prime-hunt/discussions) for general questions and ideas. Pull requests are welcome; add or update tests for changes to the sieves, proofs or checkpoints. Do not include credentials or large checkpoint files.
