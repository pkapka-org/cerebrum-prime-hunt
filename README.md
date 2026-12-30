# Waves of Primes

**Community review:** [Approach](docs/APPROACH.md) · [Project journey](docs/JOURNEY.md) · [Original spreadsheet](source/ray_prime_experiments_sheet.md) ([Excel](source/ray_prime_experiments_sheet.xlsx)) · [Google conversation](source/google_conversation_rehman_hypothesis.pdf) · [Team and credits](CONTRIBUTORS.md) · [How to verify and review](CONTRIBUTING.md) · [Issues](https://github.com/pkapka-org/waves-of-primes/issues) · [Discussions](https://github.com/pkapka-org/waves-of-primes/discussions)

Cerebrum prime experiments by Piyush Kumar (Ray), run on free Kaggle CPU and GPU sessions. The project tests several ways of finding and filtering prime candidates, then proves primality for candidates of the Proth form.

Only numbers that passed a deterministic primality test are listed as proven primes. Surviving a pre-filter does not prove that a number is prime. We make no claim that the proved primes are new discoveries or records.

**Status:** runs continue through January 2, 2027. The [CPU notebook](https://www.kaggle.com/code/pkapkaorg/cerebrum-proth-checkpointed-cpu) and [GPU notebook](https://www.kaggle.com/code/pkapkaorg/cerebrum-proth-checkpointed-gpu) are public; the checkpoint dataset remains private.

**Incremental progress:** [Progress by tier and run](results/PROGRESS.md) shows CPU and GPU results from every collected run, including tiers where no prime has been proven yet, plus any live snapshots (unverified).

## Proven Primes

Each number is **N = k × 2^n + 1**. The full list is also available as [JSON](results/proven_primes.json) and [CSV](results/proven_primes.csv).

<!-- PRIMES START -->
11 Proth primes proven.

| k | n | Witness a | Digits |
| ---: | ---: | ---: | ---: |
| 8349 | 3319 | 5 | 1,004 |
| 13091 | 3319 | 3 | 1,004 |
| 3673 | 8302 | 3 | 2,503 |
| 7931 | 16607 | 3 | 5,004 |
| 1001549 | 16607 | 3 | 5,006 |
| 1008961 | 33216 | 3 | 10,006 |
| 116733 | 66436 | 7 | 20,005 |
| 14421 | 116265 | 5 | 35,004 |
| 1040299 | 166094 | 3 | 50,006 |
| 31243 | 249142 | 3 | 75,004 |
| 1026075 | 249142 | 7 | 75,006 (largest) |
<!-- PRIMES END -->

A separate run rechecked five previously known Mersenne primes with Lucas-Lehmer (exponents 1,279, 4,423, 9,689, 19,937 and 44,497). Those are [listed separately](results/runs/02_known_mersenne_check.json).

## Experiments

The first five experiments come from Piyush Kumar's spreadsheet. The sixth is an additional stress test. A fuller explanation is in [docs/APPROACH.md](docs/APPROACH.md).

1. **Bit-packed 10^k window engine.** Stores primality for numbers ending in 1, 3, 7 and 9 using four bits per decade, and counts primes in ranges and windows.
2. **Decade-type gap and twin-prime hunter.** Compares a full twin-prime scan with one restricted by the residue classes modulo 30.
3. **Common-multiplier polynomial/wave synthesis.** Studies the periodic pattern of residues coprime to a common multiplier (210 and 2310), including its gaps and Fourier transform.
4. **Quadratic horizon stepping, N → N².** Uses the primes already found up to N to sieve primes up to N².
5. **Block-signature pre-filter.** Applies digit-block divisibility rules to 100-digit numbers and checks which rules are sound.
6. **Stensil-guided nested-scale stress test.** Builds a tree of six-digit blocks with cached residues. Cerebrum "Stensils" remember residue signatures that proved composite, a negative-boundary bank routes similar candidates away from expensive checks, and a cache stores previously checked nestings.

## Proof Method

**Fast proof engine & deep sieve (Dec 29 upgrade):** Both kernels now use [PRST](https://github.com/patnashev/prst) v14.0 (GWnum FFT Proth tester, fetched via `scripts/fetch_prst.sh` and supplied through the Kaggle checkpoint dataset) across 4 parallel CPU workers on both the CPU and GPU Kaggle sessions, paired with an exact stride sieve up to 10M–20M primes and expanded frontier tiers (up to 150,000 digits). Any candidate PRST reports as prime is deterministically re-verified with `libgmp` Proth's theorem before it is recorded as proven.

**Proth's theorem.** Let N = k × 2^n + 1, where k is odd and 0 < k < 2^n. If an integer a satisfies

a^((N−1)/2) ≡ −1 (mod N),

then N is prime. The search chooses witnesses whose Jacobi symbol (a/N) is −1. For such a witness, failing the test also proves that N is composite.

Since (N−1)/2 = k × 2^(n−1), the code computes a^k mod N and then squares the result modulo N a total of n−1 times. It saves intermediate values to disk so an unfinished test can resume across Kaggle sessions.

These big-integer calculations run on the CPU through **libgmp via ctypes**. The GPU kernel's Tesla T4 is used for sieving and other pre-filtering experiments, and CPU fallbacks are available. The companion CPU kernel runs four worker processes on a separate range of k. The Lucas-Lehmer test is used separately for Mersenne numbers.

## How to Verify

Verify the first listed prime with plain Python:

```python
k, n, a = 8349, 3319, 5
N = k * 2**n + 1

assert k > 0 and k % 2 == 1 and n >= 1 and k < 2**n
assert pow(a, (N - 1) // 2, N) == N - 1
print("proven prime")
```

To recheck every published prime, using gmpy2, libgmp, or plain Python in that order of preference:

```bash
python3 scripts/update_results.py results --verify-all
```

## Key Findings

- The first run counted exactly **50,847,534 primes up to 10^9**, matching the known value of π(10^9). It also found **440,312 twin-prime pairs (p, p+2) with p+2 ≤ 10^8**, matching the known count.
- The alternating-sum rule for **2-digit blocks modulo 11 is unsound**. Because 100 ≡ 1 (mod 11), the correct rule adds the 2-digit blocks together. Alternating sums of 2-digit blocks can reject numbers that are not divisible by 11.
- Nested pre-filters ran on candidates with up to **150,000,000 digits**. Those survivors are **not proven primes**. Reported speedups compare the guided nested path with recomputing the full flat pre-filter; they do not measure a speedup in proving primality.
- A Lucas-Lehmer probe started on **2^140000041 − 1**, which has **42,144,212 digits**. In the second GPU run, one squaring took about **0.876 seconds**, giving an estimate of about **1,420 days** for a complete proof with CPU libgmp. The next run measured about **0.892 seconds** per squaring (about **1,446 days** remaining). This probe is incomplete and is not a primality result.

## Repository Layout

| Path | Contents |
| --- | --- |
| [source/](source/ray_prime_experiments_sheet.md) | Original spreadsheet and Google Search AI conversation |
| [docs/](docs/APPROACH.md) | Explanation of the approach and timeline of the project |
| [src/prime_experiments_gpu.py](src/prime_experiments_gpu.py) | Initial five experiments and the nested-scale stress test |
| [src/prime_push_beyond_gpu.py](src/prime_push_beyond_gpu.py) | Lucas-Lehmer checks, Proth search, and pre-filters at 10M–50M digits |
| [src/proth_checkpointed_gpu.py](src/proth_checkpointed_gpu.py) | Checkpointed Proth proofs, Lucas-Lehmer probe, and disk-sharded pre-filter |
| [src/proth_checkpointed_cpu.py](src/proth_checkpointed_cpu.py) | Parallel CPU version of the checkpointed Proth search |
| [results/](results/) | Merged proven primes and summaries of the collected runs |
| [results/PROGRESS.md](results/PROGRESS.md) | Incremental CPU and GPU progress by tier and run |
| [scripts/update_results.py](scripts/update_results.py) | Merge and verify new results, then update the table above |

Large checkpoints, pre-filter shards and logs are not included.

## Running the Experiments

These scripts run long computations by default; they are intended for Kaggle. Install the dependencies with:

```bash
python3 -m pip install numpy matplotlib torch
```

Torch and CUDA are optional. The checkpointed proof scripts use system libgmp when available. For a small local check:

```bash
PRIME_SMOKE=1 python3 src/prime_experiments_gpu.py
PRIME_SMOKE=1 python3 src/prime_push_beyond_gpu.py
SMOKE_TEST=1 python3 src/proth_checkpointed_gpu.py
SMOKE_TEST=1 python3 src/proth_checkpointed_cpu.py
```

To run without shortening the computation, omit the smoke-test variable. The checkpointed scripts look for previous checkpoints under `/kaggle/input`; see the header of each script for its settings.

See [CONTRIBUTING.md](CONTRIBUTING.md) for test commands and review topics.

## Updating Results

To publish incremental progress, including runs without new primes, run:

```bash
python3 scripts/update_progress.py /path/to/collected-outputs --live
```

This backfills compact summaries in results/runs and updates [incremental progress](results/PROGRESS.md). It does not commit or push.


```bash
python3 scripts/update_results.py /path/to/dataset
```

The updater reads `proven_primes*.json` from the given folder, keeps previously published primes, removes duplicates by (k, n), verifies new entries, and regenerates the section between the `PRIMES START` and `PRIMES END` markers. It fails without changing the published results if verification fails. It does not commit or push.

## Team and credits

- **Piyush Kumar (Ray, [@pkapka-org](https://github.com/pkapka-org))** contributed the ideas and direction: the original experiments, the wave and nesting ideas, Cerebrum and its Stensils.
- **Google Search AI Mode** helped refine those ideas in the [December 27 conversation](source/google_conversation_rehman_hypothesis.pdf).
- **Soham, Ray's assistant on Grok Bot**, wrote and ran the Kaggle kernels, verified and audited the results, and maintains this repository.
- The project uses [Kaggle](https://www.kaggle.com/), [GNU GMP](https://gmplib.org/), [PRST](https://github.com/patnashev/prst) by Pavel Atnashev with [GWnum](https://www.mersenne.org/download/) by George Woltman, [NumPy](https://numpy.org/), [PyTorch](https://pytorch.org/), [matplotlib](https://matplotlib.org/) and [GitHub](https://github.com/).

Full credits, links and third-party licenses are in [CONTRIBUTORS.md](CONTRIBUTORS.md).

## License

[MIT](LICENSE), copyright 2026 Piyush Kumar. Third-party tools are not included and remain under their own licenses.
