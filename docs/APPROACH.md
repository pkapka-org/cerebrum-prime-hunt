# Approach

This project separates two jobs: **filtering**, which quickly discards numbers that have a small factor, and **proving**, which establishes that a remaining number is prime. A number that survives a pre-filter is **not** thereby a proven prime. See [the original sheet](../source/ray_prime_experiments_sheet.md) for where the first five experiments came from and [the journey](JOURNEY.md) for the order of the runs.

## The five experiments from the spreadsheet

These are implemented in [src/prime_experiments_gpu.py](../src/prime_experiments_gpu.py), with results in [results/runs/01_initial_experiments.json](../results/runs/01_initial_experiments.json).

### 1. Bit-packed 10^k window engine

Every prime greater than 5 ends in 1, 3, 7 or 9. The engine stores one bit for each of those four endings, so ten consecutive integers need only four bits. It uses segmented sieves to count primes up to a limit and inside a window starting at a power of ten.

- At a limit of 10^7, the packed array used **500,001 bytes**, compared with 10,000,001 bytes for a Boolean array (20× less) and 39,579,756 bytes for a Python dictionary of candidates.
- The counts matched known values: π(10^7) = 664,579, π(10^8) = 5,761,455 and **π(10^9) = 50,847,534**.
- The window from 10^10 to 10^10 + 10^8 contained 4,341,930 primes on both CPU and GPU.
- In these sweeps the CPU was faster than the Tesla T4. Counting up to 10^9 took 2.78 s on CPU and 7.077 s on the device.

### 2. Decade-type gap and twin-prime hunter

Group decades by their start modulo 30: Type A starts at 30k, Type B at 30k + 10 and Type C at 30k + 20. For twin primes (p, p + 2) above (5, 7), neither p nor p + 2 can be divisible by 2 or 3. The only possible starting values are therefore 11, 17 and 29 modulo 30. These correspond to Type B slots 1 and 7, and Type C slot 9, whose partner starts the next decade.

The code scanned only those positions and added the small pairs (3, 5) and (5, 7) explicitly. Up to 10^8, the restricted scan and the full scan found exactly the same **440,312 twin-prime pairs** with p + 2 ≤ 10^8, matching the known count. The restricted scan considered 80% fewer starting points than a scan of all odd numbers, but its CPU scan was not faster (0.4446 s versus 0.4264 s).

### 3. Common-multiplier polynomial/wave synthesis

Take the common multiplier M = 210 = 2 × 3 × 5 × 7 or M = 2310 = 2 × 3 × 5 × 7 × 11. Set a signal S(x) to 1 when gcd(x, M) = 1 and to 0 otherwise. This is a periodic wheel: it repeats every M steps and can be viewed as a superposition of the wheels for the individual prime factors.

| M | Surviving residues per period | Next prime p | First new square p² |
| ---: | ---: | ---: | ---: |
| 210 | 48 | 11 | 121 |
| 2310 | 480 | 13 | 169 |

Below p², the surviving numbers, together with the primes dividing M, are exactly the primes. At p² and above, composites that survive the wheel also appear. The gap sequence inside one cycle is palindromic when the gap wrapping into the next cycle is excluded, and is not palindromic when that wrap gap is included. The experiment computes the Fourier transform of the signal and of its gaps. A finite wheel describes only divisibility by the primes in M; the periodic pattern does not give the position of every larger prime.

### 4. Quadratic horizon stepping, N → N²

Every composite number N has a prime factor no larger than its square root. Therefore, knowing all primes up to N is enough to sieve every prime up to N². Starting from the four primes up to 10, the code stepped through 100, 10,000 and 100,000,000.

| Horizon | Prime count | Base primes used |
| ---: | ---: | ---: |
| 10 | 4 | seed |
| 100 | 25 | 4 |
| 10,000 | 1,229 | 25 |
| 100,000,000 | 5,761,455 | 1,229 |

All four counts matched the known values. The output still has to store the generated primes, so the size of the table, rather than the size of the seed, limits further steps.

### 5. Block-signature pre-filter

Split a large decimal number into blocks of digits and combine the blocks by addition or alternating addition. Whether this preserves divisibility depends on the value of the block base modulo the divisor. For example, 1000 ≡ −1 (mod 7), so alternating sums of 3-digit blocks test divisibility by 7.

The run tested 500,000 random 100-digit numbers.

- The combined sound rules rejected **63.018%**, leaving 184,908 survivors.
- On a 3,000-number truth-check sample, the sound filter had no false rejections and missed no divisible numbers.
- On a separate sample of 4,000 numbers, 36 were probable primes under Miller–Rabin, and the sound filter rejected none of them. It saved 63.35% of the Miller–Rabin calls, but total time was essentially unchanged (1.0× speedup).

## Nested scales and Stensils

Experiment 6, and the later push-beyond runs, test whether filtering can be reused across very large numbers.

1. A large decimal number is split into six-digit blocks. These blocks are the leaves of a tree in which each parent groups 32 children. Every node stores the residue of its part of the number modulo each of 12 filter primes: 3, 7, 11, 13, 37, 101, 271, 9901, 9091, 41, 73 and 137. The root stores the residue of the whole number.
2. Changing one block (the "diffusion" step) updates only the path from that block to the root, instead of recomputing the whole number.
3. **Negative boundaries.** When a residue is zero, that filter prime divides the number. A Cerebrum **Stensil** records that signature. Each Stensil counts how often it has seen the signature; after three or more hits, with enough accumulated weight, later matches are rejected immediately. Earlier matches are rechecked at the root.
4. **Cache.** Previously checked nestings that survived are cached, so repeating the same change reuses the earlier result. The cache also holds small primes verified by sieving and known Mersenne primes, kept under separate labels. A cached giant survivor remains labelled as a pre-filter survivor.

For the Proth search, Stensils store composite signatures (p, k mod p, n mod ord_p(2)). A signature is recorded only when p divides k × 2^n + 1, so rejecting the same arithmetic class again does not reject a prime.

The checkpointed GPU kernel moved the largest trees to memory-mapped disk shards. Its parent levels remain in memory.

**What pre-filter survivors mean:** a survivor has no factor among the primes used by that filter. It may still be composite because of a larger factor. Only a deterministic proof makes it a proven prime here.

Reported nested-filter speedups compare the guided path with recomputing the full flat pre-filter. The nested tests repeatedly draw changes from a limited pool, which helps the cache, and some baselines compare a CPU guided path with a GPU baseline. These figures are not speedups in proving primality.

## Deterministic proofs

### Proth's theorem

Most of the search uses **N = k × 2^n + 1**, where k is odd and 0 < k < 2^n. [Proth's theorem](https://en.wikipedia.org/wiki/Proth_prime) says that if there is an integer a with

**a^((N−1)/2) ≡ −1 (mod N)**,

then N is prime.

The code chooses a with Jacobi symbol (a/N) = −1 and gcd(a, N) = 1. For a prime N this condition on a guarantees that the congruence holds. Therefore:

- if the result is −1, N is proven prime;
- if the result is anything else, N is proven composite.

### Checkpointed squaring

(N − 1)/2 = k × 2^(n−1). The GMP proof computes b = a^k mod N and then replaces b with b² mod N, repeating this n − 1 times. It saves k, n, a, the number of completed squarings and the current value of b. A later Kaggle session resumes from that value. At the end of a session, the checkpoints are saved to the Kaggle checkpoint dataset, because Kaggle does not automatically feed one run's output into the next.

### Lucas-Lehmer

For Mersenne numbers 2^p − 1 with prime p, the project uses the Lucas-Lehmer test as a separate check. Five previously known Mersenne primes were rechecked, as well as the composite 2^11 − 1 = 2047 = 23 × 89.

## Sieving Proth candidates

For a fixed n and an odd prime p, N = k × 2^n + 1 is divisible by p exactly when

**k ≡ −(2^n)^(−1) (mod p)**.

The first versions checked these residues in batches, using PyTorch on the Tesla T4 when available and NumPy otherwise. The December 29 upgrade added an exact stride sieve: for each small prime it computes the first rejected k and then marks every subsequent candidate spaced p positions apart in the list of odd k values. It discards a candidate only when p divides N and p < N.

The current sieve limits depend on the target size:

| Target digits | Sieve through primes up to |
| --- | ---: |
| Up to 10,000 | 1,000,000 |
| 20,000–50,000 | 10,000,000 |
| Above 50,000 | 20,000,000 |

In the first push-beyond run, the earlier sieve rejected 180,068 of 200,000 candidates at 1,000 digits (90.034%).

## PRST and the GMP recheck

Since December 29, the kernels can use [PRST](https://github.com/patnashev/prst) v14.0, which uses George Woltman's GWnum FFT library. Up to four worker processes run on each Kaggle session. Compared with the earlier GMP engine, PRST was roughly **10–16× faster at 10,000 digits** and **30–58× faster at 50,000 digits**. A 50,000-digit test took about 220 seconds with GMP and about 4–7 seconds with PRST.

- If PRST reports a prime, the kernel runs a fresh deterministic Proth test with GMP (libgmp 6.3.0 through ctypes on Kaggle). The number is recorded only if GMP agrees; a disagreement is logged as an error.
- If PRST reports a composite, that result is recorded as composite.
- If a PRST test times out or errors, the candidate is returned to the pending list.
- If no PRST binary is available, the kernel uses the checkpointed GMP squaring chain.

Both PRST and GMP run on the CPU. On the GPU session, the Tesla T4 is used for sieving and other filtering work. The PRST binary is not stored in this repository; [scripts/fetch_prst.sh](../scripts/fetch_prst.sh) downloads it from its own release page.

## CPU/GPU split

Both current kernels search odd values of k, divided at **1,000,001**:

- the GPU kernel searches odd k from 1 up to 999,999, that is, **k < 1,000,001**;
- the CPU kernel searches odd **k ≥ 1,000,001**.

Each kernel writes its own checkpoint files. At the start of a run, each reads the other's proven primes and skips tiers that the other has already solved. Before commit [47af25b](https://github.com/pkapka-org/cerebrum-prime-hunt/commit/47af25b), the GPU kernel could generate candidates beyond this boundary.

## Tier ladder

Each tier fixes n so that 2^n has approximately the target number of digits. The current GPU ladder has targets **2,500, 5,000, 10,000, 20,000, 35,000, 50,000, 75,000, 100,000 and 150,000 digits**; the first push-beyond run also covered 1,000 digits. The CPU kernel uses the same ladder starting at 5,000 digits.

After proving at least one prime in a tier, the search climbs to the next tier. If a tier uses up its time budget, the search moves on and keeps its position in k. When a session has remaining time, the CPU kernel cycles through the unsolved tiers again. The goal is to prove some primes at increasing sizes, not to enumerate every prime at any size.

## Negative findings and limitations

**The alternating two-digit rule modulo 11 is unsound.** One variant discussed in the Google conversation takes alternating sums of 2-digit blocks modulo 11. This is wrong because **100 ≡ 1 (mod 11)**: every power of 100 is also 1 modulo 11, so the correct test **adds** the 2-digit blocks. Alternation is valid for single digits, where 10 ≡ −1 (mod 11). For example, split **1021** from the right into the blocks **21** and **10**. The alternating result is 21 − 10 = 11, which is divisible by 11, so the incorrect rule rejects 1021, although 1021 is prime. The correct sum is 21 + 10 = 31, which is not divisible by 11.

In experiment 5, the alternating variant recorded **101 false rejections**: it rejected numbers that were not multiples of 11. The current filters use the correct sum.

**The 42-million-digit Lucas-Lehmer probe is incomplete.** A probe started on 2^140000041 − 1, a number with **42,144,212 digits**. In GPU run 2, one CPU libgmp squaring took about **0.876 seconds**, and a full proof was estimated to take **1,419.57 days (about 1,420 days)**. GPU run 3 measured about 0.892 seconds per squaring, or about 1,446 days. The estimate assumes a constant time per squaring. This probe has not produced a primality result; see [results/lucas_lehmer_probe.json](../results/lucas_lehmer_probe.json).

**Pre-filter survivors at 50, 100 and 150 million digits are not proven primes.**

| Run | Digits | Survivors in each completed round | Storage |
| --- | ---: | --- | --- |
| [Push beyond](../results/runs/02_push_beyond.json) | 50,000,000 | 469, 258 | In-memory tree |
| [Checkpointed GPU run 6](../results/runs/10_checkpointed_gpu_2026-12-29.json) | 100,000,000 | 137, 84, 48 | Disk shards |
| [Checkpointed GPU run 6](../results/runs/10_checkpointed_gpu_2026-12-29.json) | 150,000,000 | 131 | Disk shards |

These runs show that the pre-filter can process numbers longer than the 41,024,320-digit Mersenne prime used as the reference scale. They do not show that any number of that size is prime. The largest proven prime published when this review documentation was added, on December 30, 2026, had 10,006 digits; see the [README](../README.md) for the current list.
