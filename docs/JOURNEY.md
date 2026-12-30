# Project journey: December 27–30, 2026

Times are India Standard Time (IST). The run summaries for every collected experiment are in [results/runs/](../results/runs/). All collected runs listed below recorded no errors.

## Every collected run

| Date | Run and data | Duration | Result |
| --- | --- | ---: | --- |
| Dec 28 | [Initial experiments](../results/runs/01_initial_experiments.json) | 118.729 s | Ran the five spreadsheet experiments and the nested-scale stress test. |
| Dec 28 | [Push beyond](../results/runs/02_push_beyond.json) | 1,200.73 s | Proved two 1,004-digit primes; rechecked five known Mersenne primes; ran nested pre-filters at 10M, 25M and 50M digits. |
| Dec 28 | [GPU 1](../results/runs/03_checkpointed_gpu_v1.json) | 1,740.23 s | Proved the 2,503-digit prime. 577 tests finished: 1 prime and 576 composite. |
| Dec 28–29 | [GPU 2](../results/runs/04_checkpointed_gpu_v2.json) | 9,795.12 s | Proved the 5,004-digit prime. 594 tests finished: 1 prime and 593 composite. Started the 42M-digit Lucas-Lehmer probe and disk-sharded pre-filters. |
| Dec 29 | [GPU 3](../results/runs/05_checkpointed_gpu_2026-12-29.json) | 9,777.59 s | 525 tests finished, all composite. |
| Dec 28–29 | [CPU 1](../results/runs/06_checkpointed_cpu_2026-12-29.json) | 23,295.01 s | Proved the 5,006-digit and 10,006-digit primes. 1,138 tests finished: 2 prime and 1,136 composite. |
| Dec 29 | [GPU 4](../results/runs/07_checkpointed_gpu_2026-12-29.json) | 9,796.76 s | 514 tests finished, all composite, including the resumed 50,002-digit candidate. |
| Dec 29 | [GPU 5](../results/runs/08_checkpointed_gpu_2026-12-29.json) | 9,748.88 s | 115 tests finished, all composite. First GPU run to skip tiers already solved by the CPU. |
| Dec 29 | [CPU 2](../results/runs/09_checkpointed_cpu_2026-12-29.json) | 21,896.24 s | 620 tests finished; no new primes. |
| Dec 29 | [GPU 6](../results/runs/10_checkpointed_gpu_2026-12-29.json) | 9,801.64 s | 111 tests finished, all composite. Last collected GPU run before the PRST upgrade. |

The duration is the `total_seconds` value in each result file. Counts are the tests finished in that run; some tier statistics inside the same files are cumulative across runs. The five known Mersenne checks from the push-beyond run are also saved in [results/runs/02_known_mersenne_check.json](../results/runs/02_known_mersenne_check.json).

## Proven primes

Each number is k × 2^n + 1.

| First reported | Run | k | n | Witness | Digits |
| --- | --- | ---: | ---: | ---: | ---: |
| Dec 28 | Push beyond | 8,349 | 3,319 | 5 | 1,004 |
| Dec 28 | Push beyond | 13,091 | 3,319 | 3 | 1,004 |
| Dec 28 | GPU 1 | 3,673 | 8,302 | 3 | 2,503 |
| Dec 28–29 | GPU 2 | 7,931 | 16,607 | 3 | 5,004 |
| Dec 29 | CPU 1 | 1,001,549 | 16,607 | 3 | 5,006 |
| Dec 29 | CPU 1 | 1,008,961 | 33,216 | 3 | 10,006 |

## December 27, 2026

- Piyush Kumar discussed the distribution of primes with Google Search AI Mode. The conversation moved from the Riemann hypothesis to his ideas about last-digit filters, growing stencils, layered lookup tables, decade groups, wave superposition and an expanding horizon. It ended with a summary of his framework and a table of five experiments. The 36-page conversation was printed at 08:54 IST. See [the conversation](../source/google_conversation_rehman_hypothesis.pdf) and [the spreadsheet](../source/ray_prime_experiments_sheet.md).

## December 28, 2026

- Soham, Piyush Kumar's assistant on Grok Bot, implemented the five experiments and a sixth nested-scale stress test, and ran them on Kaggle. The first run reproduced the known counts of primes up to 10^9 and twin primes up to 10^8, and showed that the alternating 2-digit rule modulo 11 is unsound.
- The push-beyond run moved to deterministic proofs and found the first two Proth primes, both with 1,004 digits. Its nested pre-filter reached 50,000,000 digits; those survivors were not proven primes.
- The first checkpointed GPU run added saved intermediate proof states and proved a 2,503-digit prime.
- The second checkpointed GPU run gave the proof stage its own time budget, resumed unfinished work, and proved a 5,004-digit prime. It also started the Lucas-Lehmer probe on 2^140000041 − 1 (42,144,212 digits), estimated at about 1,420 days with CPU libgmp, and ran disk-sharded pre-filters at 100 and 150 million digits.
- A separate CPU kernel started searching k ≥ 1,000,001 with four workers.

## December 29, 2026

- **Morning, about 07:00.** CPU run 1 and GPU run 3 were collected. The CPU run had proved primes with 5,006 and 10,006 digits, both independently rechecked with Proth's theorem. GPU run 3 proved no new prime. The checkpoints were uploaded to the Kaggle dataset, and CPU run 2 and GPU run 4 were started with the CPU search reset to revisit unproven tiers.
- **09:06.** This public repository was created with the code and verified results ([6d10f10](https://github.com/pkapka-org/waves-of-primes/commit/6d10f10)).
- **10:02.** GPU run 4 had finished without a new prime and had spent about 38 minutes on 10,000-digit candidates, although the CPU kernel had already proved a 10,006-digit prime. [b22ca78](https://github.com/pkapka-org/waves-of-primes/commit/b22ca78) made the GPU kernel skip tiers already proven by the CPU. GPU run 5 started with that change.
- **13:08.** GPU run 5 was collected at about 13:07: no new primes and no errors. Its results were published in [18a8adb](https://github.com/pkapka-org/waves-of-primes/commit/18a8adb), and GPU run 6 started from the saved checkpoints.
- **13:40.** CPU run 2 was collected: no new primes and no errors. [36401ae](https://github.com/pkapka-org/waves-of-primes/commit/36401ae) changed the CPU kernel to cycle through unsolved tiers until its 11-hour session budget is used, and CPU run 3 started with that change.

### Audit and fixes

At Piyush Kumar's request, the search was audited for false primes and missed primes. **No false prime and no missed prime were found in the tested ranges.**

- At 1,004 digits (k up to 399,999), the sieve rejected 180,068 of 200,000 candidates. Its rejections matched an independent sieve exactly, and every rejected number had a small prime factor. Of the 647 candidates tested in that stretch, both primes were found. The other 175 of the 177 primes in the full range were beyond where that run stopped.
- All **660** results recorded as composite at the 2,500- and 5,000-digit sizes were recomputed from scratch, and all were composite.
- All **28** saved mid-proof checkpoints matched a fresh calculation exactly.
- A brute-force test checked every valid odd k < 2^n for **n = 1 through 16** (65,535 numbers) with the proof and sieve code of all three kernels, against a separate primality check, with zero disagreements.

The search still does not enumerate every prime: it stops a tier after finding a prime and skips tiers already solved by the other kernel.

The audit also found three minor bugs, fixed at 16:26 in [47af25b](https://github.com/pkapka-org/waves-of-primes/commit/47af25b):

1. The GPU kernel could pass k = 1,000,001 and duplicate work in the CPU kernel's range. It now stops before that boundary.
2. The older push-beyond kernel hung forever when given a perfect square.
3. That older kernel chose the "largest" prime by digit count, which could mislabel primes of equal length. It now compares exact values.

None of these bugs could have produced a false prime or caused a prime to be rejected. The commit added 15 regression tests.

### PRST upgrade

- **17:09–17:10.** GPU run 6 was collected with 111 composite results, no new primes and no errors. [d00ae1f](https://github.com/pkapka-org/waves-of-primes/commit/d00ae1f) added PRST v14.0 as a faster proof engine, with every PRST prime rechecked by GMP. It also added four parallel proof workers to the GPU session, the deeper stride sieve, and tiers at 75,000, 100,000 and 150,000 digits. The test suite grew to 21 tests, all passing at that commit.
- In benchmarks, PRST was about **10–16× faster than GMP at 10,000 digits** and about **30–58× faster at 50,000 digits**.
- The PRST binary was added to the private Kaggle checkpoint dataset, and upgraded GPU run 7 was launched. The CPU kernel was scheduled to receive the same upgrade at its next relaunch.

## December 30, 2026

- At Piyush Kumar's request, the repository was prepared for community review: the original spreadsheet and Google conversation were added under [source/](../source/), along with the [approach](APPROACH.md), this timeline, [credits](../CONTRIBUTORS.md) and [review instructions](../CONTRIBUTING.md).
- Runs are planned to continue through January 2, 2027. Newly proven primes are added to the [README](../README.md) after independent verification.
- While the day's Kaggle runs were still in progress, the CPU run proved a 50,006-digit prime (k = 1040299, n = 166094, a = 3), and the GPU run proved a 75,004-digit prime (k = 31243, n = 249142, a = 3). Both passed GMP verification on Kaggle and a separate PRST check before publication.
- On December 30, 2026, CPU kernel version 4 proved a 75,006-digit prime (k = 1026075, n = 249142, a = 7). It passed PRST and GMP verification on Kaggle and a separate PRST check before publication.
