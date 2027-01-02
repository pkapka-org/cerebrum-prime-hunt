# Incremental progress

This page records progress from every collected checkpointed run, including runs that found no new prime.

Only the numbers in [proven primes](proven_primes.json) are listed as proven primes. Sieve survivors, timed-out tests, unfinished tests and candidates awaiting independent verification are **unproven**.

## Totals

- **11** deterministically proven Proth primes are published.
- **22,118** primality tests completed: **22,102** composite and **11** published proven primes.
- Of these, **21,389** tests completed in 15 checkpointed runs, and **729** in the earlier [push-beyond run](runs/02_push_beyond.json).
- Checkpointed runs recorded **20** test timeouts and used **87h 07m 18s** of combined CPU-session and GPU-session time.
- **5** collected test results are unproven.

Live snapshots are excluded from these totals. The GPU kernel searches k below 1,000,001; the CPU kernel searches k from 1,000,001 upward.

## Progress by tier

A tier is named by its approximate number of decimal digits. The search stops a tier after finding a prime and can skip a tier solved by the other kernel. It does not enumerate every prime in a tier.

Filter counts are the latest cumulative counts for each kernel and tier. "Filtered out" includes the Stensil filter and the sieve, including later re-sieving.

### CPU

Latest collected run: [CPU 7](runs/17_checkpointed_cpu_2027-01-02_v7.json).

| Tier (digits) | Status | Tests completed | Composite | Proven by this kernel | Timeouts | Candidates filtered | Filtered out |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,500 | Proven prime found (2,503 digits) | 0 | 0 | 0 | 0 | 0 | — |
| 5,000 | Proven prime found (5,004, 5,006 digits) | 90 | 89 | 1 | 0 | 200,000 | 90.11% |
| 10,000 | Proven prime found (10,006 digits) | 435 | 434 | 1 | 0 | 200,000 | 90.07% |
| 20,000 | Proven prime found (20,005 digits) | 1,746 | 1,746 | 0 | 0 | 200,000 | 90.09% |
| 35,000 | Proven prime found (35,004 digits) | 449 | 449 | 0 | 0 | 200,000 | 90.04% |
| 50,000 | Proven prime found (50,006 digits) | 1,435 | 1,434 | 1 | 0 | 200,000 | 93.05% |
| 75,000 | Proven prime found (75,004, 75,006 digits) | 899 | 898 | 1 | 0 | 200,000 | 93.28% |
| 100,000 | Still searching; no proven prime yet; see live snapshot | 3,432 | 3,432 | 0 | 0 | 200,000 | 93.34% |
| 150,000 | Still searching; no proven prime yet; see live snapshot | 1,104 | 1,104 | 0 | 16 | 200,000 | 93.37% |
| **Total** | | **9,590** | **9,586** | **4** | **16** | **1,600,000** | **91.67%** |

### GPU

Latest collected run: [GPU 8](runs/13_checkpointed_gpu_2026-12-30_v8.json).

| Tier (digits) | Status | Tests completed | Composite | Proven by this kernel | Timeouts | Candidates filtered | Filtered out |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,500 | Proven prime found (2,503 digits) | 184 | 183 | 1 | 0 | 200,000 | 90.10% |
| 5,000 | Proven prime found (5,004, 5,006 digits) | 389 | 388 | 1 | 0 | 200,000 | 90.12% |
| 10,000 | Proven prime found (10,006 digits) | 1,328 | 1,328 | 0 | 0 | 200,000 | 90.11% |
| 20,000 | Proven prime found (20,005 digits) | 4,187 | 4,186 | 1 | 0 | 200,000 | 92.96% |
| 35,000 | Proven prime found (35,004 digits) | 530 | 529 | 1 | 0 | 200,000 | 93.04% |
| 50,000 | Proven prime found (50,006 digits) | 3,910 | 3,910 | 0 | 0 | 200,000 | 93.06% |
| 75,000 | Proven prime found (75,004, 75,006 digits) | 1,047 | 1,046 | 1 | 0 | 200,000 | 93.30% |
| 100,000 | Still searching; no proven prime yet | 224 | 224 | 0 | 4 | 200,000 | 93.33% |
| 150,000 | No collected test yet; no proven prime | 0 | 0 | 0 | 0 | 0 | — |
| **Total** | | **11,799** | **11,794** | **5** | **4** | **1,600,000** | **92.00%** |

## Live snapshots — unverified

These snapshots are read from Kaggle logs. They are excluded from the collected totals and the published proven-prime list. A snapshot may be retained if a later capture fails or until a finished run is collected. Composite progress is logged periodically, so additional composite counts are lower bounds.

### CPU live status

**CPU 8: running. Live data below is unverified.**

| Tier (digits) | Cumulative composite count reported | Additional composites since previous run (at least) | Logged timeouts | Live prime candidates (unproven) |
| ---: | ---: | ---: | ---: | --- |
| 100,000 | 4,200 | 768 | 0 | — |
| 150,000 | 1,400 | 296 | 0 | — |

### GPU live status

Queued on Kaggle; no live progress captured.

## Collected runs

| Run | Tests completed | Composite | Proven | Unproven test results | Timeouts | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Earlier push-beyond run](runs/02_push_beyond.json) | 729 | 722 | 2 | 5 | not recorded | 20m 01s |
| [GPU 1](runs/03_checkpointed_gpu_v1.json) | 577 | 576 | 1 | 0 | 0 | 29m 00s |
| [GPU 2](runs/04_checkpointed_gpu_v2.json) | 594 | 593 | 1 | 0 | 0 | 2h 43m 15s |
| [GPU 3](runs/05_checkpointed_gpu_2026-12-29.json) | 525 | 525 | 0 | 0 | 0 | 2h 42m 58s |
| [CPU 1](runs/06_checkpointed_cpu_2026-12-29.json) | 1,138 | 1,136 | 2 | 0 | 0 | 6h 28m 15s |
| [GPU 4](runs/07_checkpointed_gpu_2026-12-29.json) | 514 | 514 | 0 | 0 | 0 | 2h 43m 17s |
| [GPU 5](runs/08_checkpointed_gpu_2026-12-29.json) | 115 | 115 | 0 | 0 | 0 | 2h 42m 29s |
| [CPU 2](runs/09_checkpointed_cpu_2026-12-29.json) | 620 | 620 | 0 | 0 | 0 | 6h 04m 56s |
| [GPU 6](runs/10_checkpointed_gpu_2026-12-29.json) | 111 | 111 | 0 | 0 | 0 | 2h 43m 22s |
| [GPU 7](runs/11_checkpointed_gpu_2026-12-29.json) | 6,877 | 6,875 | 2 | 0 | 0 | 2h 56m 51s |
| [CPU 3](runs/12_checkpointed_cpu_2026-12-30.json) | 1,134 | 1,134 | 0 | 0 | 0 | 10h 55m 15s |
| [GPU 8](runs/13_checkpointed_gpu_2026-12-30_v8.json) | 2,486 | 2,485 | 1 | 0 | 4 | 2h 57m 16s |
| [CPU 4](runs/14_checkpointed_cpu_2026-12-30_v4.json) | 3,034 | 3,032 | 2 | 0 | 4 | 10h 55m 00s |
| [CPU 5](runs/15_checkpointed_cpu_2026-12-31_v5.json) | 1,076 | 1,076 | 0 | 0 | 4 | 10h 55m 00s |
| [CPU 6](runs/16_checkpointed_cpu_2027-01-01_v6.json) | 1,388 | 1,388 | 0 | 0 | 4 | 10h 55m 23s |
| [CPU 7](runs/17_checkpointed_cpu_2027-01-02_v7.json) | 1,200 | 1,200 | 0 | 0 | 4 | 10h 55m 00s |

### Collected runs by tier

Each row shows one run's completed tests at that tier. The filter percentage is cumulative at the end of that run.

<details>
<summary>GPU 1 — 577 tests completed, 0 timeouts</summary>

| Tier (digits) | Tests completed | Composite | Proven | Unproven test results | Timeouts | Filtered out |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,500 | 184 | 183 | 1 | 0 | 0 | 90.10% |
| 5,000 | 317 | 317 | 0 | 0 | 0 | 90.12% |
| 10,000 | 61 | 61 | 0 | 0 | 0 | 90.11% |
| 20,000 | 11 | 11 | 0 | 0 | 0 | 90.07% |
| 35,000 | 3 | 3 | 0 | 0 | 0 | 90.10% |
| 50,000 | 1 | 1 | 0 | 0 | 0 | 90.06% |

</details>

<details>
<summary>GPU 2 — 594 tests completed, 0 timeouts</summary>

| Tier (digits) | Tests completed | Composite | Proven | Unproven test results | Timeouts | Filtered out |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5,000 | 72 | 71 | 1 | 0 | 0 | 90.12% |
| 10,000 | 426 | 426 | 0 | 0 | 0 | 90.11% |
| 20,000 | 79 | 79 | 0 | 0 | 0 | 90.07% |
| 35,000 | 12 | 12 | 0 | 0 | 0 | 90.10% |
| 50,000 | 5 | 5 | 0 | 0 | 0 | 90.06% |

</details>

<details>
<summary>GPU 3 — 525 tests completed, 0 timeouts</summary>

| Tier (digits) | Tests completed | Composite | Proven | Unproven test results | Timeouts | Filtered out |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 425 | 425 | 0 | 0 | 0 | 90.11% |
| 20,000 | 80 | 80 | 0 | 0 | 0 | 90.07% |
| 35,000 | 14 | 14 | 0 | 0 | 0 | 90.10% |
| 50,000 | 6 | 6 | 0 | 0 | 0 | 90.06% |

</details>

<details>
<summary>CPU 1 — 1,138 tests completed, 0 timeouts</summary>

| Tier (digits) | Tests completed | Composite | Proven | Unproven test results | Timeouts | Filtered out |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5,000 | 90 | 89 | 1 | 0 | 0 | 90.11% |
| 10,000 | 435 | 434 | 1 | 0 | 0 | 90.07% |
| 20,000 | 448 | 448 | 0 | 0 | 0 | 90.09% |
| 35,000 | 113 | 113 | 0 | 0 | 0 | 90.04% |
| 50,000 | 52 | 52 | 0 | 0 | 0 | 90.13% |

</details>

<details>
<summary>GPU 4 — 514 tests completed, 0 timeouts</summary>

| Tier (digits) | Tests completed | Composite | Proven | Unproven test results | Timeouts | Filtered out |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 416 | 416 | 0 | 0 | 0 | 90.11% |
| 20,000 | 79 | 79 | 0 | 0 | 0 | 90.07% |
| 35,000 | 13 | 13 | 0 | 0 | 0 | 90.10% |
| 50,000 | 6 | 6 | 0 | 0 | 0 | 90.06% |

</details>

<details>
<summary>GPU 5 — 115 tests completed, 0 timeouts</summary>

| Tier (digits) | Tests completed | Composite | Proven | Unproven test results | Timeouts | Filtered out |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20,000 | 82 | 82 | 0 | 0 | 0 | 90.07% |
| 35,000 | 23 | 23 | 0 | 0 | 0 | 90.10% |
| 50,000 | 10 | 10 | 0 | 0 | 0 | 90.06% |

</details>

<details>
<summary>CPU 2 — 620 tests completed, 0 timeouts</summary>

| Tier (digits) | Tests completed | Composite | Proven | Unproven test results | Timeouts | Filtered out |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20,000 | 452 | 452 | 0 | 0 | 0 | 90.09% |
| 35,000 | 116 | 116 | 0 | 0 | 0 | 90.04% |
| 50,000 | 52 | 52 | 0 | 0 | 0 | 90.13% |

</details>

<details>
<summary>GPU 6 — 111 tests completed, 0 timeouts</summary>

| Tier (digits) | Tests completed | Composite | Proven | Unproven test results | Timeouts | Filtered out |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20,000 | 78 | 78 | 0 | 0 | 0 | 90.07% |
| 35,000 | 23 | 23 | 0 | 0 | 0 | 90.10% |
| 50,000 | 10 | 10 | 0 | 0 | 0 | 90.06% |

</details>

<details>
<summary>GPU 7 — 6,877 tests completed, 0 timeouts</summary>

| Tier (digits) | Tests completed | Composite | Proven | Unproven test results | Timeouts | Filtered out |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20,000 | 3,778 | 3,777 | 1 | 0 | 0 | 92.96% |
| 35,000 | 442 | 441 | 1 | 0 | 0 | 93.04% |
| 50,000 | 1,985 | 1,985 | 0 | 0 | 0 | 93.06% |
| 75,000 | 672 | 672 | 0 | 0 | 0 | 93.30% |

</details>

<details>
<summary>CPU 3 — 1,134 tests completed, 0 timeouts</summary>

| Tier (digits) | Tests completed | Composite | Proven | Unproven test results | Timeouts | Filtered out |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20,000 | 846 | 846 | 0 | 0 | 0 | 90.09% |
| 35,000 | 220 | 220 | 0 | 0 | 0 | 90.04% |
| 50,000 | 68 | 68 | 0 | 0 | 0 | 90.13% |

</details>

<details>
<summary>GPU 8 — 2,486 tests completed, 4 timeouts</summary>

| Tier (digits) | Tests completed | Composite | Proven | Unproven test results | Timeouts | Filtered out |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50,000 | 1,887 | 1,887 | 0 | 0 | 0 | 93.06% |
| 75,000 | 375 | 374 | 1 | 0 | 0 | 93.30% |
| 100,000 | 224 | 224 | 0 | 0 | 4 | 93.33% |

</details>

<details>
<summary>CPU 4 — 3,034 tests completed, 4 timeouts</summary>

| Tier (digits) | Tests completed | Composite | Proven | Unproven test results | Timeouts | Filtered out |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50,000 | 1,263 | 1,262 | 1 | 0 | 0 | 93.05% |
| 75,000 | 899 | 898 | 1 | 0 | 0 | 93.28% |
| 100,000 | 708 | 708 | 0 | 0 | 0 | 93.34% |
| 150,000 | 164 | 164 | 0 | 0 | 4 | 93.37% |

</details>

<details>
<summary>CPU 5 — 1,076 tests completed, 4 timeouts</summary>

| Tier (digits) | Tests completed | Composite | Proven | Unproven test results | Timeouts | Filtered out |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100,000 | 800 | 800 | 0 | 0 | 0 | 93.34% |
| 150,000 | 276 | 276 | 0 | 0 | 4 | 93.37% |

</details>

<details>
<summary>CPU 6 — 1,388 tests completed, 4 timeouts</summary>

| Tier (digits) | Tests completed | Composite | Proven | Unproven test results | Timeouts | Filtered out |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100,000 | 1,032 | 1,032 | 0 | 0 | 0 | 93.34% |
| 150,000 | 356 | 356 | 0 | 0 | 4 | 93.37% |

</details>

<details>
<summary>CPU 7 — 1,200 tests completed, 4 timeouts</summary>

| Tier (digits) | Tests completed | Composite | Proven | Unproven test results | Timeouts | Filtered out |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100,000 | 892 | 892 | 0 | 0 | 0 | 93.34% |
| 150,000 | 308 | 308 | 0 | 0 | 4 | 93.37% |

</details>

## Milestone history

- Initial experiments and the nested-scale stress test were run ([results](runs/01_initial_experiments.json)).
- [Earlier push-beyond run](runs/02_push_beyond.json): proved 2 primes with **1,004, 1,004 digits**; new largest size.
- [GPU 1](runs/03_checkpointed_gpu_v1.json): proved 1 prime with **2,503 digits**; new largest size.
- [GPU 2](runs/04_checkpointed_gpu_v2.json): proved 1 prime with **5,004 digits**; new largest size.
- [CPU 1](runs/06_checkpointed_cpu_2026-12-29.json): proved 2 primes with **5,006, 10,006 digits**; new largest size.
- [GPU 7](runs/11_checkpointed_gpu_2026-12-29.json): proved 2 primes with **20,005, 35,004 digits**; new largest size.
- [GPU 8](runs/13_checkpointed_gpu_2026-12-30_v8.json): proved 1 prime with **75,004 digits**; new largest size.
- [CPU 4](runs/14_checkpointed_cpu_2026-12-30_v4.json): proved 2 primes with **50,006, 75,006 digits**; new largest size.
- 100,000-digit tier: 3,656 collected primality tests completed; no proven prime yet.
- 150,000-digit tier: 1,104 collected primality tests completed; no proven prime yet.

## Other experiments

- Lucas-Lehmer probe of 2<sup>140,000,041</sup> − 1: 3,648 of 140,000,039 iterations recorded in [GPU 8](runs/13_checkpointed_gpu_2026-12-30_v8.json). This progress record is not a primality result.
- Nested pre-filter at 100,000,000 digits in [GPU 8](runs/13_checkpointed_gpu_2026-12-30_v8.json): 137 survivors in the last recorded round. These survivors are **unproven**.

## Updating this page

```bash
python3 scripts/update_progress.py --live
```

Optionally pass folders containing collected output directories. By default, the script looks in a sibling prime-experiments folder. It uses only the Python standard library, keeps existing run paths, and writes files only when their contents change. It does not commit or push. Omit the live option to rebuild from saved data while retaining the previous live snapshot.
