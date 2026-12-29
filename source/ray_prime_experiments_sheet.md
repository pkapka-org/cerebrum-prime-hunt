# Piyush Kumar's prime experiments sheet

Readable copy of [ray_prime_experiments_sheet.xlsx](ray_prime_experiments_sheet.xlsx), the original single worksheet ("Untitled"). The text below is reproduced as written. The performance figures in the third column were expectations from the planning stage; measured results are in [the approach document](../docs/APPROACH.md) and [the first run](../results/runs/01_initial_experiments.json).

This table comes from the end of the [Google Search AI conversation](google_conversation_rehman_hypothesis.pdf) of December 27, 2026.

| Idea / Experiment | What It Tests | Why It Is Worth Trying |
| --- | --- | --- |
| 1. Bit-Packed $10^k$ Window Engine | Replace Python dictionaries with bit-arrays (bytearray or numpy) representing only {1, 3, 7, 9} slots (4 bits per decade). | Cuts memory usage by ~16x and speeds up your $10^k$ window leaps by 20x–50x, letting a standard laptop sweep past 10¹²–10¹⁴. |
| 2. Decade-Type Gap & Twin-Prime Hunter | Restrict searches exclusively to Type B decades (30k+10) and the {1, 3} / {7, 9} slots of Type A/C decades, where twin primes (p, p+2) are forced to live. | Eliminates over 70% of the search space immediately when hunting twin primes or measuring local prime clustering. |
| 3. Common-Multiplier Polynomial / Wave Synthesis | Build a single composite periodic signal $S_k(x)$ for M = 210 or M = 2310 and analyze the Fourier spectrum of its surviving gaps. | Lets you visually and numerically study how gap symmetry (palindromic spacing) behaves before larger prime "ghosts" (p²) enter the window. |
| 4. Quadratic Horizon Stepping (N → N²) | Write a recursive bootstrapper that starts with primes ≤ 10, generates primes ≤ 10², then 10⁴, then 10⁸ in four automated leaps. | Proves out your "expanding universe" model in code—demonstrating minimal seed data generating massive verified prime tables. |
| 5. Block-Signature Pre-Filter for Large Numbers | Test how many random 100-digit odd numbers get rejected by a single pass of your 100s / 1,000s / 1,000,000s block-sum rules before running a probabilistic primality test (like Miller–Rabin). | Mirrors real-world cryptographic prime generation, which uses small-prime wheel/block filters to discard ~80% of random candidates before running expensive math. |

## Other source material

- [google_conversation_rehman_hypothesis.pdf](google_conversation_rehman_hypothesis.pdf): the 36-page Firefox print of Piyush Kumar's Google Search AI Mode conversation, titled "rehman hypothesis proved ?", printed December 27, 2026 at 08:54 IST. This copy was compressed with Ghostscript; all 36 pages are retained.
- The printed pages cut off some text, and many formulas did not render in the original print. Page 35 ends with a failed response ("Something went wrong and an AI response wasn't generated"), and page 36 is otherwise empty.
- The conversation is an exploratory discussion, not proof that any candidate in this repository is prime. One proposed rule in that discussion, alternating sums of 2-digit blocks modulo 11, was later found to be unsound. See [the approach document](../docs/APPROACH.md#negative-findings-and-limitations).
