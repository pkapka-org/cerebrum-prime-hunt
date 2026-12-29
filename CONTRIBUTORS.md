# Team and credits

This is a team project. As Piyush Kumar put it, the ideas were his, the execution was by Soham, and Google helped refine the ideas.

## Contributors

### Piyush Kumar (Ray), [@pkapka-org](https://github.com/pkapka-org): ideas and direction

- Originated the ideas behind the [five spreadsheet experiments](source/ray_prime_experiments_sheet.md): last-digit and block filters, decade groups, waves, and expanding horizons.
- Proposed the wave and nesting concepts and the Cerebrum **Stensils**, including negative boundaries and caching of previously checked nestings, as part of his **Cerebrum** framework.
- Directed the project to push beyond the scale of the largest known prime.
- Independently observed that **(2^n + 1) / 3** often gives primes. For odd prime n, prime values of (2^n + 1) / 3 are known in the literature as [Wagstaff primes](https://en.wikipedia.org/wiki/Wagstaff_prime); the expression is an integer only when n is odd.
- Called for the review of the results that led to the [audit](docs/JOURNEY.md#audit-and-fixes), and decided to publish the project and its sources for community review.

### Google Search AI conversation: refining the ideas

In the [December 27, 2026 conversation](source/google_conversation_rehman_hypothesis.pdf), Google Search AI Mode connected Piyush Kumar's ideas to established mathematics: wheel factorization, primorial and segmented sieves, digit-block divisibility rules, Fourier analysis of periodic signals, and the step from primes up to N to primes up to N². It wrote a Python prototype using layered dictionaries and block filters, and it organized the discussion into the five experiments that became the spreadsheet. Google also pointed out that record-size primes are found by testing special forms such as Mersenne numbers.

The conversation was exploratory. Some of its statements were overconfident, and it included the incorrect alternating 2-digit rule modulo 11, which the [experiments identified](docs/APPROACH.md#negative-findings-and-limitations).

### Soham, Ray's assistant on Grok Bot: execution

- Wrote the experiment and proof kernels.
- Ran the kernels on Kaggle and carried checkpoints between runs.
- Verified the reported primes and carried out the audit and bug fixes.
- Prepared and maintained this repository.

## Tools and infrastructure

| Tool | Use in this project | License or terms |
| --- | --- | --- |
| [Kaggle](https://www.kaggle.com/) | Free [CPU and Tesla T4 GPU notebooks](https://www.kaggle.com/docs/notebooks), run on the [PKAPKA.ORG](https://www.kaggle.com/pkapkaorg) account; Kaggle Dataset for checkpoints | Hosted service under the [Kaggle Terms of Use](https://www.kaggle.com/terms) |
| [GNU GMP](https://gmplib.org/), libgmp 6.3.0 | Big-integer arithmetic, checkpointed proofs and independent rechecks, called through Python ctypes | Dual licensed under GNU LGPL v3 or GNU GPL v2 ([GMP licensing](https://gmplib.org/#COPYING)) |
| [PRST](https://github.com/patnashev/prst) by Pavel Atnashev | [v14.0](https://github.com/patnashev/prst/releases/tag/v14.0), faster Proth testing | No license file or license statement was found in the PRST repository, including v14.0. Public availability of the source does not itself grant a license to redistribute it. |
| [GWnum](https://www.mersenne.org/download/) by George Woltman (Mersenne Research, Inc.) | FFT multiplication library used inside PRST (GWnum 31.06 in PRST v14.0) | GWnum's own custom terms permit redistribution and use in source and binary forms, with or without modification, provided that redistributed source retains the copyright notice, limitations and disclaimer, and that GIMPS is credited as discoverer if the software finds Mersenne primes, under the GIMPS prize rules. See [GIMPS source terms](https://www.mersenne.org/download/#source) and this [copy of the GWnum readme](https://github.com/ILW8/gwnum/blob/master/readme.txt). |
| [NumPy](https://numpy.org/) | Arrays, sieves and CPU fallbacks | [BSD 3-Clause](https://numpy.org/doc/stable/license.html), with additional terms for bundled components |
| [PyTorch](https://pytorch.org/) | GPU sieving and Fourier transforms | [BSD-style license](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| [matplotlib](https://matplotlib.org/) | Plots of wave patterns and search progress | [Matplotlib license](https://matplotlib.org/stable/users/project/license.html), based on the PSF license |
| [GitHub](https://github.com/) | Hosting this repository for public review | Hosted service under the [GitHub Terms of Service](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service) |

This repository's own code is under the [MIT License](LICENSE). Third-party tools retain their own licenses and are not bundled here.
