# adaptive-agent-lab

Experiments on how AI agents can improve from experience.

Part 1 asks one question: does a small code graph find files that change together better than
simple baselines? Part 2 will test a small coding agent and will be added to this repository.

## Reproduce

Needs Git and Python 3.10+ (tested on 3.13). No packages to install.

```bash
git clone https://github.com/psf/requests.git
git -C requests checkout 76dfda3d
python codegraph.py requests 100
python -m unittest
```

Compare the output with `results/requests-76dfda3d-100.txt`. The 50 and 200 commit runs are there too.

## Results (100 commits, 261 queries)

| Method | Recall@5 |
| --- | --- |
| Import neighbors | 0.234 |
| Keyword search on the module name | 0.365 |
| Most-edited files, ignoring the query | 0.572 |
| Imports + PageRank | 0.573 |
| Co-edits + PageRank | 0.634 |
| Imports + co-edits + PageRank | 0.658 |
| Co-edit neighbors | **0.704** |

Differences come with a 95% percentile bootstrap interval, resampled by commit
(5,000 resamples, seed 0).

## Protocol

The full protocol is in the docstring of `codegraph.py`. In short: each query is one file from a
past commit, the targets are the other files changed in it, and every method sees only what
existed in that commit's parent.

## Limits

- One small library, with 26 to 32 candidate files.
- "Changed in the same commit" is a proxy for related files, not proof of relevance.
- No call edges, and a simple keyword baseline.
- Keyword search returns 3.16 files per query on average (100 commits), fewer than the other
  methods.
- "Most-edited files" counts only past commits that touched 2 to 8 candidate files.
- "2 to 8 files" means candidate `.py` files, so a larger commit can still qualify.
- With 50 or 200 commits, the lead of co-edit neighbors over PageRank on the same graph is
  smaller, and the 200-commit interval includes zero.
