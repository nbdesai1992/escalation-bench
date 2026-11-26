# Paper

`escalationbench.pdf` is an eight-page report on the benchmark, its June 2026 results and the second look at the saved rollouts. It is built from `escalationbench.tex` with the NeurIPS 2025 style file, which is used for layout only through its `preprint` option. The report has not been submitted to or reviewed by NeurIPS.

## Where the numbers come from

No number in the text, the tables or the figures is typed by hand.

1. `make_numbers.py` reads `leaderboard.json`, `results/second-look.json` and `results/rollout-facts.json` and writes `numbers.tex` and the four files in `tables/`. The text refers to every value as `\val{key}`, and the build stops if a key is missing.
2. `make_figures.py` reads `leaderboard.json` and `results/second-look.json` and writes the three TikZ figures in `figures/`.
3. `rescore.py` in the repository root recomputes those three data files from `bench-v0.json`, so the chain runs from the saved rollouts to the PDF.

Where the text makes a claim in words, such as five of the other seven models or two intervals that do not overlap, an assert in `make_numbers.py` checks it against the data. `tests/test_paper.py` checks that the committed `numbers.tex`, tables and figures are what the two scripts write.

## Build

The machine this was built on has no LaTeX, so the PDF was compiled with Tectonic 0.17.0, a single binary that fetches the TeX files it needs on its first run. These are the commands, run from the repository root on an Apple silicon Mac. Keep the binary outside the repository.

```bash
# once, in a folder outside the repository
curl -L -o tectonic.tar.gz \
  https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%400.17.0/tectonic-0.17.0-aarch64-apple-darwin.tar.gz
tar -xzf tectonic.tar.gz

# every build, from the repository root
python3 paper/make_numbers.py
python3 paper/make_figures.py
cd paper && /path/to/tectonic escalationbench.tex
```

The two scripts need Python 3.8 or newer and no packages. Any XeTeX-based engine with `fontspec` and TikZ should compile the source. The figures are TikZ, drawn in the paper's own fonts, because matplotlib is not installed on that machine either.

## Related work

Each of the ten references was checked against its arXiv page or its publisher's page on 2026-11-26.
