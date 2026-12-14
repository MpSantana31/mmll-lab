# MMLL — Mathematical Machine Learning Laboratory

ML math implemented from scratch in pure Python, with zero runtime dependencies — the tests are the reference to beat.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## What this is

A laboratory where each piece of machine learning math is written by hand instead of imported.
The rule is that nothing counts as done until a test pins its numbers.
It exists to be able to derive every line, not just call it.

## Status

| Module | Implementation | Tests | Notebook |
| --- | --- | --- | --- |
| `linalg` | ⬜ | ⬜ | ⬜ |
| `stats` | ⬜ | ⬜ | ⬜ |
| `optim` | ⬜ | ⬜ | ⬜ |
| `losses` | ⬜ | ⬜ | ⬜ |
| `models` | ⬜ | ⬜ | ⬜ |
| `metrics` | ⬜ | ⬜ | ⬜ |
| `preprocessing` | ⬜ | ⬜ | ⬜ |

Nothing is green yet: `src/mmll_lab/linalg.py` is still a stub, so the 16 tests in
`tests/test_linalg.py` fail on import. The table turns green as each piece lands.

## Results

The four linear solvers, benchmarked on the same systems as they get implemented.

| Method | Residual error | Time | cond(A) |
| --- | --- | --- | --- |
| LU with partial pivoting | — | — | — |
| Cholesky | — | — | — |
| QR | — | — | — |
| Gauss–Seidel | — | — | — |

## Quickstart

```bash
pip install -e ".[dev]"
pytest
jupyter lab
```

## How I know it's right

- `linalg.matmul` — exact equality against hand-computed products; identity, rectangular and 2×3·3×2 cases.
- `linalg.transpose` — exact equality, plus the involution `transpose(transpose(A)) == A`.
- `linalg.solve` — `pytest.approx` (rel 1e-6) against hand-solved systems, covering row pivoting, multiple right-hand sides and the singular case.
- No other module has tests yet.

## Structure

```
.
├── pyproject.toml
├── README.md
├── src/mmll_lab/
│   ├── __init__.py
│   └── linalg.py
├── tests/test_linalg.py
└── notebooks/
```

## Notebooks

Empty for now — the first one lands with the solver benchmarks.

## License

MIT. See [LICENSE](LICENSE).

Questions, corrections: [@MpSantana31](https://github.com/MpSantana31) — or open an issue on
[MpSantana31/mmll-lab](https://github.com/MpSantana31/mmll-lab).
