# The QR Algorithm with Shifting and Deflation

An implementation of the QR algorithm for the eigenvalues of real matrices with real eigenvalues, in three versions: unshifted, shifted, and shifted with deflation. The accompanying experiment measures how fast each version converges and checks the measured rates against the rates predicted by theory.

This is a school project. I wrote it as the self-designed course project for PIC 16A (Python with Applications I) at UCLA in Fall 2026. It is a study of a textbook algorithm, not a replacement for `numpy.linalg.eig`, which is far faster and handles complex eigenvalues.

See the [write-up](writeup.pdf) for the algorithm, the proofs that it preserves eigenvalues, and the full evaluation.

## Results

The experiment runs all three versions on 51 random 4 × 4 matrices of the form P D P⁻¹, where D holds eigenvalues drawn uniformly from [1, 10) and P has standard normal entries with condition number below 1000. Each run uses a per-entry tolerance of 10⁻⁸ and a limit of 10,000 steps.

| Steps to converge | Unshifted | Shifted | Shifted with deflation |
|:--|--:|--:|--:|
| Median | 175 | 71 | 10 |
| Minimum | 30 | 10 | 8 |
| Maximum | 3,057 | 1,168 | 16 |
| Runs that did not converge in 10,000 steps | 0 | 0 | 0 |
| Representative matrix (index 12) | 182 | 48 | 10 |

All three versions agree with `numpy.linalg.eig` on every matrix in the sample, within a tolerance scaled by the conditioning of the eigenvectors.

![Convergence of the three versions on the representative matrix](conv_plot.png)

The figure shows the distance from upper-triangular form (the Frobenius norm of the below-diagonal part) after each step, for one representative matrix. The dashed lines have the slopes that theory predicts from the eigenvalues, and the measured curves are parallel to them:

| Version | Predicted rate per step | Measured rate per step |
|:--|--:|--:|
| Unshifted | 0.9155 | 0.9154 |
| Shifted (after the first eigenvalue converges) | 0.7078 | 0.7078 |

The representative matrix is the one whose step-count ranks, summed over the three versions, lie closest to the median ranks.

## Files

- `qr.py`: the algorithm (`eigvals`), a random test-matrix generator, and a test function that checks the results against NumPy.
- `experiment.py`: runs the experiment, prints the step-count table, and saves the convergence plot.
- `writeup.pdf`: the write-up.
- `conv_plot.png`: the figure produced by `experiment.py`.
- `environment.yml`: a conda environment with the package versions listed below.

## Requirements

The code was tested with these versions:

| Package | Version |
|:--|:--|
| Python | 3.13 |
| NumPy | 2.5 |
| SciPy | 1.18 |
| pandas | 3.0 |
| Matplotlib | 3.11 |
| tabulate | 0.10 |

To create the environment with conda:

```
conda env create -f environment.yml
conda activate qr-algorithm
```

Or with pip:

```
pip install numpy scipy pandas matplotlib tabulate
```

`qr.py` needs only NumPy. The other packages are used by `experiment.py`: SciPy for ranking, pandas and tabulate for the results table, and Matplotlib for the plot.

## Running the experiment

```
python experiment.py
```

This does the following, in order:

1. Checks all three versions against `numpy.linalg.eig` on the sample and prints how many cases agree.
2. Prints the step-count table, as a DataFrame and as Markdown.
3. Saves `conv_plot.png` in the current folder.
4. Prints the predicted and measured convergence rates.
5. Opens the plot in a window.

The random seed is fixed at 0, so the results are the same on every run.

## Using the algorithm

```python
import numpy as np
from qr import eigvals

A = np.array([[4.0, 1.0], [2.0, 3.0]])
eigs, distances = eigvals(A, tolerance=1e-8, version="shifted_deflation")
```

`version` is one of `"unshifted"`, `"shifted"` or `"shifted_deflation"`.

- `eigs` holds the eigenvalues in the order they were found (bottom-right entry first), not sorted.
- `distances` holds the distance from upper-triangular form after each step, starting with the input matrix.

A `numpy.linalg.LinAlgError` is raised if the matrix does not converge within `maxiter` steps. This is expected for matrices with complex eigenvalues.

## Running the tests

```python
import numpy as np
from qr import randiagonalizable, run_tests

rng = np.random.default_rng(0)
sample = [randiagonalizable((4, 4), rng)[0] for _ in range(51)]
run_tests(sample, 1e-8)
```

This compares all three versions against `numpy.linalg.eig` on each matrix, prints the result for each case, and raises an `AssertionError` on any mismatch. `experiment.py` runs the same check and prints a one-line summary.

## Scope and limitations

- **Real eigenvalues only.** A real matrix with complex eigenvalues does not converge to upper-triangular form under real QR steps, so the algorithm stops at the step limit.
- **Not optimized.** There is no reduction to Hessenberg form and no implicit shifting, so each step costs a full QR factorization. Comparisons in this project are in steps, not running time.
- **Simple shift.** The shift is the bottom-right entry of the current matrix. More robust choices, such as the Wilkinson shift, are not implemented.
- **Narrow experiment.** The evaluation uses one matrix size and one eigenvalue distribution.
- **Convergence rates are quoted, not proved.** The write-up cites them from the literature and checks them numerically.

## About this project

I designed and wrote this project for PIC 16A at UCLA (Fall 2026), where the brief was to take an existing algorithm, modify it, and evaluate the change. The base algorithm is the unshifted QR iteration, and the modifications are shifting and deflation.

## References

- L. N. Trefethen and D. Bau III, *Numerical Linear Algebra*, SIAM, Philadelphia, 1997. Lectures 7, 28 and 29.
- Wikipedia contributors, [QR algorithm](https://en.wikipedia.org/wiki/QR_algorithm).

The write-up has the full reference list.