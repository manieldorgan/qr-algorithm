import contextlib
import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tabulate  # noqa: F401  (dependency of pandas to_markdown())
from scipy.stats import rankdata

from qr import eigvals, randiagonalizable, run_tests, versions

# Experiment variables
seed = 0
tolerance = 1e-8
maxiter = 10000
n_samples = 51
size = 4

# Display name for each version, used for table columns and plot labels
display_names = {
    "unshifted": "Unshifted",
    "shifted": "Shifted",
    "shifted_deflation": "Shifted with deflation",
}

# Steps between which the linear convergence rates are measured.
# These windows were chosen for the seed-0 representative matrix.
unsh_window = (50, 150)
sh_window = (20, 45)


def measured_rate(dists: np.ndarray, start: int, stop: int) -> float:
    """Return the average factor by which dists shrinks per step."""
    return (dists[stop] / dists[start]) ** (1 / (stop - start))


def main() -> None:
    rng = np.random.default_rng(seed)
    sample = [
        randiagonalizable((size, size), rng)[0] for _ in range(n_samples)
    ]

    # ---------- Correctness check against NumPy ----------

    # run_tests prints one block per case, so capture its output and
    # report a single summary line instead.
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        run_tests(sample, tolerance)
    n_passed = captured.getvalue().count("PASSED")
    n_cases = n_samples * len(versions)
    print(f"Agreement with np.linalg.eig: {n_passed} of {n_cases} cases\n")

    # ---------- Result Organization / Setup for writeup ----------

    # Building Count Array
    counts = np.zeros((n_samples, len(versions)), dtype=np.float64)
    for i, matrix in enumerate(sample):
        for j, version in enumerate(versions):
            try:
                counts[i, j] = (
                    len(eigvals(matrix, tolerance, maxiter, version)[1]) - 1
                )
            except np.linalg.LinAlgError:
                counts[i, j] = np.inf  # run didn't converge in iter limit

    # Scoring Matrices to find fair representative
    ranked = rankdata(counts, "average", axis=0) - 1
    medians = np.median(ranked, axis=0)
    scores = np.sum(np.abs(ranked - medians), axis=1)

    # Sets score to inf if matrix didn't converge
    scores[np.any(np.isinf(counts), axis=1)] = np.inf
    rep_idx = np.argmin(scores)

    # Build representative justification table
    # NOTE: The integer conversion below only works if all matrices
    # converge. For seed 0, every sampled matrix converged so this is fine.
    table = np.array(
        [
            np.median(counts, axis=0),
            np.min(counts, axis=0),
            np.max(counts, axis=0),
            np.count_nonzero(np.isinf(counts), axis=0),
            counts[rep_idx],
        ],
        dtype=np.int64,
    )
    df = pd.DataFrame(
        table,
        index=[
            "Median steps",
            "Minimum steps",
            "Maximum steps",
            f"Number of matrices that didn't converge in {maxiter} steps",
            f"Step count for representative matrix (index {rep_idx})",
        ],
        columns=[display_names[version] for version in versions],
    )
    print(df)
    print(df.to_markdown())

    # ---------- Plotting ----------

    # Plotting dist from upper tri vs. step count for rep matrix
    # i.e. frobenius norm of lower triangular part vs. step count
    rep_mat = sample[rep_idx]
    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    eval_data = {}

    for version in versions:
        eigs, dists = eigvals(
            rep_mat, tolerance=tolerance, maxiter=maxiter, version=version
        )

        eval_data[version] = (eigs, dists)

        step_arr = np.arange(len(dists))
        (line,) = ax.semilogy(
            step_arr,
            dists,
            label=display_names[version],
            marker="o",
            markevery=[-1],
        )

        # Labeling final steps
        ax.annotate(
            f"Step {step_arr[-1]}",
            (step_arr[-1], dists[-1]),
            textcoords="offset points",
            xytext=(-20, -15) if version == "unshifted" else (5, 5),
            color=line.get_color(),
        )

    ax.set_xlabel("Step count")
    ax.set_ylabel("Frobenius norm of below diagonal part")
    ax.set_title("Convergence curve of representative matrix for each version")

    # Predicted eigenvalues (used for various calculations below)
    pred_eigs = np.real(np.linalg.eigvals(rep_mat))

    # For unshifted prediction reference curve:
    unsh_anchor = 25
    unsh_dists = eval_data["unshifted"][1]
    unsh_sorted = np.sort(np.abs(pred_eigs))
    max_unsh_ratio = (unsh_sorted[:-1] / unsh_sorted[1:]).max()

    unsh_ref_steps = np.arange(unsh_anchor, len(unsh_dists))
    # 3 * ... below just shifts curve upwards on log scale for visibility
    unsh_ref_curve = (
        3
        * unsh_dists[unsh_anchor]
        * max_unsh_ratio ** (unsh_ref_steps - unsh_anchor)
    )

    ax.semilogy(
        unsh_ref_steps,
        unsh_ref_curve,
        color="black",
        linestyle="--",
        label=f"Predicted unshifted rate ({max_unsh_ratio:.3f} per step)",
    )

    # For shifted prediction reference curve:
    sh_anchor = 15
    sh_eigs, sh_dists = eval_data["shifted"]
    sh_mu = sh_eigs[0]
    mu_idx = np.argmin(np.abs(pred_eigs - sh_mu))
    pred_mu = pred_eigs[mu_idx]

    sh_sorted = np.sort(np.abs(np.delete(pred_eigs, mu_idx) - pred_mu))
    max_sh_ratio = (sh_sorted[:-1] / sh_sorted[1:]).max()

    sh_ref_steps = np.arange(sh_anchor, len(sh_dists))
    # 3 * ... below just shifts curve upwards on log scale for visibility
    sh_ref_curve = (
        3 * sh_dists[sh_anchor] * max_sh_ratio ** (sh_ref_steps - sh_anchor)
    )

    ax.semilogy(
        sh_ref_steps,
        sh_ref_curve,
        color="black",
        linestyle="-.",
        label=f"Predicted shifted rate ({max_sh_ratio:.3f} per step)",
    )

    # Tolerance line
    ax.axhline(
        tolerance,
        color="grey",
        linestyle=":",
        label=f"Per entry tolerance ({tolerance})",
    )

    ax.legend()
    ax.grid(True, which="both", alpha=0.5)
    fig.tight_layout()
    fig.savefig("conv_plot.png", dpi=200)

    # ---------- Important Numbers for Evaluation ----------

    # Unshifted Case (both rates should be approx 0.9155):
    print("\n----- Unshifted -----")
    print(f"Predicted convergence rate: {max_unsh_ratio:.4f}")
    print(
        "Measured convergence rate: "
        f"{measured_rate(unsh_dists, *unsh_window):.4f}"
    )

    # Shifted Case (both rates should be approx 0.7078):
    print("\n----- Shifted -----")
    print(f"Shift settles at: {pred_mu:.3f}")
    print(f"Predicted convergence rate: {max_sh_ratio:.4f}")
    print(
        f"Measured convergence rate: {measured_rate(sh_dists, *sh_window):.4f}"
    )

    # Shifted vs. Shifted + Deflation comparison
    # (for seed 0 the curves coincide through step 6)
    sh_defl_dists = eval_data["shifted_deflation"][1]
    diff_mask = sh_dists[: len(sh_defl_dists)] != sh_defl_dists
    split_idx = np.argmax(diff_mask)

    print("\n----- Shifted + Deflation -----")
    print(f"Shifted and shifted+deflation split at step {split_idx}")

    plt.show()


if __name__ == "__main__":
    main()
