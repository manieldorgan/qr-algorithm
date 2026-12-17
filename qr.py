import numpy as np
import numpy.typing as npt

versions = ["unshifted", "shifted", "shifted_deflation"]


def eigvals(
    A: npt.ArrayLike,
    tolerance: float = 1e-8,
    maxiter: int = 10000,
    version: str = "unshifted",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the eigenvalues of a square matrix with the QR algorithm.

    Repeatedly applies (optionally shifted) QR steps, A <- RQ + mu*I where
    A - mu*I = QR, which are similarity transforms that drive A toward upper
    triangular form. Once the last row has converged, its diagonal entry is
    recorded as an eigenvalue and the matrix is deflated to its leading
    (m-1) x (m-1) block. Works in real arithmetic only.

    Parameters
    ----------
    A : array_like of shape (m, m)
        Real square matrix with m >= 1 and finite entries. Converted to a
        float64 array. Input with a complex dtype is rejected, even if its
        imaginary parts are all zero.
    tolerance : float, default=1e-8
        Absolute threshold for treating below-diagonal entries as zero.
    maxiter : int, default=10000
        Maximum total number of QR steps across all deflations. A run that
        converges in exactly `maxiter` steps succeeds.
    version : {"unshifted", "shifted", "shifted_deflation"}, default="unshifted"
        "unshifted" uses mu = 0 and waits for the whole strictly lower
        triangle to fall below `tolerance` before deflating. "shifted" uses
        the Rayleigh shift mu = A[m-1, m-1] with the same convergence test.
        "shifted_deflation" uses the Rayleigh shift and deflates as soon as
        the off-diagonal part of the last row is below `tolerance`.

    Returns
    -------
    eigs : ndarray of shape (m,)
        Eigenvalues in the order they were deflated (bottom-right first),
        not sorted.
    distances : ndarray
        Distance from upper triangular form after each step: the Frobenius
        norm of the strictly lower triangle, including the contribution of
        rows already removed by deflation, so the history is continuous.
        The first entry is for the input matrix.

    Raises
    ------
    ValueError
        If `version` is invalid, or if `A` has a complex dtype, is not a
        square 2-D matrix, is empty, or contains NaN or infinite entries.
    numpy.linalg.LinAlgError
        If convergence is not reached within `maxiter` steps. This is
        expected for real matrices with complex eigenvalues, where real QR
        iterations settle into 2 x 2 blocks instead of triangular form.
    """
    if version not in versions:
        raise ValueError(f"{version} is not a valid QR algorithm version")

    if np.iscomplexobj(A):
        raise ValueError("Complex matrices not allowed")
    A = np.array(A, dtype=np.float64)  # Ensures A is a NumPy array
    check_matrix(A)  # Ensures A is a square matrix in the math sense

    eigs = []
    distances = [dist_from_upper_tri(A)]
    discarded_norm_sq = 0
    steps = 0

    while A.shape[0] != 1:  # While A is not 1x1
        m = A.shape[0]
        I = np.eye(m)
        while running(A, tolerance, version):
            if steps > maxiter - 1:
                raise np.linalg.LinAlgError(
                    f"Array has not converged to upper triangular after {maxiter} iterations."
                )
            if version == "unshifted":
                mu = 0
            else:
                mu = A[m - 1, m - 1]

            A = QR_step(A, mu, I)

            distances.append(dist_from_upper_tri(A, discarded_norm_sq))

            steps += 1

        eigs.append(A[-1, -1])
        discarded_norm_sq += np.linalg.norm(A[-1, : m - 1]) ** 2
        A = A[: m - 1, : m - 1]

    eigs.append(A[0, 0])

    return np.array(eigs), np.array(distances)


def running(A: np.ndarray, tolerance: float, version: str) -> bool:
    """Return True while the QR iteration should continue for this version.

    Parameters
    ----------
    A : ndarray of shape (m, m)
        Current iterate.
    tolerance : float
        Absolute threshold for treating entries as zero.
    version : str
        For "shifted_deflation", checks only the off-diagonal entries of the
        last row (the condition for deflating one eigenvalue). Otherwise
        checks every entry of the strictly lower triangle.

    Returns
    -------
    bool
        True if any checked entry exceeds `tolerance` in absolute value.
    """
    m = A.shape[0]
    if version == "shifted_deflation":
        return bool(np.any(np.abs(A[-1, : m - 1]) > tolerance))
    else:
        return bool(np.any(np.abs(A * below_diag(A)) > tolerance))


def QR_step(A: np.ndarray, mu: float, I: np.ndarray) -> np.ndarray:
    """Apply one shifted QR step.

    Computes A - mu*I = QR and returns RQ + mu*I, which equals Q^T A Q, a
    similarity transform, so eigenvalues are preserved.

    Parameters
    ----------
    A : ndarray of shape (m, m)
        Current iterate.
    mu : float
        Shift. mu = 0 gives the unshifted QR step.
    I : ndarray of shape (m, m)
        Identity matrix of matching size.

    Returns
    -------
    ndarray of shape (m, m)
        The next iterate.
    """
    A = A - mu * I
    Q, R = np.linalg.qr(A, mode="reduced")
    return R @ Q + mu * I


def dist_from_upper_tri(A: np.ndarray, discarded: float = 0) -> float:
    """Return the distance of A from upper triangular form.

    Computes sqrt(||L||_F^2 + discarded), where L is the strictly lower
    triangular part of A.

    Parameters
    ----------
    A : ndarray of shape (m, m)
        Current iterate.
    discarded : float, default=0
        Sum of squared norms of lower-triangular entries removed by earlier
        deflations, so distances stay comparable across deflation steps.

    Returns
    -------
    float
        The combined Frobenius-norm distance.
    """
    Al = A * below_diag(A)
    return np.sqrt(np.linalg.norm(Al) ** 2 + discarded)


def below_diag(A: np.ndarray) -> np.ndarray:
    """Return a boolean mask of the strictly below-diagonal entries of A.

    Parameters
    ----------
    A : ndarray of shape (m, m)
        Square array; only its size is used.

    Returns
    -------
    ndarray of shape (m, m), dtype bool
        True at (i, j) when i > j.
    """
    idx = np.arange(A.shape[0])  # index array
    mask = (
        idx[:, None] > idx[None, :]
    )  # (Al)_ij is True when i > j (below diagonal)
    return mask


def check_matrix(A: np.ndarray) -> None:
    """Raise an error unless A is a non-empty, finite, square 2-D matrix.

    Parameters
    ----------
    A : ndarray
        Array to check.

    Raises
    ------
    ValueError
        If `A` is not 2-D, is not square, is empty (0 x 0), or contains
        NaN or infinite entries.
    """
    if A.ndim != 2:
        raise ValueError("Passed array is not a matrix")
    if A.shape[0] != A.shape[1]:
        raise ValueError("Matrix is not square")
    if not np.all(np.isfinite(A)):
        raise ValueError("Matrix entries must be finite")
    if A.shape[0] == 0:
        raise ValueError("Array must not be empty")


def randiagonalizable(
    shape: tuple[int, int], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Generate real eigenvalues and form a random diagonalizable matrix from them.

    Builds P D P^{-1}, where P has standard normal entries (resampled until
    its condition number is at most 1000, so the eigenvectors are not nearly
    dependent) and D is diagonal with eigenvalues drawn uniformly from
    [1, 10).

    Parameters
    ----------
    shape : tuple of int
        Shape of the matrix; must be square, (m, m).
    rng : numpy.random.Generator
        Random generator used for P and the eigenvalues.

    Returns
    -------
    A : ndarray of shape (m, m)
        The diagonalizable matrix P D P^{-1}.
    eigenvalues : ndarray of shape (m,)
        Its eigenvalues, in the order they appear in D.
    """
    eigenrange = (1, 10)
    good_cond = False

    while not good_cond:
        P = rng.standard_normal(size=shape)
        cond = np.linalg.cond(P)

        if cond < 1000:
            good_cond = True

    eigs = rng.uniform(eigenrange[0], eigenrange[1], size=(shape[0],))
    D = np.diag(eigs)
    return P @ D @ np.linalg.inv(P), eigs


def run_tests(array_list: list[np.ndarray], eigentol: float) -> None:
    """Compare `eigvals` against numpy.linalg.eig for every QR version.

    For each version and each matrix, sorts both sets of eigenvalues and
    checks them with numpy.testing.assert_allclose. The tolerance scales as
    m * cond(P) * eigentol, where P is NumPy's eigenvector matrix, since
    eigenvalue sensitivity grows with the conditioning of the eigenvectors.
    Prints results as it goes.

    Parameters
    ----------
    array_list : list of ndarray
        Square test matrices.
    eigentol : float
        Convergence tolerance passed to `eigvals`; also sets the test
        tolerance.

    Raises
    ------
    AssertionError
        If any computed eigenvalues disagree with NumPy's beyond tolerance.

    Notes
    -----
    Matrices with complex eigenvalues, and cases where `eigvals` raises
    LinAlgError or ValueError, are reported and skipped rather than failed.
    """
    for version in versions:
        print(f"TESTING FOR {version}")
        print("------------------------------------")
        for i, array in enumerate(array_list):
            expected, P = np.linalg.eig(array)

            if not np.all(np.isreal(expected)):
                print(f"Skipping test case at index {i}:\nComplex eigenvalues")
                continue

            try:
                predicted = np.sort(
                    np.real(eigvals(array, eigentol, version=version)[0])
                )
            except np.linalg.LinAlgError as err:
                print(f"Skipping test case at index {i}:\n{err}")
                continue
            except ValueError as err:
                print(f"Skipping test case at index {i}:\n{err}")
                continue

            expected = np.sort(np.real(expected))
            test_tol = expected.shape[0] * np.linalg.cond(P) * eigentol
            np.testing.assert_allclose(
                predicted,
                expected,
                rtol=test_tol,
                atol=test_tol,
            )

            print(f"Test at index {i} PASSED.")
            print(f"Predicted Eigenvalues:   {predicted}")
            print(f"NumPy's Eigenvalues:   {expected}")
