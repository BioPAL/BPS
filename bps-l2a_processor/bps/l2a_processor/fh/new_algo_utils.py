# Project: BIOMASS Processing Suite (BPS)
#
# Copyright (c) 2025, ARESYS S.r.l.
# Developed under contract with the European Space Agency (ESA)
#
# SPDX-License-Identifier: MIT

"""
New FH algorithm utilities
--------------------------

Building blocks of the new forest height (FH) algorithm, used by ``fh_commands.py``.
The new algorithm is made of two independent parts, each one enabled by its own flag in ``fh_commands.py``:

PolInSAR ground phase correction (``POLINSAR_GROUND_PHASE_CORRECTION_FLAG``)
    For each pair of acquisitions (i, j) with a temporal baseline of 3 days (j = i + 1) or 6 days (j = i + 2), a ground
    phase screen ``phi0`` is estimated from the polarimetric-interferometric covariance of the two SLCs
    (see :func:`estimate_polinsar_rg_decor_phi0_from_slc_pair`). The interferometric coherences of the same pairs are
    then multiplied by ``exp(-1j * phi0)``, so that the ground contribution gets zero phase
    (see :func:`get_baseline_matrix_indices` to locate the pairs inside the stack of the baseline combinations).

Family-based dual baseline selection (``NEW_ALGORITHM_FLAG``)
    Replaces the original selection of the baselines with minimum and maximum |kz|: for each pixel, the best coherence
    of the 3-day family and of the 6-day family are picked among the pairs whose |kz| is within the validity limits,
    and the two selected baselines are then sorted by |kz| (see :func:`select_dual_baseline_coherences`).

Debug figures are produced only when a ``save_dir`` is given (``DEBUG_FIGS_FLAG`` in ``fh_commands.py``), by the
functions of ``new_algo_debug_plots.py``, which is imported lazily (matplotlib is not a dependency of the processor).
All the debug code can be removed by deleting the blocks marked with ``NEW ALGORITHM DEBUG``.
"""

import math
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, pairwise
from pathlib import Path

import numba as nb
import numpy as np
from bps.common import bps_logger
from scipy.sparse import spmatrix

# Number of polarimetric channels of the Pauli scattering vector: HH + VV, HH - VV, 2 * XP
_NUM_POLS = 3

# Small positive number, used both as threshold for the valid pixels (multilooked power) and as regularization of the
# vertical wavenumber when it is used as denominator (as in the local prototype of the phi0 estimation)
_EPS = 1e-8

# Nominal interval between two consecutive acquisitions of the stack [days]
_ACQUISITION_REPEAT_DAYS = 3

# The phi0 estimation of a pair is done in tiles of consecutive azimuth lines of the coherence grid, so that the SLC
# level temporaries (Pauli vectors, products) exist only for a few lines at a time (see _phi0_tile_limits()).
# A tile covers about _PHI0_TILE_SLC_PIXELS pixels of the SLCs: smaller tiles fit better the caches of the processor,
# larger ones repeat less the SLC level work on the lines shared by the averaging windows of adjacent tiles. This
# overlap is at most _PHI0_TILE_MAX_OVERLAP times the SLC lines of a tile (the tile is longer, if needed). The tiles
# must not be too small either: the product planes of a tile must stay above the 256 KiB below which numpy computes
# the products of the Pauli channels in a different way (see multilook_pauli_covariance_blocks()), so every tile covers
# at least _PHI0_TILE_MIN_SLC_PIXELS pixels of the SLCs (1 MiB of complex64 pixels).
_PHI0_TILE_SLC_PIXELS = 1 << 19
_PHI0_TILE_MAX_OVERLAP = 0.4
_PHI0_TILE_MIN_SLC_PIXELS = 1 << 17

# Complex64 items allocated after the data of a Pauli vector (see _pauli_vector())
_PAULI_PADDING_ITEMS = 8


# --------------------------------------------------------------------------------------------------------------------
# Acquisition pairs
# --------------------------------------------------------------------------------------------------------------------


def acquisition_pairs(n_acquisitions: int = 7, spacing_days: int = 6) -> list[tuple[int, int]]:
    """
    Acquisition pairs (i, j) of a stack with regular 3-day acquisitions, for a given temporal baseline

    Parameters
    ----------
    n_acquisitions: int
        Number of acquisitions M of the stack
    spacing_days: int
        Temporal baseline of the pairs [days]: 3 for the pairs (i, i + 1), 6 for the pairs (i, i + 2)

    Returns
    -------
    pairs: list[tuple[int, int]]
        Acquisition pairs (i, j), with i < j, sorted by i. Empty if the stack is too short for the requested baseline.
    """
    step = round(spacing_days / _ACQUISITION_REPEAT_DAYS)
    if step not in (1, 2):
        raise ValueError("spacing_days should be 3 or 6 for regular 3-day acquisitions")
    return [(ii, ii + step) for ii in range(n_acquisitions - step)]


def get_acquisition_pairs_3_6_days(num_imms: int) -> list[list[int]]:
    """
    All the acquisition pairs [i, j] with a temporal baseline of 3 days, followed by those of 6 days

    Parameters
    ----------
    num_imms: int
        Number of acquisitions M of the stack

    Returns
    -------
    pairs: list[list[int]]
        Pairs [i, j]: first the 3-day pairs [i, i + 1], then the 6-day pairs [i, i + 2].
        This is the order of the phase screens phi0 estimated in coherence_estimation().
    """
    return [
        list(pair) for pair in acquisition_pairs(num_imms, spacing_days=3) + acquisition_pairs(num_imms, spacing_days=6)
    ]


def get_baseline_matrix_indices(num_imms: int, pairs: list[list[int]]) -> list[int]:
    """
    Position of acquisition pairs inside the baseline combinations axis

    The baseline combinations axis (coherence_for_baseline_combinations and the stack of the vertical wavenumbers)
    follows the order of itertools.combinations(range(num_imms), 2): 01, 02, ..., 12, 13, ...

    Parameters
    ----------
    num_imms: int
        Number of acquisitions M of the stack
    pairs: list[list[int]]
        Acquisition pairs [i, j], with i < j, typically the output of get_acquisition_pairs_3_6_days()

    Returns
    -------
    matrix_indices: list[int]
        matrix_indices[k] is the position of pairs[k] along the baseline combinations axis;
        the list is index-aligned with pairs (and so with the phase screens phi0)
    """
    combination_to_matrix_idx = {pair: idx for idx, pair in enumerate(combinations(range(num_imms), 2))}
    return [combination_to_matrix_idx[tuple(pair)] for pair in pairs]


# --------------------------------------------------------------------------------------------------------------------
# PolInSAR ground phase estimation
# --------------------------------------------------------------------------------------------------------------------


def polar_unitary_factor(matrix: np.ndarray) -> np.ndarray:
    """
    Unitary factor of the polar decomposition

    The polar decomposition writes each matrix A as A = U P, where U is unitary and P is positive semi-definite
    (see https://en.wikipedia.org/wiki/Polar_decomposition). With the SVD A = W S V^H, the unitary factor is U = W V^H.
    The positive factor P is not needed by the new algorithm and it is not computed.

    Parameters
    ----------
    matrix: np.ndarray
        Complex matrices to decompose, of dimensions [..., N, N]. The SVD does not work with NaN values.

    Returns
    -------
    unitary_factor: np.ndarray
        Unitary factor U of each matrix, of dimensions [..., N, N]
    """
    u, _, vh = np.linalg.svd(matrix)
    return np.einsum("...ij,...jk->...ik", u, vh)


def _inverse_sqrt_hermitian(matrix: np.ndarray) -> np.ndarray:
    """
    Matrix power -1/2 of Hermitian positive definite matrices, through their eigendecomposition

    Parameters
    ----------
    matrix: np.ndarray
        Hermitian matrices, of dimensions [..., N, N]

    Returns
    -------
    inverse_sqrt: np.ndarray
        Matrix power -1/2 of each matrix, of dimensions [..., N, N]
    """
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    diagonal = np.zeros_like(eigenvectors)
    diagonal[..., range(matrix.shape[-1]), range(matrix.shape[-1])] = np.sqrt(1.0 / eigenvalues)
    # Same eigenvectors, powered eigenvalues: V D V^H
    return np.einsum(
        "...ij,...jk->...ik",
        eigenvectors,
        np.einsum("...ij,...jk->...ik", diagonal, np.conj(np.swapaxes(eigenvectors, -1, -2))),
    )


def clip_coherence_modulus(coherence: np.ndarray) -> np.ndarray:
    """
    Normalize to unit modulus the complex coherences having modulus larger than one (phase is preserved)

    Parameters
    ----------
    coherence: np.ndarray
        Complex coherences

    Returns
    -------
    clipped_coherence: np.ndarray
        Complex coherences with modulus <= 1, same dimensions of the input
    """
    coherence_abs = np.abs(coherence)
    return np.where(coherence_abs > 1.0, coherence / coherence_abs, coherence)


def coh_pha_max_min_from_pi(
    pi_matrix: np.ndarray,
    kz: np.ndarray,
    coh_tr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Coherences with maximum and minimum phase from the whitened multi-polarimetric coherency matrix

    The polar decomposition Pi = U P of the whitened matrix is computed; the eigenvectors of its unitary factor U are
    the polarimetric channels with optimized (extreme) interferometric phase. For each of them the coherence is
    computed, then rotated by the phase of the trace coherence to avoid the phase ambiguity, and converted to a
    relative height (phase / kz), which accounts for the sign of kz. The channels with the maximum and the minimum
    relative height are returned: the first one is the least affected by the ground (e.g. the volume-only coherence),
    the second one is the closest to the ground phase.

    Parameters
    ----------
    pi_matrix: np.ndarray
        Whitened coherency matrix Pi, of dimensions [N x P x P] (or [N_az x N_rg x P x P]), no NaN values allowed
    kz: np.ndarray
        Vertical wavenumber [rad/m], of dimensions [N] (or [N_az x N_rg])
    coh_tr: np.ndarray | None
        Trace coherence, of dimensions [N] (or [N_az x N_rg]). If None, it is computed from the Pi matrix

    Returns
    -------
    coh_phamax: np.ndarray
        Coherence with maximum phase (relative height), of dimensions [N] (or [N_az x N_rg])
    coh_phamin: np.ndarray
        Coherence with minimum phase (relative height), of dimensions [N] (or [N_az x N_rg])
    """
    trace_coherence = np.trace(pi_matrix, axis1=-2, axis2=-1) / pi_matrix.shape[-1] if coh_tr is None else coh_tr

    # Coherences of the polarimetric channels with extreme phases: eigenvectors of the unitary factor of the polar
    # decomposition (the eigenvalues are not needed), diagonal of V^H Pi V
    _, eigenvectors = np.linalg.eig(polar_unitary_factor(pi_matrix))
    cohs = np.einsum("...ii->...i", np.swapaxes(eigenvectors.conj(), -2, -1) @ pi_matrix @ eigenvectors)

    # Rotate by the phase of the trace coherence to avoid ambiguity, then convert phase to relative height
    coh_rot = cohs * np.exp(-1j * np.angle(trace_coherence))[..., None]
    relative_height = np.angle(coh_rot) / (kz[..., None] + _EPS)
    idx_phamax = np.argmax(relative_height, axis=-1)
    idx_phamin = np.argmin(relative_height, axis=-1)

    coh_phamax = np.take_along_axis(cohs, idx_phamax[..., None], axis=-1)[..., 0]
    coh_phamin = np.take_along_axis(cohs, idx_phamin[..., None], axis=-1)[..., 0]
    return coh_phamax, coh_phamin


def compute_ground_phase(coh_phamax: np.ndarray, coh_phamin: np.ndarray) -> np.ndarray:
    """
    Ground coherence (i.e. topographic phase) from the two coherences with extreme phases

    Author of the method: Noelia Romero-Puig, DLR (equivalent to topography_phases_extremes()).
    The coherences with maximum and minimum phase are two points inside the unit circle of the complex plane; the
    ground coherence is the point where the half-line starting from coh_phamax and passing through coh_phamin crosses
    the unit circle (solution "X1" of the quadratic equation, the one lying beyond coh_phamin).

    Parameters
    ----------
    coh_phamax: np.ndarray
        Complex coherence with maximum phase (minimum ground contribution, e.g. the volume-only coherence)
    coh_phamin: np.ndarray
        Complex coherence with minimum phase (maximum ground contribution, closest to the ground phase)

    Returns
    -------
    ground_coherence: np.ndarray
        Complex coherence of unit modulus, whose angle is the ground phase; same dimensions of the inputs
    """
    # Direction of the half-line: from the maximum phase coherence towards the minimum phase one.
    # "X1" is the correct solution, as long as -kz is passed to coh_pha_max_min_from_pi() (X2 and a dynamic choice
    # between X1 and X2 were tested)
    v = coh_phamin - coh_phamax
    # Points of the half-line: coh_phamax + v * x, with x real and positive. They are on the unit circle if
    # |coh_phamax + v * x|^2 = 1, a quadratic equation of x: its positive solution is
    # x = (-Re(conj(v) * coh_phamax) + sqrt(Re(conj(v) * coh_phamax)^2 - (|coh_phamax|^2 - 1) * |v|^2)) / |v|^2
    re_vc_a = np.real(np.conj(v) * coh_phamax)
    abs_v_sq = np.real(np.conj(v) * v)
    abs_a_sq_minus_one = np.real(coh_phamax * np.conj(coh_phamax) - 1)
    x = -re_vc_a / abs_v_sq + np.sqrt(re_vc_a**2 - abs_a_sq_minus_one * abs_v_sq) / abs_v_sq
    return coh_phamax + v * x


def _pauli_vector(hh: np.ndarray, xp: np.ndarray, vv: np.ndarray) -> np.ndarray:
    """
    Pauli scattering vector (HH + VV, HH - VV, 2 * XP) / sqrt(2), as complex64, in the last axis

    The array is allocated with some unused items after its data. In numpy 1.25 and 1.26 the product of a channel of
    this array (a strided operand) by another array is computed with the fast SIMD loop only if, in its overlap check,
    the range [start, start + stride * length) of the strided operand does not contain the output: that range exceeds
    the end of the last channels by up to 24 bytes, so an output allocated right after the Pauli vector (it happens with
    the small arrays of the tiles) would be computed with the slower scalar loop, whose rounding of the last bit of the
    result is different. The padding keeps any other array out of that range. It does not change the values.
    """
    shape = hh.shape + (_NUM_POLS,)
    size = math.prod(shape)
    pauli = np.zeros(size + _PAULI_PADDING_ITEMS, dtype=np.complex64)[:size].reshape(shape)
    pauli[..., 0] = (hh + vv) / np.sqrt(2)
    pauli[..., 1] = (hh - vv) / np.sqrt(2)
    pauli[..., 2] = (2 * xp) / np.sqrt(2)
    return pauli


@nb.njit(nogil=True, cache=True)
def _filter_rows(
    plane, fa_indptr, fa_indices, fa_data, first_row, last_row, plane_first_slc_row, fr_indptr, fr_indices, fr_data, out
):
    """
    Azimuth and slant range averaging of a complex plane, for the rows [first_row, last_row) of the multilooked grid

    It computes ``(fa @ plane @ fr_t)[first_row:last_row]``, with fa and fr_t the sparse averaging matrices, and it
    does it with the same floating point operations that scipy performs on the CSR (fa) and CSC (fr_t) matrices
    multiplied by a complex64 matrix: the weights are summed in their stored order into float64 accumulators (first the
    azimuth weights, then the slant range ones), without fused multiply-add, and the result is rounded to complex64 at
    the end. The output is therefore bit-identical to the one of the scipy products, for finite values (the non finite
    values are propagated to the same output pixels), but it is computed without the temporary full-size complex128
    matrices, and without the SLC-sized sparse matrix products.

    Parameters
    ----------
    plane: np.ndarray
        float32 array [N_rows x 2 * N_rg], real and imaginary parts interleaved (a complex64 plane viewed as float32);
        row 0 is the SLC row plane_first_slc_row, so that only the SLC rows needed by the output rows are required
    fa_indptr, fa_indices, fa_data: np.ndarray
        CSR arrays of the azimuth averaging matrix (float64 weights)
    first_row, last_row: int
        Rows of the multilooked grid to compute
    plane_first_slc_row: int
        SLC row (column index of fa) corresponding to the first row of plane
    fr_indptr, fr_indices, fr_data: np.ndarray
        CSR arrays of the transposed slant range averaging matrix (i.e. the CSC arrays of fr_normalized_transposed)
    out: np.ndarray
        complex64 array [last_row - first_row x N_rg_subsampled], output (it can be a strided view)
    """
    num_values = plane.shape[1]
    azimuth_averaged = np.empty(num_values, np.float64)
    for row in range(first_row, last_row):
        for k in range(num_values):
            azimuth_averaged[k] = 0.0
        for jj in range(fa_indptr[row], fa_indptr[row + 1]):
            weight = fa_data[jj]
            slc_row = fa_indices[jj] - plane_first_slc_row
            for k in range(num_values):
                azimuth_averaged[k] += weight * plane[slc_row, k]
        for col in range(out.shape[1]):
            real = 0.0
            imag = 0.0
            for kk in range(fr_indptr[col], fr_indptr[col + 1]):
                weight = fr_data[kk]
                slc_col = fr_indices[kk]
                real += weight * azimuth_averaged[2 * slc_col]
                imag += weight * azimuth_averaged[2 * slc_col + 1]
            out[row - first_row, col] = np.complex64(complex(real, imag))


def _averaging_filter_arrays(
    fa_normalized: spmatrix, fr_normalized_transposed: spmatrix
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    CSR arrays (indptr, indices, float64 data) of the azimuth averaging matrix and of the transposed slant range one

    The matrices built by build_filtering_sparse_matrices() are a CSR and a CSC matrix: their arrays are used as they
    are (no copy), keeping the stored order of the entries, which is the order of the summations of the scipy products.
    (Matrices in other formats are converted: the order of the summations, and so the last bit of the result, may then
    differ from the one of the scipy products.)
    """
    fa = fa_normalized.tocsr()
    fr = fr_normalized_transposed.T.tocsr()
    return (
        fa.indptr,
        fa.indices,
        np.asarray(fa.data, dtype=np.float64),
        fr.indptr,
        fr.indices,
        np.asarray(fr.data, dtype=np.float64),
    )


def multilook_pauli_covariance_blocks(
    slc1_hh: np.ndarray,
    slc1_xp: np.ndarray,
    slc1_vv: np.ndarray,
    slc2_hh: np.ndarray,
    slc2_xp: np.ndarray,
    slc2_vv: np.ndarray,
    *,
    fa_normalized: spmatrix,
    fr_normalized_transposed: spmatrix,
    num_az_subsampled: int,
    num_rg_subsampled: int,
    az_rows: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Multilooked Pauli covariance blocks of a pair of acquisitions

    With k1 and k2 the Pauli scattering vectors of the first and second acquisition, the blocks of the 6x6 covariance
    matrix T6 needed by the phi0 estimation are computed: T11 = <k1 k1^H>, T22 = <k2 k2^H> and Omega12 = <k1 k2^H>.
    The multilook uses the same sparse averaging matrices of mpmb_covariance_estimation() (see coherence_estimation()),
    so the output is on the same grid of the coherence, regardless of the upsampling factor.

    The multilook can be limited to a range of azimuth lines of the coherence grid (az_rows): only the SLC lines under
    the averaging windows of those lines are used, so that the temporary data have the size of the requested lines and
    not the size of the SLCs. The values of the requested lines are the same obtained for the whole grid, provided that
    the SLC lines of the range are enough to make planes of at least 256 KiB (see the comment on the products below).
    Without az_rows all the SLC lines are used.

    T11 and T22 are Hermitian: only their lower triangle (diagonal included) is multilooked, the upper triangle is its
    complex conjugate. The eigendecomposition of the next steps uses only the lower triangle.

    Parameters
    ----------
    slc1_hh, slc1_xp, slc1_vv: np.ndarray
        SLCs of the first acquisition in the HH, XP, VV polarizations, each of dimensions [N_az x N_rg]
    slc2_hh, slc2_xp, slc2_vv: np.ndarray
        SLCs of the second acquisition in the HH, XP, VV polarizations, each of dimensions [N_az x N_rg]
    fa_normalized: spmatrix
        Azimuth normalized sparse averaging matrix (see build_filtering_sparse_matrices)
    fr_normalized_transposed: spmatrix
        Slant range normalized sparse averaging matrix (see build_filtering_sparse_matrices)
    num_az_subsampled: int
        Number of azimuth samples of the multilooked output
    num_rg_subsampled: int
        Number of slant range samples of the multilooked output
    az_rows: tuple[int, int] | None
        First (included) and last (excluded) azimuth lines of the coherence grid to compute.
        If None, all the num_az_subsampled lines are computed.

    Returns
    -------
    t11: np.ndarray
        Covariance of the first acquisition, of dimensions [N_rows x N_rg_subsampled x 3 x 3]
    t22: np.ndarray
        Covariance of the second acquisition, of dimensions [N_rows x N_rg_subsampled x 3 x 3]
    omega12: np.ndarray
        Cross-covariance between the two acquisitions, of dimensions [N_rows x N_rg_subsampled x 3 x 3]
    where N_rows is N_az_subsampled, or the number of lines in az_rows.
    """
    slc_shape = (fa_normalized.shape[1], fr_normalized_transposed.shape[0])
    for slc in (slc1_hh, slc1_xp, slc1_vv, slc2_hh, slc2_xp, slc2_vv):
        if slc.shape != slc_shape:
            raise ValueError(f"SLC {slc.shape} vs sparse averaging matrices {slc_shape}: unexpected grid mismatch")
    if (fa_normalized.shape[0], fr_normalized_transposed.shape[1]) != (num_az_subsampled, num_rg_subsampled):
        raise ValueError(
            f"Sparse averaging matrices {(fa_normalized.shape[0], fr_normalized_transposed.shape[1])} vs "
            f"multilooked grid {(num_az_subsampled, num_rg_subsampled)}: unexpected grid mismatch"
        )
    first_row, last_row = (0, num_az_subsampled) if az_rows is None else az_rows
    if not 0 <= first_row <= last_row <= num_az_subsampled:
        raise ValueError(f"Azimuth lines {az_rows} out of the multilooked grid of {num_az_subsampled} lines")

    block_shape = (last_row - first_row, num_rg_subsampled, _NUM_POLS, _NUM_POLS)
    t11 = np.zeros(block_shape, dtype=np.complex64)
    t22 = np.zeros(block_shape, dtype=np.complex64)
    omega12 = np.zeros(block_shape, dtype=np.complex64)

    fa_indptr, fa_indices, fa_data, fr_indptr, fr_indices, fr_data = _averaging_filter_arrays(
        fa_normalized, fr_normalized_transposed
    )

    if az_rows is None:
        first_slc_row, slc_rows = 0, slice(None)
    else:
        # SLC lines under the averaging windows of the requested lines (the others are not needed)
        slc_rows_used = fa_indices[fa_indptr[first_row] : fa_indptr[last_row]]
        if slc_rows_used.size == 0:
            return t11, t22, omega12
        first_slc_row = int(slc_rows_used.min())
        slc_rows = slice(first_slc_row, int(slc_rows_used.max()) + 1)

    pauli1 = _pauli_vector(slc1_hh[slc_rows], slc1_xp[slc_rows], slc1_vv[slc_rows])
    pauli2 = _pauli_vector(slc2_hh[slc_rows], slc2_xp[slc_rows], slc2_vv[slc_rows])

    def multilook_product(block: np.ndarray, product: np.ndarray, p: int, q: int) -> None:
        _filter_rows(
            np.ascontiguousarray(product).view(np.float32),
            fa_indptr,
            fa_indices,
            fa_data,
            first_row,
            last_row,
            first_slc_row,
            fr_indptr,
            fr_indices,
            fr_data,
            block[:, :, p, q],
        )

    lower_triangle = [(p, q) for p in range(_NUM_POLS) for q in range(p + 1)]

    # The products of two Pauli channels are written with the very same expression of the full-size implementation,
    # (channel of the Pauli vector) * np.conj(channel), as the operand of the call that multilooks it. This matters
    # for the last bit of the imaginary part of the products: the complex product of numpy uses fused multiply-add
    # instructions, so it is not commutative in floating point, and when the conjugate (a temporary array of at least
    # 256 KiB) is the second operand numpy reuses it for the result, computing conj(channel) * channel instead. Writing
    # the products in a different way (e.g. keeping the conjugates, or using out=) changes some bits of the result in
    # the numpy versions that do it. Also the size of the arrays matters, so the tiles must not be too small (see
    # _PHI0_TILE_MIN_SLC_PIXELS).

    # Omega12 and T22 use the conjugate of the second acquisition...
    for p in range(_NUM_POLS):
        for q in range(_NUM_POLS):
            multilook_product(omega12, pauli1[..., p] * np.conj(pauli2[..., q]), p, q)
    for p, q in lower_triangle:
        multilook_product(t22, pauli2[..., p] * np.conj(pauli2[..., q]), p, q)
    del pauli2

    # ... while T11 the one of the first acquisition
    for p, q in lower_triangle:
        multilook_product(t11, pauli1[..., p] * np.conj(pauli1[..., q]), p, q)

    for covariance in (t11, t22):
        for p in range(_NUM_POLS):
            for q in range(p + 1, _NUM_POLS):
                covariance[:, :, p, q] = np.conj(covariance[:, :, q, p])

    return t11, t22, omega12


def _phi0_tile_limits(num_az: int, num_rg: int, num_az_subsampled: int, window_az: int, num_threads: int) -> list[int]:
    """
    Limits of the tiles of azimuth lines of the coherence grid that are processed together by the phi0 estimation

    The tile i covers the lines from limits[i] (included) to limits[i + 1] (excluded), and the tiles have the same
    number of lines (give or take one). Their number is chosen so that:

    - a tile covers about _PHI0_TILE_SLC_PIXELS pixels of the SLCs, unless the SLC lines shared with the next tile (the
      lines under the averaging windows of both tiles, i.e. the length of the window minus the azimuth decimation)
      would be more than _PHI0_TILE_MAX_OVERLAP times the SLC lines of the tile: the tile is then longer;
    - with several threads, the number of tiles is a multiple of the number of threads (the nearest to the one given by
      the previous point), so that all the threads have the same amount of work;
    - no tile covers less than _PHI0_TILE_MIN_SLC_PIXELS pixels of the SLCs: this limit has the priority over the others,
      so for small images the tiles may be fewer than the threads.

    Parameters
    ----------
    num_az, num_rg: int
        Dimensions of the SLCs
    num_az_subsampled: int
        Number of azimuth lines of the coherence grid
    window_az: int
        Number of SLC lines under the averaging window of a line of the coherence grid
    num_threads: int
        Number of threads that process the tiles

    Returns
    -------
    limits: list[int]
        Limits of the tiles, from 0 to num_az_subsampled
    """
    decimation_az = max(num_az / max(num_az_subsampled, 1), 1.0)
    slc_pixels_per_line = max(num_rg, 1) * decimation_az
    overlap_az = max(window_az - decimation_az, 0.0)
    lines = max(
        _PHI0_TILE_SLC_PIXELS / slc_pixels_per_line,
        overlap_az / (_PHI0_TILE_MAX_OVERLAP * decimation_az),
    )
    num_tiles = max(-(-num_az_subsampled // max(math.ceil(lines), 1)), 1)
    if num_threads > 1:
        num_tiles = num_threads * max((num_tiles + num_threads // 2) // num_threads, 1)
    # The shortest tile of the balanced partition has num_az_subsampled // num_tiles lines
    min_lines = max(math.ceil(_PHI0_TILE_MIN_SLC_PIXELS / slc_pixels_per_line), 1)
    num_tiles = max(min(num_tiles, num_az_subsampled // min_lines), 1)
    return [tile * num_az_subsampled // num_tiles for tile in range(num_tiles + 1)]


def _phi0_num_threads() -> int:
    """
    Number of worker threads of the phi0 estimation: the one of the numba parallel kernels of the FH processing, i.e. the
    number of threads of the job order (set with nb.set_num_threads() when the processing starts), which by default is
    the number of available cores (NUMBA_NUM_THREADS)
    """
    return max(int(nb.get_num_threads()), 1)


def _phi0_from_covariance_blocks(
    t11: np.ndarray,
    t22: np.ndarray,
    omega12: np.ndarray,
    kz: np.ndarray,
    rg_decor: np.ndarray | None,
    pi_matrix: np.ndarray,
    ground_coherence: np.ndarray,
    *,
    return_debug: bool = False,
) -> tuple[np.ndarray, ...] | None:
    """
    Steps 2 to 5 of estimate_polinsar_rg_decor_phi0_from_slc_pair() for a group of lines of the coherence grid

    All the operations are performed independently on each pixel, so they give the same result for the pixels of the
    group and for the same pixels in the whole grid.

    Parameters
    ----------
    t11, t22, omega12: np.ndarray
        Multilooked Pauli covariance blocks of the lines, each of dimensions [N_rows x N_rg_subsampled x 3 x 3]
    kz: np.ndarray
        Vertical wavenumber of the pair on the lines, of dimensions [N_rows x N_rg_subsampled]
    rg_decor: np.ndarray | None
        Range spectral decorrelation factor of the pair on the lines, of dimensions [N_rows x N_rg_subsampled]
    pi_matrix: np.ndarray
        Output, whitened coherency matrix of the lines, of dimensions [N_rows x N_rg_subsampled x 3 x 3] (NaN where the
        pixel is not valid)
    ground_coherence: np.ndarray
        Output, complex ground coherence of the lines, of dimensions [N_rows x N_rg_subsampled] (NaN where the pixel is
        not valid)
    return_debug: bool
        If True, the data needed by the debug figures are returned (NEW ALGORITHM DEBUG, to be removed)

    Returns
    -------
    debug_data: tuple[np.ndarray, ...] | None
        If return_debug and there are valid pixels: coherences with maximum and minimum phase before the range
        decorrelation compensation, kz, coherence with minimum phase after the range decorrelation compensation and
        ground coherence, of the valid pixels. Otherwise None.
    """
    # Valid pixels: strictly positive and finite power (first Pauli channel) in both acquisitions
    valid = (
        (t11[..., 0, 0].real > _EPS)
        & (t22[..., 0, 0].real > _EPS)
        & np.isfinite(t11[..., 0, 0])
        & np.isfinite(t22[..., 0, 0])
    )

    # 2. Whitened coherency matrix Pi = Tavg^(-1/2) Omega12 Tavg^(-1/2)
    pi_matrix[...] = np.nan
    ground_coherence[...] = np.nan
    if valid.any():
        whitening = _inverse_sqrt_hermitian((t11[valid] + t22[valid]) / 2)
        pi_matrix[valid] = whitening @ omega12[valid] @ whitening
    valid = valid & np.all(np.isfinite(pi_matrix), axis=(-2, -1))
    if not valid.any():
        return None

    # 3. Coherences with maximum and minimum phase. For a correct result use here minus kz (together with the "X1"
    # solution of compute_ground_phase())
    kz_sign = -1
    pi_valid = pi_matrix[valid]
    kz_valid = kz_sign * kz[valid]
    phamax_coh, phamin_coh = coh_pha_max_min_from_pi(pi_valid, kz_valid)
    debug_data = (phamax_coh, phamin_coh, kz_valid) if return_debug else ()

    # 4. Range spectral decorrelation compensation, then remove the coherences with modulus larger than one
    if rg_decor is not None:
        phamax_coh = clip_coherence_modulus(phamax_coh / rg_decor[valid])
        phamin_coh = clip_coherence_modulus(phamin_coh / rg_decor[valid])

    # 5. Ground coherence and phase
    ground_coherence[valid] = compute_ground_phase(phamax_coh, phamin_coh)

    return debug_data + (phamin_coh, ground_coherence[valid]) if return_debug else None


def estimate_polinsar_rg_decor_phi0_from_slc_pair(
    slc1_hh: np.ndarray,
    slc1_xp: np.ndarray,
    slc1_vv: np.ndarray,
    slc2_hh: np.ndarray,
    slc2_xp: np.ndarray,
    slc2_vv: np.ndarray,
    kz: np.ndarray,
    *,
    rg_decor: np.ndarray | None = None,
    fa_normalized: np.ndarray,
    fr_normalized_transposed: np.ndarray,
    num_az_subsampled: int,
    num_rg_subsampled: int,
    save_dir: Path | None = None,  # NEW ALGORITHM DEBUG, to be removed
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    PolInSAR ground phase screen phi0 of one pair of acquisitions

    The phase screen is estimated, on the coherence grid, with the following steps:

    1. Pauli covariance blocks T11, T22 and Omega12 of the two SLCs, multilooked as the coherence;
    2. whitened coherency matrix Pi = Tavg^(-1/2) Omega12 Tavg^(-1/2), with Tavg = (T11 + T22) / 2;
    3. coherences with maximum and minimum phase from the polar decomposition of Pi, using -kz;
    4. (optional) division of both coherences by the range spectral decorrelation factor, followed by the
       normalization of the ones with modulus larger than one;
    5. ground coherence as the intersection of the unit circle and the half-line passing through the two coherences
       (see compute_ground_phase()), whose angle is the ground phase phi0.

    Pixels with non positive or not finite power (first Pauli channel), or with a not finite Pi matrix, are set to NaN.

    The coherence grid is processed in tiles of consecutive azimuth lines, by several threads (as many as the ones of
    the numba parallel kernels, i.e. the number of threads of the job order): the temporary data of the SLC grid (Pauli
    vectors, products) exist only for the SLC lines of the tiles being processed, and not for the whole SLCs. Each pixel
    is computed independently of the others, so the output does not depend on the tiling and on the number of threads.

    Parameters
    ----------
    slc1_hh, slc1_xp, slc1_vv: np.ndarray
        SLCs of the first acquisition i in the HH, XP, VV polarizations, each of dimensions [N_az x N_rg]
    slc2_hh, slc2_xp, slc2_vv: np.ndarray
        SLCs of the second acquisition j in the HH, XP, VV polarizations, each of dimensions [N_az x N_rg]
    kz: np.ndarray
        Vertical wavenumber of the pair (kz_i - kz_j) [rad/m], on the coherence grid
        of dimensions [N_az_subsampled x N_rg_subsampled]
    rg_decor: np.ndarray | None
        Range spectral decorrelation factor of the pair, on the coherence grid
        of dimensions [N_az_subsampled x N_rg_subsampled]. If None, no compensation is applied.
    fa_normalized: spmatrix
        Azimuth normalized sparse averaging matrix (see build_filtering_sparse_matrices)
    fr_normalized_transposed: spmatrix
        Slant range normalized sparse averaging matrix (see build_filtering_sparse_matrices)
    num_az_subsampled: int
        Number of azimuth samples of the coherence grid
    num_rg_subsampled: int
        Number of slant range samples of the coherence grid
    save_dir: Path | None
        Debug folder of this pair, named pair_<i>_<j>: if given, debug figures are saved there

    Returns
    -------
    phi0: np.ndarray
        Ground phase screen [rad], of dimensions [N_az_subsampled x N_rg_subsampled]
    ground_coherence: np.ndarray
        Complex ground coherence, whose angle is phi0, of dimensions [N_az_subsampled x N_rg_subsampled]
    pi_matrix: np.ndarray
        Whitened coherency matrix Pi, of dimensions [N_az_subsampled x N_rg_subsampled x 3 x 3]
    """
    if save_dir is not None:  # NEW ALGORITHM DEBUG, to be removed
        from bps.l2a_processor.fh.new_algo_debug_plots import plot_kz_debug

        plot_kz_debug(kz, title_pair=save_dir.name, out_path=save_dir.joinpath("kz.png"))
    # NEW ALGORITHM DEBUG END

    img_shape = (int(num_az_subsampled), int(num_rg_subsampled))
    if kz.shape != img_shape:
        raise ValueError(f"kz {kz.shape} vs multilooked covariance {img_shape}: unexpected grid mismatch")
    if rg_decor is not None and rg_decor.shape != img_shape:
        raise ValueError(f"rg_decor {rg_decor.shape} vs multilooked covariance {img_shape}: unexpected grid mismatch")

    phi0 = np.empty(img_shape, dtype=np.float32)
    ground_coherence = np.empty(img_shape, dtype=np.complex64)
    pi_matrix = np.empty(img_shape + (_NUM_POLS, _NUM_POLS), dtype=np.complex64)

    # The grid is processed in tiles of consecutive azimuth lines: the temporary data (Pauli vectors, covariances) of a
    # tile are small, and the tiles are independent, so they are processed in parallel. Every pixel is computed on its
    # own, so the output does not depend on the tiling and on the number of threads. The tiles have the same number of
    # lines (give or take one), so that none of them is much smaller than the others.
    num_threads = _phi0_num_threads()
    window_az = int(fa_normalized.getnnz(axis=1).max(initial=1))
    tile_limits = _phi0_tile_limits(slc1_hh.shape[0], slc1_hh.shape[1], img_shape[0], window_az, num_threads)
    tiles = list(pairwise(tile_limits))

    # The floating point error handling of numpy is per thread: the worker threads use the one of the calling thread
    floating_point_errors = np.geterr()

    def estimate_tile(az_rows: tuple[int, int]) -> tuple[np.ndarray, ...] | None:
        first_row, last_row = az_rows
        with np.errstate(**floating_point_errors):
            # 1. Multilooked Pauli covariance blocks (only the ones needed, not the whole T6 matrix). A grid made of a
            # single tile is multilooked with all the SLC lines, exactly as the full-size implementation does
            t11, t22, omega12 = multilook_pauli_covariance_blocks(
                slc1_hh,
                slc1_xp,
                slc1_vv,
                slc2_hh,
                slc2_xp,
                slc2_vv,
                fa_normalized=fa_normalized,
                fr_normalized_transposed=fr_normalized_transposed,
                num_az_subsampled=num_az_subsampled,
                num_rg_subsampled=num_rg_subsampled,
                az_rows=az_rows if len(tiles) > 1 else None,
            )
            # 2. to 5. Whitening, extreme phase coherences, range decorrelation compensation, ground coherence
            debug_data = _phi0_from_covariance_blocks(
                t11,
                t22,
                omega12,
                kz[first_row:last_row],
                None if rg_decor is None else rg_decor[first_row:last_row],
                pi_matrix[first_row:last_row],
                ground_coherence[first_row:last_row],
                return_debug=save_dir is not None,
            )
            phi0[first_row:last_row] = np.angle(ground_coherence[first_row:last_row])
        return debug_data

    num_threads = min(num_threads, len(tiles))
    if num_threads > 1:
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [executor.submit(estimate_tile, tile) for tile in tiles]
            try:
                debug_tiles = [future.result() for future in futures]
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    else:
        debug_tiles = [estimate_tile(tile) for tile in tiles]

    if save_dir is not None:  # NEW ALGORITHM DEBUG, to be removed
        from bps.l2a_processor.fh.new_algo_debug_plots import (
            log_ground_phase_verification,
            plot_phamax_vs_phamin_scatter,
        )

        # Data of the valid pixels of the whole grid, in the order of the pixels (tiles are in the order of the lines)
        valid_tiles = [debug_data for debug_data in debug_tiles if debug_data is not None]
        if valid_tiles:
            phamax_coh, phamin_coh, kz_valid, phamin_coh_decorrelated, ground_coherence_valid = (
                np.concatenate(arrays) for arrays in zip(*valid_tiles)
            )
            plot_phamax_vs_phamin_scatter(
                phamax_coh,
                phamin_coh,
                kz_valid,
                out_path=save_dir.joinpath("phamax_vs_phamin_scatter.png"),
                title_pair=save_dir.name,
                max_points=15000,
            )
            log_ground_phase_verification(ground_coherence_valid, phamin_coh_decorrelated, title_pair=save_dir.name)
        bps_logger.info(f"slc shape {slc1_hh.shape}")
        bps_logger.info(f"phi0 shape {ground_coherence.shape}")
    # NEW ALGORITHM DEBUG END

    return phi0, ground_coherence, pi_matrix


# --------------------------------------------------------------------------------------------------------------------
# Family-based dual baseline selection
# --------------------------------------------------------------------------------------------------------------------


def kz_is_valid(kz: np.ndarray, kz_min: float = 0.02, kz_max: float = 0.2, use_kz_mask: bool = False) -> np.ndarray:
    """
    Mask of the valid vertical wavenumbers

    Parameters
    ----------
    kz: np.ndarray
        Vertical wavenumbers [rad/m]
    kz_min: float
        Lower limit of |kz| [rad/m], excluded (used only if use_kz_mask is True)
    kz_max: float
        Upper limit of |kz| [rad/m], excluded (used only if use_kz_mask is True)
    use_kz_mask: bool
        If True, kz is valid when finite and kz_min < |kz| < kz_max; if False, when finite

    Returns
    -------
    valid: np.ndarray
        Boolean mask, same dimensions of kz
    """
    if not use_kz_mask:
        return np.isfinite(kz)
    return np.isfinite(kz) & (np.abs(kz) > kz_min) & (np.abs(kz) < kz_max)


def _build_full_pair_matrix(flat_stack: np.ndarray, num_imms: int) -> np.ndarray:
    """
    Stack of the baseline combinations to full matrix of the acquisition pairs

    Converts a stack of dimensions [N x N_az x N_rg], where N is the number of baseline combinations in the order of
    itertools.combinations(range(num_imms), 2), into the full matrix [N_az x N_rg x M x M], to be accessed as
    full_matrix[:, :, i, j] by _select_best_acquisition_pair().
    The lower triangle is filled with the Hermitian symmetric of the upper one for the complex coherences
    (full[j, i] = conj(full[i, j])), and with the antisymmetric one for the real wavenumbers (full[j, i] = -full[i, j]).

    Parameters
    ----------
    flat_stack: np.ndarray
        Coherences (complex) or vertical wavenumbers (real) for each baseline combination,
        of dimensions [N x N_az x N_rg]
    num_imms: int
        Number of acquisitions M of the stack

    Returns
    -------
    full_matrix: np.ndarray
        Full matrix of dimensions [N_az x N_rg x M x M], same data type of the input
    """
    combos = list(combinations(range(num_imms), 2))
    if len(combos) != flat_stack.shape[0]:
        raise ValueError(
            f"num_imms={num_imms} implies {len(combos)} combinations, but flat_stack has N={flat_stack.shape[0]}"
        )

    n_az, n_rg = flat_stack.shape[1], flat_stack.shape[2]
    full = np.zeros((n_az, n_rg, num_imms, num_imms), dtype=flat_stack.dtype)
    is_complex = np.iscomplexobj(flat_stack)
    for n, (i, j) in enumerate(combos):
        full[:, :, i, j] = flat_stack[n]
        full[:, :, j, i] = np.conj(flat_stack[n]) if is_complex else -flat_stack[n]
    return full


def _select_best_acquisition_pair(
    coh_matrix: np.ndarray,
    kz_matrix: np.ndarray,
    *,
    spacing_days: int,
    kz_min: float,
    kz_max: float,
    use_kz_mask: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Strongest valid coherence of one temporal baseline family, for each pixel

    The candidate pairs are (i, i + 1) for spacing_days = 3 and (i, i + 2) for spacing_days = 6. A candidate is
    valid if its coherence is finite and its kz is valid (see kz_is_valid()). The valid candidate with the highest
    |coherence| is selected. Pixels without any valid candidate get coherence = 0 and kz = 0.

    Note: for these pixels, the returned pair is the first candidate (it is the argmax of all -inf scores):
    use kz == 0 to identify them.

    Parameters
    ----------
    coh_matrix: np.ndarray
        Coherences of all the acquisition pairs, of dimensions [N_az x N_rg x M x M], see _build_full_pair_matrix()
    kz_matrix: np.ndarray
        Vertical wavenumbers [rad/m] of all the acquisition pairs, of dimensions [N_az x N_rg x M x M]
    spacing_days: int
        Temporal baseline of the family: 3 or 6 [days]
    kz_min: float
        Lower limit of |kz| [rad/m], excluded
    kz_max: float
        Upper limit of |kz| [rad/m], excluded
    use_kz_mask: bool
        Flag to apply the kz limits (see kz_is_valid())

    Returns
    -------
    best_coh: np.ndarray
        Selected coherence, of dimensions [N_az x N_rg]
    best_kz: np.ndarray
        Vertical wavenumber of the selected pair [rad/m], of dimensions [N_az x N_rg]
    best_pair: np.ndarray
        Indices (i, j) of the selected pair, of dimensions [N_az x N_rg x 2] and type int16
    """
    pairs = acquisition_pairs(coh_matrix.shape[2], spacing_days=spacing_days)
    coherences = np.stack([coh_matrix[:, :, ii, jj] for ii, jj in pairs], axis=-1)
    kzs = np.stack([kz_matrix[:, :, ii, jj] for ii, jj in pairs], axis=-1)

    # Score of each candidate: |coherence|, -inf if the candidate is not valid
    score = np.abs(coherences)
    score[~np.isfinite(score)] = -np.inf
    score[~kz_is_valid(kzs, kz_min=kz_min, kz_max=kz_max, use_kz_mask=use_kz_mask)] = -np.inf

    best_idx = np.argmax(score, axis=-1)  # dimensions [N_az x N_rg]
    best_score = np.take_along_axis(score, best_idx[..., None], axis=-1)[..., 0]
    best_coh = np.take_along_axis(coherences, best_idx[..., None], axis=-1)[..., 0]
    best_kz = np.take_along_axis(kzs, best_idx[..., None], axis=-1)[..., 0]
    no_valid_candidate = ~np.isfinite(best_score)
    best_coh[no_valid_candidate] = 0
    best_kz[no_valid_candidate] = 0

    pairs_arr = np.asarray(pairs, dtype=np.int16)
    return best_coh, best_kz, pairs_arr[best_idx]


def _log_dual_baseline_selection(
    pairs_3day: np.ndarray,
    pairs_6day: np.ndarray,
    coherence_kz_min_mat: np.ndarray,
    coherence_kz_max_mat: np.ndarray,
    vertical_wavenumber_min_mat: np.ndarray,
    vertical_wavenumber_max_mat: np.ndarray,
    vertical_wavenumbers_stacked: np.ndarray,
    num_imms: int,
    kz_min: float,
    kz_max: float,
) -> None:
    """
    NEW ALGORITHM DEBUG, to be removed: log a summary of the dual baseline selection
    """
    bps_logger.info(f"NEW ALGO DEBUG: baseline pair kz validity limits min: {kz_min}, max: {kz_max}")

    # How many pixels have selected each pair
    bps_logger.info("NEW ALGO DEBUG: _debug_pairs")
    for family, pairs in (("pairs_3day", pairs_3day), ("pairs_6day", pairs_6day)):
        unique_pairs, counts = np.unique(pairs.reshape(-1, 2), axis=0, return_counts=True)
        bps_logger.info(f"NEW ALGO DEBUG: {family} distribution: {list(zip(unique_pairs.tolist(), counts.tolist()))}")

    for name, coherence in (
        ("coherence_kz_min_mat", coherence_kz_min_mat),
        ("coherence_kz_max_mat", coherence_kz_max_mat),
    ):
        bps_logger.info(f"NEW ALGO DEBUG: {name} non-zero: {(coherence != 0).sum()}, zero: {(coherence == 0).sum()}")

    for idx, pair in enumerate(combinations(range(num_imms), 2)):
        kz_pair = vertical_wavenumbers_stacked[idx, :, :]
        bps_logger.info(
            f"NEW ALGO DEBUG: pair: {pair}, wavenumber nanmean: {np.nanmean(kz_pair)}, "
            f"nanmax: {np.nanmax(kz_pair)}, nanmin: {np.nanmin(kz_pair)}"
        )

    # A family without any valid pair is flagged by kz == 0 (see _select_best_acquisition_pair)
    for name, kz_mat in (("min", vertical_wavenumber_min_mat), ("max", vertical_wavenumber_max_mat)):
        frac_family_invalid = (kz_mat == 0).mean()
        bps_logger.info(f"NEW ALGO DEBUG: {name}-|kz| family invalid in {frac_family_invalid * 100:.1f}% of pixels")


def select_dual_baseline_coherences(
    optimized_coherence_mat: np.ndarray,
    vertical_wavenumbers_stacked: np.ndarray,
    num_imms: int,
    *,
    kz_min: float = 0.02,
    kz_max: float = 0.2,
    use_kz_mask: bool = True,
    save_dir: Path | None = None,  # NEW ALGORITHM DEBUG, to be removed
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """
    Family-based dual baseline selection

    Replaces the original selection of the baselines with minimum and maximum |kz|. For each pixel:

    1. the best coherence of the 3-day family (pairs (i, i + 1)) and the best of the 6-day family (pairs (i, i + 2))
       are selected, as the ones with the highest |coherence| among the pairs with valid kz
       (kz_min < |kz| < kz_max, see _select_best_acquisition_pair());
    2. the two selected baselines are sorted by |kz|, to keep the convention of the original algorithm
       (coherence_kz_min_mat, coherence_kz_max_mat, and forest height = kh / |vertical_wavenumber_max_mat|).
       The sorting is done pixel by pixel, without assuming that the 6-day family has the larger |kz|.

    If a family has no valid pair in a pixel, its coherence and kz are set to 0, so that kz_min is 0 for that pixel
    (the caller masks the pixels with zero kz).

    Parameters
    ----------
    optimized_coherence_mat: np.ndarray
        Optimized coherence of each baseline combination, of dimensions [N x N_az x N_rg]
        (N baseline combinations in the order of itertools.combinations(range(num_imms), 2))
    vertical_wavenumbers_stacked: np.ndarray
        Vertical wavenumber [rad/m] of each baseline combination, of dimensions [N x N_az x N_rg]
    num_imms: int
        Number of acquisitions M of the stack
    kz_min: float
        Lower limit of the valid |kz| [rad/m], excluded.
        Default: same value of BASELINE_PAIR_KZ_VALIDITY_LIMIT_MIN in fh_commands.py
    kz_max: float
        Upper limit of the valid |kz| [rad/m], excluded.
        Default: same value of BASELINE_PAIR_KZ_VALIDITY_LIMIT_MAX in fh_commands.py
    use_kz_mask: bool
        Flag to apply the kz limits
    save_dir: Path | None
        Debug folder: if given, debug figures are saved there

    Returns
    -------
    coherence_kz_min_mat: np.ndarray
        Coherence of the selected baseline with the smaller |kz|, of dimensions [N_az x N_rg]
    coherence_kz_max_mat: np.ndarray
        Coherence of the selected baseline with the larger |kz|, of dimensions [N_az x N_rg]
    vertical_wavenumber_min_mat: np.ndarray
        Smaller |kz| of the two selected baselines [rad/m], of dimensions [N_az x N_rg]
    vertical_wavenumber_max_mat: np.ndarray
        Larger |kz| of the two selected baselines [rad/m], of dimensions [N_az x N_rg]
    selected_pairs: dict[str, np.ndarray]
        Indices (i, j) of the pair selected in each pixel, of dimensions [N_az x N_rg x 2],
        for the 3-day family ("pairs_3day") and for the 6-day family ("pairs_6day").
        Pixels without a valid pair (kz == 0) report the first candidate pair of the family.
    """
    coh_mnm = _build_full_pair_matrix(optimized_coherence_mat, num_imms)
    kz_mnm = _build_full_pair_matrix(vertical_wavenumbers_stacked, num_imms)

    # Best pair of each temporal baseline family
    coh_3day, kz_3day, pairs_3day = _select_best_acquisition_pair(
        coh_mnm, kz_mnm, spacing_days=3, kz_min=kz_min, kz_max=kz_max, use_kz_mask=use_kz_mask
    )
    coh_6day, kz_6day, pairs_6day = _select_best_acquisition_pair(
        coh_mnm, kz_mnm, spacing_days=6, kz_min=kz_min, kz_max=kz_max, use_kz_mask=use_kz_mask
    )

    # Explicit reordering by |kz|, pixel by pixel
    is_3day_min = np.abs(kz_3day) <= np.abs(kz_6day)
    vertical_wavenumber_min_mat = np.where(is_3day_min, kz_3day, kz_6day)
    vertical_wavenumber_max_mat = np.where(is_3day_min, kz_6day, kz_3day)
    coherence_kz_min_mat = np.where(is_3day_min, coh_3day, coh_6day)
    coherence_kz_max_mat = np.where(is_3day_min, coh_6day, coh_3day)

    # NEW ALGORITHM DEBUG, to be removed: log of the selection
    _log_dual_baseline_selection(
        pairs_3day,
        pairs_6day,
        coherence_kz_min_mat,
        coherence_kz_max_mat,
        vertical_wavenumber_min_mat,
        vertical_wavenumber_max_mat,
        vertical_wavenumbers_stacked,
        num_imms,
        kz_min,
        kz_max,
    )
    # NEW ALGORITHM DEBUG END

    if save_dir is not None:  # NEW ALGORITHM DEBUG, to be removed
        from bps.l2a_processor.fh.new_algo_debug_plots import plot_dual_baseline_selection

        plot_dual_baseline_selection(coh_mnm, kz_mnm, num_imms, pairs_3day, pairs_6day, save_dir)
    # NEW ALGORITHM DEBUG END

    return (
        coherence_kz_min_mat,
        coherence_kz_max_mat,
        vertical_wavenumber_min_mat,
        vertical_wavenumber_max_mat,
        {"pairs_3day": pairs_3day, "pairs_6day": pairs_6day},
    )
