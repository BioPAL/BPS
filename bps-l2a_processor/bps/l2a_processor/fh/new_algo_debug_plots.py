# Project: BIOMASS Processing Suite (BPS)
#
# Copyright (c) 2025, ARESYS S.r.l.
# Developed under contract with the European Space Agency (ESA)
#
# SPDX-License-Identifier: MIT

"""
New FH algorithm debug plots
----------------------------

Debug figures and logs of the new FH algorithm (work in progress).

This module is imported only when the debug folder is enabled (``DEBUG_FIGS_FLAG`` in ``fh_commands.py``) and it can be
removed together with the blocks marked with ``NEW ALGORITHM DEBUG`` in ``fh_commands.py`` and ``new_algo_utils.py``.
matplotlib is not a dependency of the processor, hence this module must never be imported at the top of other modules.

The figures are built with the object oriented matplotlib API, without pyplot: no global state is touched
(no backend selection, no figure left open).
"""

from pathlib import Path

import numpy as np
from bps.common import bps_logger
from bps.l2a_processor.fh.new_algo_utils import acquisition_pairs
from matplotlib import colormaps
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure


def _save_figure(fig: Figure, out_path: Path, dpi: int | None = None) -> None:
    """
    Save a figure to out_path, creating the output folder if needed
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)


def _save_map(image: np.ndarray, title: str, out_path: Path) -> None:
    """
    Save the map of a [N_az x N_rg] image, with colorbar
    """
    fig = Figure()
    ax = fig.subplots()
    im = ax.imshow(image, cmap="jet")
    ax.axis("tight")
    fig.colorbar(im, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("range pixels")
    ax.set_ylabel("azimuth pixels")
    _save_figure(fig, out_path)


def _subsample(*arrays: np.ndarray, max_points: int) -> tuple[np.ndarray, ...]:
    """
    Random subsampling (fixed seed) of 1D arrays of the same size, to at most max_points points
    """
    if arrays[0].size <= max_points:
        return arrays
    idx = np.random.default_rng(0).choice(arrays[0].size, max_points, replace=False)
    return tuple(array[idx] for array in arrays)


# --------------------------------------------------------------------------------------------------------------------
# PolInSAR ground phase estimation
# --------------------------------------------------------------------------------------------------------------------


def plot_kz_debug(kz_matrix: np.ndarray, title_pair: str, out_path: Path) -> None:
    """
    Map and histogram of the vertical wavenumber of a pair, to check sign, values and spatial distribution

    Parameters
    ----------
    kz_matrix: np.ndarray
        Vertical wavenumber [rad/m], of dimensions [N_az x N_rg]
    title_pair: str
        Name of the pair, used in the titles
    out_path: Path
        Output figure path
    """
    kz_vals = kz_matrix[np.isfinite(kz_matrix)]
    if kz_vals.size == 0:
        return

    pct_neg = np.nanmean(kz_vals < 0) * 100
    pct_pos = np.nanmean(kz_vals > 0) * 100
    pct_near_zero = np.nanmean(np.abs(kz_vals) < 0.01) * 100
    kz_mean = np.nanmean(kz_vals)

    fig = Figure(figsize=(6, 6))
    ax = fig.subplots(1, 2)

    # Spatial map of kz
    im = ax[0].imshow(kz_matrix, cmap="jet", aspect="auto")
    fig.colorbar(im, ax=ax[0]).set_label("kz [rad/m]")
    ax[0].set_title(f"{title_pair}: kz")
    ax[0].set_xlabel("Range pixels")
    ax[0].set_ylabel("Azimuth pixels")

    # Histogram of kz, with the zero marked
    ax[1].hist(kz_vals.ravel(), bins=60, color="teal", edgecolor="black", alpha=0.7)
    ax[1].axvline(0, color="red", linestyle="--", linewidth=2, label="kz = 0")
    ax[1].set_title(f"kz sign (neg: {pct_neg:.1f}%, pos: {pct_pos:.1f}%)", fontsize=10)
    ax[1].set_xlabel("kz [rad/m]")
    ax[1].set_ylabel("Pixel count")
    ax[1].grid(True)
    ax[1].legend()

    fig.suptitle(
        f"Debug kz {title_pair} | mean: {kz_mean:.4f} rad/m | |kz|<0.01: {pct_near_zero:.2f}% pixel",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    _save_figure(fig, out_path, dpi=150)


def plot_phamax_vs_phamin_scatter(
    coh_phamax: np.ndarray,
    coh_phamin: np.ndarray,
    kz: np.ndarray,
    out_path: Path,
    title_pair: str,
    max_points: int = 15000,
) -> None:
    """
    Scatter plot of the phase of the coherence with maximum phase (canopy dominant) against the one with minimum
    phase (ground dominant), both as phases [rad] and as equivalent heights phase / kz [m].
    The points are expected above the 1:1 line (canopy higher than ground).

    Parameters
    ----------
    coh_phamax: np.ndarray
        Complex coherence with maximum phase, of dimensions [N]
    coh_phamin: np.ndarray
        Complex coherence with minimum phase, of dimensions [N]
    kz: np.ndarray
        Vertical wavenumber used to extract the coherences [rad/m], of dimensions [N]
    out_path: Path
        Output figure path
    title_pair: str
        Name of the pair, used in the titles
    max_points: int
        Maximum number of points of the scatter plots (random subsampling)
    """
    valid = np.isfinite(coh_phamax) & np.isfinite(coh_phamin) & np.isfinite(kz) & (np.abs(kz) > 0.01)

    phi_max = np.angle(coh_phamax[valid])
    phi_min = np.angle(coh_phamin[valid])
    kz_vals = kz[valid]

    # Equivalent heights h = phi / kz [m]
    h_max = phi_max / kz_vals
    h_min = phi_min / kz_vals
    phi_max, phi_min, h_max, h_min = _subsample(phi_max, phi_min, h_max, h_min, max_points=max_points)

    fig = Figure(figsize=(12, 5))
    ax = fig.subplots(1, 2)

    # Phases [rad]
    ax[0].scatter(phi_min, phi_max, s=3, alpha=0.4, c="blue")
    ax[0].plot([-np.pi, np.pi], [-np.pi, np.pi], "r--", label="1:1 Zero Elevation")
    ax[0].set_xlabel("Ground-Dominant Phase [rad] (phi_min)")
    ax[0].set_ylabel("Canopy-Dominant Phase [rad] (phi_max)")
    ax[0].set_title(
        f"{title_pair}: Phases Separation Ground vs Canopy [rad]\n"
        r"✓ Cloud ABOVE 1:1 line is EXPECTED ($k_z > 0$)"
    )
    ax[0].grid(True)
    ax[0].legend()

    # Equivalent heights [m]
    ax[1].scatter(h_min, h_max, s=3, alpha=0.4, c="green")
    h_range = [np.nanpercentile(h_min, 1), np.nanpercentile(h_max, 99)]
    ax[1].plot(h_range, h_range, "r--", label="1:1")
    ax[1].set_xlabel("Observed Ground Height [m] (phi_min/kz)")
    ax[1].set_ylabel("Observed Canopy Height [m] (phi_max/kz)")
    ax[1].set_title(
        "Equivalent Phase Heights (phi/kz)\n✓ Cloud ABOVE 1:1 line confirms PHYSICAL HEIGHT (Canopy > Ground)"
    )
    ax[1].grid(True)
    ax[1].legend()

    fig.tight_layout()
    _save_figure(fig, out_path, dpi=150)


def log_ground_phase_verification(ground_coherence: np.ndarray, phamin_coherence: np.ndarray, title_pair: str) -> None:
    """
    Log how far the estimated ground phase is from the phase of the coherence with minimum phase

    Parameters
    ----------
    ground_coherence: np.ndarray
        Complex ground coherence of the valid pixels, of dimensions [N]
    phamin_coherence: np.ndarray
        Complex coherence with minimum phase of the valid pixels, of dimensions [N]
    title_pair: str
        Name of the pair, used in the log messages
    """
    delta_phi = np.angle(ground_coherence * np.conj(phamin_coherence))
    mean_abs_diff_deg = np.rad2deg(np.nanmean(np.abs(delta_phi)))
    pct_pi_outliers = np.nanmean(np.abs(delta_phi) > (np.pi / 2)) * 100

    bps_logger.info(
        f"PHI0 VERIFICATION, {title_pair}: Mean angular deviation |ptopo - phamin|: {mean_abs_diff_deg:.2f}°"
    )
    bps_logger.info(
        f"PHI0 VERIFICATION, {title_pair}: Fraction of outlier pixels (phase shift > 90°): {pct_pi_outliers:.2f}%"
    )


def save_phi0_screens(phi0_list: list[np.ndarray], pairs: list[list[int]], save_dir: Path) -> None:
    """
    Save the phi0 screens of all the pairs as a numpy array (phi0_list_optimized.npy) and as maps (phi0_<pair>.png)

    Parameters
    ----------
    phi0_list: list[np.ndarray]
        Ground phase screens [rad], one for each pair, each of dimensions [N_az x N_rg]
    pairs: list[list[int]]
        Acquisition pairs [i, j], index-aligned with phi0_list
    save_dir: Path
        Output folder
    """
    save_dir.mkdir(exist_ok=True, parents=True)
    np.save(save_dir.joinpath("phi0_list_optimized.npy"), phi0_list, allow_pickle=False)
    for phi0, pair in zip(phi0_list, pairs):
        _save_map(phi0, f"phi0 {pair}", save_dir.joinpath(f"phi0_{pair}.png"))


# --------------------------------------------------------------------------------------------------------------------
# Family-based dual baseline selection
# --------------------------------------------------------------------------------------------------------------------


def _plot_kz_vs_coherence_per_candidate(
    coh_mnm: np.ndarray,
    kz_mnm: np.ndarray,
    num_imms: int,
    spacing_days: int,
    out_path: Path,
    max_points: int = 20000,
) -> None:
    """
    Scatter plot of |kz| against |coherence|, one color for each candidate pair of a temporal baseline family
    """
    fig = Figure()
    ax = fig.subplots()
    rng = np.random.default_rng(0)
    for ii, jj in acquisition_pairs(num_imms, spacing_days=spacing_days):
        kz_vals = np.abs(kz_mnm[:, :, ii, jj]).ravel()
        coh_vals = np.abs(coh_mnm[:, :, ii, jj]).ravel()
        valid = np.isfinite(kz_vals) & np.isfinite(coh_vals)
        kz_vals, coh_vals = kz_vals[valid], coh_vals[valid]
        if kz_vals.size > max_points:
            idx = rng.choice(kz_vals.size, max_points, replace=False)
            kz_vals, coh_vals = kz_vals[idx], coh_vals[idx]
        ax.scatter(kz_vals, coh_vals, s=1, alpha=0.7, label=f"({ii},{jj})")
    ax.set_xlabel("|kz| [rad/m]")
    ax.set_ylabel("|coherence|")
    ax.legend(markerscale=10)
    ax.set_title(f"{spacing_days}-day family: kz vs coherence per candidate")
    _save_figure(fig, out_path, dpi=150)


def _plot_winning_pair_map(pair_array: np.ndarray, num_imms: int, spacing_days: int, out_path: Path) -> None:
    """
    Map of the pair selected in each pixel, for a temporal baseline family

    Each candidate pair has always the same color (tab10 palette indexed by its first acquisition), in every figure.
    Pixels without a valid pair are drawn as the first candidate (see _select_best_acquisition_pair()).
    """
    candidates = acquisition_pairs(num_imms, spacing_days=spacing_days)
    palette = colormaps["tab10"]
    cmap = ListedColormap([palette(ii % palette.N) for ii, _ in candidates])
    norm = BoundaryNorm(np.arange(len(candidates) + 1) - 0.5, cmap.N)

    label_map = np.zeros(pair_array.shape[:2], dtype=np.int16)
    for idx, pair in enumerate(candidates):
        label_map[np.all(pair_array == pair, axis=-1)] = idx

    fig = Figure()
    ax = fig.subplots()
    im = ax.imshow(label_map, cmap=cmap, norm=norm, interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax, ticks=range(len(candidates)))
    cbar.ax.set_yticklabels([str(pair) for pair in candidates])
    ax.set_title(f"winning pair ({spacing_days}-day family)")
    ax.set_xlabel("range pixels")
    ax.set_ylabel("azimuth pixels")
    _save_figure(fig, out_path, dpi=150)


def plot_dual_baseline_selection(
    coh_mnm: np.ndarray,
    kz_mnm: np.ndarray,
    num_imms: int,
    pairs_3day: np.ndarray,
    pairs_6day: np.ndarray,
    save_dir: Path,
) -> None:
    """
    Debug figures of the family-based dual baseline selection, for both the 3-day and the 6-day families:
    |kz| vs |coherence| of the candidate pairs (kz_vs_coh_<3|6>day.png) and map of the selected pair
    (winning_pair_<3|6>day.png)

    Parameters
    ----------
    coh_mnm: np.ndarray
        Coherences of all the acquisition pairs, of dimensions [N_az x N_rg x M x M]
    kz_mnm: np.ndarray
        Vertical wavenumbers [rad/m] of all the acquisition pairs, of dimensions [N_az x N_rg x M x M]
    num_imms: int
        Number of acquisitions M of the stack
    pairs_3day: np.ndarray
        Pair (i, j) selected in each pixel for the 3-day family, of dimensions [N_az x N_rg x 2]
    pairs_6day: np.ndarray
        Pair (i, j) selected in each pixel for the 6-day family, of dimensions [N_az x N_rg x 2]
    save_dir: Path
        Output folder
    """
    for spacing_days, pair_array in ((3, pairs_3day), (6, pairs_6day)):
        _plot_kz_vs_coherence_per_candidate(
            coh_mnm, kz_mnm, num_imms, spacing_days, save_dir.joinpath(f"kz_vs_coh_{spacing_days}day.png")
        )
        _plot_winning_pair_map(
            pair_array, num_imms, spacing_days, save_dir.joinpath(f"winning_pair_{spacing_days}day.png")
        )


def plot_wavenumbers_ratio_mat(wavenumbers_ratio_mat: np.ndarray, save_dir: Path) -> None:
    """
    Map (wavenumbers_ratio_mat.png) and histogram (wavenumbers_ratio_mat_hist.png) of the ratio between the
    vertical wavenumbers of the two baselines of the dual baseline inversion

    Parameters
    ----------
    wavenumbers_ratio_mat: np.ndarray
        Ratio kz_min / kz_max, NaN where not valid, of dimensions [N_az x N_rg]
    save_dir: Path
        Output folder
    """
    _save_map(wavenumbers_ratio_mat, "wavenumbers_ratio_mat", save_dir.joinpath("wavenumbers_ratio_mat.png"))

    fig = Figure()
    ax = fig.subplots()
    ax.hist(wavenumbers_ratio_mat.flatten(), bins=50)
    ax.set_title("wavenumbers_ratio_mat hist")
    ax.set_xlabel("wavenumbers ratio")
    ax.set_ylabel("pixel count")
    _save_figure(fig, save_dir.joinpath("wavenumbers_ratio_mat_hist.png"))
