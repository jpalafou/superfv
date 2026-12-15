"""Advect a centered density square for one orbit on the periodic unit square."""

from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import spd.initial_conditions as spd_ics
from common import (
    generate_fv_runner,
    generate_sd_runner,
    get_fv_trouble_array,
    get_sd_trouble_array,
    plot_fv_fallback_history,
    plot_sd_fallback_history,
)
from spd.numerics.polynomials import intfromsol_matrix
from spd.numerics.transforms import compute_A_from_B_full

from superfv import ics
from superfv.tools.device_management import cp_array_to_numpy_array

base_output_path = Path("/scratch/gpfs/jp7427/FVvsSD/square_wave")
periodic = ("periodic", "periodic")
flow = dict(vx=2.0, vy=1.0, vz=0.0, P=1.0)

run_fv_simulation = generate_fv_runner(
    base_output_path,
    ic=partial(ics.square, rho_min=1.0, rho_max=2.0, **flow),
    bcx=periodic,
    bcy=periodic,
    positivity_guard=False,
    cupy=True,
)
run_sd_simulation = generate_sd_runner(
    base_output_path,
    init_fct=spd_ics.step_function(**flow),
    BC=(periodic, periodic),
    use_cupy=True,
)


def uniform_sd_density(sd):
    """Average the reconstructed SD density over uniform FV cells."""
    faces = np.linspace(0, 1, sd.p + 2)
    weights = intfromsol_matrix(sd.ho_scheme.sp["x"], faces)
    rho_sp = sd.dm.asnumpy(sd.compute_sp_from_cv(sd.dm.W_cv[:1]))
    return sd.transpose_to_fv(compute_A_from_B_full(rho_sp, weights, sd.ndim))[0]


def uniform_sd_trouble(sd, faces):
    """Return the fraction of each uniform cell covered by troubled SD subcells."""
    flags, x, y = get_sd_trouble_array(sd)

    def overlap_weights(edges):
        left = np.maximum(faces[:-1, None], edges[:-1])
        right = np.minimum(faces[1:, None], edges[1:])
        return np.maximum(right - left, 0) / np.diff(faces)[:, None]

    return overlap_weights(y) @ flags @ overlap_weights(x).T


def map_grid(titles, degrees):
    fig, axs = plt.subplots(
        len(degrees),
        len(titles),
        sharex=True,
        sharey=True,
        figsize=(2.2 * len(titles) + 1, 4.9),
        layout="compressed",
    )
    for ax, title in zip(axs[0], titles):
        ax.set_title(title, pad=18)
        for x, method in ((0.25, "FV"), (0.75, "SD")):
            ax.text(x, 1.02, method, transform=ax.transAxes, ha="center", fontsize=9)
    for ax, p in zip(axs[:, 0], degrees):
        ax.set_ylabel(rf"$p={p}$")
    for ax in axs[-1]:
        ax.set_xlabel(r"$x$")
    axs[0, 0].set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.25", "0"])
    return fig, axs


def plot_mirrored(ax, faces, fv, sd, **kwargs):
    """Compare the same physical left half of both solutions."""
    mid = fv.shape[1] // 2
    values = np.concatenate((fv[:, :mid], sd[:, :mid][:, ::-1]), axis=1)
    mesh = ax.pcolormesh(faces, faces, values, **kwargs)
    ax.axvline(0.5, color="0.5", lw=0.6)
    ax.set_aspect("equal")
    return mesh


if __name__ == "__main__":
    t = 1.0
    n = 128
    faces = np.linspace(0, 1, n + 1)
    centers = (faces[1:] + faces[:-1]) / 2
    degrees = (3, 7)
    tolerances = (1e-5, 1e-3, 1e-2)
    titles = [f"{rtol=}" for rtol in tolerances]
    output_dir = Path("out/square_wave")
    output_dir.mkdir(parents=True, exist_ok=True)

    map_fig, map_axs = map_grid([*titles, "Unlimited"], degrees)
    trouble_fig, trouble_axs = map_grid(titles, degrees)
    density_norm = plt.Normalize()
    extrema = []
    layout = dict(sharex=True, sharey=True, layout="constrained")
    for row, p in enumerate(degrees):
        nelems = n // (p + 1)
        fv_run = partial(run_fv_simulation, t, nx=n, ny=n, p=p)
        sd_run = partial(
            run_sd_simulation, t, N=(nelems, nelems), p=p, cfl_coeff={3: 0.7, 7: 0.4}[p]
        )
        density_fig, density_axs = plt.subplots(2, len(titles) + 1, **layout, figsize=(9, 4))
        history_fig, history_axs = plt.subplots(1, len(titles), **layout, figsize=(8, 4))
        density_fig.suptitle(rf"Density at $y={centers[n // 2]}$, $p={p}$")
        density_axs[0, 0].set_ylabel(r"FV $\rho$")
        density_axs[1, 0].set_ylabel(r"SD $\rho$")
        for ax in density_axs[1]:
            ax.set_xlabel(r"$x$")
        history_axs[0].set_ylabel("Limiting fraction")
        history_axs[0].set_yscale("log")

        for i, rtol in enumerate((*tolerances, None)):
            if rtol is None:
                fv = fv_run(use_MOOD=False)
                sd = sd_run(scheme="SD")
                density_axs[0, i].set_title("Unlimited")
            else:
                fv = fv_run(
                    use_MOOD=True, scale_by_cfl=True, atol=1e-12, rtol=rtol, MUSCL_limiter="pp2d"
                )
                sd = sd_run(NAD_cfl=True, atol=1e-12, tolerance=rtol, slope_limiter="pp2d")
                density_axs[0, i].set_title(titles[i])
                ax = history_axs[i]
                ax.set_title(titles[i])
                plot_fv_fallback_history(ax, fv, n_avg=100, label="FV")
                plot_sd_fallback_history(ax, sd, n_avg=100, label="SD")
                ax.set_xlabel(r"$t$")
                ax.legend()
                ax.grid()

            irho = fv.params.variable_index_map("rho")
            rho_fv = cp_array_to_numpy_array(fv.snapshot_history[-1].u[irho, :, :, 0]).T
            rho_sd = uniform_sd_density(sd)
            for ax, rho in zip(density_axs[:, i], (rho_fv, rho_sd)):
                ax.plot(centers, rho[n // 2])
                extrema.extend((rho.min(), rho.max()))
            density_mesh = plot_mirrored(
                map_axs[row, i], faces, rho_fv, rho_sd, cmap="viridis", norm=density_norm
            )

            # SD trouble detection mutates the solution and its history, so call it last.
            if rtol is not None:
                flags, _, _ = get_fv_trouble_array(fv)
                trouble_mesh = plot_mirrored(
                    trouble_axs[row, i],
                    faces,
                    flags,
                    uniform_sd_trouble(sd, faces),
                    cmap="binary",
                    vmin=0,
                    vmax=1,
                )

        suffix = "" if p == 3 else f"_p{p}"
        density_fig.savefig(output_dir / f"compare{suffix}.pdf")
        history_fig.savefig(output_dir / f"fallback_compare{suffix}.pdf")
        plt.close(density_fig)
        plt.close(history_fig)

    density_norm.autoscale(extrema)
    map_fig.colorbar(density_mesh, ax=map_axs, label=r"$\rho$")
    trouble_fig.colorbar(trouble_mesh, ax=trouble_axs, label="Troubled area fraction")
    map_fig.savefig(output_dir / "compare.png", dpi=600)
    trouble_fig.savefig(output_dir / "trouble.png", dpi=600)
    plt.close(map_fig)
    plt.close(trouble_fig)
