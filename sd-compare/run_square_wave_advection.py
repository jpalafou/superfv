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


def trouble_grid(titles, degrees):
    fig, axs = plt.subplots(
        len(degrees),
        len(titles),
        sharex=True,
        sharey=True,
        figsize=(2.2 * len(titles), 4.9),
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


def plot_trouble(ax, fv, sd):
    """Mirror the left half of the SD grid while preserving native subcell widths."""
    style = dict(cmap="binary", vmin=0, vmax=1)
    flags, x, y = get_fv_trouble_array(fv)
    mid = flags.shape[1] // 2
    ax.pcolormesh(x[: mid + 1], y, flags[:, :mid], **style)

    flags, x, y = get_sd_trouble_array(sd)
    mid = flags.shape[1] // 2
    ax.pcolormesh(1 - x[: mid + 1], y, flags[:, :mid], **style)
    ax.axvline(0.5, color="0.5", lw=0.6)
    ax.set_aspect("equal")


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

    layout = dict(sharex=True, sharey=True, layout="constrained")
    density_fig, density_axs = plt.subplots(
        len(degrees), len(titles) + 1, **layout, figsize=(10, 5)
    )
    density_fig.suptitle(rf"Density at $y={centers[n // 2]}$")
    for ax, title in zip(density_axs[0], [*titles, "Unlimited"]):
        ax.set_title(title)
    for ax, p in zip(density_axs[:, 0], degrees):
        ax.set_ylabel(rf"$p={p}$" + "\n" + r"$\rho$")
    for ax in density_axs[-1]:
        ax.set_xlabel(r"$x$")
    density_axs[0, 0].set_xlim(0, 1)
    trouble_fig, trouble_axs = trouble_grid(titles, degrees)

    for row, p in enumerate(degrees):
        nelems = n // (p + 1)
        fv_run = partial(run_fv_simulation, t, nx=n, ny=n, p=p)
        sd_run = partial(
            run_sd_simulation, t, N=(nelems, nelems), p=p, cfl_coeff={3: 0.7, 7: 0.4}[p]
        )
        history_fig, history_axs = plt.subplots(1, len(titles), **layout, figsize=(8, 4))
        history_axs[0].set_ylabel("Limiting fraction")
        history_axs[0].set_yscale("log")

        for i, rtol in enumerate((*tolerances, None)):
            if rtol is None:
                fv = fv_run(use_MOOD=False)
                sd = sd_run(scheme="SD")
            else:
                fv = fv_run(
                    use_MOOD=True, scale_by_cfl=True, atol=1e-12, rtol=rtol, MUSCL_limiter="pp2d"
                )
                sd = sd_run(NAD_cfl=True, atol=1e-12, tolerance=rtol, slope_limiter="pp2d")
                ax = history_axs[i]
                ax.set_title(titles[i])
                plot_fv_fallback_history(ax, fv, n_avg=100, label="FV")
                plot_sd_fallback_history(ax, sd, n_avg=100, label="SD")
                ax.set_xlabel(r"$t$")
                ax.legend()
                ax.grid()

            irho = fv.params.variable_index_map("rho")
            rho_fv = fv.snapshot_history[-1].u[irho, :, n // 2, 0]
            rho_sd = uniform_sd_density(sd)[n // 2]
            ax = density_axs[row, i]
            ax.plot(centers, cp_array_to_numpy_array(rho_fv), label="FV")
            ax.plot(centers, rho_sd, "--", label="SD")

            # SD trouble detection mutates the solution and its history, so call it last.
            if rtol is not None:
                plot_trouble(trouble_axs[row, i], fv, sd)

        suffix = "" if p == 3 else f"_p{p}"
        history_fig.savefig(output_dir / f"fallback_compare{suffix}.pdf")
        plt.close(history_fig)

    density_axs[0, 0].legend()
    density_fig.savefig(output_dir / "compare.pdf")
    density_fig.savefig(output_dir / "compare.png", dpi=600)
    trouble_fig.savefig(output_dir / "trouble.png", dpi=600)
    plt.close(density_fig)
    plt.close(trouble_fig)
