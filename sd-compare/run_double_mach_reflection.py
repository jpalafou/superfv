from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import spd.initial_conditions as spd_ics
from common import (
    generate_fv_runner,
    generate_muscl_runner,
    generate_sd_runner,
    plot_fv_2d_density_map,
    plot_fv_2d_trouble_map,
    plot_fv_fallback_history,
    plot_sd_2d_density_map,
    plot_sd_2d_trouble_map,
    plot_sd_fallback_history,
)

from superfv import ics as superfv_ics
from superfv.boundary_conditions import apply_dirichlet_bc, apply_reflective_bc
from superfv.tools.device_management import cp_array_to_numpy_array
from superfv.tools.slicing import crop

gamma = 1.4

base_output_path = Path("/scratch/gpfs/jp7427/FVvsSD/dmr")


def dirichlet_x0(idx, x, y, z, t, xp):
    out = xp.zeros((len(idx.idxs), *x.shape))
    out[idx("rho")] = 8.0
    out[idx("vx")] = 8.25 * np.cos(np.pi / 6)
    out[idx("vy")] = -4.125
    out[idx("P")] = 116.5
    return out


def dirichlet_y1(idx, x, y, z, t, xp):
    shock_x = 10 * t / xp.sin(np.pi / 3) + 1 / 6 + y / xp.tan(np.pi / 3)
    behind_shock = x < shock_x

    out = xp.zeros((len(idx.idxs), *x.shape))
    out[idx("rho")] = xp.where(behind_shock, 8.0, gamma)
    out[idx("vx")] = xp.where(behind_shock, 8.25 * np.cos(np.pi / 6), 0.0)
    out[idx("vy")] = xp.where(behind_shock, -4.125, 0.0)
    out[idx("P")] = xp.where(behind_shock, 116.5, 1.0)
    return out


def patch_bc(u, context):
    x = cp_array_to_numpy_array(context.mesh.Centers[0][:, 0, 0])
    i = np.max(np.where(x < 1 / 6)[0]).item() + 1 + context.nghost

    apply_dirichlet_bc(u, replace(context, f=dirichlet_x0))
    apply_reflective_bc(u[crop(1, (i, None), ndim=4)], context)


fv_config = dict(
    ic=superfv_ics.double_mach_reflection,
    gamma=gamma,
    xlims=(0, 4),
    ylims=(0, 1),
    bcx=("dirichlet", "free"),
    bcy=("patch", "dirichlet"),
    bcx_callable_lower=dirichlet_x0,
    bcy_callable_lower=patch_bc,
    bcy_callable_upper=dirichlet_y1,
    cupy=True,
)
run_muscl = generate_muscl_runner(base_output_path, **fv_config)
generic_run_fv_simulation = generate_fv_runner(
    base_output_path, use_MOOD=True, positivity_guard=False, **fv_config
)


def run_fv_simulation(t, *, nx, **solver_config):
    return generic_run_fv_simulation(t, nx=nx, ny=nx // 4, **solver_config)


generic_run_sd_simulation = generate_sd_runner(
    base_output_path,
    xlim=(0.0, 4.0),
    gamma=gamma,
    BC=(
        ("doublemach", "doublemach"),
        ("doublemach", "doublemach"),
    ),
    init_fct=spd_ics.double_mach_reflection(gamma=gamma),
    use_cupy=True,
)


def run_sd_simulation(t, *, ndofx, p, **solver_config):
    nelemsx = ndofx // (p + 1)
    return generic_run_sd_simulation(t, N=(nelemsx, nelemsx // 4), p=p, **solver_config)


if __name__ == "__main__":
    t = 0.2
    N = 3200
    degrees = (3, 7)
    tolerances = (1e-5, 1e-3, 1e-2)
    cfl_nad = True
    uniform_sd = True
    suffix = ""

    output_dir = Path("out/dmr")
    output_dir.mkdir(parents=True, exist_ok=True)

    density_fig = plt.figure(figsize=(10, 8.5), layout="constrained")
    grid = density_fig.add_gridspec(2, 1, height_ratios=(8, 3 * len(tolerances)))
    overview = density_fig.add_subplot(grid[0])
    density_axs = (
        grid[1].subgridspec(len(tolerances), 2 * len(degrees)).subplots(sharex=True, sharey=True)
    )
    density_norm = plt.Normalize()
    density_config = dict(cmap="viridis", norm=density_norm)
    trouble_config = dict(cmap="binary", vmin=0, vmax=1)

    muscl = run_muscl(t, nx=N, ny=N // 4, MUSCL_limiter="pp2d")
    plot_fv_2d_density_map(overview, muscl, **density_config)
    del muscl
    overview.set(title="FV2", xlim=(0, 3), ylim=(0, 1))
    overview.add_patch(
        plt.Rectangle((2, 0), 1, 0.5, fill=False, edgecolor="white", linestyle="--", zorder=3)
    )
    density_axs[0, 0].set(xlim=(2, 3), ylim=(0, 0.5))
    for ax, rtol in zip(density_axs[:, 0], tolerances):
        ax.set_ylabel(f"{rtol=}")
    for ax in density_axs[-1]:
        ax.set_xlabel(r"$x$")

    history_fig, history_axs = plt.subplots(
        len(degrees),
        len(tolerances),
        sharex=True,
        sharey=True,
        figsize=(9, 6),
        layout="constrained",
    )
    history_axs[0, 0].set_yscale("log")
    for i, rtol in enumerate(tolerances):
        history_axs[0, i].set_title(f"{rtol=}")
        history_axs[-1, i].set_xlabel(r"$t$")

    for row, p in enumerate(degrees):
        history_axs[row, 0].set_ylabel(rf"$p={p}$" + "\nLimiting fraction")
        density_pair = density_axs[:, 2 * row : 2 * row + 2]
        trouble_fig, trouble_axs = plt.subplots(
            len(tolerances), 2, sharex=True, sharey=True, figsize=(9, 5), layout="compressed"
        )
        trouble_axs[0, 0].set_xlim(0, 3)
        for axs in (density_pair, trouble_axs):
            axs[0, 0].set_title(f"FV{p + 1}")
            axs[0, 1].set_title(f"SD{p + 1}")
        for ax in trouble_axs[-1]:
            ax.set_xlabel(r"$x$")

        for i, rtol in enumerate(tolerances):
            trouble_axs[i, 0].set_ylabel(f"{rtol=}")
            fv_sim = run_fv_simulation(
                t=t,
                nx=N,
                p=p,
                scale_by_cfl=cfl_nad,
                atol=1e-12,
                rtol=rtol,
                MUSCL_limiter="pp2d",
            )
            sd_sim = run_sd_simulation(
                t=t,
                ndofx=N,
                p=p,
                cfl_coeff={3: 0.7, 7: 0.4}[p],
                NAD_cfl=cfl_nad,
                tolerance=rtol,
                atol=1e-12,
                slope_limiter="pp2d",
            )

            ax = history_axs[row, i]
            plot_fv_fallback_history(ax, fv_sim, n_avg=100, label="FV")
            plot_sd_fallback_history(ax, sd_sim, n_avg=100, label="SD")
            ax.grid()

            plot_fv_2d_density_map(density_pair[i, 0], fv_sim, **density_config)
            plot_sd_2d_density_map(density_pair[i, 1], sd_sim, uniform=uniform_sd, **density_config)

            # Plot trouble last because SD trouble detection mutates the simulation.
            plot_fv_2d_trouble_map(trouble_axs[i, 0], fv_sim, **trouble_config)
            plot_sd_2d_trouble_map(trouble_axs[i, 1], sd_sim, **trouble_config)

        trouble_fig.savefig(output_dir / f"fig_dmr_trouble_p={p}{suffix}.png", dpi=600)
        plt.close(trouble_fig)

    density_norm.autoscale(
        [
            value
            for ax in density_fig.axes
            for value in (ax.collections[0].get_array().min(), ax.collections[0].get_array().max())
        ]
    )
    density_fig.savefig(output_dir / f"fig_dmr{suffix}.png", dpi=600)
    plt.close(density_fig)

    history_axs[0, 0].legend()
    history_fig.savefig(output_dir / f"fallback_compare{suffix}.pdf")
    plt.close(history_fig)
