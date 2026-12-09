from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import spd.initial_conditions as spd_ics
from common import (
    generate_fv_runner,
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


generic_run_fv_simulation = generate_fv_runner(
    base_output_path,
    ic=superfv_ics.double_mach_reflection,
    gamma=gamma,
    xlims=(0, 4),
    ylims=(0, 1),
    bcx=("dirichlet", "free"),
    bcy=("patch", "dirichlet"),
    bcx_callable_lower=dirichlet_x0,
    bcy_callable_lower=patch_bc,
    bcy_callable_upper=dirichlet_y1,
    use_MOOD=True,
    positivity_guard=False,
    cupy=True,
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
    p = 3
    sd_cfl = 0.7
    cfl_nad = True
    uniform_sd = True
    suffix = ""

    output_dir = Path("out/dmr")
    output_dir.mkdir(parents=True, exist_ok=True)

    map_layout = dict(nrows=2, ncols=3, sharex=True, sharey=True, figsize=(7, 4))
    density_fig, density_axs = plt.subplots(**map_layout)
    trouble_fig, trouble_axs = plt.subplots(**map_layout)
    density_norm = plt.Normalize()
    density_config = dict(cmap="viridis", norm=density_norm)
    trouble_config = dict(cmap="binary", vmin=0, vmax=1)
    for axs in (density_axs, trouble_axs):
        axs[0, 0].set_xlim(2, 3)
        axs[0, 0].set_ylabel("FV")
        axs[1, 0].set_ylabel("SD")

    history_fig, history_axs = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(8, 4))
    for ax in history_axs.flatten():
        ax.set_xlabel(r"$t$")
    history_axs[0].set_yscale("log")
    history_axs[0].set_ylabel("Limiting fraction")

    for i, rtol in enumerate([1e-5, 1e-3, 1e-2]):
        fv_sim = run_fv_simulation(
            t=t,
            nx=N,
            p=p,
            scale_by_cfl=cfl_nad,
            # omit_vars=["vx", "vy", "vz"],
            atol=1e-12,
            rtol=rtol,
            MUSCL_limiter="pp2d",
        )
        sd_sim = run_sd_simulation(
            t=t,
            ndofx=N,
            p=p,
            cfl_coeff=sd_cfl,
            NAD_cfl=cfl_nad,
            tolerance=rtol,
            # riemann_solver_sd="llf",
            # riemann_solver_fv="llf",
            # wave_speed_capping=True,
            # limiting_variables=[0, 4],
            atol=1e-12,
            slope_limiter="pp2d",
        )

        for ax in (density_axs[0, i], trouble_axs[0, i], history_axs[i]):
            ax.set_title(f"{rtol=}")
        plot_fv_2d_density_map(density_axs[0, i], fv_sim, **density_config)
        plot_sd_2d_density_map(density_axs[1, i], sd_sim, uniform=uniform_sd, **density_config)

        plot_fv_fallback_history(history_axs[i], fv_sim, n_avg=100, label="FV")
        plot_sd_fallback_history(history_axs[i], sd_sim, n_avg=100, label="SD")

        # Plot trouble last because SD trouble detection mutates the simulation.
        plot_fv_2d_trouble_map(trouble_axs[0, i], fv_sim, **trouble_config)
        plot_sd_2d_trouble_map(trouble_axs[1, i], sd_sim, **trouble_config)

    density_norm.autoscale(
        [
            value
            for ax in density_axs.flatten()
            for value in (ax.collections[0].get_array().min(), ax.collections[0].get_array().max())
        ]
    )
    for fig, name in ((density_fig, "compare"), (trouble_fig, "trouble")):
        fig.tight_layout()
        fig.savefig(output_dir / f"{name}{suffix}.png", dpi=600)
        plt.close(fig)

    # history_ax.set_yscale("log")
    for ax in history_axs.flatten():
        ax.legend()
        ax.grid()
    history_fig.tight_layout()
    history_fig.savefig(output_dir / f"fallback_compare{suffix}.pdf")
    plt.close(history_fig)

    exit()

    fv_sim = run_fv_simulation(
        t=t,
        nx=N,
        p=p,
        scale_by_cfl=cfl_nad,
        # omit_vars=["vx", "vy", "vz"],
        atol=1e-12,
        rtol=rtol,
        MUSCL_limiter="pp2d",
    )
    sd_sim = run_sd_simulation(
        t=t,
        ndofx=N,
        p=p,
        cfl_coeff=sd_cfl,
        NAD_cfl=cfl_nad,
        tolerance=rtol,
        # riemann_solver_sd="llf",
        # riemann_solver_fv="llf",
        # wave_speed_capping=True,
        # limiting_variables=[0, 4],
        atol=1e-12,
        slope_limiter="pp2d",
    )

    density_fig, density_axs = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(8, 5))
    density_norm = plt.Normalize()
    density_config = dict(cmap="viridis", norm=density_norm)
    plot_fv_2d_density_map(density_axs[0], fv_sim, **density_config)
    plot_sd_2d_density_map(density_axs[1], sd_sim, uniform=uniform_sd, **density_config)
    density_norm.autoscale(
        [
            value
            for ax in density_axs
            for value in (ax.collections[0].get_array().min(), ax.collections[0].get_array().max())
        ]
    )
    for ax, label in zip(density_axs, ("FV", "SD")):
        ax.set_ylabel(label)
    density_axs[1].set_xlabel(r"$x$")
    density_axs[1].set_xlim(0, 3)
    density_fig.tight_layout()
    density_fig.savefig(output_dir / f"compare{suffix}.png", dpi=600)
    plt.close(density_fig)

    history_fig, history_ax = plt.subplots(figsize=(8, 4))
    plot_fv_fallback_history(history_ax, fv_sim, n_avg=100, label="FV")
    plot_sd_fallback_history(history_ax, sd_sim, n_avg=100, label="SD")
    history_ax.set_xlabel(r"$t$")
    history_ax.set_ylabel("Limiting fraction")
    # history_ax.set_yscale("log")
    history_ax.legend()
    history_ax.grid()
    history_fig.tight_layout()
    history_fig.savefig(output_dir / f"fallback_compare{suffix}.pdf")
    plt.close(history_fig)

    # Plot trouble last: the SD helper mutates the simulation and its diagnostics.
    trouble_fig, trouble_axs = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(8, 5))
    trouble_config = dict(cmap="binary", vmin=0, vmax=1)
    plot_fv_2d_trouble_map(trouble_axs[0], fv_sim, **trouble_config)
    plot_sd_2d_trouble_map(trouble_axs[1], sd_sim, uniform=False, **trouble_config)
    for ax, label in zip(trouble_axs, ("FV", "SD")):
        ax.set_ylabel(label)
    trouble_axs[1].set_xlabel(r"$x$")
    trouble_axs[1].set_xlim(0, 3)
    trouble_fig.tight_layout()
    trouble_fig.savefig(output_dir / f"trouble{suffix}.png", dpi=600)
    plt.close(trouble_fig)
