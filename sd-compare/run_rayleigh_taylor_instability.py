from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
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

gamma = 5 / 3

base_output_path = Path("/scratch/gpfs/jp7427/FVvsSD/rti")


def gravity(idx, u, *, xp):
    out = xp.zeros_like(u)
    out[idx("my")] = u[idx("rho")]
    out[idx("E")] = u[idx("my")]
    return out


def run_muscl_hancock_simulation(t, *, ny, P_background=1.0, **solver_config):
    generic_run_muscl_hancock_simulation = generate_muscl_runner(
        base_output_path / f"{P_background=}",
        ic=partial(superfv_ics.rayleigh_taylor, gamma=gamma, P0=P_background),
        gamma=gamma,
        source=gravity,
        xlims=(0, 0.25),
        bcy=("reflective", "reflective"),
        cupy=True,
    )
    return generic_run_muscl_hancock_simulation(t, nx=ny // 4, ny=ny, **solver_config)


def run_fv_simulation(t, *, ny, P_background=1.0, **solver_config):
    generic_run_fv_simulation = generate_fv_runner(
        base_output_path / f"{P_background=}",
        ic=partial(superfv_ics.rayleigh_taylor, gamma=gamma, P0=P_background),
        gamma=gamma,
        source=gravity,
        xlims=(0, 0.25),
        bcy=("reflective", "reflective"),
        use_MOOD=True,
        positivity_guard=False,
        cupy=True,
    )
    return generic_run_fv_simulation(t, nx=ny // 4, ny=ny, **solver_config)


def run_sd_simulation(t, *, ndofy, p, P_background=1.0, **solver_config):
    generic_run_sd_simulation = generate_sd_runner(
        base_output_path / f"{P_background=}",
        xlim=(0, 0.25),
        gamma=gamma,
        BC=(
            ("periodic", "periodic"),
            ("reflective", "reflective"),
        ),
        init_fct=spd_ics.RTI(P0=P_background, gamma=gamma),
        potential=True,
        use_cupy=True,
    )
    nelemsy = ndofy // (p + 1)
    return generic_run_sd_simulation(t, N=(nelemsy // 4, nelemsy), p=p, **solver_config)


if __name__ == "__main__":
    t = 1.95
    N = 192 * 4
    P_background = 1.0
    p = 7
    sd_cfl = 0.4
    cfl_nad = True
    rtol = 1e-5
    uniform_sd = True
    suffix = ""

    output_dir = Path("out/rti")
    output_dir.mkdir(parents=True, exist_ok=True)

    fv_sim = run_fv_simulation(
        t=t,
        ny=N,
        p=p,
        P_background=P_background,
        scale_by_cfl=cfl_nad,
        # omit_vars=["vx", "vy", "vz"],
        atol=1e-12,
        rtol=rtol,
        MUSCL_limiter="pp2d",
    )
    sd_sim = run_sd_simulation(
        t=t,
        ndofy=N,
        p=p,
        P_background=P_background,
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

    density_fig, density_axs = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(2.4, 7))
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
    density_axs[1].set_xlim(0, 0.25)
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
    trouble_fig, trouble_axs = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(2.4, 7))
    trouble_config = dict(cmap="binary", vmin=0, vmax=1)
    plot_fv_2d_trouble_map(trouble_axs[0], fv_sim, **trouble_config)
    plot_sd_2d_trouble_map(trouble_axs[1], sd_sim, uniform=False, **trouble_config)
    for ax, label in zip(trouble_axs, ("FV", "SD")):
        ax.set_ylabel(label)
    trouble_axs[1].set_xlabel(r"$x$")
    trouble_axs[1].set_xlim(0, 0.25)
    trouble_fig.tight_layout()
    trouble_fig.savefig(output_dir / f"trouble{suffix}.png", dpi=600)
    plt.close(trouble_fig)
