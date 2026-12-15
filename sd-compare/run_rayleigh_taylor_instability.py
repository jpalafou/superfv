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


def map_grid(degrees, tolerances):
    fig = plt.figure(figsize=(7.2, 8.4))
    pairs = fig.subfigures(1, len(tolerances), wspace=0)
    grids = []
    for i, (rtol, pair) in enumerate(zip(tolerances, pairs)):
        pair.suptitle(f"{rtol=}")
        axs = pair.subplots(len(degrees), 2, sharex=True, sharey=True)
        pair.subplots_adjust(left=0.12, right=0.88, bottom=0.05, top=0.91, wspace=0.08, hspace=0.05)
        axs[0, 0].set_title("FV")
        axs[0, 1].set_title("SD")
        for ax, p in zip(axs[:, 0], degrees):
            if i == 0:
                ax.set_ylabel(rf"$p={p}$")
            else:
                ax.tick_params(labelleft=False)
        grids.append(axs)
    return fig, grids


if __name__ == "__main__":
    t = 1.95
    N = 192 * 4
    P_background = 1.0
    degrees = (3, 7)
    tolerances = (1e-5, 1e-3, 1e-2)
    cfl_nad = True
    uniform_sd = True
    suffix = ""

    output_dir = Path("out/rti")
    output_dir.mkdir(parents=True, exist_ok=True)

    density_fig, density_axs = map_grid(degrees, tolerances)
    trouble_fig, trouble_axs = map_grid(degrees, tolerances)
    trouble_config = dict(cmap="binary", vmin=0, vmax=1)
    density_norm = plt.Normalize()
    density_config = dict(cmap="viridis", norm=density_norm)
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
            fv_ax, sd_ax = density_axs[i][row]
            ax = history_axs[row, i]
            if i == 0:
                ax.set_ylabel(rf"$p={p}$" + "\nLimiting fraction")

            fv_sim = run_fv_simulation(
                t=t,
                ny=N,
                p=p,
                P_background=P_background,
                scale_by_cfl=cfl_nad,
                atol=1e-12,
                rtol=rtol,
                MUSCL_limiter="pp2d",
            )
            sd_sim = run_sd_simulation(
                t=t,
                ndofy=N,
                p=p,
                P_background=P_background,
                cfl_coeff={3: 0.7, 7: 0.4}[p],
                NAD_cfl=cfl_nad,
                tolerance=rtol,
                atol=1e-12,
                slope_limiter="pp2d",
            )

            plot_fv_2d_density_map(fv_ax, fv_sim, **density_config)
            plot_sd_2d_density_map(sd_ax, sd_sim, uniform=uniform_sd, **density_config)
            plot_fv_fallback_history(ax, fv_sim, n_avg=100, label="FV")
            plot_sd_fallback_history(ax, sd_sim, n_avg=100, label="SD")
            ax.grid()

            # Plot trouble last because SD trouble detection mutates the simulation.
            fv_ax, sd_ax = trouble_axs[i][row]
            plot_fv_2d_trouble_map(fv_ax, fv_sim, **trouble_config)
            plot_sd_2d_trouble_map(sd_ax, sd_sim, uniform=False, **trouble_config)

    density_norm.autoscale(
        [
            value
            for ax in density_fig.axes
            for value in (ax.collections[0].get_array().min(), ax.collections[0].get_array().max())
        ]
    )
    for fig, name in ((density_fig, "compare"), (trouble_fig, "trouble")):
        fig.savefig(output_dir / f"{name}{suffix}.png", dpi=600, bbox_inches="tight")
        plt.close(fig)

    history_axs[0, 0].legend()
    history_fig.savefig(output_dir / f"fallback_compare{suffix}.pdf")
    plt.close(history_fig)
