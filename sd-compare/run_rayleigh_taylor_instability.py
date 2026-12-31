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


def map_grid(degrees):
    fig = plt.figure(figsize=(7, 9.6))
    baseline, density, trouble = fig.subfigures(1, 3, width_ratios=(1, 2, 2), wspace=0)
    for pair, title in ((density, "Density"), (trouble, "Troubled cells")):
        pair.suptitle(title, y=0.945)
        pair.subplots_adjust(left=0.08, right=0.92, bottom=0.04, top=0.88, wspace=0.08, hspace=0.05)
    density_axs = density.subplots(len(degrees), 2, sharex=True, sharey=True)
    trouble_axs = trouble.subplots(len(degrees), 2, sharex=True, sharey=True)
    for axs in (density_axs, trouble_axs):
        axs[0, 0].set_title("FV")
        axs[0, 1].set_title("SD")
    for row, p in enumerate(degrees):
        density_axs[row, 0].set_ylabel(rf"$p={p}$")
        trouble_axs[row, 0].tick_params(labelleft=False)

    top = density_axs[0, 0].get_position()
    bottom = density_axs[-1, 0].get_position()
    y = (bottom.y0 + top.y1 - top.height) / 2
    muscl_ax = baseline.add_axes([0, y, 0.85, top.height])
    muscl_ax.set_title("MUSCL–Hancock", fontsize=10)
    muscl_ax.tick_params(labelleft=False)
    return fig, muscl_ax, density_axs, trouble_axs


def scale_density_maps(norm, axes):
    densities = [ax.collections[0].get_array() for ax in axes]
    norm.autoscale([min(rho.min() for rho in densities), max(rho.max() for rho in densities)])


if __name__ == "__main__":
    t = 1.95
    N = 192 * 4
    P_background = 1.0
    degrees = (3, 7)
    map_rtol = 1e-3
    tolerances = (1e-5, map_rtol, 1e-2)
    cfl_nad = True
    uniform_sd = True
    suffix = ""

    output_dir = Path("out/rti")
    output_dir.mkdir(parents=True, exist_ok=True)

    map_fig, muscl_ax, density_axs, trouble_axs = map_grid(degrees)
    trouble_config = dict(cmap="binary", vmin=0, vmax=1)
    density_norm = plt.Normalize()
    density_config = dict(cmap="viridis", norm=density_norm)
    muscl_sim = run_muscl_hancock_simulation(
        t=t, ny=N, P_background=P_background, MUSCL_limiter="pp2d"
    )
    plot_fv_2d_density_map(muscl_ax, muscl_sim, **density_config)

    history_fig, history_axs = plt.subplots(
        len(degrees),
        len(tolerances),
        sharex=True,
        sharey=True,
        figsize=(9, 6),
        layout="constrained",
    )
    history_axs[0, 0].set_yscale("log")

    mega_fig, mega_axs = plt.subplots(
        len(degrees),
        2 * len(tolerances),
        sharex=True,
        sharey=True,
        figsize=(9, 11),
        layout="constrained",
    )
    mega_norm = plt.Normalize()
    mega_config = dict(cmap="viridis", norm=mega_norm)
    for i, rtol in enumerate(tolerances):
        history_axs[0, i].set_title(f"{rtol=}")
        history_axs[-1, i].set_xlabel(r"$t$")
        for j, method in enumerate(("FV", "SD")):
            mega_axs[0, 2 * i + j].set_title(f"{method}\n{rtol:.0e}")

    for row, p in enumerate(degrees):
        history_axs[row, 0].set_ylabel(rf"$p={p}$" + "\nLimiting fraction")
        mega_axs[row, 0].set_ylabel(rf"$p={p}$")
        for i, rtol in enumerate(tolerances):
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

            ax = history_axs[row, i]
            plot_fv_fallback_history(ax, fv_sim, n_avg=100, label="FV")
            plot_sd_fallback_history(ax, sd_sim, n_avg=100, label="SD")
            ax.grid()

            fv_ax, sd_ax = mega_axs[row, 2 * i : 2 * i + 2]
            plot_fv_2d_density_map(fv_ax, fv_sim, **mega_config)
            plot_sd_2d_density_map(sd_ax, sd_sim, uniform=uniform_sd, **mega_config)

            if rtol != map_rtol:
                continue

            fv_ax, sd_ax = density_axs[row]
            plot_fv_2d_density_map(fv_ax, fv_sim, **density_config)
            plot_sd_2d_density_map(sd_ax, sd_sim, uniform=uniform_sd, **density_config)

            # Plot trouble last because SD trouble detection mutates the simulation.
            fv_ax, sd_ax = trouble_axs[row]
            plot_fv_2d_trouble_map(fv_ax, fv_sim, **trouble_config)
            plot_sd_2d_trouble_map(sd_ax, sd_sim, uniform=False, **trouble_config)

    scale_density_maps(mega_norm, mega_axs.flat)
    mega_fig.savefig(output_dir / "rti_mega.png", dpi=300, bbox_inches="tight")
    plt.close(mega_fig)

    scale_density_maps(density_norm, (muscl_ax, *density_axs.flat))
    map_fig.savefig(output_dir / f"compare{suffix}.png", dpi=600, bbox_inches="tight")
    plt.close(map_fig)

    history_axs[0, 0].legend()
    history_fig.savefig(output_dir / f"fallback_compare{suffix}.pdf")
    plt.close(history_fig)
