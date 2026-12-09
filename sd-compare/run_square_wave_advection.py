"""Advect a centered density square for one orbit on the periodic unit square."""

from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import spd.initial_conditions as spd_ics
from common import (
    generate_fv_runner,
    generate_sd_runner,
    get_sd_density_array,
    plot_fv_2d_density_map,
    plot_fv_2d_trouble_map,
    plot_fv_fallback_history,
    plot_sd_2d_density_map,
    plot_sd_2d_trouble_map,
    plot_sd_fallback_history,
)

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


def plot_density_slices(axs, fv, sd):
    """Plot the upper middle row of each uniform grid at the final time."""
    x = cp_array_to_numpy_array(fv.mesh.centers[0])
    irho = fv.params.variable_index_map("rho")
    rho_fv = fv.snapshot_history[-1].u[irho, :, fv.mesh.ny // 2, 0]
    axs[0].plot(x, cp_array_to_numpy_array(rho_fv))

    rho_sd, x_faces, _ = get_sd_density_array(sd, uniform=True)
    x_sd = (x_faces[:-1] + x_faces[1:]) / 2
    axs[1].plot(x_sd, sd.dm.asnumpy(rho_sd[rho_sd.shape[0] // 2, :]))


if __name__ == "__main__":
    t = 1.0
    n = 128
    p = 3
    sd_cfl = 0.7
    nelems = n // (p + 1)
    tolerances = (1e-5, 1e-3, 1e-2)
    output_dir = Path("out/square_wave")
    output_dir.mkdir(parents=True, exist_ok=True)

    fv_run = partial(run_fv_simulation, t, nx=n, ny=n, p=p)
    sd_run = partial(run_sd_simulation, t, N=(nelems, nelems), p=p, cfl_coeff=sd_cfl)
    layout = dict(sharex=True, sharey=True)
    density_fig, density_axs = plt.subplots(2, len(tolerances) + 1, **layout, figsize=(9, 4))
    map_fig, map_axs = plt.subplots(2, len(tolerances) + 1, **layout, figsize=(9, 4))
    density_norm = plt.Normalize()
    map_config = dict(cmap="viridis", norm=density_norm)
    trouble_fig, trouble_axs = plt.subplots(2, len(tolerances), **layout, figsize=(7, 4))
    history_fig, history_axs = plt.subplots(1, len(tolerances), **layout, figsize=(8, 4))
    slice_y = (n // 2 + 0.5) / n
    print(f"Plotting density slices at y = {slice_y}", flush=True)
    density_fig.suptitle(rf"Density at $y={slice_y}$")
    density_axs[0, 0].set_ylabel(r"FV $\rho$")
    density_axs[1, 0].set_ylabel(r"SD $\rho$")
    for ax in density_axs[1]:
        ax.set_xlabel(r"$x$")
    for axs in (map_axs, trouble_axs):
        axs[0, 0].set_ylabel("FV")
        axs[1, 0].set_ylabel("SD")
    history_axs[0].set_ylabel("Limiting fraction")
    history_axs[0].set_yscale("log")
    trouble_config = dict(cmap="binary", vmin=0, vmax=1)

    for i, rtol in enumerate(tolerances):
        fv = fv_run(use_MOOD=True, scale_by_cfl=True, atol=1e-12, rtol=rtol, MUSCL_limiter="pp2d")
        sd = sd_run(NAD_cfl=True, atol=1e-12, tolerance=rtol, slope_limiter="pp2d")
        for ax in (density_axs[0, i], map_axs[0, i], trouble_axs[0, i], history_axs[i]):
            ax.set_title(f"{rtol=}")
        plot_density_slices(density_axs[:, i], fv, sd)
        plot_fv_2d_density_map(map_axs[0, i], fv, **map_config)
        plot_sd_2d_density_map(map_axs[1, i], sd, **map_config)

        ax = history_axs[i]
        plot_fv_fallback_history(ax, fv, n_avg=100, label="FV")
        plot_sd_fallback_history(ax, sd, n_avg=100, label="SD")
        ax.set_xlabel(r"$t$")
        ax.legend()
        ax.grid()

        # SD trouble detection mutates the solution and its history, so call it last.
        plot_fv_2d_trouble_map(trouble_axs[0, i], fv, **trouble_config)
        plot_sd_2d_trouble_map(trouble_axs[1, i], sd, **trouble_config)

    for axs in (density_axs, map_axs):
        axs[0, -1].set_title("Unlimited")
    fv = fv_run(use_MOOD=False)
    sd = sd_run(scheme="SD")
    plot_density_slices(density_axs[:, -1], fv, sd)
    plot_fv_2d_density_map(map_axs[0, -1], fv, **map_config)
    plot_sd_2d_density_map(map_axs[1, -1], sd, **map_config)

    densities = [ax.collections[0].get_array() for ax in map_axs.flat]
    density_norm.autoscale(
        [min(rho.min() for rho in densities), max(rho.max() for rho in densities)]
    )
    for fig, name in (
        (density_fig, "compare.pdf"),
        (map_fig, "compare.png"),
        (trouble_fig, "trouble.png"),
        (history_fig, "fallback_compare.pdf"),
    ):
        fig.tight_layout()
        fig.savefig(output_dir / name, dpi=600)
        plt.close(fig)
