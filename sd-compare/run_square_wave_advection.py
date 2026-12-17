"""Advect a centered density square for one orbit on the periodic unit square."""

from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import spd.initial_conditions as spd_ics
from common import generate_fv_runner, generate_sd_runner, get_sd_density_array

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


def plot_density(ax, fv, sd, centers, marker="o", suffix="", linestyle="none"):
    j = len(centers) // 2
    irho = fv.params.variable_index_map("rho")
    rho_fv = fv.snapshot_history[-1].u[irho, :, j, 0]
    rho_sd, _, _ = get_sd_density_array(sd, uniform=True)
    style = dict(
        marker=marker, linestyle=linestyle, linewidth=1, markersize=3, markerfacecolor="none"
    )
    ax.plot(
        centers, cp_array_to_numpy_array(rho_fv), color="tab:blue", label=f"FV{suffix}", **style
    )
    ax.plot(centers, rho_sd[j], color="tab:orange", label=f"SD{suffix}", **style)


def make_figure(degrees, titles, y_slice, figsize):
    layout = dict(sharex=True, sharey=True, layout="constrained")
    fig, axs = plt.subplots(len(degrees), len(titles), **layout, squeeze=False, figsize=figsize)
    fig.suptitle(rf"Density at $y={y_slice}$")
    for ax, title in zip(axs[0], titles):
        ax.set_title(title)
    for ax, p in zip(axs[:, 0], degrees):
        ax.set_ylabel(rf"$p={p}$" + "\n" + r"$\rho$")
    for ax in axs[-1]:
        ax.set_xlabel(r"$x$")

    for ax in axs.flat:
        ax.stairs([1, 2, 1], [0, 0.25, 0.75, 1], baseline=None, color="black", label="Exact")
    return fig, axs


if __name__ == "__main__":
    t = 1.0
    n = 128
    faces = np.linspace(0, 1, n + 1)
    centers = (faces[1:] + faces[:-1]) / 2
    y_slice = centers[n // 2]
    degrees = (3, 7)
    tolerances = (1e-5, 1e-3, 1e-2)
    titles = [rf"$\mathrm{{rtol}}={rtol:g}$" for rtol in tolerances]
    output_dir = Path("out/square_wave")
    output_dir.mkdir(parents=True, exist_ok=True)

    density_fig, density_axs = make_figure(degrees, titles + ["Unlimited"], y_slice, (12, 5))
    zoom_rtol = 1e-5
    zoom_title = titles[tolerances.index(zoom_rtol)]
    zoom_fig, zoom_axs = make_figure(degrees, [zoom_title], y_slice, (8, 5))
    density_axs[0, 0].set_xlim(0, 1)
    zoom_axs[0, 0].set(xlim=(0.1, 0.9), ylim=(1.75, 2.1))

    for row, p in enumerate(degrees):
        nelems = n // (p + 1)
        fv_run = partial(run_fv_simulation, t, nx=n, ny=n, p=p)
        sd_run = partial(
            run_sd_simulation, t, N=(nelems, nelems), p=p, cfl_coeff={3: 0.7, 7: 0.4}[p]
        )

        for i, rtol in enumerate(tolerances):
            fv_fb = partial(fv_run, use_MOOD=True, scale_by_cfl=True, atol=1e-12, rtol=rtol)
            sd_fb = partial(sd_run, NAD_cfl=True, atol=1e-12, tolerance=rtol)
            fv = fv_fb(MUSCL_limiter="pp2d")
            sd = sd_fb(slope_limiter="pp2d")
            plot_density(density_axs[row, i], fv, sd, centers)
            if rtol == zoom_rtol:
                plot_density(zoom_axs[row, 0], fv, sd, centers, suffix=" + MUSCL", linestyle="-")
                plot_density(
                    zoom_axs[row, 0],
                    fv_fb(fallback_cascade="first_order"),
                    sd_fb(fallback="first-order"),
                    centers,
                    marker="x",
                    suffix=" + first-order",
                )

        plot_density(density_axs[row, -1], fv_run(use_MOOD=False), sd_run(scheme="SD"), centers)

    for fig, axs, filename in (
        (density_fig, density_axs, "compare.pdf"),
        (zoom_fig, zoom_axs, "compare_zoom.pdf"),
    ):
        handles, labels = axs[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=len(labels))
        fig.savefig(output_dir / filename)
        plt.close(fig)
