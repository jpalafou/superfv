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


def plot_density(ax, fv, sd, centers):
    j = len(centers) // 2
    irho = fv.params.variable_index_map("rho")
    rho_fv = fv.snapshot_history[-1].u[irho, :, j, 0]
    rho_sd, _, _ = get_sd_density_array(sd, uniform=True)
    ax.plot(centers, cp_array_to_numpy_array(rho_fv), label="FV")
    ax.plot(centers, rho_sd[j], "--", label="SD (projected)")


if __name__ == "__main__":
    t = 1.0
    n = 128
    faces = np.linspace(0, 1, n + 1)
    centers = (faces[1:] + faces[:-1]) / 2
    y_slice = centers[n // 2]
    degrees = (3, 7)
    tolerances = (1e-5, 1e-3, 1e-2)
    titles = [f"{rtol=}" for rtol in tolerances] + ["Unlimited", "MUSCL + SSPRK3"]
    output_dir = Path("out/square_wave")
    output_dir.mkdir(parents=True, exist_ok=True)

    layout = dict(sharex=True, sharey=True, layout="constrained")
    density_fig, density_axs = plt.subplots(len(degrees), len(titles), **layout, figsize=(12, 5))
    density_fig.suptitle(rf"Density at $y={y_slice}$")
    for ax, title in zip(density_axs[0], titles):
        ax.set_title(title)
    for ax, p in zip(density_axs[:, 0], degrees):
        ax.set_ylabel(rf"$p={p}$" + "\n" + r"$\rho$")
    for ax in density_axs[-1]:
        ax.set_xlabel(r"$x$")
    density_axs[0, 0].set_xlim(0, 1)

    fv_muscl = run_fv_simulation(
        t, nx=n, ny=n, p=1, use_MUSCL=True, use_SED=False, MUSCL_limiter="pp2d"
    )

    for row, p in enumerate(degrees):
        nelems = n // (p + 1)
        fv_run = partial(run_fv_simulation, t, nx=n, ny=n, p=p)
        sd_run = partial(
            run_sd_simulation, t, N=(nelems, nelems), p=p, cfl_coeff={3: 0.7, 7: 0.4}[p]
        )

        for i, rtol in enumerate(tolerances):
            fv = fv_run(
                use_MOOD=True, scale_by_cfl=True, atol=1e-12, rtol=rtol, MUSCL_limiter="pp2d"
            )
            sd = sd_run(NAD_cfl=True, atol=1e-12, tolerance=rtol, slope_limiter="pp2d")
            plot_density(density_axs[row, i], fv, sd, centers)

        plot_density(density_axs[row, -2], fv_run(use_MOOD=False), sd_run(scheme="SD"), centers)
        sd_muscl = sd_run(godunov=True, slope_limiter="pp2d")
        plot_density(density_axs[row, -1], fv_muscl, sd_muscl, centers)

    density_fig.legend(
        *density_axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2
    )
    density_fig.savefig(output_dir / "compare.pdf")
    plt.close(density_fig)
