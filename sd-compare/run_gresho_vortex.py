"""Compare FV, SD, and MUSCL-Hancock on the Gresho vortex."""

from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import spd.initial_conditions as spd_ics
from common import (
    generate_fv_runner,
    generate_muscl_runner,
    generate_sd_runner,
    uniform_sd_subcell_averages,
)

from superfv import ics as superfv_ics

gamma = 5 / 3
base_output_path = Path("/scratch/gpfs/jp7427/FVvsSD/gresho")


def compute_M(x, y, fields, *, t, v0):
    """Compute tangential Mach number in the moving vortex frame."""
    rho, vx, vy, pressure = fields
    xc = (x - v0 * t) % 1.0 - 0.5
    yc = y - 0.5
    r = np.hypot(xc, yc)
    v_phi = np.divide(xc * vy - yc * (vx - v0), r, out=np.zeros_like(r), where=r > 0)
    return np.abs(v_phi) / np.sqrt(gamma * pressure / rho)


def fv_mach_data(sim):
    idx = sim.params.variable_index_map
    w = sim.snapshot_history[-1].w
    return [w[idx(name), :, :, 0].T for name in ("rho", "vx", "vy", "P")]


def sd_mach_data(sim):
    w = uniform_sd_subcell_averages(sim, sim.dm.W_cv)
    return [w[i] for i in (sim._d_, sim._vx_, sim._vy_, sim._p_)]


def plot_mach_slice(ax, fields, *, centers, t, v0, M_max, **style):
    j = len(centers) // 2
    mach = compute_M(centers, centers[j], [field[j] for field in fields], t=t, v0=v0)
    ax.plot(centers, mach / M_max, linestyle="none", marker="o", ms=3, mfc="none", **style)


if __name__ == "__main__":
    t = 1.0
    n = 96
    v0 = 5.0
    rtol = 1e-1
    cfl_nad = True
    mach_numbers = (0.1, 0.01, 0.001)
    centers = (np.arange(n) + 0.5) / n
    y_slice = centers[n // 2]
    x_exact = np.linspace(0.0, 1.0, 1001)
    exact_coords = np.stack(((x_exact - v0 * t) % 1.0, np.full_like(x_exact, y_slice)))
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(11, 4), layout="constrained")

    for ax, M_max in zip(axes, mach_numbers, strict=True):
        output_path = base_output_path / f"{v0=}" / f"{M_max=}"
        vortex = dict(gamma=gamma, v0=v0, M_max=M_max)
        sd_vortex = spd_ics.gresho_vortex(**vortex)
        superfv_config = dict(
            ic=partial(superfv_ics.gresho_vortex, **vortex),
            gamma=gamma,
            cupy=True,
        )
        run_muscl_hancock_simulation = generate_muscl_runner(output_path, **superfv_config)
        run_fv_simulation = generate_fv_runner(
            output_path, use_MOOD=True, positivity_guard=False, **superfv_config
        )
        run_sd_simulation = generate_sd_runner(
            output_path, init_fct=sd_vortex, gamma=gamma, use_cupy=True
        )

        exact_fields = [sd_vortex(exact_coords, case) for case in (0, 1, 2, 4)]
        exact_mach = compute_M(x_exact, y_slice, exact_fields, t=t, v0=v0)
        ax.plot(x_exact, exact_mach / M_max, color="black", label="Analytical")

        slice_config = dict(centers=centers, t=t, v0=v0, M_max=M_max)
        muscl = run_muscl_hancock_simulation(t, nx=n, ny=n, MUSCL_limiter="pp2d")
        plot_mach_slice(
            ax, fv_mach_data(muscl), **slice_config, color="gray", label="MUSCL-Hancock"
        )
        for p in (3, 7):
            fv = run_fv_simulation(
                t,
                nx=n,
                ny=n,
                p=p,
                scale_by_cfl=cfl_nad,
                atol=1e-12,
                rtol=rtol,
                MUSCL_limiter="pp2d",
            )
            nelems = n // (p + 1)
            sd = run_sd_simulation(
                t,
                N=(nelems, nelems),
                p=p,
                scheme="SDFB",
                cfl_coeff={3: 0.7, 7: 0.4}[p],
                NAD_cfl=cfl_nad,
                tolerance=rtol,
                atol=1e-12,
                slope_limiter="pp2d",
            )
            plot_mach_slice(ax, fv_mach_data(fv), **slice_config, label=f"FV{p + 1}")
            plot_mach_slice(ax, sd_mach_data(sd), **slice_config, label=f"SD{p + 1}")
        ax.set(title=rf"$M_{{\max}}={M_max:g}$", xlabel="$x$")

    axes[0].set(xlim=(0.0, 1.0), ylabel=r"$M/M_{\max}$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=6)
    output_dir = Path("out/gresho")
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "mach_profiles.pdf")
    plt.close(fig)
