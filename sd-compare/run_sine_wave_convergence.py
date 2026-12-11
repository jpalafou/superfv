import csv
from functools import partial
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from common import generate_fv_runner, generate_sd_runner

from superfv import ics as superfv_ics
from superfv.tools.device_management import cp_array_to_numpy_array

gamma = 5 / 3
ndim = 2

if ndim not in (1, 2):
    raise ValueError("ndim must be 1 or 2.")

vx, vy = (1.0, 0.0) if ndim == 1 else (2.0, 1.0)
slope_limiter = "moncen" if ndim == 1 else "pp2d"

base_output_path = Path("/scratch/gpfs/jp7427/FVvsSD/sinus")

superfv_density_wave = partial(
    superfv_ics.sinus,
    rho_min=1.0,
    rho_max=2.0,
    vx=vx,
    vy=vy,
    vz=0.0,
    P=1.0,
)


def spd_density_wave(coords, case):
    if case == 0:
        return 1.5 + 0.5 * np.sin(2 * np.pi * np.sum(coords, axis=0))
    return np.full_like(coords[0], {1: vx, 2: vy, 4: 1.0}.get(case, 0.0))


def choose_cfl(p, n, base_cfl=0.8):
    """Scale RK4's time step to retain spatial convergence of order p + 1."""
    return base_cfl * (1 / n) ** (max(p - 3, 0) / 4)


generic_run_fv_simulation = generate_fv_runner(
    base_output_path,
    time_integrator="rk4",
    ic=superfv_density_wave,
    gamma=gamma,
    positivity_guard=False,
    cupy=ndim == 2,
)


def run_fv_simulation(t, *, n, p, cfl=None, **solver_config):
    cfl = choose_cfl(p, n) if cfl is None else cfl
    defaults = dict(
        use_MOOD=True, scale_by_cfl=True, atol=1e-12, rtol=1e-5, MUSCL_limiter=slope_limiter
    )
    ny = 1 if ndim == 1 else n
    return generic_run_fv_simulation(t, nx=n, ny=ny, p=p, CFL=cfl, **(defaults | solver_config))


generic_run_sd_simulation = generate_sd_runner(
    base_output_path,
    time_integrator="rk4",
    init_fct=spd_density_wave,
    gamma=gamma,
    use_cupy=ndim == 2,
)


def run_sd_simulation(t, *, n, p, riemann_solver="hllc", cfl=None, **solver_config):
    if n % (p + 1):
        raise ValueError(f"n={n} must be divisible by p + 1={p + 1}.")
    nelems = n // (p + 1)
    if cfl is None:
        base_cfl = {3: 0.7, 7: 0.4}[p]
        cfl = choose_cfl(p, n, base_cfl=base_cfl)
    defaults = dict(NAD_cfl=True, atol=1e-12, tolerance=1e-5, slope_limiter=slope_limiter)
    return generic_run_sd_simulation(
        t,
        N=(nelems,) * ndim,
        p=p,
        cfl_coeff=cfl,
        riemann_solver_sd=riemann_solver,
        riemann_solver_fv=riemann_solver,
        **(defaults | solver_config),
    )


def absolute_density_error(sim, solver):
    if solver == "fv":
        irho = sim.params.variable_index_map("rho")
        rho0 = sim.snapshot_history[0].u[irho]
        rho1 = sim.snapshot_history[-1].u[irho]
    elif solver == "sd":
        rho0 = sim.dm.asnumpy(sim.W_init_cv[0])
        rho1 = sim.dm.asnumpy(sim.dm.W_cv[0])
    else:
        raise ValueError(f"Unknown solver '{solver}'.")
    return np.abs(rho1 - rho0)


def density_error(sim, solver):
    error = absolute_density_error(sim, solver)
    weights = None
    if solver == "sd":
        widths = np.diff(sim.fp["x"]) * sim.h["x"]
        if sim.ndim == 2:
            dy = np.diff(sim.fp["y"]) * sim.h["y"]
            # SD arrays end in (subcell_y, subcell_x), repeated over elements.
            widths = dy[:, None] * widths[None, :]
        weights = np.broadcast_to(widths, error.shape)
    return float(np.average(error, weights=weights)), float(np.max(error))


def density_error_map(sim, solver):
    error = absolute_density_error(sim, solver)
    if solver == "fv":
        x, y = sim.mesh.faces[:2]
        return tuple(cp_array_to_numpy_array(a) for a in (x, y, error[:, :, 0].T))

    ngh = sim.Nghc
    x = sim.dm.asnumpy(sim.faces["x"][ngh:-ngh])
    y = sim.dm.asnumpy(sim.faces["y"][ngh:-ngh]) if sim.ndim == 2 else None
    return x, y, sim.transpose_to_fv(error[np.newaxis])[0]


if __name__ == "__main__":
    times = (1.0, 100.0)
    solvers = ("fv", "sd")
    degrees = (3, 7)
    map_resolution = 128
    configs = product(times, solvers, ["hllc"], degrees, [32, 64, map_resolution])

    output_dir = Path("out/sinus")
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "errors.csv"
    plot_path = output_dir / "errors.pdf"
    fieldnames = ["solver", "p", "n", "riemann_solver", "L1", "L1_rate", "Linf", "Linf_rate", "t"]
    with open(csv_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    data = {t: {} for t in times}
    error_maps = {}
    for t, solver, riemann_solver, p, n in configs:
        runner = run_fv_simulation if solver == "fv" else run_sd_simulation
        sim = runner(t, n=n, p=p, riemann_solver=riemann_solver)
        L1, Linf = density_error(sim, solver)
        if t == 1.0 and n == map_resolution:
            error_maps[solver, p] = density_error_map(sim, solver)
        rows = data[t].setdefault((solver, riemann_solver, p), [])
        row = dict(
            solver=solver,
            p=p,
            n=n,
            riemann_solver=riemann_solver,
            L1=L1,
            L1_rate="",
            Linf=Linf,
            Linf_rate="",
            t=t,
        )
        if rows:
            old = rows[-1]
            scale = np.log(n / old["n"])
            if L1 > 0 and old["L1"] > 0:
                row["L1_rate"] = np.log(old["L1"] / L1) / scale
            if Linf > 0 and old["Linf"] > 0:
                row["Linf_rate"] = np.log(old["Linf"] / Linf) / scale
        rows.append(row)
        with open(csv_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow(row)

    fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
    for i, key in enumerate(data[times[0]]):
        solver, _, p = key
        for t, linestyle in zip(times, ("-", "--"), strict=True):
            rows = data[t][key]
            ax.plot(
                [row["n"] for row in rows],
                [row["Linf"] for row in rows],
                marker="o",
                mfc="none",
                color=f"C{i}",
                linestyle=linestyle,
                label=f"{solver.upper()}, p={p}, t={t:g}",
            )
    ax.set(xlabel="N", ylabel=r"$\mathcal{L}^\infty$ error")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.grid()
    ax.legend()
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(
        2, 2, figsize=(8, 8), sharex=True, sharey=ndim == 2, layout="constrained"
    )
    for ax, (p, solver) in zip(axes.flat, product(degrees, solvers), strict=True):
        x, y, error = error_maps[solver, p]
        ax.set(title=f"{solver.upper()}{p + 1}", xlabel="$x$")
        ax.tick_params(labelbottom=True)
        if ndim == 1:
            ax.stairs(error.ravel(), x, baseline=None)
            ax.set_ylabel(r"$|\Delta\rho|$")
        else:
            image = ax.pcolormesh(x, y, error, shading="flat", rasterized=True)
            ax.set_aspect("equal")
            cax = ax.inset_axes([1, 0, 0.05, 1])
            fig.colorbar(image, cax=cax, label=r"$|\Delta\rho|$")
    dofs = r" \times ".join([str(map_resolution)] * ndim)
    fig.suptitle(rf"Absolute density error, HLLC, ${dofs}$ DOFs")
    if ndim == 2:
        fig.supylabel("$y$")
    fig.savefig(output_dir / "error_maps.pdf")
    plt.close(fig)
