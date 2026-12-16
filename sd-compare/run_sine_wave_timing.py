"""Time FV and SD with and without MOOD on a periodic 2D density wave."""

import csv
import gc
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from spd.sdfb_simulator import SPD_Simulator

from superfv import HydroSolver, ics

gamma = 5 / 3
vx, vy = 2.0, 1.0
rtol, atol = 0.0, 0.0

routine_labels = {
    "compute_dt": "dt",
    "boundary_conditions": "BCs",
    "stencil_sweep": "interpolation",
    "einsum": "interpolation",
    "primitive_conservative": "prim/cons",
    "physical_fluxes": "interpolation",
    "interfaces": "Riemann",
    "riemann_solver": "Riemann",
    "transpose": "transposes",
    "candidate_solution": "candidate solution",
    "detect_troubles": "detect troubles",
    "fallback_fluxes": "fallback fluxes",
    "assign_fluxes": "correct fluxes",
}


def spd_density_wave(coords, case):
    if case == 0:
        return 1.5 + 0.5 * np.sin(2 * np.pi * np.sum(coords, axis=0))
    return np.full_like(coords[0], {1: vx, 2: vy, 4: 1.0}.get(case, 0.0))


def time_fv(n, p, nsteps, limited):
    sim = HydroSolver(
        ic=partial(ics.sinus, vx=vx, vy=vy),
        gamma=gamma,
        nx=n,
        ny=n,
        p=p,
        positivity_guard=False,
        use_MOOD=limited,
        scale_by_cfl=True,
        rtol=rtol,
        atol=atol,
        MUSCL_limiter="pp2d",
        cupy=True,
        profile=True,
    )
    sim.take_n_steps(nsteps + 1, "ssprk3", snapshot_mode="none", print_update=False)
    # Skip the initial condition and the first step, which compiles GPU kernels.
    return [step.timer for step in sim.step_history[2:]]


def time_sd(n, p, nsteps, limited):
    nelems = n // (p + 1)
    sim = SPD_Simulator(
        init_fct=spd_density_wave,
        gamma=gamma,
        N=(nelems, nelems),
        p=p,
        time_integrator="rk3",
        scheme="SDFB" if limited else "SD",
        cfl_coeff={3: 0.7, 7: 0.4}[p],
        NAD_cfl=True,
        tolerance=rtol,
        atol=atol,
        slope_limiter="pp2d",
        use_cupy=True,
        profile=True,
    )
    # Warm up on device. Ending a separate run would move the state back to the host.
    sim.init_sim()
    sim.compute_dt()
    sim.perform_update()
    sim.perform_iterations(nsteps)  # Resets SPD's cumulative timer.
    return [sim.timer]


def timing_report(timers, n, p, scheme, nsteps, limited):
    if sum(timer["take_step"].n_calls for timer in timers) != nsteps:
        raise ValueError("Unexpected number of timed steps.")
    fallback_calls = sum(timer["fallback_fluxes"].n_calls for timer in timers)
    expected = 3 * nsteps if limited else 0
    assert (
        fallback_calls == expected
    ), f"{scheme}{p + 1}, N={n}: expected {expected} fallback calls, got {fallback_calls}."
    elapsed = sum(timer["take_step"].cum_time for timer in timers)
    row = dict(
        NDOF=n,
        p=p,
        scheme=scheme,
        nsteps=nsteps,
        update_rate=nsteps * n**2 / elapsed,
        total_time_per_step=elapsed / nsteps,
    )
    for name in (*routine_labels, "update_unew", "f", "compute_dudt", "final_projection"):
        samples = [timer[name] for timer in timers if name in timer.timers]
        row[f"{name}_time_per_step"] = sum(s.cum_time for s in samples) / nsteps
        row[f"{name}_ncalls_per_step"] = sum(s.n_calls for s in samples) / nsteps
    rk = row["update_unew_time_per_step"] - row["f_time_per_step"]
    if scheme == "SD":
        # Count the final projection with the stage einsums, once.
        assert row["final_projection_ncalls_per_step"] == 1
        rk -= row["final_projection_time_per_step"]
        row["einsum_time_per_step"] += row["final_projection_time_per_step"]
        row["einsum_ncalls_per_step"] += row["final_projection_ncalls_per_step"]
        assert row["einsum_ncalls_per_step"] == 13
    row["RK_time_per_step"] = rk + row["compute_dudt_time_per_step"]
    return row


def plot_timings(unlimited, results, output_dir):
    rates, axes = plt.subplots(1, 2, sharey=True, figsize=(9, 3), layout="constrained")
    axes[0].set(ylabel="DOF updates / s", yscale="log")
    for ax, data, title in zip(axes, (unlimited, results), ("Unlimited", "MOOD")):
        ax.set(title=title, xlabel="NDOF")
        ax.set_xscale("log", base=2)
        ax.grid(which="both")
        for scheme, p in results:
            rows = data[scheme, p]
            ax.plot(
                [r["NDOF"] for r in rows],
                [r["update_rate"] for r in rows],
                marker="o",
                label=f"{scheme}{p + 1}",
            )
    rates.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    rates.savefig(output_dir / "fig_roofline.pdf")
    plt.close(rates)

    n = max(row["NDOF"] for rows in results.values() for row in rows)
    breakdown, panels = plt.subplots(2, 2, sharey=True, figsize=(11, 7))
    breakdown.suptitle(f"Subroutine timings at NDOF={n}")
    # Older CSVs include physical fluxes and interface transfers in overhead.
    columns = next(iter(results.values()))[0].dtype.names
    groups = {}
    for name, label in routine_labels.items():
        if f"{name}_time_per_step" in columns:
            groups.setdefault(label, []).append(name)
    labels = ["RK", *groups, "overhead"]
    divider = labels.index("Riemann") + 0.5
    colors = [*plt.get_cmap("tab20").colors[: len(labels) - 1], "0.85"]
    for panel, ((scheme, p), rows) in zip(panels.flat, results.items(), strict=True):
        title = f"{scheme}{p + 1}"
        row = rows[-1]
        times = [row["RK_time_per_step"]]
        calls = [row["compute_dudt_ncalls_per_step"]]
        for names in groups.values():
            times.append(sum(row[f"{name}_time_per_step"] for name in names))
            # Count solves, excluding separate interface copies in older runs.
            calls.append(sum(row[f"{k}_ncalls_per_step"] for k in names if k != "interfaces"))
        times.append(row["total_time_per_step"] - sum(times))
        bars = panel.bar(range(len(labels)), times, color=colors)
        panel.axvline(divider, color="black", alpha=0.25, lw=0.8)
        call_labels = [f"{c:g}" if c else "" for c in calls]
        panel.bar_label(bars, labels=call_labels + [""], fontsize=7, padding=2)
        panel.set_title(title)
        panel.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        panel.set_xlim(-0.5, len(labels) - 0.5)
        panel.margins(y=0.13)
        panel.grid(axis="y")

    for panel in panels[:, 0]:
        panel.set_ylabel("time / step (s)")
    breakdown.tight_layout()
    breakdown.savefig(output_dir / "fig_subroutine_times.pdf", bbox_inches="tight")
    plt.close(breakdown)


def run_timings(csv_path, limited):
    resolutions = (64, 128, 256, 512, 1024, 2048, 3072)
    degrees = (3, 7)
    nsteps = 10

    # Only publish a complete sweep as the cache.
    tmp = csv_path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = None
        for n in resolutions:
            for p in degrees:
                for scheme, run in (("FV", time_fv), ("SD", time_sd)):
                    gc.collect()
                    timers = run(n, p, nsteps, limited)
                    row = timing_report(timers, n, p, scheme, nsteps, limited)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    print(f"{scheme}{p + 1}, N={n}: {row['update_rate']:.2e} DOF updates/s")
    tmp.replace(csv_path)


def load_timings(csv_path, *, limited):
    if not csv_path.exists():
        run_timings(csv_path, limited)

    results = {}
    for row in np.genfromtxt(csv_path, delimiter=",", names=True, dtype=None, encoding="utf-8"):
        results.setdefault((row["scheme"], row["p"]), []).append(row)
    return results


if __name__ == "__main__":
    output_dir = Path("out/timing")
    output_dir.mkdir(parents=True, exist_ok=True)
    unlimited = load_timings(output_dir / "timing_results_unlimited.csv", limited=False)
    limited = load_timings(output_dir / "timing_results.csv", limited=True)
    plot_timings(unlimited, limited, output_dir)
