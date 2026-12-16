import gc
import warnings
from dataclasses import replace

import numpy as np
from spd.numerics.polynomials import intfromsol_matrix
from spd.numerics.transforms import compute_A_from_B_full_fv
from spd.sdfb_simulator import SPD_Simulator

from superfv import HydroSolver, HydroSolverOutput
from superfv.finite_volume_driver import get_interior_view
from superfv.hydro_driver import (
    compute_hydro_dt,
    update_hydro_fluxes,
    update_hydro_workspace,
)
from superfv.slope_limiting.mood import mood_loop
from superfv.tools.device_management import CUPY_AVAILABLE, cp_array_to_numpy_array
from superfv.tools.step_history import SubstepSummary

if CUPY_AVAILABLE:
    import cupy as cp


def _get_path(solver, output_folder, t, **solver_config):
    if solver not in ("muscl_hancock", "fv", "sd"):
        raise ValueError(f"Invalid {solver=}.")
    return output_folder / "_".join(
        [solver, f"{t=}"] + [f"{key}={val}" for key, val in sorted(solver_config.items())]
    )


def _target_times(t):
    if not isinstance(t, (tuple, list)):
        return [t]
    if not t or sorted(set(t)) != list(t):
        raise ValueError("Target times must be nonempty and strictly increasing.")
    return t


def _run_superfv(solver, output_folder, t, time_integrator, config, solver_config):
    targets = _target_times(t)
    path = _get_path(solver, output_folder, targets[-1], **solver_config)
    if (path / "snapshot_history.pkl").exists():
        sim = HydroSolverOutput(path)
        if sim.snapshot_history and sim.snapshot_history[-1].t == targets[-1]:
            print(f"Loaded superfv output from '{path}'")
            return sim

    restart_from = max(path.glob("output_*.pkl"), default=None)
    if restart_from is not None:
        print(f"Restarting superfv from '{restart_from}'")
    if CUPY_AVAILABLE:
        gc.collect()
    sim = HydroSolver(**config, **solver_config, output_path=path, restart_from=restart_from)
    remaining = [target for target in targets if target > sim.t]
    if remaining:
        sim.run(remaining, time_integrator)
    return sim


def generate_muscl_runner(output_folder, **ic_config):
    """Run MUSCL-Hancock to a target time or sequence of checkpoint times."""
    config = dict(p=1, use_MUSCL=True, **ic_config)

    def f(t, **solver_config):
        return _run_superfv(
            "muscl_hancock", output_folder, t, "muscl_hancock", config, solver_config
        )

    return f


def generate_fv_runner(output_folder, *, time_integrator="ssprk3", **ic_config):
    """Run superfv to a target time or sequence of checkpoint times."""
    config = dict(use_MUSCL=False, **ic_config)

    def f(t, **solver_config):
        return _run_superfv("fv", output_folder, t, time_integrator, config, solver_config)

    return f


def generate_sd_runner(
    output_folder, *, time_integrator="rk3", bonus_snapshot_routine=None, **ic_config
):
    """Run spd to a target time or sequence of checkpoint times."""

    def output(sim):
        sim.output()
        if bonus_snapshot_routine is not None:
            bonus_snapshot_routine(sim)

    def f(t, **solver_config):
        targets = _target_times(t)
        path = _get_path("sd", output_folder, targets[-1], **solver_config)

        config = {**ic_config, **solver_config}
        if not CUPY_AVAILABLE:
            config["use_cupy"] = False
        else:
            gc.collect()
        sim = SPD_Simulator(time_integrator=time_integrator, **config, folder=str(path))

        if (path / "outputs.out").exists():
            sim.load_output()
            print(f"Loaded spd output at t={sim.time} from '{path}'")
        else:
            output(sim)

        for target in targets:
            if sim.time < target:
                sim.perform_time_evolution(target)
                if not np.isclose(sim.time, target, rtol=0, atol=1e-14):
                    raise RuntimeError(f"SPD stopped at t={sim.time}, expected {target}.")
                output(sim)
        return sim

    return f


def plot_fv_2d_density_map(ax, sim, i=-1, **kwargs):
    x = sim.mesh.faces[0]
    y = sim.mesh.faces[1]
    rho = sim.snapshot_history[i].u[sim.params.variable_index_map("rho"), :, :, 0]

    x, y, rho = (cp_array_to_numpy_array(a) for a in (x, y, rho))

    ax.pcolormesh(x, y, rho.T, shading="flat", **kwargs)
    ax.set_aspect("equal")


def uniform_sd_subcell_averages(sim, fields_cv):
    """Project native SD subcell averages onto uniform subcells in FV layout."""
    faces = np.linspace(0, 1, sim.p + 2)
    weights = intfromsol_matrix(sim.ho_scheme.sp["x"], faces)
    fields_sp = sim.dm.asnumpy(sim.compute_sp_from_cv(fields_cv))
    return compute_A_from_B_full_fv(fields_sp, weights, sim.ndim)


def get_sd_density_array(sim, uniform):
    rho = sim.dm.W_cv[0:1]
    if uniform:
        x, y = sim.regular_faces()
        rho = uniform_sd_subcell_averages(sim, rho)
    else:
        ngh = sim.Nghc
        x = sim.faces["x"][ngh:-ngh]
        y = sim.faces["y"][ngh:-ngh]
        rho = sim.transpose_to_fv(rho)
    return rho[0], x, y


def plot_sd_2d_density_map(ax, sim, uniform=True, **kwargs):
    rho, x, y = get_sd_density_array(sim, uniform)

    x, y, rho = (sim.dm.asnumpy(a) for a in (x, y, rho))
    ax.pcolormesh(x, y, rho, shading="flat", **kwargs)
    ax.set_aspect("equal")


def get_fv_trouble_array(sim, i=-1):
    """Recompute binary trouble flags from one forward-Euler candidate at snapshot i."""
    params, mesh = sim.params, sim.mesh
    scheme = params.fv_scheme
    if not scheme.mood_params.use_MOOD:
        raise ValueError("Trouble maps require a simulation configured with MOOD.")
    if mesh.active_dims != ("x", "y"):
        raise ValueError("Trouble maps require a 2D xy simulation.")

    if scheme.lazy_primitive_mode != "full":
        raise NotImplementedError("Trouble maps require full lazy primitives.")
    # Detect only the initial candidate, regardless of the run's revision limit.
    scheme = replace(
        scheme, mood_params=replace(scheme.mood_params, max_revs=1, count_cell_fallbacks=False)
    )

    snapshot = sim.snapshot_history[i]
    xp = cp if CUPY_AVAILABLE and mesh.cupy else np
    u = xp.asarray(snapshot.u)
    idx = params.variable_index_map
    dt = compute_hydro_dt(u, idx, mesh, params.hydro)
    interior = get_interior_view(mesh.active_dims, mesh.nghost)
    shape = (idx.nvars, *mesh._shape_)
    uold, wold, unew, wnew = (xp.empty(shape) for _ in range(4))
    alpha = xp.empty(shape)
    troubles = xp.zeros((1, *mesh._shape_), dtype=xp.int32)
    cascade = xp.zeros_like(troubles)
    revisable = xp.zeros((1, *mesh.shape), dtype=xp.int32)
    F = xp.empty((idx.nvars, mesh.nx + 1, mesh._shape_[1], mesh._shape_[2]))
    G = xp.empty((idx.nvars, mesh._shape_[0], mesh.ny + 1, mesh._shape_[2]))
    F_fallback = xp.empty((2, *F.shape))
    G_fallback = xp.empty((2, *G.shape))
    empty = xp.empty(0)

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        update_hydro_workspace(
            u,
            uold,
            wold,
            empty,
            empty,
            snapshot.t,
            idx,
            mesh,
            scheme,
            params.bc,
            params.hydro,
        )
        update_hydro_fluxes(
            uold,
            wold,
            empty,
            F,
            G,
            empty,
            empty,
            empty,
            alpha,
            idx,
            mesh.active_dims,
            mesh,
            scheme,
            params.hydro,
        )
        source = xp.zeros_like(u) if params.source is None else params.source(idx, u, xp=xp)
        mood_loop(
            uold,
            wold,
            empty,
            unew,
            wnew,
            alpha,
            empty,
            empty,
            troubles,
            revisable,
            cascade,
            F,
            G,
            empty,
            F_fallback,
            G_fallback,
            empty,
            source,
            idx,
            snapshot.t,
            dt,
            mesh,
            scheme,
            params.bc,
            SubstepSummary(
                substep=0,
                t_wall=np.nan,
                n_MOOD_revisions=0,
                n_troubles_hist=[],
                fallback_counts={},
            ),
            params.hydro,
        )

    x, y = mesh.faces[:2]
    flags = troubles[interior][0, :, :, 0].T
    if CUPY_AVAILABLE and xp is cp:
        x, y, flags = (cp.asnumpy(a) for a in (x, y, flags))
    return flags, x, y


def plot_fv_2d_trouble_map(ax, sim, i=-1, **kwargs):
    flags, x, y = get_fv_trouble_array(sim, i)
    ax.pcolormesh(x, y, flags, shading="flat", **kwargs)
    ax.set_aspect("equal")


def get_sd_trouble_array(sim):
    """Recompute forward-Euler flags in place; call last when plotting a snapshot.

    Leaves sim in FV layout and appends a diagnostic trouble count.
    """
    if sim.ndim != 2:
        raise ValueError("Trouble maps require a 2D simulation.")
    if sim.ader:
        raise NotImplementedError("Trouble maps currently require an RK simulation.")
    if not hasattr(sim.lo_scheme.dm, "troubles") or sim.lo_scheme.godunov:
        raise ValueError("Trouble maps require an SD simulation with trouble detection.")

    warnings.warn(
        "get_sd_trouble_array mutates sim: it leaves sim in FV layout and appends "
        "a diagnostic trouble count. Call it last when plotting a snapshot.",
        stacklevel=2,
    )
    sim.convert_solution(W=True, call_timer=False)
    sim.compute_dt()
    ho, lo = sim.ho_scheme, sim.lo_scheme
    u = ho.get_solution()
    if sim.WB:
        u = u - ho.dm.U_eq_sp
    ho.solve_faces(u, ader=False)
    ho.switch_to_finite_volume(U_sp=u)
    lo.working_arrays()
    lo.store_high_order_fluxes(0, ader=False)
    lo.W_cv[...] = ho.compute_primitives_cv(lo.U_cv, call_timer=False)
    lo.apply_fluxes(sim.dt)
    lo.detect_troubles(sim.dt)

    ngh = sim.Nghc
    x, y = (lo.faces[dim][ngh:-ngh] for dim in ("x", "y"))
    flags = lo.dm.troubles[0]
    x, y, flags = (lo.dm.asnumpy(a) for a in (x, y, flags))
    return flags, x, y


def plot_sd_2d_trouble_map(ax, sim, uniform=False, **kwargs):
    """Plot forward-Euler flags in place. Call last when plotting a snapshot."""
    if uniform:
        raise NotImplementedError("Uniform remapping of trouble flags is not implemented.")
    flags, x, y = get_sd_trouble_array(sim)
    ax.pcolormesh(x, y, flags, shading="flat", **kwargs)
    ax.set_aspect("equal")


def get_fv_rho_maxmin(sim):
    rho = sim.snapshot_history[-1].u[sim.params.variable_index_map("rho"), :, :, 0]
    return (rho.max(), rho.min())


def get_sd_rho_maxmin(sim, uniform=False):
    rho, _, _ = get_sd_density_array(sim, uniform=uniform)
    return (rho.max(), rho.min())


def update_maxmin(sim, rhomax=-np.inf, rhomin=np.inf, *, uniform_sd=False):
    if isinstance(sim, (HydroSolver, HydroSolverOutput)):
        newrhomax, newrhomin = get_fv_rho_maxmin(sim)
    else:
        newrhomax, newrhomin = get_sd_rho_maxmin(sim, uniform=uniform_sd)
    if newrhomin < rhomin:
        rhomin = newrhomin
    if newrhomax > rhomax:
        rhomax = newrhomax
    return rhomax, rhomin


def _apply_moving_average(t, data, n_avg):
    if not 1 <= n_avg <= len(data):
        raise ValueError("n_avg must be between 1 and the number of history samples.")
    kernel = np.ones(n_avg) / n_avg
    data = np.convolve(data, kernel, mode="valid")
    t = t[n_avg - 1 :]
    return t, data


def plot_fv_fallback_history(ax, sim, n_avg=None, **kwargs):
    steps = sim.step_history.steps[1:]  # Skip the initial condition.
    ntotal = sim.mesh.nx * sim.mesh.ny * sim.mesh.nz
    t = np.array([s.t_sim for s in steps])
    fallback_rates = np.empty(len(steps))
    for i, s in enumerate(steps):
        if s.n_dt_revisions:
            raise NotImplementedError("FV limiting fractions do not support timestep revisions.")
        if len(s.substeps) != 3:
            raise NotImplementedError("FV limiting fractions currently require SSPRK3.")
        if any(ss.n_MOOD_revisions > 1 for ss in s.substeps):
            raise NotImplementedError(
                "FV limiting fractions do not support multiple MOOD revisions."
            )
        n1, n2, n3 = (ss.n_troubles_hist[0] for ss in s.substeps)
        fallback_rates[i] = (n1 + n2 + 4 * n3) / (6 * ntotal)

    if n_avg is not None:
        t, fallback_rates = _apply_moving_average(t, fallback_rates, n_avg)

    ax.plot(t, fallback_rates, **kwargs)


def plot_sd_fallback_history(ax, sim, n_avg=None, *, volume_weighted=True, **kwargs):
    """Plot stage-weighted trouble fractions by volume (default) or cell count."""
    if volume_weighted:
        fallback_rates = np.asarray(sim.limiting_fractions)
    else:
        weights = sim.scheme.dm.asnumpy(sim.scheme.dm.w_tp) if sim.ader else sim.integrator.b
        counts = np.asarray(sim.trouble_counts, dtype=float).reshape(-1, len(weights))
        fallback_rates = counts @ weights / (sim.domain_size * sim.comms.size)
    t = np.asarray(sim.step_times)
    assert len(t) == len(fallback_rates)

    if n_avg is not None:
        t, fallback_rates = _apply_moving_average(t, fallback_rates, n_avg)

    ax.plot(t, fallback_rates, **kwargs)
