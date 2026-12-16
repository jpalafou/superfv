"""Compare dye fields for the Lecoanet Kelvin-Helmholtz instability."""

from functools import partial
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import spd.initial_conditions as spd_ics
from common import generate_fv_runner, generate_muscl_runner, generate_sd_runner

from superfv import ics as superfv_ics

base_output_path = Path("/scratch/gpfs/jp7427/FVvsSD/lecoanet")
dataset_path = base_output_path.parent / "Lecoanet_dataset"


def fv_dye(snapshot):
    # Dye is the only passive scalar, after the five hydro variables.
    return snapshot.w[5, :, :, 0].T


def sd_dye(sim):
    i = sim.variables.index("dye")
    dye = sim.compute_sp_from_cv(sim.dm.W_cv[i : i + 1])
    return sim.dm.asnumpy(sim.transpose_to_fv(sim.regular_mesh(dye))[0])


def plot_dye(ax, dye, title, ylim=(0, 1)):
    im = ax.imshow(dye, origin="lower", extent=(0, 1, 0, 2), vmin=0, vmax=1)
    ax.set(title=title, ylim=ylim)
    return im


def save_dye(dye, folder, t):
    fig, ax = plt.subplots(figsize=(3, 5), layout="constrained")
    im = plot_dye(ax, dye, f"Dye, $t={t:g}$", ylim=(0, 2))
    fig.colorbar(im, ax=ax)
    fig.savefig(folder / f"t={t:g}.png", dpi=100)
    plt.close(fig)


def save_fv_dye(snapshot):
    save_dye(fv_dye(snapshot), snapshot.path.parent, snapshot.t)


def save_sd_dye(sim):
    save_dye(sd_dye(sim), Path(sim.folder), sim.time)


if __name__ == "__main__":
    target_times = [2.0, 4.0, 6.0]
    n = 2048
    p = 3
    nref = 4096
    log10_Re = 5
    density_ratio = 2
    gamma = 5 / 3
    nu = 2 / 10**log10_Re
    rtol = 1e-5
    atol = 1e-12
    cfl_nad = True

    output_path = base_output_path / f"{log10_Re=}" / f"{density_ratio=}"
    superfv_config = dict(
        ic=partial(superfv_ics.lecoanet_kelvin_helmholtz, density_jump=density_ratio - 1),
        passive_ics={"dye": superfv_ics.lecoanet_kelvin_helmholtz_dye},
        gamma=gamma,
        nu=nu,
        Chi=nu,
        ylims=(0, 2),
        cupy=True,
        bonus_snapshot_routine=save_fv_dye,
    )
    run_muscl_hancock_simulation = generate_muscl_runner(output_path, **superfv_config)
    run_fv_simulation = generate_fv_runner(output_path, positivity_guard=False, **superfv_config)
    run_sd_simulation = generate_sd_runner(
        output_path,
        bonus_snapshot_routine=save_sd_dye,
        init_fct=spd_ics.KH_instability(density_jump=density_ratio - 1),
        passives=["dye"],
        gamma=gamma,
        viscosity=True,
        thdiffusion=True,
        nu=nu,
        chi=nu,
        ylim=(0, 2),
        BC=(("periodic", "periodic"), ("periodic", "periodic")),
        use_cupy=True,
    )

    fig, axs = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(12, 8), layout="constrained")
    reference = dataset_path / f"{log10_Re}_{nref}_{density_ratio}_{target_times[-1]:g}.h5"
    with h5py.File(reference, "r") as f:
        plot_dye(axs[0, 0], f["tasks/c"][0].T, f"Dedalus (N={nref})")

    grid = dict(nx=n, ny=2 * n, MUSCL_limiter="pp2d")
    muscl = run_muscl_hancock_simulation(target_times, **grid)
    plot_dye(axs[1, 0], fv_dye(muscl.snapshot_history[-1]), "MUSCL-Hancock")
    del muscl
    nelems = n // (p + 1)
    for col, use_mood in enumerate((False, True), start=1):
        label = "single-rev MOOD" if use_mood else "unlimited"
        fv = run_fv_simulation(
            target_times,
            p=p,
            use_MOOD=use_mood,
            scale_by_cfl=cfl_nad,
            atol=atol,
            rtol=rtol,
            **grid,
        )
        plot_dye(axs[0, col], fv_dye(fv.snapshot_history[-1]), f"FV{p + 1} ({label})")
        del fv

        sd = run_sd_simulation(
            target_times,
            N=(nelems, 2 * nelems),
            p=p,
            scheme="SDFB" if use_mood else "SD",
            limiting_variables=[0, 1, 2, 3, 4, 5],  # Match FV, excluding derived temperature.
            cfl_coeff=0.7,
            cfl_diffusion=0.04,
            NAD_cfl=cfl_nad,
            tolerance=rtol,
            atol=atol,
            slope_limiter="pp2d",
        )
        plot_dye(axs[1, col], sd_dye(sd), f"SD{p + 1} ({label})")
        del sd

    output_dir = Path("out/lecoanet")
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "compare.png", dpi=300)
    plt.close(fig)
