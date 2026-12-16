"""Compare dye fields for the Lecoanet Kelvin-Helmholtz instability."""

from functools import partial
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import spd.initial_conditions as spd_ics
from common import generate_fv_runner, generate_muscl_runner, generate_sd_runner

from superfv import ics as superfv_ics
from superfv.tools.device_management import cp_array_to_numpy_array

base_output_path = Path("/scratch/gpfs/jp7427/FVvsSD/lecoanet")
dataset_path = base_output_path.parent / "Lecoanet_dataset"


def fv_dye(sim):
    dye = sim.snapshot_history[-1].w[sim.params.variable_index_map("dye"), :, :, 0]
    return cp_array_to_numpy_array(dye).T


def sd_dye(sim):
    i = sim.variables.index("dye")
    dye = sim.compute_sp_from_cv(sim.dm.W_cv[i : i + 1])
    return sim.dm.asnumpy(sim.transpose_to_fv(sim.regular_mesh(dye))[0])


def plot_dye(ax, dye, title):
    ax.imshow(dye, origin="lower", extent=(0, 1, 0, 2), vmin=0, vmax=1)
    ax.set(title=title, ylim=(0, 1))


if __name__ == "__main__":
    t = 4.0
    n = 2048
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
    )
    run_muscl_hancock_simulation = generate_muscl_runner(output_path, **superfv_config)
    run_fv_simulation = generate_fv_runner(
        output_path, use_MOOD=True, positivity_guard=False, **superfv_config
    )
    run_sd_simulation = generate_sd_runner(
        output_path,
        init_fct=spd_ics.KH_instability(density_jump=density_ratio - 1),
        passives=["dye"],
        gamma=gamma,
        viscosity=True,
        thdiffusion=True,
        nu=nu,
        chi=nu,
        ylim=(0, 2),
        BC=(("periodic", "periodic"), ("periodic", "periodic")),
        limiting_variables=[0, 4, 5],
        use_cupy=True,
    )

    fig, axs = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(12, 8), layout="constrained")
    reference = dataset_path / f"{log10_Re}_{nref}_{density_ratio}_{t:g}.h5"
    with h5py.File(reference, "r") as f:
        plot_dye(axs[0, 0], f["tasks/c"][0].T, f"Dedalus (N={nref})")

    grid = dict(nx=n, ny=2 * n, MUSCL_limiter="pp2d")
    plot_dye(axs[1, 0], fv_dye(run_muscl_hancock_simulation(t, **grid)), "MUSCL-Hancock")
    for col, p in enumerate((3, 7), start=1):
        fv = run_fv_simulation(t, p=p, scale_by_cfl=cfl_nad, atol=atol, rtol=rtol, **grid)
        plot_dye(axs[0, col], fv_dye(fv), f"FV{p + 1}")
        del fv

        nelems = n // (p + 1)
        sd = run_sd_simulation(
            t,
            N=(nelems, 2 * nelems),
            p=p,
            cfl_coeff={3: 0.7, 7: 0.4}[p],
            NAD_cfl=cfl_nad,
            tolerance=rtol,
            atol=atol,
            slope_limiter="pp2d",
        )
        plot_dye(axs[1, col], sd_dye(sd), f"SD{p + 1}")
        del sd

    output_dir = Path("out/lecoanet")
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"t={t:g}.png", dpi=300)
    plt.close(fig)
