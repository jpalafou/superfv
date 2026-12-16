import pickle
import shutil
import time
import warnings
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import Callable, Dict, List, Literal, Optional, Tuple, Union

import numpy as np

from . import initial_conditions as ics
from .axes import DIM_TO_AXIS, XYZ_TUPLE
from .boundary_conditions import BC, PatchBC
from .configs import (
    BoundaryConditionParameters,
    FluxQuadrature,
    FluxRecipe,
    FV_SchemeParameters,
    HydroParameters,
    InitialConditionParameters,
    LazyPrimitiveMode,
    MeshParameters,
    MOOD_Parameters,
    MUSCL_Parameters,
    MUSCL_SlopeLimiter,
    NumericalAdmissibilityDetectionParameters,
    PhysicalAdmissibilityDetectionParameters,
    RiemannSolver,
    ShockDetectionParameters,
    SmoothExtremaDetectionParameters,
    SolverParameters,
    ZhangShuParameters,
    pickle_SolverParameters,
    validate_literal_membership,
)
from .field import MultivarField, SourceTerm, UnivarField
from .finite_volume_driver import compute_fv_dudt, get_interior_view
from .hydro import cons_to_prim, prim_to_cons
from .hydro_driver import (
    compute_hydro_dt,
    compute_hydro_nghost,
    update_hydro_fluxes,
    update_hydro_workspace,
)
from .mesh import UniformFiniteVolumeMesh
from .slope_limiting.mood import mood_loop
from .tools.device_management import CUPY_AVAILABLE, ArrayLike, ArrayManager, xp
from .tools.slicing import replace_slice
from .tools.snapshot import Snapshot, SnapshotData, SnapshotHistory
from .tools.step_history import MultiTimer, StepHistory, StepSummary, SubstepSummary
from .tools.variable_index_map import VariableIndexMap
from .tools.yaml_helper import yaml_dump

TimeIntegrator = Literal[
    "muscl_hancock",
    "forward_euler",
    "ssprk2",
    "ssprk3",
    "rk4",
    "match_p_up_to_ssprk3",
    "match_p_up_to_rk4",
]
SnapshotMode = Literal["target", "every", "none"]


class HydroSolver:
    """
    SuperFV Hydrodynamics Solver for the compressible Euler equations in 1D, 2D, or 3D.

    Initialize the solver with the desired parameters:

        from superfv import HydroSolver, ic
        sim = HydroSolver(ic=ic.square, ...)

    Then call the `take_n_steps` or `run` methods to advance the simulation in time. For
    example, to take 10 steps:

        sim.take_n_steps(n=10, ...)

    or to run until t=1.0:

        sim.run(t=1.0, ...)

    Refer to the `step_history` to access the simulation history and the `snapshot_history`
    to access the snapshots. For example, to get the total energy across all steps:

        sim.step_history.get_history("E_total")

    or to get the density field from the 5th snapshot:

        idx = sim.params.variable_index_map
        sim.snapshot_history[5].u[idx("rho")]

    or to get the pressure field at time t=1.0:

        sim.snapshot_history(1.0).w[idx("P")]

    """

    # Initialization methods

    def __init__(
        self,
        # Hydro params
        gamma: float = 1.4,
        riemann_solver: RiemannSolver = "hllc",
        CFL: float = 0.8,
        CFL_diffusion: float = 0.2,
        nu: float = 0.0,
        Chi: float = 0.0,
        dt_min: float = 1e-15,
        positivity_guard: bool = True,
        rho_min: float = 1e-12,
        P_min: float = 1e-12,
        isothermal: bool = False,
        iso_cs: float = 1.0,
        # IC params
        ic: MultivarField = partial(ics.square, vx=1),
        passive_ics: Optional[Dict[str, UnivarField]] = None,
        sampling_p: Optional[int] = None,
        # Source term params
        source: Optional[SourceTerm] = None,
        # BC params
        bcx: Tuple[BC, BC] = ("periodic", "periodic"),
        bcy: Tuple[BC, BC] = ("periodic", "periodic"),
        bcz: Tuple[BC, BC] = ("periodic", "periodic"),
        bcx_callable_lower: Optional[Union[MultivarField, PatchBC]] = None,
        bcx_callable_upper: Optional[Union[MultivarField, PatchBC]] = None,
        bcy_callable_lower: Optional[Union[MultivarField, PatchBC]] = None,
        bcy_callable_upper: Optional[Union[MultivarField, PatchBC]] = None,
        bcz_callable_lower: Optional[Union[MultivarField, PatchBC]] = None,
        bcz_callable_upper: Optional[Union[MultivarField, PatchBC]] = None,
        # Mesh params
        nx: int = 64,
        ny: int = 1,
        nz: int = 1,
        xlims: Tuple[float, float] = (0.0, 1.0),
        ylims: Tuple[float, float] = (0.0, 1.0),
        zlims: Tuple[float, float] = (0.0, 1.0),
        # Finite volume scheme params
        p: int = 0,
        flux_recipe: FluxRecipe = "cons_prim_lim",
        flux_quadrature: FluxQuadrature = "transverse",
        lazy_primitive_mode: LazyPrimitiveMode = "full",
        # SED params
        use_SED: bool = True,
        # MUSCL params
        use_MUSCL: bool = False,
        MUSCL_limiter: MUSCL_SlopeLimiter = "moncen",
        # PAD params
        PAD_bounds: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = None,
        # Zhang-Shu params
        use_ZS: bool = False,
        adaptive_dt: bool = False,
        adaptive_dt_tol: float = 1e-15,
        theta_denom_tol: float = 1e-15,
        # shock detection params
        eta_max: float = 0.025,
        # NAD params
        use_NAD: bool = True,
        rtol: float = 1e-5,
        atol: float = 0.0,
        delta: bool = False,
        # MOOD params
        use_MOOD: bool = False,
        fallback_cascade: Literal["full", "muscl", "muscl0", "first_order"] = "muscl",
        fallback_riemann_solver: Optional[RiemannSolver] = None,
        max_revs: int = 1,
        blend_troubles: bool = False,
        count_cell_fallbacks: bool = True,
        # Shared Zhang-Shu / MOOD params
        omit_vars: Optional[List[str]] = None,
        include_corners: bool = True,
        use_global_bounds: bool = False,
        # Solver params
        cupy: bool = False,
        profile: bool = False,
        output_path: Optional[Union[str, Path]] = None,
        discard_after_writing: bool = True,
        overwrite: bool = False,
        bonus_snapshot_routine: Optional[Callable[[Snapshot], None]] = None,
        scale_by_cfl: bool = False,
        restart_from: Optional[Union[str, Path]] = None,
    ):
        """
        Initialize the HydroSolver with the specified parameters.

        Hydro parameters:
            gamma: Adiabatic index for the ideal gas equation of state.
            riemann_solver: Riemann solver literal.
                "llf": Local Lax-Friedrichs solver; robust and diffusive.
                "hll": Two-wave Harten-Lax-van Leer approximate Riemann solver.
                "hllc": Contact-resolving HLLC solver; default for Euler runs.
                "hllc_teyssier": 1D HLLC variant adapted from teyssier/; no passives or CuPy.
            CFL: CFL number for advection time step calculation of the form
                dt = CFL * h / |v|.
            CFL_diffusion: Diffusion-number limit, giving dt = CFL_diffusion /
                (diffusivity * sum(1 / h_d^2)) over active dimensions, where
                diffusivity = max(nu, (gamma - 1) * Chi).
            nu: Kinematic viscosity for viscous and passive-scalar diffusive fluxes. If 0.0,
                these fluxes are not computed.
            Chi: Thermal conductivity for thermal fluxes. If 0.0, thermal fluxes are not computed.
            dt_min: Minimum allowed time step size.
            positivity_guard: If True, enforce positivity of density and pressure by setting lower
                bounds, `rho_min` and `P_min`, respectively. Violations of the face reconstruction
                immediately before the Riemann solver will trigger a fallback to a first order
                reconstruction for that node. It is only performed in the base scheme and not in
                any fallback scheme.
            rho_min: Minimum allowed density.
            P_min: Minimum allowed pressure.
            isothermal: If True, use an isothermal equation of state.
            iso_cs: Isothermal sound speed (only used if isothermal=True).

        Initial condition parameters:
            ic: Initial condition function that takes (idx, x, y, z, t, xp=xp) and returns an
                array of shape (nvars, nx, ny, nz).
            passive_ics: Optional dictionary with keys as variable names and values as functions
                that take (x, y, z, t, xp=xp) and return an array of shape (nx, ny, nz).
            sampling_p: If specified, use this polynomial degree for Gauss-Legendre quadrature when
                computing cell averages from the initial condition or Dirichlet boundary
                conditions. If None, defaults to the polynomial degree `p`.

        Source term parameters:
            source: Optional source term function that takes (idx, w, xp=xp) and returns an array
                of shape (nvars, nx, ny, nz). Note that `w` is an array of primitive cell
                averages, so the source term will only be correct for constant multiples of the
                primitive variables.

        Boundary condition parameters:
            bcx, bcy, bcz: Boundary conditions for x, y, z directions. Each is a tuple of two
                boundary condition literals (lower, upper).
                "periodic": Wrap ghost cells from the opposite side; both sides must be periodic.
                "dirichlet": Fill ghost cells from the corresponding boundary callable.
                "free": Copy the adjacent interior value; useful for outflow boundaries.
                "symmetric": Mirror interior values into ghost cells.
                "reflective": Mirror interior values and flip the normal velocity.
                "zeros": Fill conservative ghost cells with 0.
                "ones": Fill conservative ghost cells with 1.
                "patch": Let a `PatchBC` callable mutate the boundary region directly.
                "none": Leave the boundary untouched; used internally for inactive dimensions.
                "ic": Use the initial condition as a Dirichlet boundary.
            bcx_callable_lower, bcx_callable_upper, bcy_callable_lower,
            bcy_callable_upper, bcz_callable_lower, bcz_callable_upper: Optional callable functions
                for Dirichlet boundary conditions. Each should take (idx, x, y, z, t, xp=xp) and
                return an array of shape (nvars, nx, ny, nz).

        Mesh parameters:
            nx, ny, nz: Number of cells in x, y, z directions for a uniform mesh.
            xlims, ylims, zlims: Tuples specifying the lower and upper bounds of the domain in
                x, y, z directions.

        Finite volume scheme parameters:
            p: Polynomial degree for the base finite volume scheme.
            flux_recipe: Flux recipe literal.
                "cons_lim_prim": Reconstruct and limit conservatives, then convert faces to primitives.
                "cons_prim_lim": Reconstruct conservatives, convert face nodes, then limit primitives.
                "prim_prim_lim": Reconstruct and limit primitive finite-volume averages directly.
            flux_quadrature: Flux quadrature literal.
                "transverse": Use transverse face-node integration in 2D and 3D runs.
                "gauss_legendre": Use Gauss-Legendre face quadrature in 2D and 3D runs.
                "none": Use no face quadrature; required and selected automatically in 1D.
            lazy_primitive_mode: Lazy primitive mode literal.
                "full": Convert conservative averages to 'lazy' primitive averages everywhere.
                "none": Compute high-order primitive averages everywhere.
                "adaptive": Use lazy primitive averages only near shocks or shock-PAD failures,
                    otherwise use high-order primitive averages.

        Slope limiting parameters (smooth extrema detection):
            use_SED: If True, enable smooth extrema detection.

        Slope limiting parameters (MUSCL):
            use_MUSCL: If True, enable MUSCL scheme.
            MUSCL_limiter: Slope limiter literal.
                "minmod": Most diffusive TVD limiter.
                "moncen": Monotonized central limiter; less diffusive default.
                "pp2d": Positivity-preserving 2D limiter; requires exactly two active dimensions.
                "none": Use unlimited centered slopes.

        Slope limiting parameters (physical admissibility detection):
            PAD_bounds: Optional dictionary specifying lower and upper bounds for physical
                admissibility detection. Keys are variable names, and values are tuples of
                (lower_bound, upper_bound).

        Slope limiting parameters (Zhang-Shu):
            use_ZS: If True, enable Zhang-Shu limiter.
            adaptive_dt: If True, enable adaptive time stepping based on Zhang-Shu limiter.
            adaptive_dt_tol: Tolerance for adaptive time stepping.
            theta_denom_tol: Tolerance for denominator in theta calculation.

        Slope limiting parameters (shock detection):
            eta_max: Maximum allowed shock detection parameter. Shock detection is enabled by
                setting `lazy_primitive_mode="adaptive"`.

        Slope limiting parameters (MOOD, numerical admissibility detection):
            use_NAD: If True, enable numerical admissibility detection.
            rtol: Relative tolerance for numerical admissibility detection.
            atol: Absolute tolerance for numerical admissibility detection.
            delta: If True, enable delta-based numerical admissibility detection.
            scale_by_cfl: Scale rtol by the local factor min(1, (max(|vx|, |vy|, |vz|)
                + cs) * dt / h), where dt is the current substep size and h is the maximum
                uniform mesh spacing.

        Slope limiting parameters (MOOD):
            use_MOOD: If True, enable MOOD scheme.
            fallback_cascade: Fallback cascade literal.
                "full": Fall back through progressively lower polynomial degrees down to p=0.
                "muscl": Fall back to a MUSCL scheme.
                "muscl0": Fall back to MUSCL, then to first-order.
                "first_order": Fall back directly to p=0.
            fallback_riemann_solver: Riemann solver to use in the fallback schemes in MOOD. Takes
                the same values as `riemann_solver`. If None, defaults to the same value as
                `riemann_solver`.
            max_revs: Maximum number of revisions allowed in MOOD scheme. Must be at least the
                number of fallback schemes in the cascade.
            blend_troubles: If True, blend troubled cells in MOOD scheme.
            count_cell_fallbacks: If True, count the number of cells using each fallback scheme
                after the MOOD loop has completed.

        Slope limiting parameters (shared between Zhang-Shu and MOOD):
            omit_vars: Optional list of variable names to omit from Zhang-Shu limiter or NAD. Note
                that PAD may still be active in other parts of the code, such as the Zhang-Shu
                adaptive time step check or MOOD troubled cell detection.
            include_corners: If True, include corner cells when computing the discrete maximum
                principle.
            use_global_bounds: If True, set M and m to global bounds determined by the provided
                `PAD_bounds` in Zhang-Shu or MOOD schemes. Cannot be used with SED and turns off
                PAD in MOOD schemes. Expects all simulation variables to be included in either
                `PAD_bounds` or `omit_vars`.

        Solver parameters:
            cupy: If True, use CuPy for GPU acceleration (requires CuPy to be installed).
            profile: If True, many timers are added to the solver beyond "take_step".
            output_path: Optional path to save simulation outputs. If None, no outputs are saved.
            discard_after_writing: If True, discard arrays after writing to disk to save memory.
            overwrite: If True, overwrite existing output directory if it exists.
            restart_from: Path to a snapshot pickle with an adjacent output_times.txt.
                Reuse the original grid, variable order and physics. To append snapshots,
                restart from the latest snapshot in output_path. Step history starts fresh.
            bonus_snapshot_routine: Optional callable function that takes a `Snapshot` object and
                performs additional operations on it after a snapshot is taken. If None, no
                additional operations are performed.
        """
        # Define the following attributes:
        self.arrays: ArrayManager
        self.params: SolverParameters
        self.u0_func: MultivarField
        self.mesh: UniformFiniteVolumeMesh
        self.xp: ModuleType
        self.t: float
        self.t_wall_start: float
        self.substep_summary: SubstepSummary
        self.step_summary: StepSummary
        self.step_history: StepHistory
        self.snapshot_history: SnapshotHistory
        self.bonus_snapshot_routine: Callable[[Snapshot], None]
        self.w0_func: MultivarField

        validate_literal_membership(
            fallback_cascade,
            Literal["full", "muscl", "muscl0", "first_order"],
            "fallback_cascade",
        )
        validate_literal_membership(flux_quadrature, FluxQuadrature, "flux_quadrature")

        active_dims = self._compute_active_dims(nx, ny, nz)
        if len(active_dims) == 1:
            flux_quadrature = "none"

        # This is straightforward
        self.arrays = ArrayManager()

        # Dynamically assign a bonus snapshot routine which defaults to a no-op
        if bonus_snapshot_routine is None:
            self.bonus_snapshot_routine = lambda snapshot: None  # default to no-op
        else:
            self.bonus_snapshot_routine = bonus_snapshot_routine

        # self.params requires many sub-parameters to be defined
        ic_params = InitialConditionParameters(
            ic=ic,
            passive_ics={} if passive_ics is None else passive_ics,
            sampling_p=sampling_p if sampling_p is not None else p,
        )

        bc_params = BoundaryConditionParameters(
            bcx=bcx,
            bcy=bcy,
            bcz=bcz,
            bcx_callable_lower=bcx_callable_lower,
            bcx_callable_upper=bcx_callable_upper,
            bcy_callable_lower=bcy_callable_lower,
            bcy_callable_upper=bcy_callable_upper,
            bcz_callable_lower=bcz_callable_lower,
            bcz_callable_upper=bcz_callable_upper,
            sampling_p=sampling_p if sampling_p is not None else p,
        )

        diffusion = nu > 0.0 or Chi > 0.0
        hydro_params = HydroParameters(
            gamma=gamma,
            CFL=CFL,
            CFL_diffusion=CFL_diffusion,
            nu=nu,
            Chi=Chi,
            diffusion=diffusion,
            dt_min=dt_min,
            rho_min=rho_min,
            P_min=P_min,
            isothermal=isothermal,
            iso_cs=iso_cs,
        )
        updated_PAD_bounds = self._configure_PAD_bounds(PAD_bounds, hydro_params)

        # Such as the fallback scheme cascade
        null_SED = SmoothExtremaDetectionParameters(False)
        null_MUSCL = MUSCL_Parameters(False, "none", null_SED)
        null_PAD = PhysicalAdmissibilityDetectionParameters(False, {})
        null_ZS = ZhangShuParameters(False, False, null_SED, null_PAD, [])
        null_NAD = NumericalAdmissibilityDetectionParameters(False, 0.0, 0.0, null_SED, [])
        null_MOOD = MOOD_Parameters(False, null_NAD, null_PAD, [], 0, False)
        null_shock = ShockDetectionParameters(False, null_PAD)

        fallback_cascade_list: List[FV_SchemeParameters] = []
        if use_MOOD:
            if fallback_riemann_solver is None:
                fallback_riemann_solver = riemann_solver
            if fallback_cascade == "full":
                for reduced_p in range(p - 1, -1, -1):
                    fallback_cascade_list.append(
                        FV_SchemeParameters(
                            name=f"fallback_p={reduced_p}",
                            p=reduced_p,
                            flux_recipe=flux_recipe,
                            flux_quadrature=flux_quadrature,
                            lazy_primitive_mode="full" if reduced_p < 2 else lazy_primitive_mode,
                            positivity_guard=False,
                            riemann_solver=fallback_riemann_solver,
                            muscl_params=null_MUSCL,
                            zhang_shu_params=null_ZS,
                            mood_params=null_MOOD,
                            shock_detection_params=null_shock,
                        )
                    )
            if fallback_cascade in ("muscl", "muscl0"):
                fallback_cascade_list.append(
                    FV_SchemeParameters(
                        name="fallback_MUSCL",
                        p=1,
                        flux_recipe=flux_recipe,
                        flux_quadrature=flux_quadrature,
                        lazy_primitive_mode="full",
                        positivity_guard=False,
                        riemann_solver=fallback_riemann_solver,
                        muscl_params=MUSCL_Parameters(True, MUSCL_limiter, null_SED),
                        zhang_shu_params=null_ZS,
                        mood_params=null_MOOD,
                        shock_detection_params=null_shock,
                    )
                )
            if fallback_cascade in ("muscl0", "first_order"):
                fallback_cascade_list.append(
                    FV_SchemeParameters(
                        name="fallback_p0",
                        p=0,
                        flux_recipe=flux_recipe,
                        flux_quadrature=flux_quadrature,
                        lazy_primitive_mode="full",
                        positivity_guard=False,
                        riemann_solver=fallback_riemann_solver,
                        muscl_params=null_MUSCL,
                        zhang_shu_params=null_ZS,
                        mood_params=null_MOOD,
                        shock_detection_params=null_shock,
                    )
                )

        SED_params = SmoothExtremaDetectionParameters(use_SED)
        PAD_params = PhysicalAdmissibilityDetectionParameters(
            bool(updated_PAD_bounds), updated_PAD_bounds
        )
        fv_scheme_params = FV_SchemeParameters(
            name="base_scheme",
            p=p,
            flux_recipe=flux_recipe,
            flux_quadrature=flux_quadrature,
            lazy_primitive_mode=lazy_primitive_mode,
            positivity_guard=positivity_guard,
            riemann_solver=riemann_solver,
            muscl_params=MUSCL_Parameters(
                use_MUSCL=use_MUSCL,
                MUSCL_limiter=MUSCL_limiter,
                SED_params=SED_params if use_MUSCL else null_SED,
            ),
            zhang_shu_params=ZhangShuParameters(
                use_ZS=use_ZS,
                adaptive_dt=adaptive_dt,
                SED_params=SED_params if use_ZS else null_SED,
                PAD_params=PAD_params if use_ZS else null_PAD,
                omit_vars=omit_vars or [],
                adaptive_dt_tol=adaptive_dt_tol,
                theta_denom_tol=theta_denom_tol,
                include_corners=include_corners,
                use_global_bounds=use_global_bounds,
            ),
            mood_params=MOOD_Parameters(
                use_MOOD=use_MOOD,
                NAD_params=NumericalAdmissibilityDetectionParameters(
                    use_NAD=use_NAD and use_MOOD,
                    rtol=rtol,
                    atol=atol,
                    SED_params=SED_params if use_NAD and use_MOOD else null_SED,
                    omit_vars=omit_vars or [],
                    delta=delta,
                    scale_by_cfl=scale_by_cfl,
                    include_corners=include_corners,
                    use_global_bounds=use_global_bounds,
                ),
                PAD_params=PAD_params if use_MOOD else null_PAD,
                fallback_cascade=fallback_cascade_list,
                max_revs=max_revs,
                blend_troubles=blend_troubles,
                count_cell_fallbacks=count_cell_fallbacks,
            ),
            shock_detection_params=ShockDetectionParameters(
                lazy_primitive_mode == "adaptive",
                PAD_params if lazy_primitive_mode == "adaptive" else null_PAD,
                eta_max,
            ),
        )

        mesh_params = MeshParameters(
            nx=nx,
            ny=ny,
            nz=nz,
            nghost=compute_hydro_nghost(
                fv_scheme_params,
                len(active_dims),
                viscosity=hydro_params.diffusion,
            ),
            xlims=xlims,
            ylims=ylims,
            zlims=zlims,
            active_dims=active_dims,
            ndim=len(active_dims),
        )

        # At last, we can define self.params
        self.params = SolverParameters(
            hydro=hydro_params,
            ic=ic_params,
            mesh=mesh_params,
            bc=bc_params,
            fv_scheme=fv_scheme_params,
            variable_index_map=self._define_complete_variable_index_map(
                ic_params, fv_scheme_params
            ),
            source=source,
            cupy=cupy and CUPY_AVAILABLE,
            profile=profile,
            output_path=Path(output_path) if output_path is not None else None,
            discard_after_writing=discard_after_writing,
        )

        self._build_conservative_ic_u0_func()  # defines self.u0_func
        self._enable_ic_bc_or_none_if_inactive()
        self._build_mesh()  # defines self.mesh
        self._init_cupy(cupy, CUPY_AVAILABLE)  # defines self.xp
        self._init_step_and_snapshot_histories()
        self._init_state(restart_from)
        self._allocate_arrays()
        self._reset_substep_summary()  # defines self.substep_summary
        self._reset_step_summary()  # defines self.step_summary
        if not self.snapshot_history:
            self._prepare_output_directory(overwrite)
        self._summarize_step(take_snapshot=not self.snapshot_history)

    def _configure_PAD_bounds(
        self,
        PAD_bounds: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]],
        hydro_params: HydroParameters,
    ) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
        if PAD_bounds is None:
            PAD_bounds = {}

        update = {}
        if "rho" in PAD_bounds:
            if PAD_bounds["rho"][0] != hydro_params.rho_min:
                warnings.warn(
                    f"PAD lower bound for 'rho' is {PAD_bounds['rho'][0]}, "
                    f"which is different from the hydro parameter rho_min={hydro_params.rho_min}."
                )
        else:
            update["rho"] = (hydro_params.rho_min, None)
        if not hydro_params.isothermal:
            if "P" in PAD_bounds:
                if PAD_bounds["P"][0] != hydro_params.P_min:
                    warnings.warn(
                        f"PAD lower bound for 'P' is {PAD_bounds['P'][0]}, "
                        f"which is different from the hydro parameter P_min={hydro_params.P_min}."
                    )
            else:
                update["P"] = (hydro_params.P_min, None)

        return {**PAD_bounds, **update}

    def _compute_active_dims(self, nx: int, ny: int, nz: int) -> Tuple[Literal["x", "y", "z"], ...]:
        return tuple(dim for dim, n in zip(XYZ_TUPLE, [nx, ny, nz]) if n > 1)

    def _define_base_variable_index_map(self) -> VariableIndexMap:
        return VariableIndexMap(
            {"rho": 0, "vx": 1, "vy": 2, "vz": 3, "P": 4, "mx": 1, "my": 2, "mz": 3, "E": 4},
            group_var_map={
                "v": ["vx", "vy", "vz"],
                "m": ["mx", "my", "mz"],
                "primitives": ["rho", "v", "P"],
                "conservatives": ["rho", "m", "E"],
            },
        )

    def _define_complete_variable_index_map(
        self, ic_params: InitialConditionParameters, fv_scheme_params: FV_SchemeParameters
    ) -> VariableIndexMap:
        idx = self._define_base_variable_index_map()

        if ic_params.npassives > 0:
            for v in ic_params.passive_ics.keys():
                if v not in idx.var_idx_map:
                    idx.add_var(v, idx.nvars)
                idx.add_member_to_group(v, "passives")

        if fv_scheme_params.zhang_shu_params.omit_vars:
            for v in fv_scheme_params.zhang_shu_params.omit_vars:
                idx.add_member_to_group(v, "omitted")

        if fv_scheme_params.mood_params.NAD_params.omit_vars:
            for v in fv_scheme_params.mood_params.NAD_params.omit_vars:
                idx.add_member_to_group(v, "omitted")

        return idx

    def _primitive_ic_w0_func(self) -> MultivarField:
        ic_params = self.params.ic

        def w0_func(
            idx: VariableIndexMap,
            x: ArrayLike,
            y: ArrayLike,
            z: ArrayLike,
            t: float,
            *,
            xp: ModuleType,
        ) -> ArrayLike:
            out = ic_params.ic(idx, x, y, z, t, xp=xp)
            if ic_params.npassives > 0:
                for v, func in ic_params.passive_ics.items():
                    out[idx(v)] = func(x, y, z, t, xp=xp)
            return out

        return w0_func

    def _build_conservative_ic_u0_func(self):
        w0_func = self._primitive_ic_w0_func()
        self.w0_func = w0_func

        def u0_func(
            idx: VariableIndexMap,
            x: ArrayLike,
            y: ArrayLike,
            z: ArrayLike,
            t: float,
            *,
            xp: ModuleType,
        ) -> ArrayLike:
            w0_arr = w0_func(idx, x, y, z, t, xp=xp)
            u0_arr = xp.empty_like(w0_arr)
            prim_to_cons(w0_arr, u0_arr, idx, self.params.hydro.gamma)
            return u0_arr

        self.u0_func = u0_func

    def _enable_ic_bc_or_none_if_inactive(self):
        bc = self.params.bc

        # Set BC to "none" if the corresponding dimension is inactive.
        if "x" not in self.params.mesh.active_dims:
            bc.bcx = ("none", "none")
            bc.bcx_callable_lower = None
            bc.bcx_callable_upper = None
        if "y" not in self.params.mesh.active_dims:
            bc.bcy = ("none", "none")
            bc.bcy_callable_lower = None
            bc.bcy_callable_upper = None
        if "z" not in self.params.mesh.active_dims:
            bc.bcz = ("none", "none")
            bc.bcz_callable_lower = None
            bc.bcz_callable_upper = None

        # Set BC to "dirichlet" with the primitive IC if BC is "ic".
        for dim in ["x", "y", "z"]:
            bcdim0 = getattr(bc, f"bc{dim}")[0]
            bcdim1 = getattr(bc, f"bc{dim}")[1]

            if bcdim0 != "ic" and bcdim1 != "ic":
                continue

            new_bcdim = [bcdim0, bcdim1]
            if bcdim0 == "ic":
                new_bcdim[0] = "dirichlet"
                setattr(bc, f"bc{dim}_callable_lower", self.w0_func)
            if bcdim1 == "ic":
                new_bcdim[1] = "dirichlet"
                setattr(bc, f"bc{dim}_callable_upper", self.w0_func)
            setattr(bc, f"bc{dim}", tuple(new_bcdim))

    def _build_mesh(self):
        mesh_params = self.params.mesh

        self.mesh = UniformFiniteVolumeMesh(
            xlims=mesh_params.xlims,
            ylims=mesh_params.ylims,
            zlims=mesh_params.zlims,
            nx=mesh_params.nx,
            ny=mesh_params.ny,
            nz=mesh_params.nz,
            nghost=mesh_params.nghost,
            active_dims=mesh_params.active_dims,
            cupy=self.params.cupy,
        )

    def _init_cupy(self, tried_cupy: bool, cupy_available: bool):
        if tried_cupy and not cupy_available:
            warnings.warn("CuPy is not available. Using NumPy instead.")
        if not tried_cupy and cupy_available:
            warnings.warn("CuPy not requested, but CuPy is available. Using NumPy instead.")

        if self.params.cupy:
            self.arrays.transfer_to("gpu")

            self.xp = xp
        else:
            self.xp = np

    def _compute_ic_array(self) -> ArrayLike:
        params = self.params
        idx = params.variable_index_map
        mesh = self.mesh

        u0 = mesh.perform_GaussLegendre_quadrature(
            lambda x, y, z: self.u0_func(idx, x, y, z, 0.0, xp=self.xp),
            params.ic.sampling_p,
        )

        return u0

    def _init_state(self, restart_from: Optional[Union[str, Path]]):
        self.t_wall_start = np.nan
        if restart_from is None:
            self.t = 0.0
            u = self._compute_ic_array()
        else:
            path = Path(restart_from)
            with open(path.parent / "output_times.txt") as f:
                times = dict(line.split(",") for line in f)
            if path.name not in times:
                raise ValueError(f"No snapshot time found for '{path}'.")
            self.t = float(times[path.name])
            if self.params.output_path == path.parent:
                if path.name != next(reversed(times)):
                    raise ValueError("Can only append from the latest snapshot.")
                for name, t in times.items():
                    self.snapshot_history.append(Snapshot(float(t), path=path.parent / name))
            with open(path, "rb") as f:
                u = pickle.load(f).u
            shape = (self.params.variable_index_map.nvars, *self.mesh.shape)
            if u.shape != shape:
                raise ValueError(f"Expected snapshot shape {shape}, got {u.shape}.")
        self.arrays.add("u", u)

    def _allocate_arrays(self):
        params = self.params
        nvars = params.variable_index_map.nvars
        base_scheme = params.fv_scheme
        nghost = params.mesh.nghost
        active_dims = params.mesh.active_dims
        mesh = self.mesh
        nx, ny, nz = mesh.shape
        _nx_, _ny_, _nz_ = mesh._shape_
        arrays = self.arrays

        interior = get_interior_view(active_dims, nghost)

        # define primitive state and workspace arrays
        arrays.add("w", self.xp.empty((nvars, nx, ny, nz)))
        arrays.add("source", self.xp.zeros((nvars, nx, ny, nz)))
        arrays.add("dudt", self.xp.empty((nvars, nx, ny, nz)))
        arrays.add("unew", self.xp.empty((nvars, nx, ny, nz)))
        arrays.add("_u_", self.xp.empty((nvars, _nx_, _ny_, _nz_)))
        arrays.add("_ucc_", self.xp.empty((nvars, _nx_, _ny_, _nz_)))
        arrays.add("_wcc_", self.xp.empty((nvars, _nx_, _ny_, _nz_)))
        arrays.add("_w_", self.xp.empty((nvars, _nx_, _ny_, _nz_)))
        arrays.add("_w1_", self.xp.empty((nvars, _nx_, _ny_, _nz_)))

        # define arrays for computing time-step size
        arrays.add("cs", self.xp.empty((nx, ny, nz)))
        arrays.add("sum_of_s_over_h", self.xp.empty((nx, ny, nz)))

        # define arrays associated faces along the x-direction
        if "x" in active_dims:
            arrays.add("_F_", self.xp.empty((nvars, nx + 1, _ny_, _nz_)))
            arrays.add("F", arrays["_F_"][replace_slice(interior, DIM_TO_AXIS["x"], slice(None))])

        # define arrays associated with faces along the y-direction
        if "y" in active_dims:
            arrays.add("_G_", self.xp.empty((nvars, _nx_, ny + 1, _nz_)))
            arrays.add("G", arrays["_G_"][replace_slice(interior, DIM_TO_AXIS["y"], slice(None))])

        # define arrays associated with faces along the z-direction
        if "z" in active_dims:
            arrays.add("_H_", self.xp.empty((nvars, _nx_, _ny_, nz + 1)))
            arrays.add("H", arrays["_H_"][replace_slice(interior, DIM_TO_AXIS["z"], slice(None))])

        # define smooth extrema detection array
        arrays.add("_alpha_", self.xp.ones((nvars, _nx_, _ny_, _nz_)))

        # define shock detection arrays
        if base_scheme.shock_detection_params.use_shock_detection:
            arrays.add("_has_shock_", self.xp.zeros((1, _nx_, _ny_, _nz_), dtype=np.int32))
            arrays.add("has_shock_log", self.xp.zeros((1, nx, ny, nz)))

        # define Zhang-Shu limiter arrays
        if base_scheme.zhang_shu_params.use_ZS:
            arrays.add("_theta_", self.xp.ones((nvars, _nx_, _ny_, _nz_)))
            arrays.add("_qcc_", self.xp.empty((nvars, _nx_, _ny_, _nz_)))
            arrays.add("theta_log", self.xp.ones((nvars, nx, ny, nz)))

        # define MOOD arrays
        if base_scheme.mood_params.use_MOOD:
            nfluxes = 1 + len(base_scheme.mood_params.fallback_cascade)
            if "x" in active_dims:
                arrays.add("_F_fallback_", self.xp.empty((nfluxes, nvars, nx + 1, _ny_, _nz_)))
            if "y" in active_dims:
                arrays.add("_G_fallback_", self.xp.empty((nfluxes, nvars, _nx_, ny + 1, _nz_)))
            if "z" in active_dims:
                arrays.add("_H_fallback_", self.xp.empty((nfluxes, nvars, _nx_, _ny_, nz + 1)))

            arrays.add("_unew_", self.xp.empty((nvars, _nx_, _ny_, _nz_)))
            arrays.add("_wnew_", self.xp.empty((nvars, _nx_, _ny_, _nz_)))
            arrays.add("_troubles_", self.xp.zeros((1, _nx_, _ny_, _nz_), dtype=np.int32))
            arrays.add("revisable_troubles", self.xp.zeros((1, nx, ny, nz), dtype=np.int32))
            arrays.add("_cascade_idx_", self.xp.zeros((1, _nx_, _ny_, _nz_), dtype=np.int32))
            arrays.add("troubles_log", self.xp.zeros((1, nx, ny, nz)))
            arrays.add("cascade_idx_log", self.xp.zeros((1, nx, ny, nz)))

    def _init_step_and_snapshot_histories(self):
        self.step_history = StepHistory([])
        self.snapshot_history = SnapshotHistory([])

    def _reset_substep_summary(self):
        self.substep_summary = SubstepSummary(
            substep=-1, t_wall=np.nan, n_MOOD_revisions=0, n_troubles_hist=[], fallback_counts={}
        )

    def _reset_step_summary(self, n: int = 0):
        self.step_summary = StepSummary(
            step=n,
            dt=np.nan,
            t_sim=np.nan,
            t_wall=np.nan,
            n_dt_revisions=0,
            rho_min=np.nan,
            rho_max=np.nan,
            E_total=np.nan,
            substeps=[],
            timer=MultiTimer(
                [
                    "take_step",
                    "take_snapshot",
                    "compute_dt",
                    "update_unew",
                    "f",
                    "boundary_conditions",
                    "stencil_sweep",
                    "primitive_conservative",
                    "riemann_solver",
                    "compute_dudt",
                    "zhang_shu_limiter",
                    "mood_loop",
                    "candidate_solution",
                    "detect_troubles",
                    "fallback_fluxes",
                    "assign_fluxes",
                ]
            ),
        )

    @contextmanager
    def _time(self, cat: str, sync: bool = True):
        enabled = self.params.profile or cat == "take_step"
        timer = self.step_summary.timer
        cuda_sync = self.params.cupy and sync
        if enabled:
            timer.start(cat, cuda_sync)
        try:
            yield
        finally:
            if enabled:
                timer.stop(cat, cuda_sync)

    def _take_snapshot(self):
        with self._time("take_snapshot"):
            params = self.params
            idx = params.variable_index_map
            hp = params.hydro
            output_path = params.output_path

            u = self.arrays["u"]
            w = self.arrays["w"]

            cons_to_prim(u, w, idx, hp.gamma, hp.isothermal, hp.iso_cs)

            if output_path is None:
                path = None
            else:
                n = len(self.snapshot_history)
                ndigits = params.output_n_digits
                path = output_path / f"output_{n:0{ndigits}d}.pkl"

            snapshot = Snapshot(
                t=self.t,
                data=SnapshotData(
                    u=self.arrays.get_numpy_copy("u"),
                    w=self.arrays.get_numpy_copy("w"),
                    has_shock=(
                        self.arrays.get_numpy_copy("has_shock_log")
                        if params.fv_scheme.shock_detection_params.use_shock_detection
                        else np.empty((0,))
                    ),
                    theta=(
                        self.arrays.get_numpy_copy("theta_log")
                        if params.fv_scheme.zhang_shu_params.use_ZS
                        else np.empty((0,))
                    ),
                    troubles=(
                        self.arrays.get_numpy_copy("troubles_log")
                        if params.fv_scheme.mood_params.use_MOOD
                        else np.empty((0,))
                    ),
                    cascade_idx=(
                        self.arrays.get_numpy_copy("cascade_idx_log")
                        if params.fv_scheme.mood_params.use_MOOD
                        else np.empty((0,))
                    ),
                ),
                path=path,
            )

            self.bonus_snapshot_routine(snapshot)

            if snapshot.path is not None:
                if len(self.step_history) > 1:
                    print()  # for better separation of snapshot logs in the terminal

                snapshot.dump(params.discard_after_writing)
                with open(snapshot.path.parent / "output_times.txt", "a") as f:
                    f.write(f"{snapshot.path.name},{snapshot.t}\n")

            self.snapshot_history.append(snapshot)

    def _write_params_files(self):
        output_path = self.params.output_path
        if output_path is not None:
            with open(output_path / "params.yaml", "w") as f:
                f.write(yaml_dump(self.params))
            with open(output_path / "params.pkl", "wb") as f:
                pickle_SolverParameters(self.params, f)

    def _write_mesh(self):
        output_path = self.params.output_path
        mesh = self.mesh

        if output_path is None:
            return

        with open(output_path / "mesh.pkl", "wb") as f:
            pickle.dump(mesh, f)

    def _prepare_output_directory(self, overwrite: bool):
        """
        Prepare the output directory and write the configuration file.
        """
        output_path = self.params.output_path

        if output_path is None:
            return
        if output_path.exists() and overwrite:
            warnings.warn(f"Output path '{output_path}' already exists. Overwriting.")
            shutil.rmtree(output_path)
        elif output_path.exists():
            raise FileExistsError(f"Output path '{output_path}' already exists.")

        output_path.mkdir(parents=True, exist_ok=False)

        self._write_params_files()
        self._write_mesh()

    def _summarize_step(self, take_snapshot: bool = False):
        idx = self.params.variable_index_map
        step_summary = self.step_summary

        u = self.arrays["u"]

        step_summary.t_sim = self.t
        step_summary.t_wall = time.time() - self.t_wall_start
        step_summary.rho_min = self.xp.min(u[idx("rho")]).item()
        step_summary.rho_max = self.xp.max(u[idx("rho")]).item()
        step_summary.E_total = self.xp.sum(u[idx("E")]).item()

        if take_snapshot:
            self._take_snapshot()  # updates step_summary.timer

        self.step_history.append(step_summary)
        self._reset_step_summary(step_summary.step + 1)

    # ODE solver functions

    def f(self, t: float, u: ArrayLike, dt: float, hancock: bool = False) -> ArrayLike:
        with self._time("f"):
            params = self.params
            idx = params.variable_index_map
            base_scheme = params.fv_scheme
            use_shock_detection = base_scheme.shock_detection_params.use_shock_detection
            bc_params = params.bc
            hydro_params = params.hydro
            mesh = self.mesh
            active_dims = params.mesh.active_dims
            arrays = self.arrays

            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                update_hydro_workspace(
                    u,
                    arrays["_u_"],
                    arrays["_w_"],
                    arrays["_w1_"],
                    arrays["_has_shock_"] if use_shock_detection else np.array([]),
                    t,
                    idx,
                    mesh,
                    base_scheme,
                    bc_params,
                    hydro_params,
                    self.step_summary.timer if self.params.profile else None,
                )

                update_hydro_fluxes(
                    arrays["_u_"],
                    arrays["_w_"],
                    arrays["_w1_"],
                    arrays["_F_"] if "x" in active_dims else np.array([]),
                    arrays["_G_"] if "y" in active_dims else np.array([]),
                    arrays["_H_"] if "z" in active_dims else np.array([]),
                    arrays["_theta_"] if base_scheme.zhang_shu_params.use_ZS else np.array([]),
                    arrays["_qcc_"] if base_scheme.zhang_shu_params.use_ZS else np.array([]),
                    arrays["_alpha_"],
                    idx,
                    active_dims,
                    mesh,
                    base_scheme,
                    hydro_params,
                    dt if hancock else 0.0,
                    self.step_summary.timer if self.params.profile else None,
                )

                # Compute source term
                if self.params.source is not None:
                    arrays["source"][...] = self.params.source(idx, u, xp=self.xp)

                if base_scheme.mood_params.use_MOOD:
                    with self._time("mood_loop"):
                        mood_loop(
                            arrays["_u_"],
                            arrays["_w_"],
                            arrays["_w1_"],
                            arrays["_unew_"],
                            arrays["_wnew_"],
                            arrays["_alpha_"],
                            np.array([]),  # fallback schemes could in principle use ZS
                            np.array([]),  # fallback schemes could in principle use ZS
                            arrays["_troubles_"],
                            arrays["revisable_troubles"],
                            arrays["_cascade_idx_"],
                            arrays["_F_"] if "x" in active_dims else np.array([]),
                            arrays["_G_"] if "y" in active_dims else np.array([]),
                            arrays["_H_"] if "z" in active_dims else np.array([]),
                            arrays["_F_fallback_"] if "x" in active_dims else np.array([]),
                            arrays["_G_fallback_"] if "y" in active_dims else np.array([]),
                            arrays["_H_fallback_"] if "z" in active_dims else np.array([]),
                            arrays["source"],
                            idx,
                            t,
                            dt,
                            mesh,
                            base_scheme,
                            bc_params,
                            self.substep_summary,
                            hydro_params,
                            self.step_summary.timer if self.params.profile else None,
                        )

            with self._time("compute_dudt"):
                return compute_fv_dudt(
                    arrays["F"] if "x" in active_dims else np.array([]),
                    arrays["G"] if "y" in active_dims else np.array([]),
                    arrays["H"] if "z" in active_dims else np.array([]),
                    arrays["source"],
                    mesh,
                )

    def _summarize_substep(self):
        Step_summary = self.step_summary
        substep_summary = self.substep_summary

        substep_summary.substep = (
            1 if not Step_summary.substeps else Step_summary.substeps[-1].substep + 1
        )
        substep_summary.t_wall = time.time() - self.t_wall_start

        Step_summary.substeps.append(substep_summary)
        self._reset_substep_summary()

    def _update_log_arrays(self, action: Literal["substep_add", "substep_average", "reset"]):
        params = self.params
        base_scheme = params.fv_scheme
        active_dims = params.mesh.active_dims
        nghost = params.mesh.nghost
        arrays = self.arrays

        interior = get_interior_view(active_dims, nghost)

        match action:
            case "substep_add":
                if base_scheme.shock_detection_params.use_shock_detection:
                    arrays["has_shock_log"] += arrays["_has_shock_"][interior]
                if base_scheme.zhang_shu_params.use_ZS:
                    arrays["theta_log"] += arrays["_theta_"][interior]
                if base_scheme.mood_params.use_MOOD:
                    arrays["troubles_log"] += arrays["_troubles_"][interior]
                    arrays["cascade_idx_log"] += arrays["_cascade_idx_"][interior]
            case "substep_average":
                n_substeps = max(1, len(self.step_summary.substeps))

                if base_scheme.shock_detection_params.use_shock_detection:
                    arrays["has_shock_log"] /= n_substeps
                if base_scheme.zhang_shu_params.use_ZS:
                    arrays["theta_log"] /= n_substeps
                if base_scheme.mood_params.use_MOOD:
                    arrays["troubles_log"] /= n_substeps
                    arrays["cascade_idx_log"] /= n_substeps
            case "reset":
                if base_scheme.shock_detection_params.use_shock_detection:
                    arrays["has_shock_log"][...] = 0.0
                if base_scheme.zhang_shu_params.use_ZS:
                    arrays["theta_log"][...] = 0.0
                if base_scheme.mood_params.use_MOOD:
                    arrays["troubles_log"][...] = 0.0
                    arrays["cascade_idx_log"][...] = 0.0
            case _:
                raise ValueError(f"Unsupported log array action: {action}")

    def _close_substep(self):
        self._summarize_substep()
        self._update_log_arrays("substep_add")

    def _update_unew(self, t: float, u: ArrayLike, dt: float, time_integrator: TimeIntegrator):
        params = self.params
        unew = self.arrays["unew"]

        match time_integrator:
            case "muscl_hancock":
                if not params.fv_scheme.muscl_params.use_MUSCL:
                    raise ValueError("MUSCL-Hancock time integrator requires a MUSCL FV scheme.")

                unew[...] = u + self.f(t, u, dt, hancock=True) * dt
                self._close_substep()
            case "forward_euler":
                unew[...] = u + self.f(t, u, dt) * dt
                self._close_substep()
            case "ssprk2":
                k0 = self.f(t, u, dt)  # TEMP ARRAY
                unew[...] = u + dt * k0
                self._close_substep()

                k1 = self.f(t + dt, unew, dt)  # TEMP ARRAY
                unew[...] = 0.5 * u + 0.5 * (unew + dt * k1)
                self._close_substep()
            case "ssprk3":
                k0 = self.f(t, u, dt)  # TEMP ARRAY
                unew[...] = u + dt * k0
                self._close_substep()

                k1 = self.f(t + dt, unew, dt)  # TEMP ARRAY
                self._close_substep()

                k2 = self.f(t + 0.5 * dt, u + 0.25 * dt * k0 + 0.25 * dt * k1, dt)  # TEMP ARRAY
                unew[...] = u + (1 / 6) * dt * (k0 + k1 + 4 * k2)
                self._close_substep()
            case "rk4":
                k0 = self.f(t, u, dt)  # TEMP ARRAY
                self._close_substep()

                k1 = self.f(t + 0.5 * dt, u + 0.5 * dt * k0, dt)  # TEMP ARRAY
                self._close_substep()

                k2 = self.f(t + 0.5 * dt, u + 0.5 * dt * k1, dt)  # TEMP ARRAY
                self._close_substep()

                k3 = self.f(t + dt, u + dt * k2, dt)  # TEMP ARRAY
                unew[...] = u + (1 / 6) * dt * (k0 + 2 * k1 + 2 * k2 + k3)
                self._close_substep()
            case _:
                raise ValueError(f"Unsupported time integrator: {time_integrator}")

    def _open_step(self):
        self._update_log_arrays("reset")

    def _close_step(self, take_snapshot: bool):
        self._update_log_arrays("substep_average")
        self._summarize_step(take_snapshot)

    def _start_wall_timer(self):
        self.t_wall_start = time.time()
        self._progress_line_len = 0

    def _select_time_integrator(self, time_integrator: TimeIntegrator) -> TimeIntegrator:
        p = self.params.fv_scheme.p
        if time_integrator == "match_p_up_to_ssprk3":
            if p == 0:
                return "forward_euler"
            if p == 1:
                return "ssprk2"
            return "ssprk3"
        elif time_integrator == "match_p_up_to_rk4":
            if p == 0:
                return "forward_euler"
            if p == 1:
                return "ssprk2"
            if p == 2:
                return "ssprk3"
            return "rk4"
        else:
            return time_integrator

    def _build_message(
        self, stopping_t_sim: Optional[float] = None, total_steps: Optional[int] = None
    ) -> str:
        step_summary = self.step_history[-1]
        current_time = step_summary.t_sim
        current_dt = step_summary.dt
        current_steps = len(self.step_history) - 1
        energy_conservation = abs(step_summary.E_total - self.step_history[0].E_total)

        parts = ["SuperFV: "]

        if total_steps is not None:
            parts.append(f"step {current_steps}/{total_steps}")
        else:
            parts.append("1 step" if current_steps == 1 else f"{current_steps} steps")
        if stopping_t_sim is not None:
            parts.append(f"t={current_time:.2e}/{stopping_t_sim:.2e}, dt={current_dt:.2e}")
        else:
            parts.append(f"dt={current_dt:.2e}")
        parts.append(f"rho_min={step_summary.rho_min:.2e}")
        parts.append(f"E_cons={energy_conservation:.2e}")
        parts.append(f"wall={step_summary.t_wall:.2e}s")

        message = parts[0] + " | ".join(parts[1:])
        return message

    def _print_message(self, message: str):
        print(f"\r{message}", end="", flush=True)

    def _compute_dt(
        self,
        u: ArrayLike,
        idx: VariableIndexMap,
        mesh: UniformFiniteVolumeMesh,
        hydro_params: HydroParameters,
    ) -> float:
        return compute_hydro_dt(u, idx, mesh, hydro_params)

    def _check_dt(self, dt: float):
        if not np.isfinite(dt):
            raise RuntimeError(f"Computed dt={dt} is not finite.")
        if dt < self.params.hydro.dt_min:
            raise RuntimeError(
                f"Computed dt={dt} is smaller than the minimum allowed={self.params.hydro.dt_min}."
            )

    def _check_unew_for_dt_revision(self) -> bool:
        params = self.params
        tol = params.fv_scheme.zhang_shu_params.adaptive_dt_tol
        idx = params.variable_index_map
        hp = params.hydro

        if not params.fv_scheme.zhang_shu_params.adaptive_dt:
            raise RuntimeError(
                "DT revision check called but adaptive_dt is not enabled in the parameters."
            )

        unew = self.arrays["unew"]
        wnew = self.arrays["w"]

        cons_to_prim(unew, wnew, idx, hp.gamma, hp.isothermal, hp.iso_cs)

        for v, (lb, ub) in params.fv_scheme.zhang_shu_params.PAD_params.bounds.items():
            if lb is not None and self.xp.any(wnew[idx(v)] < lb - tol):
                return True
            if ub is not None and self.xp.any(wnew[idx(v)] > ub + tol):
                return True

        return False

    def _take_step(self, time_integrator: TimeIntegrator, dt_min: Optional[float] = None):
        """
        Update "u" and self.t by taking a single step in time with the specified time integrator
        and optional minimum dt constraint.
        """
        params = self.params
        idx = params.variable_index_map
        mesh = self.mesh
        arrays = self.arrays
        t = self.t

        u = arrays["u"]
        unew = arrays["unew"]

        # Compute dt
        with self._time("compute_dt"):
            dt = self._compute_dt(u, idx, mesh, params.hydro)
            self._check_dt(dt)
            if dt_min is not None:
                dt = min(dt, dt_min)

        # Compute new state
        with self._time("update_unew"):
            self._update_unew(t, u, dt, time_integrator)

            # Revise time-step size if needed
            if self.params.fv_scheme.zhang_shu_params.adaptive_dt:
                while self._check_unew_for_dt_revision():
                    dt /= 2
                    self._check_dt(dt)
                    self._update_unew(t, u, dt, time_integrator)
                    self.step_summary.n_dt_revisions += 1

        # Update the state
        u[...] = unew
        self.t += dt

        # Update some step summary entries
        self.step_summary.dt = dt

    def _finish_run(self):
        output_path = self.params.output_path

        if output_path is None:
            return

        # Write step history to output path
        with open(output_path / "step_history.pkl", "wb") as f:
            pickle.dump(self.step_history, f)

        # Dump all snapshots and write snapshot history to output path
        for snapshot in self.snapshot_history:
            if snapshot.data is not None:
                snapshot.clear()
        with open(output_path / "snapshot_history.pkl", "wb") as f:
            pickle.dump(self.snapshot_history, f)

    def take_n_steps(
        self,
        n: int,
        time_integrator: TimeIntegrator = "match_p_up_to_ssprk3",
        snapshot_mode: SnapshotMode = "target",
        print_update: bool = True,
        print_frequency: int = 100,
    ):
        """
        Advance the solution by a fixed number of time steps.

        Args:
            n: Number of time steps to take.
            time_integrator: Time integration scheme literal.
                "muscl_hancock": MUSCL-Hancock predictor-corrector; requires `use_MUSCL=True`.
                "forward_euler": First-order explicit Euler.
                "ssprk2": Second-order strong-stability-preserving Runge-Kutta.
                "ssprk3": Third-order strong-stability-preserving Runge-Kutta.
                "rk4": Classical fourth-order Runge-Kutta.
                "match_p_up_to_ssprk3": Pick Euler, SSPRK2, or SSPRK3 from polynomial degree.
                "match_p_up_to_rk4": Pick Euler, SSPRK2, SSPRK3, or RK4 from polynomial degree.
            snapshot_mode: Snapshot cadence literal.
                "target": Snapshot only the final requested step.
                "every": Snapshot every step.
                "none": Do not add snapshots after the initial condition.
            print_update: If True, print progress updates.
            print_frequency: Print every `print_frequency` steps when `print_update=True`.
        """
        self._start_wall_timer()

        validate_literal_membership(time_integrator, TimeIntegrator, "time_integrator")
        validate_literal_membership(snapshot_mode, SnapshotMode, "snapshot_mode")
        time_integrator = self._select_time_integrator(time_integrator)
        print_frequency = max(1, print_frequency)

        for i in range(1, n + 1):
            take_snapshot_this_step = (
                snapshot_mode == "target" and i == n
            ) or snapshot_mode == "every"

            self._open_step()
            with self._time("take_step"):
                self._take_step(time_integrator)
            self._close_step(take_snapshot_this_step)

            if print_update and (i % print_frequency == 0 or i == n):
                self._print_message(self._build_message(total_steps=n))

        if print_update:
            self._print_message(self._build_message(total_steps=n) + " (done)\n")

        self._finish_run()

    def run(
        self,
        t: Union[float, List[float]],
        time_integrator: TimeIntegrator = "match_p_up_to_ssprk3",
        snapshot_mode: SnapshotMode = "target",
        allow_overshoot: bool = False,
        print_update: bool = True,
        print_frequency: int = 100,
        max_steps: Optional[int] = None,
        max_steps_raises: bool = True,
    ):
        """
        Advance the solution to one or more target times.

        Args:
            t: Target time, or sorted list of target times.
            time_integrator: Time integration scheme literal.
                "muscl_hancock": MUSCL-Hancock predictor-corrector; requires `use_MUSCL=True`.
                "forward_euler": First-order explicit Euler.
                "ssprk2": Second-order strong-stability-preserving Runge-Kutta.
                "ssprk3": Third-order strong-stability-preserving Runge-Kutta.
                "rk4": Classical fourth-order Runge-Kutta.
                "match_p_up_to_ssprk3": Pick Euler, SSPRK2, or SSPRK3 from polynomial degree.
                "match_p_up_to_rk4": Pick Euler, SSPRK2, SSPRK3, or RK4 from polynomial degree.
            snapshot_mode: Snapshot cadence literal.
                "target": Snapshot each requested target time.
                "every": Snapshot every step.
                "none": Do not add snapshots after the initial condition.
            allow_overshoot: If True, allow the final step to pass a target time.
            print_update: If True, print progress updates.
            print_frequency: Print every `print_frequency` steps when `print_update=True`.
            max_steps: Maximum number of steps to take. If None, no limit is imposed.
            max_steps_raises: If True, raise an error if `max_steps` is exceeded.
        """
        self._start_wall_timer()

        validate_literal_membership(time_integrator, TimeIntegrator, "time_integrator")
        validate_literal_membership(snapshot_mode, SnapshotMode, "snapshot_mode")
        time_integrator = self._select_time_integrator(time_integrator)
        print_frequency = max(1, print_frequency)

        if not isinstance(t, list):
            target_times = [t]
        else:
            if not t:
                raise ValueError("Target times must be non-empty.")
            if t != sorted(set(t)):
                raise ValueError("Target times must be given in sorted order without duplicates.")
            target_times = list(t)
        tstop = target_times[-1]

        if target_times[0] < self.t:
            raise ValueError("Target times cannot precede the current simulation time.")

        while target_times:
            self._open_step()
            with self._time("take_step"):
                self._take_step(
                    time_integrator,
                    dt_min=None if allow_overshoot else target_times[0] - self.t,
                )

                take_snapshot_this_step = snapshot_mode == "every"
                if self.t >= target_times[0]:
                    if snapshot_mode == "target":
                        take_snapshot_this_step = True
                    target_times.pop(0)
            self._close_step(take_snapshot_this_step)

            n_steps = self.step_history[-1].step
            if print_update and n_steps % print_frequency == 0:
                self._print_message(self._build_message(stopping_t_sim=tstop))

            if max_steps is not None and n_steps >= max_steps and target_times:
                if max_steps_raises:
                    raise RuntimeError(
                        f"Maximum number of steps ({max_steps}) reached before reaching "
                        f"target time {tstop}. Current time is {self.t}."
                    )
                break

        if print_update:
            self._print_message(self._build_message(stopping_t_sim=tstop) + " (done)\n")

        self._finish_run()

    # Helpful user attributes and methods

    @property
    def idx(self) -> VariableIndexMap:
        return self.params.variable_index_map
