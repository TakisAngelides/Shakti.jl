"""
$(TYPEDSIGNATURES)

Every field of the subglacial hydrology solve: cell-centered quantities (hydraulic head, water
and overburden pressure, effective pressure, gap height, melt rate and its three heat-source
components, ...) and the x-/y-face quantities needed for the finite-difference flux/gradient stencils
(`Nx+1 x Ny` and `Nx x Ny+1` respectively). Every field shares one array/element type `A`, so
switching backend or floating-point precision (see the `Preferences`-backed `backend`/`floattype`
constants in `Shakti.jl`) only ever touches [`Grid`](@ref)/`State` construction, not the kernels
that operate on them. Build one with `State(grid)`, then populate it via
[`set_initial_conditions!`](@ref).
"""
struct State{A <: AbstractArray}

    # Center fields
    h::A          # reduced head (the hydraulic head is h + b)
    pw::A         # water pressure
    po::A         # ice overburden pressure
    b::A          # water thickness
    b_w::A        # water thickness the face transmissivities are built from [m] (the water W, floored; unfilled_cavities.jl): at the start of the step, or at the end of it from the head iterate under ImplicitUpwind. Equals b exactly under FilledCavities and NoUplift
    fsw::A        # free-surface weight of the cell, 0 (duct, b^3 g/(12 nu)) to 1 (free surface), and its slope in the head dfsw_dh (free_surface_weight, water_flux.jl); zero unless p.fs_factor/fs_omega != 1
    dfsw_dh::A
    dsrc_dh::A    # melt_newton (ModelParameters): max(0, -dS/dh) of the head row's source S = mdot/rho_w - G(mo)/dt through the melt opening (compute_b_w_iterate!); 0 otherwise
    dbw_dh::A     # dW/dh of b_w under ImplicitUpwind (1 where the water thickness is free, unfilled or uplifted, 0 elsewhere); zero otherwise
    W::A          # water per bed area [m] (GAP-5), read by the head rows, transmissivities, bump, freeze-on cap and wall diffusion: evolved from the water budget under the elliptic scheme with UnfilledCavities (water_is_budgeted, run.jl), the water the gap and head leave otherwise. The empty part of the gap is max(0, b - W) (empty_gap: an unfilled cavity, or the dry floor), the water above it max(0, W - b) (water_above_gap: the uplift layer)
    b_e::A        # englacial water e_v*clamp(h - zb, 0, po/(rho_w g)) at the end of the last step [m] (p.e_v > 0; store_englacial_water!, linear_solver.jl): the start-of-step value of the englacial storage, kept rather than recomputed from h since po changes between steps; zero for e_v = 0
    stor::A       # water storage coefficient of an unfilled cavity [1/s]: 1/dt on GROUNDED cells under UnfilledCavities, 0 otherwise (0 = legacy, always-filled gap)
    stor_up::A    # storage coefficient of the uplift layer [1/s]: 1/dt on GROUNDED cells under IceUplift, 0 otherwise (0 = legacy, no cap on pw)
    b_next::A     # gap at the end of the step from SUHMO's coupled gap solve at the current head iterate [m] (ConsistentGapCoupling under WithDiffusion, solve_gap_iterate!); zero otherwise
    db_next::A    # its slope in the cell's own head, rho_w g |dG/dN| with the neighbours' new gaps held [m/m] (gap_iterate_slope_kernel!); zero otherwise
    beta::A       # parameter for opening by sliding over bedrock bumps, max(0, (bump - b)/lr)
    bump::A       # bump height still under the ice base [m], max(0, br - uplift layer): bumps the ice floats above (IceUplift) open no cavity. br without uplift. Lagged with beta (compute_beta!)
    lc::A         # ice-creep length scale (see AbstractCreepLengthScheme, gap_height.jl); equals b under StandardCreep
    abs_ub::A     # absolute value of the sliding velocity
    mdot::A       # melt rate
    melt_open::A  # rate the melt opens the gap [m/s of ice], written by compute_mdot!: mdot/rho_i, or less the uniform melt under gap_opening_melt = :exclude_uniform. Every gap update takes it; mdot stays the water source
    melt_open0::A # melt_open at the start of the step (ImplicitUpwind with ConsistentGapCoupling: the melt opening of the end-of-step gap in the transmissivity, compute_b_w_iterate!); untouched otherwise
    dh_it::A      # the previous head iteration's (limited) step of each cell, for the oscillation damping of limit_head_step! (unfilled_cavities.jl); zeroed at the start of each step; zero without an active PicardGuard
    mdot_min::A   # floor on mdot this step, -rho_i*C (freeze-on capacity); applied when p.limit_freeze_on
    Q_b::A        # frictional (sliding) heat |u_b . taub| [W/m^2], written by compute_mdot! (0 when that term is off)
    Q_diss::A     # heat dissipated by water flowing down the driving head gradient rho_w*g*|q . grad(h)| [W/m^2] (grad(h + b) under SheetTopPotential; 0 when off)
    Q_sens::A     # sensible heat ct*cw*rho_w*(q . grad(p_b)), p_b the water pressure at the bed [W/m^2] (0 when off)
    Re::A         # Reynolds number
    K::A          # transmissivity
    G::A          # geothermal heat flux
    q_T::A        # conductive heat flux escaping into cold ice above the bed (e.g. Yelmo's
                  # Q_ice_b), subtracted from mdot's numerator in compute_mdot!. Zero by default
                  # (no effect on mdot), so it is opt-in per run/dataset.
    zb::A         # bedrock elevation
    z_sl::A       # sea level in the datum of zb [m], per cell: the sea surface above an OCEAN cell (dirichlet_head, apply_boundary_pw!). Filled with p.z_sl by set_initial_conditions!; a coupled model with its own sea-level field sets it with set_sea_level!
    zs::A         # ice surface elevation
    H::A          # ice thickness
    ieb::A        # englacial-to-bed water input i_e->b [m/s] used by the solve: ieb_own + ieb_external (combine_ieb!)
    ieb_own::A    # Shakti's own part of ieb: seeded by set_initial_conditions! (ConstantMeltInput) or written by update_ieb! (SeasonalMeltInput, GaussianMoulinMeltInput)
    ieb_external::A # part of ieb supplied by a coupled model (e.g. Yelmo's englacial drainage), set with set_ieb_external!; zero when Shakti runs standalone
    lambda::A     # ratio of controlling bedrock bump wavelength to maximum slope
    A_visc::A     # Glen's flow law rate factor
    N::A          # effective pressure
    mask::A       # 0 grounded, 1 ocean, 2 land, 3 other grounded-ice basin, 4 frozen bed (changed only by the mask helpers, frozen_bed.jl)

    # XFace fields
    dhdx::A       # gradient of the head that drives the flux in x direction: of h, or of h + b under SheetTopPotential (hydraulic_potential.jl)
    db_x::A       # jump of the gap height across the x-face, b[i] - b[i-1] [m], between two GROUNDED cells, +-b of the grounded cell on a face to OCEAN/LAND, under SheetTopPotential; zero otherwise
    q_x::A        # water flux in x direction
    Re_x::A       # Reynolds number in x direction
    b_x::A        # water thickness in x direction
    ub_x::A       # sliding velocity in x direction
    taub_x::A     # basal shear stress in x direction
    dpwdx::A      # gradient of the water pressure at the bed, rho_w g (hhat - zb), in x direction (sensible heat, compute_dpwdx!)
    D_x::A        # channel-wall diffusion coefficient in x direction (SUHMO Eq. 10, WithDiffusion only -- see AbstractDiffusionScheme, linear_solver.jl)
    K_x::A        # face transmissivity in x direction: what the linear system assembles and q_x is built from (compute_face_flux!, water_flux.jl)
    Jw_x::A       # ImplicitUpwind: Newton coefficient of the x-face flux in the donor's head through its water thickness [m/s], signed by donor side (water_depth_newton_kernel!); zero otherwise
    Jg_x::A       # ImplicitUpwind: Newton coefficient of the x-face flux in its head gradient through the blend's upwind share [m^2/s] (blend_newton, water_flux.jl); zero otherwise
    don_x::A      # unused since ImplicitUpwind's faces blend (k_face_scheme.jl); kept so that older checkpoints, which store the whole State, still load
    valid_x::A    # 1.0 where the x-face does NOT touch an OTHER_BASIN or FROZEN_BED cell, else 0.0

    # YFace fields
    dhdy::A       # gradient of the head that drives the flux in y direction, the y-face counterpart of dhdx
    db_y::A       # jump of the gap height across the y-face, the y-face counterpart of db_x
    q_y::A        # water flux in y direction
    Re_y::A       # Reynolds number in y direction
    b_y::A        # water thickness in y direction
    ub_y::A       # sliding velocity in y direction
    taub_y::A     # basal shear stress in y direction
    dpwdy::A      # gradient of the water pressure at the bed in y direction
    D_y::A        # channel-wall diffusion coefficient in y direction, the y-face counterpart of D_x
    K_y::A        # face transmissivity in y direction, the y-face counterpart of K_x
    Jw_y::A       # ImplicitUpwind: the y-face counterpart of Jw_x
    Jg_y::A       # ImplicitUpwind: the y-face counterpart of Jg_x
    don_y::A      # unused, see don_x
    valid_y::A    # 1.0 where the y-face does NOT touch an OTHER_BASIN or FROZEN_BED cell, else 0.0
end

"""
$(TYPEDSIGNATURES)

Allocates a zeroed cell-centered (`nx x ny`) field on `g`'s backend.
"""
initialize_center_field(g::Grid) = @zeros(g.nx, g.ny)

"""
$(TYPEDSIGNATURES)

Allocates a zeroed x-face (`nx+1 x ny`) field on `g`'s backend.
"""
initialize_xface_field(g::Grid)  = @zeros(g.nx + 1, g.ny)

"""
$(TYPEDSIGNATURES)

Allocates a zeroed y-face (`nx x ny+1`) field on `g`'s backend.
"""
initialize_yface_field(g::Grid)  = @zeros(g.nx, g.ny + 1)

"""
$(TYPEDSIGNATURES)

Builds a [`State`](@ref) on `g`, with every field zeroed (`mask` defaults to all-`GROUNDED`) --
see [`set_initial_conditions!`](@ref) to populate it with real data.
"""
function State(g::Grid)

    # Center fields
    h         = initialize_center_field(g)
    pw        = initialize_center_field(g)
    po        = initialize_center_field(g)
    b         = initialize_center_field(g)
    stor_up   = initialize_center_field(g)
    b_next    = initialize_center_field(g)
    db_next   = initialize_center_field(g)
    b_w       = initialize_center_field(g)
    dbw_dh    = initialize_center_field(g)
    dsrc_dh   = initialize_center_field(g)
    fsw       = initialize_center_field(g)
    dfsw_dh   = initialize_center_field(g)
    stor      = initialize_center_field(g)
    W         = initialize_center_field(g)
    b_e       = initialize_center_field(g)
    beta      = initialize_center_field(g)
    bump      = initialize_center_field(g)
    lc        = initialize_center_field(g)
    abs_ub    = initialize_center_field(g)
    mdot      = initialize_center_field(g)
    melt_open = initialize_center_field(g)
    melt_open0 = initialize_center_field(g)
    dh_it     = initialize_center_field(g)
    mdot_min  = @fill(-Inf, g.nx, g.ny) # no floor until prepare_head_solve! sets one
    Q_b       = initialize_center_field(g)
    Q_diss    = initialize_center_field(g)
    Q_sens    = initialize_center_field(g)
    Re        = initialize_center_field(g)
    K         = initialize_center_field(g)
    G         = initialize_center_field(g)
    q_T       = initialize_center_field(g)
    zb        = initialize_center_field(g)
    z_sl      = initialize_center_field(g)
    zs        = initialize_center_field(g)
    H         = initialize_center_field(g)
    ieb       = initialize_center_field(g)
    ieb_own   = initialize_center_field(g)
    ieb_external = initialize_center_field(g)
    lambda    = initialize_center_field(g)
    A_visc    = initialize_center_field(g)
    N         = initialize_center_field(g)
    mask      = @fill(0.0, g.nx, g.ny) # 0.0: GROUNDED, 1.0: OCEAN, 2.0: LAND, 3.0: OTHER_BASIN, 4.0: FROZEN_BED

    # XFace fields
    dhdx    = initialize_xface_field(g)
    db_x    = initialize_xface_field(g)
    q_x     = initialize_xface_field(g)
    Re_x    = initialize_xface_field(g)
    b_x     = initialize_xface_field(g)
    ub_x    = initialize_xface_field(g)
    taub_x  = initialize_xface_field(g)
    dpwdx   = initialize_xface_field(g)
    D_x     = initialize_xface_field(g)
    K_x     = initialize_xface_field(g)
    Jw_x    = initialize_xface_field(g)
    Jg_x    = initialize_xface_field(g)
    don_x   = initialize_xface_field(g)
    valid_x = @fill(1.0, g.nx+1, g.ny) # float 1.0 = valid; recomputed in compute_face_masks!

    # YFace fields
    dhdy    = initialize_yface_field(g)
    db_y    = initialize_yface_field(g)
    q_y     = initialize_yface_field(g)
    Re_y    = initialize_yface_field(g)
    b_y     = initialize_yface_field(g)
    ub_y    = initialize_yface_field(g)
    taub_y  = initialize_yface_field(g)
    dpwdy   = initialize_yface_field(g)
    D_y     = initialize_yface_field(g)
    K_y     = initialize_yface_field(g)
    Jw_y    = initialize_yface_field(g)
    Jg_y    = initialize_yface_field(g)
    don_y   = initialize_yface_field(g)
    valid_y = @fill(1.0, g.nx, g.ny+1) # float 1.0 = valid; recomputed in compute_face_masks!

    return State(
        h, pw, po, b, b_w, fsw, dfsw_dh, dsrc_dh, dbw_dh, W, b_e, stor, stor_up, b_next, db_next, beta, bump, lc, abs_ub, mdot, melt_open, melt_open0, dh_it, mdot_min, Q_b, Q_diss, Q_sens, Re, K, G, q_T, zb, z_sl, zs, H, ieb, ieb_own, ieb_external, lambda, A_visc, N, mask,
        dhdx, db_x, q_x, Re_x, b_x, ub_x, taub_x, dpwdx, D_x, K_x, Jw_x, Jg_x, don_x, valid_x,
        dhdy, db_y, q_y, Re_y, b_y, ub_y, taub_y, dpwdy, D_y, K_y, Jw_y, Jg_y, don_y, valid_y,
    )

end