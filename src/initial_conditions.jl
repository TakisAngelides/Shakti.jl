"""
$(TYPEDSIGNATURES)

Populates `s` (built with [`State(::Grid)`](@ref), fields all zero) with a real starting state:
the raw input fields (`mask`, `A_visc`, `zb`, `zs`, `b`, `G`, `ub_x`, `ub_y`, `ieb`, `taub_x`,
`taub_y`) are copied in (converting to `s`'s backend/element type via `Data.Array`), then every
derived field (`H`, `beta`, `lc`, `abs_ub`, `po`, `pw`, `N`, `h`, gradients, `Re`, `b_x`/`b_y`,
`q_x`/`q_y`, `taub_x`/`taub_y`, `mdot`, `K`) is computed from those in the same order the Picard
loop itself would produce them, so `s` is immediately a valid state to time-step or Picard-solve
from. `pw` is initialized to half of ice overburden pressure (`po/2`) as a generic starting
guess -- not a converged solution, see the elliptic solver for that -- except where the mask
calls for a prescribed Dirichlet value.

The keyword `z_sl` (default `p.z_sl`) is the sea level in the datum of `zb`, a number or an `nx x ny` field
(see [`set_sea_level!`](@ref)).
"""
function set_initial_conditions!(s::State, g::Grid, p::ModelParameters, sl::AbstractSlidingLaw, mask, A_visc, zb, zs, b, G, ub_x, ub_y, ieb, taub_x, taub_y; z_sl = p.z_sl)

    # State's fields all share one array/element type, so any field's eltype
    # gives the right F -- used below wherever a bare numeric literal would
    # otherwise default to Float64 and get fused into a broadcast over
    # (possibly GPU-resident) State arrays. Under Metal (no hardware double
    # precision) that's not just wasted precision, it risks the broadcast
    # kernel failing to compile outright -- same issue as eps() in
    # elliptic_solver.jl's convergence check.
    F = eltype(s.h)

    # Inputs arrive as plain, host-resident arrays (however the caller built
    # them) regardless of backend. Under Metal, broadcasting a plain CPU
    # array directly into a GPU-resident State field doesn't work at all --
    # GPU broadcast fusion requires every operand to already live on the
    # device. Data.Array (Threads -> Array, Metal -> MtlArray) does both the
    # device placement and the eltype conversion in one step, matching s.h's
    # own storage.
    mask   = Data.Array(mask)
    A_visc = Data.Array(A_visc)
    zb     = Data.Array(zb)
    zs     = Data.Array(zs)
    b      = Data.Array(b)
    G      = Data.Array(G)
    ub_x   = Data.Array(ub_x)
    ub_y   = Data.Array(ub_y)
    ieb    = Data.Array(ieb)
    taub_x = Data.Array(taub_x)
    taub_y = Data.Array(taub_y)

    @. s.mask = mask # 0.0: grounded ice, 1.0: ocean, 2.0: land, 3.0: other basin, 4.0: frozen bed - see mask.jl
    compute_face_masks!(s) # goes into mask.jl to calculate valid_x and valid_y for the faces that touch OTHER_BASIN/FROZEN_BED cells to have their field value be zeroed there when we compute e.g. staggered gradients on faces

    @. s.A_visc = A_visc # Glen's flow law viscosity parameter field
    lambda_coeff = F(1.5) # precomputed outside the broadcast: `@.` rewrites every call it sees, including F(1.5) itself, into F.(1.5) -- fusing a Float64-literal broadcast into the kernel and risking the same GPU compile failure this was meant to avoid
    @. s.lambda = lambda_coeff * s.A_visc

    @. s.zb = zb # z elevation of bedrock
    set_sea_level!(s, z_sl) # sea level: p.z_sl, or the keyword z_sl (a number or an nx x ny field)
    @. s.zs = zs # z elevation of ice surface

    @. s.b = b
    # Vectorized rather than a scalar for-loop: GPUArrays.jl disallows
    # element-by-element getindex!/setindex! on GPU-resident arrays
    # (Metal.MtlArray included) by default, so an @inbounds for/if pattern
    # over s.mask/s.b never runs under the Metal backend.
    zero_b = F(0.0)
    @. s.b = ifelse(s.mask != GROUNDED, zero_b, s.b) # if the cell has no grounded ice the water thickness is initialized to zero

    compute_H!(s) # update the ice thickness

    # Opening-by-sliding scheme setup: same "off automatically when p.br == 0" rule as Simulation's own constructor.
    oss = iszero(p.br) ? NoOpenBySliding() : WithOpenBySliding()
    compute_beta!(s, p, oss) # update beta which is the parameter field used in the opening-by-sliding term

    # Creep-length scheme setup: same "off automatically when p.b_c == 0" rule as Simulation's own constructor.
    cls = iszero(p.b_c) ? StandardCreep() : CreepCutoff()
    compute_lc!(s, p, cls) # update lc, the ice-creep length scale read by the closure term everywhere downstream

    @. s.G = G # geothermal heat flux

    # Basal velocity
    @. s.ub_x = ub_x
    @. s.ub_y = ub_y
    # ub_x/ub_y are kept as given on every face, including faces next to non-GROUNDED cells: sliding
    # opening and frictional heat belong to the grounded cell's own bed. Water flow across those faces is
    # cut separately (valid_x/valid_y, compute_face_masks!).
    compute_abs_ub!(s) # this is the magnitude of the basal velocity vector

    s.ieb_own .= ieb # Shakti's own englacial-to-bed input i₍e → b₎, seeded as-is; per-timestep evolution (if any) is handled by update_ieb!
    combine_ieb!(s)  # ieb = ieb_own + ieb_external (the coupled model's part, zero when standalone)

    initialize_taub!(sl, s, taub_x, taub_y) # basal shear stress, the `sl` determines the sliding law

    compute_po!(s, p) # ice overburden pressure
    @. s.pw = s.po / 2 # water pressure
    # Overwrite pw with the prescribed Dirichlet value wherever the mask calls
    # for one, so the initial condition is consistent with the BC from t=0.
    # Harmless numerically (the Poisson solve overwrites h/pw on those rows
    # immediately) but keeps pw/N consistent from the start.
    # Vectorized rather than a scalar for-loop so that it is GPU compatible.
    apply_boundary_pw!(s, p)
    compute_N!(s, p) # Effective pressure

    compute_h!(s, p) # reduced head h = pw/(rho_w * g) + zb

    # Gradients of hydraulic head
    compute_dhdx!(s, g)
    compute_dhdy!(s, g)
    compute_dpwdx!(s, g, p) # gradient of the water pressure at the bed in x and y (from h, so after compute_h!), feeds the sensible-heat term (via compute_mdot! below)
    compute_dpwdy!(s, g, p)

    # Set the face fields of the water thickness according to the center fields of the water thickness via simple arithmetic mean interpolation
    compute_b_x!(s)
    compute_b_y!(s)

    # Water flux and Reynolds number: solved exactly (no arbitrary initial
    # guess, no lag) from the quadratic in Re that Eq. 5, 7 (Sommers et al. 2018)
    # reduces to once Re = |q|/nu is substituted in, by the same face kernel
    # every Picard iteration uses (refresh_head_dependents!), so q_x/q_y/Re start
    # consistent with the initial water thickness b_w and dhdx/dhdy.
    compute_face_flux!(s, p) # face transmissivity K_x/K_y, q and Re on faces (water_flux.jl); the Simulation's own k-face scheme is applied from the first step's refresh on
    compute_Re!(s) # cell-centered average of Re_x/Re_y, feeds compute_cell_K! below

    # Basal shear stress
    compute_taub_x!(s, p, sl)
    compute_taub_y!(s, p, sl)

    # Melt-rate terms setup: same rule as Simulation's own constructor -- read directly off p's
    # mdot_includes_* fields (see MeltTerms, melt_rate.jl).
    mt = melt_terms(p)
    compute_mdot!(s, p, mt) # melt rate
    compute_cell_K!(s, p) # cell-centred transmissivity (a diagnostic; the faces are compute_face_flux!'s)
    copyto!(s.W, s.b) # the water W: the gap, full (Simulation brings it within its sheet, constrain_water!)

end

"""
$(TYPEDSIGNATURES)

Sets `s.pw` to its prescribed value in every non-`GROUNDED` cell, leaving `GROUNDED` cells alone:
`OCEAN` the hydrostatic pressure of the ocean water above `zb` (up to the cell's sea level `s.z_sl`), `LAND`/`OTHER_BASIN` `p.p_atm`, and
`FROZEN_BED` exactly 0 (no water at all, so `N = po`; see `FROZEN_BED`'s docstring in mask.jl).
Used by [`set_initial_conditions!`](@ref) and [`set_mask!`](@ref). Vectorized, so GPU compatible.
"""
function apply_boundary_pw!(s::State, p::ModelParameters)
    F = eltype(s.pw)
    zero_zb = zero(F)
    zero_pw = F(0.0)
    @. s.pw = ifelse(s.mask == OCEAN, # hydrostatic pressure of the ocean water above zb, up to the sea level z_sl
                      p.p_atm - p.rho_sw * p.g * min(s.zb - s.z_sl, zero_zb), # see linear_solver.jl's dirichlet_head (OCEAN branch) for the sign convention
               ifelse((s.mask == LAND) | (s.mask == OTHER_BASIN),
                      p.p_atm,
               ifelse(s.mask == FROZEN_BED,
                      zero_pw,
                      s.pw)))
    return s
end

"""
$(TYPEDSIGNATURES)

Sets the sea level `z_sl` [m, in the datum of `zb`] of every cell: a number, or a `nx x ny` array for a host model whose
sea level varies in space (regional sea level, e.g. from a sea-level or GIA model). It enters only the `OCEAN` boundary:
`pw = p_atm + rho_sw*g*max(z_sl - zb, 0)` and the fixed head of the head solve. [`set_initial_conditions!`](@ref) sets
it from its keyword `z_sl` (default `p.z_sl`); call this at each coupling step if the host's sea level changes. The prescribed `pw` of
the boundary cells follows at the next [`set_mask!`](@ref) or [`apply_boundary_pw!`](@ref); the head solve uses the
new sea level at once.
"""
set_sea_level!(s::State, z_sl::Real) = (fill!(s.z_sl, eltype(s.z_sl)(z_sl)); s)
set_sea_level!(s::State, z_sl::AbstractMatrix) = (copyto!(s.z_sl, z_sl); s)
