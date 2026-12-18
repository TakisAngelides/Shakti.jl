"""
$(TYPEDSIGNATURES)

Physical constants and model parameters shared by every kernel, plus three precomputed
"canonical" exponents (`n_exp`, `n_minus_1_exp`, `inv_n_exp`) used for fast exponentiation of
Glen's-flow-law-style powers -- see the module-level note below the constructor for why. Build
one with the keyword constructor below rather than this positional one directly.
"""
struct ModelParameters{F <: AbstractFloat, NE1, NE2, NE3}
    rho_w::F   # density of (subglacial/fresh) water
    rho_sw::F  # density of ocean (sea) water, used only for the OCEAN Dirichlet BC's hydrostatic pressure
    z_sl::F    # sea level (m), in the same datum as zb: the ocean surface above an OCEAN cell's bed, used only for the OCEAN Dirichlet BC's hydrostatic pressure
    rho_i::F   # density of ice
    g::F       # gravitational acceleration
    nu::F      # kinematic viscosity of water
    n::F       # Glen's flow law exponent
    omega::F   # parameter controlling transition from laminar to turbulent flow
    L::F       # latent heat of fusion
    br::F      # bedrock bump height
    lr::F      # bedrock bump spacing
    b_c::F     # creep cutoff length scale (see AbstractCreepLengthScheme, gap_height.jl); 0 by default, i.e. l_c = b (StandardCreep)
    ct::F      # change of pressure melting point with pressure (K/Pa)
    cw::F      # heat capacity of water
    p_atm::F   # atmospheric pressure, used as the Dirichlet reference for LAND/OCEAN BCs
    b_min::F   # minimum gap height
    b_max::F   # maximum gap height (Inf by default, i.e. no cap -- see docstring below)
    N_min::F   # minimum effective pressure (-Inf by default, i.e. no floor -- see docstring below)
    N_max::F   # maximum effective pressure (Inf by default, i.e. no cap -- see docstring below)
    e_v::F     # englacial porosity
    T_freeze::F       # basal temperature relative to pressure melting (K): T_prime_b < T_freeze freezes a GROUNDED cell, used by update_frozen_mask! (frozen_bed.jl)
    T_hysteresis::F   # thaw threshold sits this far (K, >= 0) above T_freeze: a FROZEN_BED cell thaws once T_prime_b >= T_freeze + T_hysteresis; 0 => single threshold, no hysteresis
    fs_factor::F      # laminar transmissivity of a free-surface (unfilled) layer relative to b^3 g/(12 nu): 1 = off (SHAKTI), 4 = g W^3/(3 nu) (free_surface_weight, water_flux.jl)
    fs_omega::F       # omega multiplier in a free-surface layer: 1 = off, 2 = the Reynolds number of the mirrored duct, 2|q|/nu
    held_slope_cap::F # SchemeGapUpdate rows: cap the unclamped Newton slope of a gap held at b_min at this multiple of the row's coupling to its neighbours (faces + ImplicitUpwind Newton terms); Inf = off (scheme_head_terms)
    fs_blend::F       # empty depth zb - h, as a fraction of the gap b, over which a cell goes from duct (weight 0) to free surface (weight 1); 0 = a jump at h = zb
    mdot_includes_G::Bool           # include the geothermal-flux term in compute_mdot! (see MeltTerms, melt_rate.jl)
    mdot_includes_frictional::Bool  # include the frictional (sliding) heating term in compute_mdot!
    mdot_includes_potential::Bool   # include the potential-energy-dissipation term in compute_mdot!
    mdot_includes_sensible::Bool    # include the sensible-heat-exchange term in compute_mdot! (its own ct*cw*rho_w prefactor still applies when on)
    mdot_includes_qT::Bool          # include (subtract) the conductive-heat-into-ice term q_T in compute_mdot!
    gap_opening_melt::Symbol        # melt in the gap's opening term: :full (SHAKTI, all of mdot) or :exclude_uniform (net uniform melt makes water, not gap; see the docstring below)
    frictional_heat_abs::Symbol     # frictional heat: :cell takes abs of the cell's sum of face products u_b*taub, :face abs of each face product (Yelmo qb_method = 1)
    frictional_heat_margin::Symbol  # frictional heat: weight of a GROUNDED-OCEAN/LAND face, :half (local heat density) or :full (all of it to the grounded cell, so the friction work is conserved)
    limit_freeze_on::Bool           # cap freeze-on at the water the gap can supply this step (mdot >= -rho_i*C, see freeze_on_capacity!)
    outflow_only_land::Bool         # LAND faces pass water out of the grounded ice only, never in (compute_face_masks!, mask.jl), ShaktiSheet(original = true) keeps them open in both directions
    outflow_only_ocean::Bool        # same for OCEAN faces (false allows ocean water into the bed, e.g. tidal intrusion)
    close_shut_gaps::Bool           # a GROUNDED cell whose gap is held at b_min passes no water out (zero transmissivity on its side of each face, compute_face_flux!)
    melt_newton::Bool               # ImplicitUpwind: a cell's water-thickness slope dW/dh includes the melt opening's response to its own head (compute_b_w_iterate!)
    smooth_water_cap::Bool          # ImplicitUpwind: the transmissivity's water takes the row's water through a smooth minimum, not min(W1, W0) (compute_b_w_iterate!)
    freeze_closed_patches::Bool     # freeze_isolated! freezes every enclosed GROUNDED patch (no LAND/OCEAN cell on its border), not only single cells (frozen_bed.jl)
    n_exp::NE1         # canonical_exponent(n), see the fast-exponentiation note below
    n_minus_1_exp::NE2 # canonical_exponent(n - 1)
    inv_n_exp::NE3     # canonical_exponent(1 / n)
end

"""
$(TYPEDSIGNATURES)

Builds a [`ModelParameters`](@ref) from keyword arguments (all have defaults), converting every
value to `F` and precomputing the canonical Glen's-flow-law exponents.

# Notes

`omega` defaults to Table 2 of Sommers et al. (2018), `1e-3`. It sets the constitutive law, not just the
solver: at `Re = 2e4` the transmissivity `K ∝ 1/(1 + omega*Re)` is 7 times higher at `1e-4` than at `1e-3`.
The earlier default `1e-4` was chosen for convergence under the lagged `q`/`Re` pair; the flux now
solves `Re` exactly at every iteration ([`compute_face_flux!`](@ref)), and on a channelizing moulin case
`1e-3` took about 50 % more Picard iterations than `1e-4` with no convergence failures.

`b_min` defaults to `1e-6` (m), not `0`: with `b = 0` both the transmissivity `K` and the creep-closure term
(`l_c = b`) are exactly zero, so a cell whose neighbours are all dry has an all-zero matrix row
([`CholeskyDirectSolver`](@ref) and `CUDSSDirectSolver(grid; structure = :spd)` throw `PosDefException`,
[`LUDirectSolver`](@ref) and [`CUDSSDirectSolver`](@ref) with `structure = :general` throw `SingularException`), and thawed `FROZEN_BED` cells (reseeded at `b_min`, see [`thaw_cells!`](@ref)) need a positive
value. Pass `b_min = 0.0` explicitly to recover the old behaviour. Every existing driver/example that sets `b_min`
itself is unaffected.

`b_max` defaults to `Inf` (no cap), unlike `b_min` -- capping gap height guards against a real,
recognized SHAKTI failure mode (a local `b -> K -> q -> mdot -> b` positive feedback that blows up
where `N` approaches zero, since creep closure -- which depends on `N` -- vanishes there too;
confirmed independently in Otemma runs and by SHAKTI-in-ISSM's own author, who reports the same
behavior "eating its way" up a glacier from the terminus and recommends capping `b` to contain it
to the affected cell(s)). Left off by default rather than silently changed for every existing
example/test, since ISSM's own SHAKTI default (`b_max = 1.0` m) is a modeling choice, not a
numerical-stability constant like `b_min` -- opt in explicitly (`ModelParameters(b_max = 1.0)`)
where the risk applies.

`N_min`/`N_max` similarly default to `-Inf`/`Inf` (no floor/cap) -- `N < 0` (water pressure
exceeding ice overburden) is physically invalid under grounded ice, but is a real, observed outcome
of the elliptic solve at cells sitting on a steep local bed/thickness gradient the grid can't
resolve (confirmed on Thwaites: cells far from the grounding line, not just near it), where it
destabilizes both the sliding law's `taub` and the gap-height closure term (`N`'s sign flips the
creep-closure denominator, `gap_height.jl`'s `compute_b_fully_implicit_kernel!`, from closing to opening).
Left off by default for the same reason as `b_max` -- a modeling choice (does clamping `N` mask a
real resolution problem, or is it a reasonable numerical safeguard, is worth deciding per
application) -- opt in explicitly (e.g. `ModelParameters(N_min = 0.0)`) where the risk applies.

`b_c` (default `0.0`) switches the ice-creep length scale `l_c` used in the closure term between
`StandardCreep` (`l_c = b`, today's behavior, selected when `b_c == 0`) and `CreepCutoff`
(Felden et al. 2023's Eq. 7, `l_c = b*(1 - (b_c-b)/b_c)` for `b <= b_c`, else `l_c = b`) -- see
[`AbstractCreepLengthScheme`](@ref), `gap_height.jl`. Cuts ice-creep closure off faster than the
standard linear-in-`b` term as `b -> 0` below `b_c`, letting sheet-like drainage survive under
persistent lubricated bed areas rather than fully closing. Combines with every
[`AbstractGapScheme`](@ref), including [`FullyImplicitGapScheme`](@ref) (see
`compute_b_fully_implicit_kernel!`'s docstring for its closed-form solve).

**Before setting `b_c != 0`**: read [`CreepCutoff`](@ref)'s own docstring first -- real-dataset
testing found a known, dataset-dependent instability (an uncontained gap-height runaway on one
real dataset) triggered by cells with a deep negative-`N` excursion while `b` is still below
`b_c`; it is not a solved problem and needs checking for per dataset, not something safe to enable
by default.

`T_freeze` (default `-1.0` K) and `T_hysteresis` (default `0.5` K) parameterize
[`update_frozen_mask!`](@ref) (`frozen_bed.jl`): a `GROUNDED` cell freezes when its basal
temperature relative to pressure melting (`T_prime_b`) drops below `T_freeze`, and a `FROZEN_BED`
cell thaws once `T_prime_b >= T_freeze + T_hysteresis`; in between, a cell keeps its current state,
so noise around a single threshold can't make it flicker. `T_hysteresis = 0` recovers a single
threshold. Unused unless `update_frozen_mask!` is called.

`fs_factor`, `fs_omega` and `fs_blend` (defaults `4`, `2`, `0.65`, so the layer is on) treat the water of an unfilled cavity
([`UnfilledCavities`](@ref)) as a free-surface layer, with air above it, instead of a duct between bed and ice. A layer
of depth `W` with no shear at its surface flows as the lower half of a duct of gap `2W`: laminar, `q = g W^3 |grad h|/(3 nu)`,
four times the duct's `g W^3/(12 nu)` (`fs_factor = 4`), and the Reynolds number of that duct is `2|q|/nu`, so `omega`
counts twice (`fs_omega = 2`) for the same wall friction. Fully turbulent, the flux is then `sqrt(2)` times the duct's at
the same depth, as a force balance on the layer gives. `fs_factor = fs_omega = 1` switches the layer off (the duct
everywhere). The layer only exists in an unfilled cavity, so under [`FilledCavities`](@ref) (both [`ShaktiSheet`](@ref)s)
these parameters change nothing. `fs_blend` ramps a cell from duct to free surface over an empty
depth `zb - h` of `fs_blend * b` (smoothstep). Below `fs_blend = 0.645` (for `fs_factor = 4`, `fs_omega = 2`, from `fs_blend_monotone`) the
transmissivity falls as the head rises somewhere in the ramp, and a cell can have two steady states, one each side of
`h = zb`: with a jump (`fs_blend = 0`) the SHW12 ramp at 50 mm/d settled on 54, 84 or 117 unfilled cells depending on
`dt`, each a steady state that a later change of `dt` kept. The default `0.65` keeps the transmissivity monotone and gave
one state at every `dt` on the ramp and on Drang Drung, at about the Picard iterations of the duct law. Other
`fs_factor`/`fs_omega` need their own bound, `Shakti.fs_blend_monotone(fs_factor, fs_omega)`, and `Simulation` warns
when `fs_blend` lies below it. See `free_surface_weight` (`water_flux.jl`).

`melt_newton` (default `false`) adds to the slope `dW/dh` of a cell's end-of-step water thickness under [`ImplicitUpwind`](@ref)
the part that comes through its melt opening where that opening is taken at the iterate (`compute_b_w_iterate!`):
`dW/dmo * dmo/dh`, with `dmo/dh` the response of the dissipation `rho_w g |sum q dh|` to the cell's own head at the
current face transmissivities, and never below 0. It linearises the loop `h -> mdot -> W -> K -> q` that the
Picard iteration otherwise closes one iteration late.

`smooth_water_cap` (default `true`) changes how the transmissivity's water thickness under [`ImplicitUpwind`](@ref)
follows a melt that falls within the step (`compute_b_w_iterate!`). With `smooth_water_cap = false` it is `min(W1, W0)`, with `W0` the
end-of-step water with the melt opening of the start of the step and `W1` that with the melt at the iterate, the row's
own water. In a cell close to steady the melt at the iterate lies just above or just below that of the start of the
step, the minimum switches sides between iterations, and below `W0` it closes the loop `q -> mdot -> W -> K -> q` within
the iteration. By default the water is `W0 s(W1/W0)`, with `s(r) = r` for `r <= 0.25`
(`WATER_CAP_R0`, a cell whose melt has collapsed keeps the row's water) and `s(r) = r0 + L (u + 4u^3 - 7u^4 + 3u^5)` above,
`u = (r - r0)/L`, `L = 1 - r0`, which reaches `W0` at `r = 1` with zero slope and curvature. It changes nothing under
`WithDiffusion`, whose transmissivity takes the start-of-step melt only.

`freeze_closed_patches` (default `false`) widens [`freeze_isolated!`](@ref), which [`update_frozen_mask!`](@ref) and
[`set_mask!`](@ref) call after every change of the mask, from single cells to patches: every 4-connected patch of
`GROUNDED` cells none of which has a `LAND` or `OCEAN` neighbour is frozen. Such a patch is enclosed by `FROZEN_BED`,
`OTHER_BASIN` and the domain edge, so its water has no outlet and nothing fixes its head; once its creep term vanishes
the head system is singular there, as it is for a single isolated cell. A frozen bed from a host model's basal
temperature encloses such patches readily (Antarctica at 16 km with `T_freeze = -0.1`: 18 patches, 322 cells). Off, only
single cells are frozen, as before.

`close_shut_gaps` (default `false`) gives a `GROUNDED` cell whose gap is held at `b_min` by the clamp zero transmissivity
on its side of each face to another `GROUNDED` cell ([`compute_face_flux!`](@ref)): such a cell passes no water to its
grounded neighbours, and water still flows in through a face whose other cell is upstream ([`Upwind`](@ref),
[`ImplicitUpwind`](@ref)). Its faces to `OCEAN` and `LAND` cells stay open, with the held cell's own transmissivity, so a
grounded patch keeps its outlet and a known head. Its transmissivity `b_min^3 g/(12 nu)` (`~1e-13` m^2/s at
`b_min = 1e-6`) carries no measurable flux, but a cell, or a group of cells, coupled only through such faces and with no
creep slope (the clamp holds the gap) has a head row of that size, numerically singular (zero pivots in
[`LUDirectSolver`](@ref) and `CUDSSDirectSolver`). With the faces closed, a shut cell with no inflow takes its head from
its own budget (`closed_cell_head`, `linear_solver.jl`). Under the elliptic scheme's `SchemeGapUpdate` the held gap is
the lower of the start-of-step gap and the end-of-step gap its update gives at the current `N` (`held_gap!`,
`water_flux.jl`, written to `State.b_next`), and the head row of such a cell keeps the flat slope of its clamped update
(`scheme_head_terms`), so the faces and the rows see the same cells. Only a nearly dry cell is shut, one whose water at
the start of the step is at most `SHUT_WATER` = 1e-4 m: an uplift layer can lift the ice off a gap held at `b_min`, and its
faces then switched between closed and the transmissivity of its water between Picard iterations. Leave it off where
`b_min` is large enough to conduct (the original sheet's `1e-3`).

`held_slope_cap` (default `Inf`, off) applies to the head rows of [`ConsistentGapCoupling`](@ref) with a scheme gap update
(`scheme_head_terms`, `linear_solver.jl`). Where the clamp holds a filled cell's gap at `b_min`, the row's Newton slope
`gd` is the unclamped update's, which can be many orders above the cell's face coefficients `Kf`: the iteration then closes
only `Kf/(gd + Kf)` of the remaining head step per iteration. A dry cell that must go unfilled to feed its freeze-on
then crawls toward `zb` by millimetres. On Antarctica at 16 km with dt = 1 day a cell 155 m above `zb` with `gd/Kf ~ 1e7`
did not converge in 50 000 Picard iterations. A finite `held_slope_cap = c` caps that slope at `c*Kf` where the bed does not melt (`mdot <= 0`), so each iteration
closes at least `1/(1 + c)` of the step. Here `Kf` is the row's whole coupling to its neighbours: the face coefficients
plus, under [`ImplicitUpwind`](@ref), its Newton terms, which can exceed the face coefficients of a dry cell fed by a wet
neighbour by many orders (a cap at the face coefficients alone left such a row nearly singular). With `c = 1` that step
converged in 11 iterations, and `c` from 0.1 to 10 gave the same result (head within 2e-8 m). A melting cell held at
`b_min` keeps the unclamped slope: it fills and releases the clamp, and capped its head swung between `zb` and flotation. The source keeps the clamped gap, so a converged step solves the same equations; only
the path changes, and converged heads differ by up to the Picard tolerance.

`z_sl` (default `0.0`, m) is the sea level in the datum of the bed elevation `zb`. It sets the pressure at an `OCEAN`
cell, that of the sea water above its bed, `pw = p_atm + rho_sw*g*max(z_sl - zb, 0)` (`dirichlet_head`,
`linear_solver.jl`, and [`apply_boundary_pw!`](@ref)), so its fixed head is `h = zb + (p_atm + rho_sw*g*(z_sl - zb))/(rho_w*g)`
where the bed lies below sea level. An `OCEAN` cell whose bed lies above `z_sl` takes `p_atm`. Leave it at 0 when `zb` is
given relative to sea level; set it when `zb` is relative to another datum, or for a sea level that differs from the
datum's (a past or projected sea level). It seeds the per-cell sea level `State.z_sl`, which a host model with a
sea level that varies in space sets with [`set_sea_level!`](@ref). Nothing else in the model refers to sea level: the mask, and with it which cells
are `OCEAN`, is the caller's.

`outflow_only_land` and `outflow_only_ocean` (default `true`) let a `LAND` or `OCEAN` face pass water out of the grounded
ice only. A face whose fixed head lies above the cell's is closed (`compute_face_masks!`, `mask.jl`).
`outflow_only_ocean = false` lets seawater into the bed. [`ShaktiSheet`](@ref)`(original = true)` sets both to `false` in
the `Simulation`, so its outlets stay open in both directions.

`mdot_includes_G`/`mdot_includes_frictional`/`mdot_includes_potential`/`mdot_includes_sensible`/
`mdot_includes_qT` each independently switch one term of [`compute_mdot!`](@ref) on or off --
geothermal flux `s.G`, frictional (sliding) heating, potential-energy dissipation, the sensible-heat
exchange term (`ct*cw*rho_w*sens`), and the conductive-heat-into-ice term `s.q_T` respectively (see
[`MeltTerms`](@ref), `melt_rate.jl`). All default to `true`: every term is included unless a run
explicitly opts one out (e.g. `ModelParameters(mdot_includes_sensible = false)`). Unlike `b_max`/
`N_min` these aren't numerical safeguards, just an explicit switchboard -- a run that wants
Sommers et al. (2023) Eq. 8 without the sensible-heat term should set
`mdot_includes_sensible = false` directly rather than relying on `ct`/`cw` happening to be zero
(that coupling has been removed: `ct`/`cw` are now purely the sensible term's own physical
prefactor, not also an implicit on/off switch).

`gap_opening_melt` chooses which melt opens the gap. `:full` (the default) is SHAKTI (Sommers et al. 2018): all of
`mdot` enters the opening term, `db/dt = mdot/rho_i + beta*|u_b| + div(D grad b) - creep`. `:exclude_uniform` takes the
linked-cavity view: where the ice rests on bedrock contacts, melt spread evenly over the interface lowers the ice onto
the contacts as fast as it raises the cavity roofs, so it makes water but no cavity volume. The uniform heat is
`Q_u = G + Q_b - q_T` (each term only if its `mdot_includes_*` flag is on); the dissipation and sensible heat
(`Q_diss + Q_sens`) are released in the water and always open the gap. The gap then opens with
`mdot_open = mdot - w_c*max(0, Q_u)/L`, while the water source `mdot/rho_w`, the water budget and the `mdot` a host
reads keep the full melt (`State.melt_open = mdot_open/rho_i`, [`compute_mdot!`](@ref)):

- Only net uniform MELT is excluded. Net uniform freezing (`Q_u < 0`, e.g. `q_T > G + Q_b` at a cold margin) can freeze
  only water, i.e. onto the cavity roofs, so it still closes the gap. This is itself a simplification: the heat
  conducted away through the contacts cools the ice there and freezes nothing.
- The argument needs contacts. The contact weight is `w_c = clamp((bump - b)/bump, 0, 1)`, `0` where `bump = 0`, with
  `bump` the bump height under the ice base (`State.bump`, `br` less the uplift layer, [`compute_beta!`](@ref)) and both
  `b` and `bump` at the start of the step, so the closed-form gap update stays piecewise linear in `b`. Ice lifted
  above its bumps (`b >= bump`) or a flat bed (`br = 0`) has no contacts and all of the melt opens the gap: with
  `br = 0` the option changes nothing. The linear ramp is a smoothing of "the ice rests on its bumps or not", not a
  contact fraction derived from the bed geometry.
- Frictional heat is made at the contacts, where on its own it would lower the ice onto the bumps and close the
  cavities. Counting it in `Q_u` treats it as neutral for the gap (neither opening nor closing it): a deliberate
  simplification, with no model of that contact closure.
- The freeze-on floor (`limit_freeze_on`) bounds `mdot_open`; `mdot = mdot_open + w_c*max(0, Q_u)/L >= mdot_open`,
  so the water a cell freezes stays within its freeze-on capacity too.

Decided once, in `Simulation`'s constructor, as a type parameter of [`MeltTerms`](@ref): `:full` compiles to
the SHAKTI kernel.

`frictional_heat_abs` and `frictional_heat_margin` choose how the frictional heat `Q_b` is formed from the products
`P = u_b*taub` on the four faces of a cell (`compute_mdot!`). The defaults give Shakti.jl v1.0.0's
`Q_b = |P_E/2 + P_W/2 + P_N/2 + P_S/2|`:

- `frictional_heat_abs = :cell` (default) takes the absolute value of the cell's sum; `:face` takes it of each face
  product, `|P_E|/2 + |P_W|/2 + ...`. Every computed sliding law gives `P >= 0`, so the two differ only for a
  `PrescribedSlidingLaw` whose stress opposes the sliding on some face (e.g. Yelmo's DIVA, `taub = beta_eff*u_bar`, at
  nearly stagnant faces). `:cell` then gives the signed work of the cell, `:face` counts every face as heat.
- `frictional_heat_margin = :half` (default) weights a face between a `GROUNDED` and an `OCEAN`/`LAND` cell by 1/2 like
  any other face: `Q_b` is the local heat density of the grounded bed, `u_b*taub` for uniform sliding, and half of
  that face's work is credited to no cell. `:full` gives the grounded cell all of it (1.5 times the heat density for
  uniform sliding normal to the margin), as the dissipation terms do, so the summed `Q_b` of the `GROUNDED` cells is
  the friction work on their faces. Faces to `OTHER_BASIN`/`FROZEN_BED` cells and on the domain edge keep 1/2.

`frictional_heat_abs = :face, frictional_heat_margin = :full` is Yelmo's `qb_method = 1`, which gives each face's
heat to the fully ice-covered cells beside it so that the heat equals the friction work of its momentum balance. Use it
when coupled to Yelmo, so both models make the same heat from the same `u_b` and `taub`. Two differences remain: Yelmo
also counts a floating cell as ice covered (at the grounding line it takes half), and Yelmo's `qb_method = 2` further
spreads each face over six cells (weights 1/4 and 1/8). Both choices are decided once, as type parameters of
[`MeltTerms`](@ref).
"""
function ModelParameters(;
    F::Type{<:AbstractFloat} = floattype,
    rho_w = 1000.0,
    rho_sw = 1027.0,
    z_sl = 0.0, # sea level in zb's datum; 0 when zb is given relative to sea level
    rho_i = 910.0,
    g = 9.81,
    nu = 1.787e-6,
    n = 3.0,
    omega = 1e-3, # Table 2 (Sommers et al. 2018); see the note above on the former 1e-4
    L = 334e3,
    br = 0.1, # low/zero br (weak bed-bump opening) starves the Picard iteration and can fail to converge (observed on Thwaites: br=0 hit the 500-iteration cap every step); PicardSolver(...; alpha=0.5) (UnderHeadRelaxation) restored fast convergence there while leaving the converged N field essentially unchanged from the (non-converged) unrelaxed run -- prefer it over floor/cap hacks (N_min, b_min) which change the answer by clamping the very cells that were unstable
    lr = 2.0,
    b_c = 0.0, # 0 => StandardCreep (l_c = b, today's behavior); nonzero => CreepCutoff (Felden et al. 2023 Eq. 7)
    ct = 7.5e-8,
    cw = 4.22e3,
    p_atm = 0.0,
    b_min = 1e-6, # small positive floor: at b = 0 K and the creep-closure term vanish, so a region of zero-b cells gives an all-zero (singular) matrix row, and thawing FROZEN_BED cells (reseeded at b_min) needs b_min > 0. Runs on real pan-Antarctica data converged at 1e-3/1e-4/1e-6; smaller values are untested
    b_max = Inf,
    N_min = -Inf,
    N_max = Inf,
    e_v = 0.0,
    T_freeze = -1.0, # K below pressure melting, the same cutoff the pan_antarctica/Greenland drivers hard-coded (T_prime_b < -1)
    T_hysteresis = 0.5, # K; 0 disables hysteresis (a cell hovering at the threshold can then freeze/thaw repeatedly, resetting b/pw each time)
    fs_factor = 4.0, # free-surface layer on (unfilled cavities only), 1 = off
    fs_omega = 2.0,  # 1 = off
    held_slope_cap = Inf, # off; 1 converges the dry freezing cells (see the note above)
    fs_blend = 0.65, # >= fs_blend_monotone(4, 2) = 0.645: the transmissivity never falls as the head rises
    mdot_includes_G = true,
    mdot_includes_frictional = true,
    mdot_includes_potential = true,
    mdot_includes_sensible = true,
    mdot_includes_qT = true,
    gap_opening_melt::Symbol = :full,
    frictional_heat_abs::Symbol = :cell,
    frictional_heat_margin::Symbol = :half,
    limit_freeze_on = true,
    outflow_only_land = true,
    outflow_only_ocean = true,
    close_shut_gaps = false,
    melt_newton = false,
    smooth_water_cap = true,
    freeze_closed_patches = false)

    T_hysteresis >= 0 || throw(ArgumentError("T_hysteresis must be >= 0 (got $T_hysteresis): the thaw threshold T_freeze + T_hysteresis may not lie below the freeze threshold"))
    (fs_factor > 0 && fs_omega > 0 && fs_blend >= 0) ||
        throw(ArgumentError("fs_factor and fs_omega must be > 0 and fs_blend >= 0 (got $fs_factor, $fs_omega, $fs_blend); fs_factor = fs_omega = 1 is the duct everywhere"))
    gap_opening_melt in (:full, :exclude_uniform) ||
        throw(ArgumentError("gap_opening_melt must be :full or :exclude_uniform (got :$gap_opening_melt)"))
    frictional_heat_abs in (:cell, :face) ||
        throw(ArgumentError("frictional_heat_abs must be :cell or :face (got :$frictional_heat_abs)"))
    held_slope_cap > 0 || throw(ArgumentError("held_slope_cap must be > 0 (got $held_slope_cap); Inf turns it off"))
    frictional_heat_margin in (:half, :full) ||
        throw(ArgumentError("frictional_heat_margin must be :half or :full (got :$frictional_heat_margin)"))

    n_F = F(n)
    n_exp = canonical_exponent(n_F)
    n_minus_1_exp = canonical_exponent(n_F - 1)
    inv_n_exp = canonical_exponent(1 / n_F)

    return ModelParameters(
        F(rho_w), F(rho_sw), F(z_sl), F(rho_i), F(g), F(nu), n_F, F(omega), F(L), F(br), F(lr), F(b_c), F(ct), F(cw), F(p_atm), F(b_min), F(b_max), F(N_min), F(N_max), F(e_v), F(T_freeze), F(T_hysteresis), F(fs_factor), F(fs_omega), F(held_slope_cap), F(fs_blend),
        mdot_includes_G, mdot_includes_frictional, mdot_includes_potential, mdot_includes_sensible, mdot_includes_qT, gap_opening_melt,
        frictional_heat_abs, frictional_heat_margin, limit_freeze_on, Bool(outflow_only_land), Bool(outflow_only_ocean), Bool(close_shut_gaps), Bool(melt_newton), Bool(smooth_water_cap), Bool(freeze_closed_patches), n_exp, n_minus_1_exp, inv_n_exp
    )

end

# =============================================================================
# Fast exponentiation for Glen's-flow-law-style exponents (n, n-1, 1/n, ...)
# =============================================================================
#
# `x^y` where `y::AbstractFloat` (even when y's *value* happens to be a whole
# number, e.g. `2.0`) always takes Julia's general floating-point-exponent
# path (conceptually `exp(y*log(x))`), which is markedly slower than the
# power-by-squaring path used for `x^y::Integer` -- and this can't be fixed
# by the compiler on its own, since `n` (ModelParameters' Glen's-law exponent)
# is a runtime value, not a literal, so Julia can't tell from its *type*
# alone (always some AbstractFloat) that its *value* happens to be integral.
#
# The fix is multiple dispatch on the exponent's type, decided ONCE -- not
# outside the hot per-cell loop/kernel only, but outside the whole time loop:
# ModelParameters' constructor above computes n_exp/n_minus_1_exp/inv_n_exp
# via canonical_exponent ONE time, when p is built, and stores each as its
# own field (typed NE1/NE2/NE3 -- Int or F, whichever canonical_exponent
# returned). Every `compute_xxx!` wrapper (compute_taub_x!, compute_b!, ...)
# then just reads e.g. `p.n_minus_1_exp` -- no `isinteger` check at all, not
# even once per call, since p.n never changes after construction:
#
#   pow(abs(N[i, j]), p.n_minus_1_exp)   # dispatches on the field's TYPE, decided at ModelParameters construction
#
# `canonical_exponent` converts a whole-valued Float (`3.0`) to a plain `Int`
# (`3`); `pow` then dispatches on that Int vs Float distinction. For the
# common case of an integer Glen's-law exponent (n=3 is standard), this
# means every `pow(abs(N), 2)` (n-1) inside the hot assembly/melt/creep
# kernels takes the fast integer path automatically, while a genuinely
# fractional `n` (e.g. 2.5) still works correctly, just without the
# speedup -- pow's fallback method is exactly `x^y` either way.
"""
$(TYPEDSIGNATURES)

Returns `n` converted to a plain `Int` if it has an exact integer value (e.g. `3.0 -> 3`),
otherwise returns `n` unchanged. See the module-level note above for why/how this is used.
"""
canonical_exponent(n::AbstractFloat) = isinteger(n) ? Int(n) : n
canonical_exponent(n::Integer) = n

"""
$(TYPEDSIGNATURES)

`x^n`, dispatching on `n`'s type: `n::Integer` takes Julia's fast power-by-squaring path;
`n::AbstractFloat` falls back to the general (much slower) floating-point-exponent path. Meant to
be called with an exponent that has already been through [`canonical_exponent`](@ref) -- see the
module-level note above.
"""
@inline pow(x, n::Integer) = x^n
@inline pow(x, n::AbstractFloat) = x^n