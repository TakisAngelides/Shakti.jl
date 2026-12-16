"""
$(TYPEDEF)

Which limits [`limit_head_step!`](@ref) puts on a head iterate, resolved from the simulation's sheet, gap coupling and
boundary faces ([`picard_guard`](@ref), `run.jl`), each from the kink of the head rows it protects:

- `active`: any limit at all, and the oscillation damping. On under [`UnfilledCavities`](@ref) or [`IceUplift`](@ref)
  (the regime boundaries), [`ConsistentGapCoupling`](@ref), outflow-only faces, and [`ImplicitUpwind`](@ref) (whose
  face flows reverse); off for SHAKTI's original filled sheet with [`ExplicitGapCoupling`](@ref) and averaged faces.
- `filled_cap`: the `|dN|` cap of a filled cell, under [`ConsistentGapCoupling`](@ref) (not with englacial storage on
  the filled sheet, see [`picard_guard`](@ref)).
- `outflow_land`, `outflow_ocean`: the stops at the head of an outflow-only face (`ModelParameters.outflow_only_land`,
  `outflow_only_ocean`).
- `blisters`: the oscillation damping of an uplift blister as a whole ([`limit_blister_steps!`](@ref)), under
  [`IceUplift`](@ref).

The regime stops need no flag: they apply wherever a cell has cavity (`stor`) or uplift (`stor_up`) storage.
`PicardGuard()` is inactive, the default of the solver loops when called outside a [`Simulation`](@ref).
"""
struct PicardGuard
    active::Bool
    filled_cap::Bool
    outflow_land::Bool
    outflow_ocean::Bool
    blisters::Bool
end
PicardGuard() = PicardGuard(false, false, false, false, false)

"""
$(TYPEDEF)

Work space of [`limit_blister_steps!`](@ref), held by the [`PicardSolver`](@ref): `grp` marks the cells of the uplift
blisters on the backend (1, else 0), `lab` numbers each cell's blister (0 outside), `cells` lists the cells of the
blisters (linear indices) one blister after the other, the `k`-th from `starts[k]` to `starts[k+1] - 1`, and `stack`
holds the search. `buf` keeps the host copies of the backend's fields (none on the CPU backends).
"""
struct BlisterWork{A <: AbstractArray}
    grp::A
    lab::Matrix{Int32}
    cells::Vector{Int}
    starts::Vector{Int}
    stack::Vector{Int}
    buf::Dict{Symbol, Array}
end
BlisterWork(h::AbstractArray) = BlisterWork(zero(h), zeros(Int32, size(h)), Int[], Int[], Int[], Dict{Symbol, Array}())

"""
$(TYPEDSIGNATURES)

Whether/how the raw Picard update to `state.h` is damped (or extrapolated) before the next
iteration -- multiple dispatch on the concrete subtype ([`NoHeadRelaxation`](@ref)/
[`UnderHeadRelaxation`](@ref)/[`AndersonHeadRelaxation`](@ref)) picks whether [`relax_h!`](@ref) is
a no-op, an under-relaxation blend with the previous iteration's head, or an Anderson-accelerated
extrapolation using several previous iterations' history.
"""
abstract type AbstractHeadRelaxation end

"""
$(TYPEDSIGNATURES)

No damping: each Picard iteration's raw linear-solve result is used as-is.
"""
struct NoHeadRelaxation <: AbstractHeadRelaxation end

"""
$(TYPEDSIGNATURES)

Under-relaxation: blends the new head with the previous iteration's head by `alpha` (see
[`relax_h!`](@ref)), trading slower convergence for extra stability on stiff problems.
"""
struct UnderHeadRelaxation{F <: AbstractFloat}  <: AbstractHeadRelaxation
    alpha::F
end

"""
$(TYPEDSIGNATURES)

No-op under [`NoHeadRelaxation`](@ref).
"""
relax_h!(::NoHeadRelaxation, state::State, h_prev) = state

"""
$(TYPEDSIGNATURES)

Blends `state.h` with `h_prev` by `hr.alpha`: `h = alpha*h + (1-alpha)*h_prev`. Applied before
anything downstream of `h` is recomputed, so the next iteration's coefficients are consistent
with the relaxed `h`. Alpha should be between 0 and 1 and usually taken closer to 0 than to 1.
"""
function relax_h!(hr::UnderHeadRelaxation, state::State, h_prev)
    alpha = hr.alpha
    @. state.h = alpha * state.h + (1 - alpha) * h_prev
    return state
end

"""
$(TYPEDSIGNATURES)

Anderson acceleration (depth `depth`, mixing/damping `beta`) of the Picard fixed-point map
`h -> solve_elliptic_linear_system!(...)`. Instead of blending the new head with just the
immediately preceding iterate (as [`UnderHeadRelaxation`](@ref) does, with a fixed weight), Anderson
acceleration keeps the last `depth` (iterate, residual) pairs and, each iteration, solves a small
(at most `depth`x`depth`) least-squares problem for the linear combination of past residuals that
comes closest to canceling the current one, then extrapolates the next iterate using those same
weights. This is the standard "Type-I" formulation (residual-difference least squares -- Walker &
Ni, SIAM J. Numer. Anal. 49(4), 1715-1735, 2011; Fang & Saad, Numer. Linear Algebra Appl. 16(3),
2009), reformulated in terms of increments (`ΔX`/`ΔF`) rather than the equivalent
constrained-weights form, since increments avoid needing to explicitly enforce `sum(alpha) = 1`.

`beta = 1` recovers "pure" Anderson extrapolation (no extra damping beyond what the least-squares
step itself provides); `beta < 1` mixes in some of [`UnderHeadRelaxation`](@ref)'s damping on top,
which may help stability on stiff problems at the cost of some acceleration.

Solves the least-squares problem via Julia's `\` on the tall `n x mk` matrix `ΔF` directly (a
Householder-QR-based solve, dispatched automatically for a non-square left-hand side), NOT the
earlier normal-equations formulation (`(ΔF'ΔF) \\ (ΔF'f_k)`) -- normal equations square `ΔF`'s
condition number, a real risk once consecutive residual differences become nearly collinear
(typically once the residual is already small), and were the most likely explanation for a
specific failure mode measured empirically: on the *synthetic* benchmark
(`beyond_solver_choice.tex`), depth 5-8 sometimes extrapolated in the wrong direction, needing
*more* total iterations than plain Picard, non-monotonically in depth. `gamma_clip` remains as a
cheap safety net even with the more robust QR solve (a genuinely rank-deficient/near-collinear
`ΔF` can still produce huge weights): whenever the solved weights blow up
(`maximum(abs, gamma) > gamma_clip`), the extrapolation is discarded and this one iteration falls
back to a plain beta-damped step instead of applying a wild, unreliable correction to `h`.

**Real-dataset caveat (important -- read before using this on anything beyond a quick
experiment):** on the real Drang Drung v2 dataset (`test/drangdrung/drangdrung_anderson_compare.jl`),
depth 3 (the setting that looked best on the synthetic benchmark) was a clear, consistent net
*loss* at every one of 30 real timesteps tested -- 46% more Picard iterations and ~2x more wall
time than plain Picard, not an occasional fluke. The synthetic benchmark's spatially-uniform
coefficients (flat slope, constant viscosity/friction) apparently make it an easier fixed-point
map to extrapolate than a real, spatially-heterogeneous problem (real ice thickness/friction/mesh
geometry) is. **Do not assume the synthetic-benchmark depth=3 result transfers to a real
simulation without checking on that specific dataset first** -- this relaxation scheme is
currently NOT recommended for production use on real data, opt-in-only, kept for further
experimentation (e.g. once a scenario is found where it does help, or if this QR-based solve
changes the picture where the normal-equations version didn't -- re-validate this claim itself
when testing that).

History is reset once per Picard loop (see `reset_relaxation!`/[`Picard_loop!`](@ref)):
different timesteps solve a different fixed-point map (the Newton-linearization point and boundary
data both change), so carrying history across timesteps would extrapolate against a stale map.
"""
mutable struct AndersonHeadRelaxation{F <: AbstractFloat, M <: AbstractMatrix{F}, V <: AbstractVector{F}} <: AbstractHeadRelaxation
    depth::Int
    beta::F
    gamma_clip::F # discard the extrapolation and fall back to a plain step if maximum(abs, gamma) exceeds this
    Xhist::M   # n x (depth+1): past x_k (pre-relaxation iterates), oldest first, newest in the last column
    Fhist::M   # n x (depth+1): past f_k = g(x_k) - x_k, same column convention as Xhist
    dX::M      # n x depth workspace: consecutive columns of Xhist, differenced
    dF::M      # n x depth workspace: consecutive columns of Fhist, differenced
    gamma::V   # depth workspace, the solved least-squares weights
    fk::V      # n workspace for the current residual g(x_k) - x_k
    count::Int # how many valid raw (x, f) columns are currently held, 0..depth+1
end

"""
$(TYPEDSIGNATURES)

Builds an [`AndersonHeadRelaxation`](@ref) for grid `g`. Defaults: `depth=3`, `beta=1.0` (the
best-performing setting found on the *synthetic* benchmark used in `beyond_solver_choice.tex` --
18.5% fewer Picard iterations there, but note the real-dataset caveat in
[`AndersonHeadRelaxation`](@ref)'s own docstring before assuming this transfers). `gamma_clip`
(default `10.0`) bounds the fallback-triggering threshold described there.
"""
function AndersonHeadRelaxation(g::Grid{F}; depth::Int = 3, beta = 1.0, gamma_clip = 10.0) where F
    n = g.nx * g.ny
    Xhist = @zeros(n, depth + 1)
    Fhist = @zeros(n, depth + 1)
    dX    = @zeros(n, depth)
    dF    = @zeros(n, depth)
    gamma = zeros(F, depth)
    fk    = @zeros(n)
    return AndersonHeadRelaxation(depth, F(beta), F(gamma_clip), Xhist, Fhist, dX, dF, gamma, fk, 0)
end

"""
$(TYPEDSIGNATURES)

No-op for relaxation schemes with no history to reset (everything except
[`AndersonHeadRelaxation`](@ref)).
"""
reset_relaxation!(::AbstractHeadRelaxation) = nothing

"""
$(TYPEDSIGNATURES)

Clears [`AndersonHeadRelaxation`](@ref)'s history -- called once at the start of every
[`Picard_loop!`](@ref) (i.e. once per timestep), since a new timestep means a new fixed-point map
and old (iterate, residual) pairs are no longer valid extrapolation data for it.
"""
reset_relaxation!(hr::AndersonHeadRelaxation) = (hr.count = 0; nothing)

"""
$(TYPEDSIGNATURES)

Anderson-accelerated update: see [`AndersonHeadRelaxation`](@ref) for the derivation. `state.h`
holds `g(x_k)` (the raw, just-solved Picard update) on entry; `h_prev` is `x_k`.
"""
function relax_h!(hr::AndersonHeadRelaxation, state::State, h_prev)

    depth = hr.depth
    hvec = vec(state.h)    # g(x_k) on entry (read below into hr.fk); reused in place as the write-target
                            # for the new iterate further down, since it's a reshape (no copy) of state.h --
                            # writing through hvec IS writing into state.h, just with a flat (n,) shape that
                            # matches hprev_v/hr.fk/dX/dF for broadcasting and mul!.
    hprev_v = vec(h_prev)  # x_k

    @. hr.fk = hvec - hprev_v # f_k = g(x_k) - x_k, computed before hvec (aliasing state.h) is overwritten below

    # Shift history one column left (drop the oldest), append (x_k, f_k) as the newest column.
    @views hr.Xhist[:, 1:depth] .= hr.Xhist[:, 2:depth+1]
    @views hr.Fhist[:, 1:depth] .= hr.Fhist[:, 2:depth+1]
    hr.Xhist[:, depth+1] .= hprev_v
    hr.Fhist[:, depth+1] .= hr.fk
    hr.count = min(hr.count + 1, depth + 1)

    mk = min(hr.count - 1, depth) # usable DIFFERENCE columns (need >= 2 raw columns for 1 difference)

    if mk <= 0
        # First iteration of this Picard loop: no history yet, fall back to a plain beta-damped Picard step.
        @. hvec = hprev_v + hr.beta * hr.fk
        return state
    end

    lo = depth + 1 - mk # first raw column index among the mk+1 most recent ones
    @views begin
        X = hr.Xhist[:, lo:depth+1]
        F = hr.Fhist[:, lo:depth+1]
        dX = hr.dX[:, 1:mk]
        dF = hr.dF[:, 1:mk]
        for j in 1:mk
            @. dX[:, j] = X[:, j+1] - X[:, j]
            @. dF[:, j] = F[:, j+1] - F[:, j]
        end

        gamma = hr.gamma[1:mk]
        gamma .= dF \ hr.fk # QR-based least-squares solve (Julia's \ on a tall n x mk matrix
                             # dispatches to a Householder-QR least-squares solve automatically) --
                             # replaces the earlier normal-equations ((ΔF'ΔF) \ (ΔF'f_k)) approach,
                             # which squared ΔF's condition number and was the likely cause of
                             # depth>=5 sometimes extrapolating in the wrong direction (see below).

        if maximum(abs, gamma) > hr.gamma_clip
            # Even the more robust QR solve can still misbehave on a genuinely rank-deficient/
            # near-collinear ΔF -- discard the extrapolation rather than risk moving h in the
            # wrong direction; fall back to a plain beta-damped step for just this one iteration.
            @. hvec = hprev_v + hr.beta * hr.fk
            return state
        end

        @. hvec = hprev_v + hr.beta * hr.fk
        mul!(hvec, dX, gamma, -1.0, 1.0)
        mul!(hvec, dF, gamma, -hr.beta, 1.0)
    end

    return state
end

"""
$(TYPEDSIGNATURES)

Largest head change the linear solve itself asked for in the last iteration -- what the Picard
convergence test must measure. `delta_h` is the change actually applied, i.e. after
[`relax_h!`](@ref) and the stall damping `ω` of [`Picard_loop!`](@ref): under
[`UnderHeadRelaxation`](@ref) that is `alpha * ω` times the raw update, so testing it against `tol`
would stop `1/(alpha ω)` times too early (and, since a damped iteration contracts slowly, further
still from the fixed point). [`AndersonHeadRelaxation`](@ref) keeps the raw residual
`g(x_k) - x_k` itself (`hr.fk`, taken before the stall damping), so `ω` does not enter.
"""
raw_update_max(::AbstractHeadRelaxation, delta_h, ω) = mapreduce(abs, max, delta_h; init = zero(eltype(delta_h))) / ω
raw_update_max(hr::UnderHeadRelaxation, delta_h, ω) = mapreduce(abs, max, delta_h; init = zero(eltype(delta_h))) / (hr.alpha * ω)
raw_update_max(hr::AndersonHeadRelaxation, delta_h, ω) = mapreduce(abs, max, hr.fk; init = zero(eltype(delta_h)))

"""
$(TYPEDEF)

Work space of the secant slope of the blend's Newton term ([`PicardSolver`](@ref)'s `blend_secant`), on the x and y
faces: the gradient `gref` of each face at the converged head of the last step, the gradient `gp` of the iterate before
and the latch `rev` (1 once the face's gradient has grown or changed sign within the step, else 0).
"""
struct BlendSecantWork{A <: AbstractArray}
    grefx::A
    grefy::A
    gpx::A
    gpy::A
    revx::A
    revy::A
end
BlendSecantWork(g::Grid) = BlendSecantWork(initialize_xface_field(g), initialize_yface_field(g), initialize_xface_field(g),
                                           initialize_yface_field(g), initialize_xface_field(g), initialize_yface_field(g))

"""
$(TYPEDEF)

The melt of the last converged step ([`PicardSolver`](@ref)'s `first_melt_converged`): `mdot`, `melt_open` and the heat
terms `Q_b`, `Q_diss` and `Q_sens`, with `valid` set once a step has converged.
"""
mutable struct ConvergedMelt{A <: AbstractArray}
    mdot::A
    melt_open::A
    Q_b::A
    Q_diss::A
    Q_sens::A
    valid::Bool
end
ConvergedMelt(g::Grid) = ConvergedMelt(initialize_center_field(g), initialize_center_field(g), initialize_center_field(g),
                                       initialize_center_field(g), initialize_center_field(g), false)

"""
$(TYPEDSIGNATURES)

Drives the Picard iteration used to solve the nonlinear equation for hydraulic head, elliptic for `p.e_v = 0` and
parabolic (englacial storage, Sommers et al. 2018 Eq. 13) otherwise: holds the linear solver (`ls`), optional head
relaxation (`hr`), iteration/tolerance settings, the scratch fields (`h_prev`, `delta_h`) the convergence check needs,
and the head at the start of the step (`h_old`), which a rejected step returns to. Build one with the
keyword-free constructor below; `converged`/`last_iter` are updated in place by
[`Picard_loop!`](@ref) each time it's called. It is a mutable struct to be able to change the
iter and converged fields, but also gives the flexibility to be changing the linear solver along the
simulation if desired.
"""
mutable struct PicardSolver{F <: AbstractFloat, LS <: AbstractLinearSolver, HR <: AbstractHeadRelaxation, A <: AbstractArray}
    iters::Int # how many Picard iterations to do for a Picard loop
    tol::F # tolerance for stopping the Picard loop
    ls::LS # linear solver
    converged::Bool # whether the Picard loop converged
    last_iter::Int # at which iteration the Picard loop stopped at any given time step
    hr::HR # head relaxation
    h_prev::A     # previous-iteration head, for the Picard convergence check and under-relaxation
    h_old::A      # head at the start of the time step, held for all its iterations: what a rejected step (retry_step!) returns to
    delta_h::A    # change in head between iterations, for the Picard convergence check
    check_every::Int # convergence check forces a GPU->CPU sync (the reduction result has to reach the host for the `if`); only check every this many iterations rather than every one, trading a few possible extra (cheap, async) Picard iterations for fewer syncs -- see below
    atol::F # absolute tolerance on max|delta_h| [m]: > 0 replaces the relative check (head_converged), 0 = off (the default)
    bw::BlisterWork{A} # the blisters of the current iterate, for limit_blister_steps! (ice_uplift.jl)
    secant::Union{Nothing, BlendSecantWork{A}} # blend_secant: the secant slope of the blend's Newton term, nothing when off
    first_melt::Union{Nothing, ConvergedMelt{A}} # first_melt_converged: the melt of the last converged step, nothing when off
end

# Measured (both Threads and Metal, 32x32) check_every=1 having equal-or-lower
# total Picard iterations AND lower wall time than check_every=3 or 10: checking
# every iteration lets Picard stop as soon as it's actually converged, instead of
# running up to check_every-1 extra iterations past convergence before noticing.
# On Threads there's no sync to amortize in the first place, so this isn't a
# surprise; on Metal the sync-avoidance benefit check_every was designed for
# didn't show up either, at least not at this (small) grid size -- a larger grid,
# where each iteration does enough real work to make the sync proportionally
# cheaper, might tip this the other way.
"""
$(TYPEDSIGNATURES)

Convergence test of the Picard loops on the largest head update `dh_max` [m]: relative to the largest overburden head
`ho_max = max(p_o)/(rho_w g)`, `dh_max / (ho_max + eps) < tol`, or, when `atol > 0`, absolute, `dh_max < atol`. The bed
is fixed within a step, so a head update is a change of the water pressure, `dh = dp_w/(rho_w g)`, and the relative test
reads `max|dp_w| / max(p_o) < tol`, a change of `N/p_o`. It does not depend on the vertical datum, unlike a test relative
to the largest head itself, which contains the bed elevation (about 4.5 km on Drang Drung, so `tol = 1e-6` allowed
about 4 mm of head there, against below 1 mm for the same ice at sea level). `atol` sets the test in metres of head,
which in a free-surface or uplifted cell is metres of water thickness.
"""
@inline head_converged(dh_max, ho_max, tol, atol) = atol > 0 ? dh_max < atol : dh_max / (ho_max + eps(typeof(ho_max))) < tol

"""
Default value of [`PicardSolver`](@ref)'s `check_every`: `1` (check convergence every
iteration).
"""
const DEFAULT_CHECK_EVERY = 1

"""
$(TYPEDSIGNATURES)

Builds a [`PicardSolver`](@ref) with up to `iters` iterations, relative tolerance `tol`, linear
solver `ls`, on grid `g`. `alpha` (in `(0, 1]`) enables [`UnderHeadRelaxation`](@ref) if given,
otherwise [`NoHeadRelaxation`](@ref) is used. `atol > 0` [m] replaces the relative check by
`max|delta_h| < atol` (see `head_converged`).

Two options cut the iterations around uplift blisters under [`ImplicitUpwind`](@ref) without moving the converged
solution (both on by default):

- `blend_secant = true` scales the Newton term of the blend on a face whose gradient shrinks towards that of the last
  converged step by the secant of the flux through zero flow ([`blend_secant_scale!`](@ref)). On the rim of a blister
  the flux grows as the cube of the gradient near zero flow, and the full Newton term then shrinks the gradient by only
  about 2/3 per iteration.
- `first_melt_converged = true` starts each step with the melt of the step before rather than the melt at the
  extrapolated head, whose fluxes inside a blister can be far off ([`restore_converged_melt!`](@ref)).
"""
function PicardSolver(iters, tol, ls::AbstractLinearSolver, g::Grid; alpha = nothing, check_every::Int = DEFAULT_CHECK_EVERY, atol = 0,
                      blend_secant::Bool = true, first_melt_converged::Bool = true)

    if alpha === nothing
        hr = NoHeadRelaxation()
    else
        hr = UnderHeadRelaxation(floattype(alpha))
    end

    h_prev  = initialize_center_field(g)
    h_old   = initialize_center_field(g)
    delta_h = initialize_center_field(g)

    return PicardSolver(iters, floattype(tol), ls, false, 0, hr, h_prev, h_old, delta_h, check_every, floattype(atol), BlisterWork(h_prev),
                        blend_secant ? BlendSecantWork(g) : nothing, first_melt_converged ? ConvergedMelt(g) : nothing)
end

"""
$(TYPEDSIGNATURES)

The same with the defaults, up to `iters = 500` iterations a step and relative tolerance `tol = 1e-6`, the values of the
examples on real glaciers. `PicardSolver(LUDirectSolver(grid), grid)` is the solver of the default sheet on the CPU.
"""
PicardSolver(ls::AbstractLinearSolver, g::Grid; iters::Integer = 500, tol = 1e-6, kw...) = PicardSolver(iters, tol, ls, g; kw...)

"""
$(TYPEDSIGNATURES)

Solves the nonlinear elliptic equation for hydraulic head at the current timestep via Picard
iteration ([`Picard_loop!`](@ref)), updating `state` and `ps` (`ps.converged`/`ps.last_iter`) in
place.

# Notes

`state`/`grid`/`p`/`mt` are taken as separate arguments (rather than a bundled `sim::Simulation`)
so this file doesn't need `Simulation` to already be defined -- it can be included, and
`PicardSolver`'s struct fully written, before `simulation.jl`, letting `PicardHeadScheme{PS}`
(`simulation.jl`) use a proper `PS <: PicardSolver` bound instead of leaving `PS` unbounded. The `mt`
(a [`MeltTerms`](@ref)) chooses which terms of Eq. 7 in https://doi.org/10.1017/jog.2023.39 to include
in the melt rate -- e.g. its `Sensible` flag is the last term, accounting for changes in the
pressure-melting-point temperature with changes in the water pressure at the bed. The `kfs` that stands for K face scheme determines how to calculate the
transmissivity on a grid cell face given the two cell center values, with choices such as arithmetic or harmonic mean.
The `sl` sliding law determines which sliding law to use to calculate the basal shear stress tau_b. The choices can be
regularized Coulomb law, linear law, or prescribed by the user. The `ds` keyword (an
[`AbstractDiffusionScheme`](@ref), `linear_solver.jl`; [`NoDiffusion`](@ref) by default) chooses whether the
channel-wall diffusion coefficient `D` is refreshed every Picard iteration ([`WithDiffusion`](@ref) recomputes it
from the current `q`/`∇h`/`∇P_w`; `NoDiffusion` skips it entirely).
"""
function elliptic_solver!(ps::PicardSolver, state::State, grid::Grid, p::ModelParameters, mt::MeltTerms, kfs::AbstractKFaceScheme, sl::AbstractSlidingLaw; cnc::AbstractCellNClamping = NoCellNClamping(), ds::AbstractDiffusionScheme = NoDiffusion(), gc::AbstractGapCoupling = ExplicitGapCoupling(), dt = 0, h_old_set::Bool = false, wdt = 0, wtol = WATER_TOL, guard::PicardGuard = PicardGuard())
    Picard_loop!(ps, state, grid, p, mt, kfs, sl; cnc, ds, gc, dt, h_old_set, wdt, wtol, guard)
end

# Stall damping of the Picard loops: when the largest head update has not fallen below STALL_DROP times its smallest
# value so far for STALL_ITERS checks, the iteration is cycling (at a kink of the head rows that the per-cell limits of
# limit_head_step! do not catch, e.g. a block of filled cells whose heads move together), and the step factor halves,
# down to MIN_STALL_FACTOR. A converging iteration never triggers it, unless it shrinks by less than 10 % in 20 checks.
# The drop keeps a cycle whose smallest update creeps down from passing as progress: on Helheim at 250 m, a cycle of
# ten iterations over three cells set a new smallest update each time round, 0.1 % lower, and ran to the iteration cap.
const STALL_ITERS = 20
const STALL_DROP = 0.9
const MIN_STALL_FACTOR = 1 / 8
function stall_damping(ω, best, since, dh)
    dh < STALL_DROP * best && return ω, dh, 0
    since + 1 < STALL_ITERS && return ω, best, since + 1
    return max(ω / 2, MIN_STALL_FACTOR), dh, 0
end

"""
$(TYPEDSIGNATURES)

Second convergence test of [`Picard_loop!`](@ref), on the water instead of the head: every `GROUNDED` cell's end-of-step
water thickness from its head row ([`compute_b_w_iterate!`](@ref)'s, with the current melt rate) must match the water its fluxes and sources
leave it, `W + dt (mdot/rho_w + ieb - div q)` (`W` the water at the start of the step) less the change of its englacial water
(`p.e_v > 0`, from `s.b_e`) ([`update_water_budget!`](@ref)), or to `atol` metres of water when `atol > 0`. Relative, the
residual is measured against the cell's own terms (its water then and before, and `dt` times its sources), to `tol` but
no less than `wtol` (`WATER_TOL` = 1e-3; 0 under [`FilledCavities`](@ref), see `water_test_tol` in `run.jl`), and passes as well within 100 eps of the sum of the magnitudes of all its terms, its face
fluxes as well (the scale of the balance's round-off). An unfilled or uplifted cell's row takes its water from a difference
of heads, `G + (h - zb)` or `G + (h - h_o)`, which resolves it only to the round-off of the head, so such a cell also passes within
100 eps of `|h| + |zb|` (1e-10 m at 2 km). Without it a cell that had frozen dry (1e-20 m of water, a row at 1e-16 m) kept a
relative residual of 1 whatever the head, and the step ran to the iteration cap (Antarctica at 16 km). The face fluxes are left out of the scale on purpose: a cell the water
flows through carries many times its own input, and on a free-surface layer (`fs_factor = 4`, `fs_omega = 2`,
millimetres of water) a head 1e-5 m off upstream changed the flux of a face by 1 % and the cell's water by a third of its
input, at 0.6 % of the throughflow. `strict = false` is the earlier test, against all the cell's terms to `tol` but no less
than `WATER_TOL_FLOOR` = 1e-2: [`Picard_loop!`](@ref) falls back to it after `WATER_STRICT_CHECKS` iterations whose head
had converged. `wdt` is the time step, 0 to skip the test: it applies
where the head rows conserve exactly `b_w` ([`ImplicitUpwind`](@ref), [`ConsistentGapCoupling`](@ref),
[`UnfilledCavities`](@ref), see `water_check_dt` in `run.jl`). The head test alone passes wherever a limit of
[`limit_head_step!`](@ref) stops the iterate, since the head then hardly moves, although the rows are not solved
there: on a thin-ice slab (1-day steps) such steps created and destroyed up to 100 times the melt (code guide, pitfalls).
Neither test depends on the vertical datum, the water test beyond that round-off. Both tests also ask that no
`GROUNDED` cell's budget fall below `-WATER_DRY_TOL` = 1e-6 m, water the floor `W >= 0` of [`update_water_budget!`](@ref)
would create: a nearly dry cell that passes `atol` with a negative budget (Greenland 2 km, 1e-4 m under `atol = 1e-3`)
otherwise created water no unconverged step accounted for.
"""
# The water test asks for no less than WATER_TOL of the cell's own terms. The fallback asks for no less than WATER_TOL_FLOOR
# of all its terms: the iterates it must reject are off by 0.1 to 1 (a stop of limit_head_step!), while a solved step
# levels off at 1e-9 on a thin-ice slab and, on Helheim (500 m, dt = 1 day), at up to 1e-3 in a cell next to an uplift
# blister (the budget keeps that in W); the fallback lets such a cell through after
# WATER_STRICT_CHECKS iterations.
const WATER_TOL = 1e-3
const WATER_TOL_FLOOR = 1e-2
const WATER_STRICT_CHECKS = 10
const WATER_DRY_TOL = 1e-6
function water_converged(ps::PicardSolver, s::State, g::Grid, p::ModelParameters, gc::AbstractGapCoupling, wdt; strict::Bool = true, wtol = WATER_TOL)
    wdt > 0 || return true
    T = eltype(ps.delta_h)
    rtol = T(max(ps.tol, strict ? wtol : WATER_TOL_FLOOR))
    guard = ps.atol > 0 ? -one(T) : strict ? 100 * eps(T) / rtol : one(T)
    hguard = 100 * eps(T) / rtol
    @parallel water_budget_residual_kernel!(ps.delta_h, guard, hguard, s.mask, s.W, s.q_x, s.q_y, s.mdot, s.melt_open, s.ieb, g.dx, g.dy, floattype(wdt), p.rho_w, s.b, s.h, s.zb, s.po, s.N,
                                            s.stor, s.stor_up, p.b_min, p.b_max, p.g, gc, s.beta, s.abs_ub, s.A_visc, p.rho_i, p.n_minus_1_exp, s.bump, s.b_next, s.b_e, p.e_v)
    r_max = mapreduce(abs, max, ps.delta_h; init = zero(eltype(ps.delta_h)))
    (ps.atol > 0 ? r_max < ps.atol : r_max < max(rtol, 100 * eps(T))) || return false
    @parallel water_deficit_kernel!(ps.delta_h, s.mask, s.W, s.q_x, s.q_y, s.mdot, s.ieb, g.dx, g.dy, floattype(wdt), p.rho_w, s.h, s.b_e, s.zb, s.po, s.stor, s.stor_up, p.e_v, p.g)
    return maximum(ps.delta_h) < T(WATER_DRY_TOL)
end

# The secant slope of the blend's Newton term (PicardSolver's blend_secant). On a blended ImplicitUpwind face below
# grad_blend the flux grows as |dphi|^3 where K_thin << K_up (the rim of an uplift blister), so a face that must carry
# almost no flow seeks a near-triple root, where Newton's tangent K0 + Jg shrinks the gradient by only about 2/3 per
# iteration. The secant through the origin, K0 (the modified Newton step for a root of multiplicity (K0 + Jg)/K0), is
# exact there. While a face's gradient shrinks towards that of the converged head of the last step, its Newton term is
# scaled by (rho + rho^2)/2, rho = |dphi_ref|/|dphi| (the exact secant of a pure cubic between dphi and dphi_ref,
# relative to the tangent), 0 if the reference flows the other way; once its gradient grows or changes sign within the
# step, the full Newton term. Jg cancels at the converged head (add_blend_newton!), so the converged solution does not
# change.
@inline secant_rev(gk, gp, rev, first) = (rev > 0 || (!first && gk != 0 && (sign(gk) != sign(gp) || abs(gk) > abs(gp)))) ? one(gk) : zero(gk)
@inline function secant_theta(gk, gr, rev)
    (rev > 0 || gk == 0) && return one(gk)
    rho = sign(gr) == sign(gk) ? min(one(gk), abs(gr) / abs(gk)) : zero(gk)
    return (rho + rho * rho) / 2
end
@parallel_indices (ix, iy) function blend_secant_kernel!(Jg_x, Jg_y, dhdx, dhdy, grefx, grefy, gpx, gpy, revx, revy, h, h_old, inv_dx, inv_dy, first, setref)
    nx, ny = size(h, 1), size(h, 2)
    if ix <= size(Jg_x, 1) && iy <= size(Jg_x, 2)
        gk = dhdx[ix, iy]
        if setref # the face's gradient at the converged head of the last step: the guess's, less the guess's change across the face
            gr = gk
            1 < ix <= nx && (gr -= ((h[ix, iy] - h_old[ix, iy]) - (h[ix-1, iy] - h_old[ix-1, iy])) * inv_dx)
            grefx[ix, iy] = gr
            revx[ix, iy] = zero(gk)
        end
        r = secant_rev(gk, gpx[ix, iy], revx[ix, iy], first)
        revx[ix, iy] = r
        Jg_x[ix, iy] *= secant_theta(gk, grefx[ix, iy], r)
        gpx[ix, iy] = gk
    end
    if ix <= size(Jg_y, 1) && iy <= size(Jg_y, 2)
        gk = dhdy[ix, iy]
        if setref
            gr = gk
            1 < iy <= ny && (gr -= ((h[ix, iy] - h_old[ix, iy]) - (h[ix, iy-1] - h_old[ix, iy-1])) * inv_dy)
            grefy[ix, iy] = gr
            revy[ix, iy] = zero(gk)
        end
        r = secant_rev(gk, gpy[ix, iy], revy[ix, iy], first)
        revy[ix, iy] = r
        Jg_y[ix, iy] *= secant_theta(gk, grefy[ix, iy], r)
        gpy[ix, iy] = gk
    end
    return
end

"""
$(TYPEDSIGNATURES)

Scales the Newton terms of the blend, `s.Jg_x` and `s.Jg_y`, by the secant factor of each face (`blend_secant` of the
[`PicardSolver`](@ref)), from the work space `w`. `first = true` at the start of a step, where `setref = true` also
stores each face's gradient at the converged head `h_old` of the last step and clears the latches. A no-op where the
Newton terms are zero (any face scheme but [`ImplicitUpwind`](@ref)).
"""
blend_secant_scale!(w::BlendSecantWork, s::State, g::Grid, h_old, first::Bool, setref::Bool = false) =
    (@parallel (1:size(s.h, 1) + 1, 1:size(s.h, 2) + 1) blend_secant_kernel!(s.Jg_x, s.Jg_y, s.dhdx, s.dhdy, w.grefx, w.grefy, w.gpx, w.gpy, w.revx, w.revy, s.h, h_old, 1 / g.dx, 1 / g.dy, first, setref); nothing)

"""
$(TYPEDSIGNATURES)

Stores the melt of a converged step in `w` (`first_melt_converged` of the [`PicardSolver`](@ref)).
"""
function save_converged_melt!(w::ConvergedMelt, s::State)
    copyto!(w.mdot, s.mdot); copyto!(w.melt_open, s.melt_open); copyto!(w.Q_b, s.Q_b); copyto!(w.Q_diss, s.Q_diss); copyto!(w.Q_sens, s.Q_sens)
    w.valid = true
    return nothing
end

"""
$(TYPEDSIGNATURES)

Puts the melt of the last converged step into `s` for the first iterate of a step (`first_melt_converged` of the
[`PicardSolver`](@ref)), once one has converged. The refresh at the extrapolated head of a step evaluates the melt
from the fluxes of that guess. Inside an uplift blister the transmissivity is so large that a head error of microns
gives fluxes, and through `q . grad(p_b)` on a sloping bed a sensible heat, tens of W/m^2 off. The first solve then
moves the whole blister and the next one moves it back. The melt is recomputed after every solve, so the converged
solution does not change, and the start-of-step melt of the transmissivity (`State.melt_open0`) is untouched.
"""
function restore_converged_melt!(w::ConvergedMelt, s::State)
    w.valid || return nothing
    copyto!(s.mdot, w.mdot); copyto!(s.melt_open, w.melt_open); copyto!(s.Q_b, w.Q_b); copyto!(s.Q_diss, w.Q_diss); copyto!(s.Q_sens, w.Q_sens)
    return nothing
end

"""
$(TYPEDSIGNATURES)

Repeatedly calls [`Picard_iteration!`](@ref) (up to `ps.iters` times), checking convergence every
`ps.check_every` iterations via a relative max-norm on the head update
(`max|delta_h| / (max(p_o)/(rho_w g) + eps) < ps.tol`, or `max|delta_h| < ps.atol` when `ps.atol > 0`, see
`head_converged`), and sets `ps.converged`/`ps.last_iter` accordingly. With `p.e_v > 0` the rows store englacial water
over the time step `dt` (required then) from the englacial water at the start of the step, `state.b_e`. Unless
`h_old_set` says the caller stored the start of the step before replacing `state.h` by an initial guess ([`step!`](@ref)
does, and keeps `b_e` from the last step), the loop starts it here: `ps.h_old = state.h` and `state.b_e` the englacial
water at that head ([`store_englacial_water!`](@ref)), and solves SUHMO's gap at that head ([`solve_gap_iterate!`](@ref));
under `step!` the refresh of `prepare_head_solve!` has solved it already.
"""
function Picard_loop!(ps::PicardSolver, state::State, grid::Grid, p::ModelParameters, mt::MeltTerms, kfs::AbstractKFaceScheme, sl::AbstractSlidingLaw; cnc::AbstractCellNClamping = NoCellNClamping(), ds::AbstractDiffusionScheme = NoDiffusion(), gc::AbstractGapCoupling = ExplicitGapCoupling(), dt = 0, h_old_set::Bool = false, wdt = 0, wtol = WATER_TOL, guard::PicardGuard = PicardGuard())

    s = state
    p.e_v > 0 && !(dt > 0) && error("Picard_loop!: p.e_v > 0 needs the time step dt > 0 of its englacial storage")
    h_old_set || (copyto!(ps.h_old, s.h); store_englacial_water!(s, p))

    # Initialize PicardSolver state
    ps.converged = false
    ps.last_iter = 0
    reset_relaxation!(ps.hr) # no-op except for AndersonHeadRelaxation, whose history is only valid within one timestep's fixed-point map
    ω, best, since = 1.0, Inf, 0 # stall damping: the step factor, the smallest update so far and the iterations since it
    wmiss = 0 # iterations whose head converged but whose water did not (water_converged)

    h_old_set || solve_gap_iterate!(gc, ds, s, grid, p) # the gap the first head rows store, unless step! has solved it (refresh_head_dependents! keeps it current after each solve)

    iter, limit = 0, ps.iters
    ps.secant === nothing || blend_secant_scale!(ps.secant, s, grid, ps.h_old, true, true) # blend_secant: each face's reference gradient, and the first rows' Newton terms
    ps.first_melt === nothing || !h_old_set || restore_converged_melt!(ps.first_melt, s) # first_melt_converged: the first rows with the melt of the last converged step
    @inbounds while iter < limit # start the Picard loop
        iter += 1

        # Store previous head for convergence check
        @. ps.h_prev = s.h

        blisters = guard.active && guard.blisters && iter <= BLISTER_ITERS # the blisters damped as a whole (limit_blister_steps!, ice_uplift.jl)
        guard.active && guard.blisters && iter == BLISTER_ITERS + 1 && fill!(s.dh_it, 0) # then each cell, started afresh as at the start of a step
        Picard_iteration!(ps.ls, ps.hr, state, grid, p, mt, kfs, sl, ps.h_prev; cnc, ds, gc, ω, guard, dt, be_old = s.b_e, bw = blisters ? ps.bw : nothing) # run one linear solve to update h and the relevant fields

        @. ps.delta_h = s.h - ps.h_prev
        ps.secant === nothing || blend_secant_scale!(ps.secant, s, grid, ps.h_old, false) # blend_secant: the Newton terms of the next rows

        if iter % ps.check_every == 0 || iter == limit
            # The convergence check uses the maximum difference between h and h_prev normalized by the largest overburden head to compare to the tolerance and stop the Picard loop if reached
            # Two separate single-array mapreduce calls, NOT one fused two-array mapreduce(f, op, A, B) as this used to be: mapreduce over a SINGLE array is Julia's genuinely non-allocating
            # streaming reduction, but the two-array form silently falls back to map+collect(zip(...)) internally, materializing a full temporary array of (delta_h, h) tuples every single
            # call -- confirmed via Profile.Allocs to allocate ~1.3MB/call at a ~200x400 grid, pure waste since check_every=1's own comment already establishes there's no GPU sync to
            # amortize on the Threads backend. NOT the cause of a separate, much larger long-run memory leak also found on this workload (traced instead to a Julia SparseArrays/CHOLMOD
            # ldiv! bug, JuliaSparse/SparseArrays.jl#726, unrelated to this call) -- this fix reduces allocation/GC pressure, nothing more.
            delta_h_max = raw_update_max(ps.hr, ps.delta_h, ω) # the UNrelaxed, undamped update, see raw_update_max
            ω, best, since = stall_damping(ω, best, since, delta_h_max)
            ho_max = mapreduce(abs, max, s.po; init = zero(eltype(s.po))) / (p.rho_w * p.g) # the largest overburden head above the bed, datum-free (head_converged)
            if head_converged(delta_h_max, ho_max, ps.tol, ps.atol)
                water_converged(ps, s, grid, p, gc, wdt; strict = wmiss < WATER_STRICT_CHECKS, wtol) || (wmiss += 1; continue) # the head stands still but a row is not solved: a stop of limit_head_step!, or a flux off by more than the head test sees
                ps.converged = true
                ps.last_iter = iter
                ps.first_melt === nothing || save_converged_melt!(ps.first_melt, s) # first_melt_converged: the first rows of the next step
                return
            end
        end

    end

    ps.last_iter = iter
    return

end

"""
$(TYPEDSIGNATURES)

Refreshes every state field that depends on the just-solved `h` (`pw`, `N`, `q`/`Re`, `taub`,
`mdot`, `K`, and -- under [`WithDiffusion`](@ref) -- `D`) -- the tail shared by one elliptic Picard
iteration ([`Picard_iteration!`](@ref)), once it has updated `h` by its linear solve. The water thickness `b` is left untouched here in either case until we step out of the
head solve entirely and update `b` following Eq. 2 of
https://gmd.copernicus.org/articles/11/2955/2018/.
"""
function refresh_head_dependents!(s::State, g::Grid, p::ModelParameters, mt::MeltTerms, kfs::AbstractKFaceScheme, sl::AbstractSlidingLaw; cnc::AbstractCellNClamping = NoCellNClamping(), ds::AbstractDiffusionScheme = NoDiffusion(), gc::AbstractGapCoupling = ExplicitGapCoupling())

    (p.outflow_only_land || p.outflow_only_ocean) && compute_face_masks!(s, p.outflow_only_land, p.outflow_only_ocean) # close LAND/OCEAN faces that would feed the ice, from the new head
    compute_dhdxy!(s, g) # updates gradient of h in both x and y directions in one kernel to reduce the number of kernels

    compute_pw!(s, p) # update water pressure
    compute_dpwdxy!(s, g, p) # update the bed-pressure gradient in both x and y in one kernel, feeds the sensible-heat term (via compute_mdot! below)
    compute_N!(s, p, cnc) # update effective pressure (ice overburden pressure - pw)
    kfs isa ImplicitUpwind && solve_gap_iterate!(gc, ds, s, g, p; melt = s.melt_open0) # ConsistentGapCoupling under WithDiffusion: SUHMO's gap at the new N, with the start-of-step melt, for the transmissivity (compute_b_w_iterate!); no-op otherwise

    compute_face_flux!(s, p, kfs, gc; g = g) # face transmissivity K_x/K_y, flux q and Reynolds number Re on faces, lag-free and in one kernel -- K_x/K_y are exactly what the next linear solve assembles, so the solve and every flux diagnostic see the same flux (water_flux.jl)
    compute_Re!(s) # update the Reynold's number based on the Re_x and Re_y doing an average over the four faces of a grid cell

    compute_taub_xy!(s, p, sl) # update the basal shear stress based on the sliding law `sl` chosen

    compute_mdot!(s, p, mt) # update the melt rate, including/excluding each term per `mt`

    compute_cell_K!(s, p) # cell-centred transmissivity (diagnostic; the solve reads the face values K_x/K_y set above)

    compute_D!(s, p, mt, ds) # update the channel-wall diffusion coefficient (no-op under NoDiffusion)

    solve_gap_iterate!(gc, ds, s, g, p) # ConsistentGapCoupling under WithDiffusion: SUHMO's gap at the new N, melt and D, for the next head rows; no-op otherwise

    return s

end

"""
$(TYPEDSIGNATURES)

One Picard iteration: solves the linearized system for a new `h` ([`solve_elliptic_linear_system!`](@ref), with the
englacial storage over `dt` from the start-of-step englacial water `be_old` when `p.e_v > 0`),
optionally relaxes it ([`relax_h!`](@ref)), limits it ([`limit_head_step!`](@ref), or [`limit_blister_steps!`](@ref)
with the work space `bw` of the [`PicardSolver`](@ref)), then refreshes every field that depends on the new `h`
via [`refresh_head_dependents!`](@ref) so the next iteration's linearization is consistent.
"""
function Picard_iteration!(ls::AbstractLinearSolver, hr::AbstractHeadRelaxation, s::State, g::Grid, p::ModelParameters, mt::MeltTerms, kfs::AbstractKFaceScheme, sl::AbstractSlidingLaw, h_prev; cnc::AbstractCellNClamping = NoCellNClamping(), ds::AbstractDiffusionScheme = NoDiffusion(), gc::AbstractGapCoupling = ExplicitGapCoupling(), ω = 1, guard::PicardGuard = PicardGuard(), dt = 0, be_old = s.b_e, bw::Union{Nothing, BlisterWork} = nothing)

    solve_elliptic_linear_system!(ls, s, g, p, kfs, ds, gc, dt, be_old) # update the h field, including the -div(D*grad(b)) source term under WithDiffusion (ExplicitGapCoupling) and the englacial storage over dt from be_old (p.e_v > 0)
    relax_h!(hr, s, h_prev) # update the h field again according to the relaxation parameter, damp the raw Picard update before anything downstream of h is recomputed, so the next iteration's coefficients are consistent with the relaxed h
    ω < 1 && (@. s.h = h_prev + ω * (s.h - h_prev)) # stall damping of Picard_loop!, 1 unless the iteration stopped making progress; before the limits, so that a stop at a regime boundary stays exact
    if bw === nothing
        limit_head_step!(guard, s, h_prev, p) # the filled |dN| cap, regime and outflow stops, oscillation damping, as the guard says (unfilled_cavities.jl)
    else
        limit_blister_steps!(bw, guard, s, g, h_prev, p, dt) # the same, with each uplift blister damped as a whole (ice_uplift.jl)
    end

    refresh_head_dependents!(s, g, p, mt, kfs, sl; cnc, ds, gc)

end

