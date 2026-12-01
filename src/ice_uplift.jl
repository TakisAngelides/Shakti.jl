# =============================================================================
# Ice uplift (water pressure capped at the overburden)
# =============================================================================
# Without it Shakti lets the water pressure exceed the ice overburden (N < 0, N_min = -Inf by default):
# creep then turns into opening at a rate proportional to the gap, which no steady state balances, and a
# coupled ice model receives negative effective pressure. In reality the ice is lifted off the bed
# (hydraulic jacking) once p_w reaches p_o, and extra water is stored in the lifted space at p_w = p_o
# (Schoof, Hewitt & Werder 2012, Part 1, region Omega^f; Wells et al. 2026, GlaDS-2, Eq. 4 upper branch,
# with the ice treated as hydrostatic and static, so p_o does not change with the uplift).
#
# This is the mirror of the unfilled cavities (unfilled_cavities.jl) at the other bound. With the
# overburden head h_o = zb + p_o/(rho_w g), a GROUNDED cell whose head rises above h_o has
#     p_w = p_o, N = 0 (no creep closure; the gap opens only by sliding and melt),
#     uplift layer W - b = h - h_o [m of water], stored with coefficient 1/dt,
# so its water balance (W_new - W_old)/dt + div(q) = mdot/rho_w + ieb, with W (State.W) the water per bed area,
# gives the head row
#     div(q) + h/dt = mdot/rho_w + ieb - rate_up - (b_old - W_old)/dt + h_o/dt,
#     rate_up = mdot/rho_i + beta*|u_b| (db/dt at N = 0).
# At h = h_o it equals the filled row (which then has N = 0 too), so the cell lifts off continuously.
# The filled and unfilled rows get the source (W_old - b_old)/dt: water lifted last step is released first.
# The row is chosen from the previous Picard iterate (h > h_o), as for the unfilled row; its diagonal 1/dt
# replaces the creep derivative, which vanishes at N = 0. The flux through an uplifted cell uses the water
# layer W for its transmissivity, and its head h = h_o + (W - b) already contains the thickness of
# the lifted water (with SheetTopPotential the potential is h + b, GlaDS-2 Eq. 7 exactly).
#
# State.stor_up = 1/dt marks cells where uplift is allowed (GROUNDED under IceUplift, 0 otherwise: the
# legacy rows, bit for bit). The uplift layer is the water above the gap, W - b, in a cell whose head is above h_o
# (uplift_layer, gap_height.jl): W is set from the head after the solve (water_from_head!) and, with unfilled
# cavities, from the water budget (update_water_budget!, unfilled_cavities.jl).

"""
$(TYPEDSIGNATURES)

Whether the ice may be lifted off the bed when the water pressure reaches the overburden -- multiple
dispatch on the concrete subtype ([`NoUplift`](@ref)/[`IceUplift`](@ref)), chosen once by the caller of
`Simulation` (keyword `uplift`), same idiom as [`AbstractCavityFilling`](@ref).
"""
abstract type AbstractIceUplift end

"""
$(TYPEDSIGNATURES)

No upper bound on the water pressure (`N < 0` allowed, as in SHAKTI's original equations).
"""
struct NoUplift <: AbstractIceUplift end

"""
$(TYPEDSIGNATURES)

The water pressure is capped at the overburden: above it the ice is lifted and the extra water is stored
in an uplift layer at `p_w = p_o`, `N = 0`. See this file's header. The default of [`Simulation`](@ref).
"""
struct IceUplift <: AbstractIceUplift end

@parallel_indices (ix, iy) function set_uplift_storage_kernel!(stor_up, mask, inv_dt)
    if ix <= size(stor_up, 1) && iy <= size(stor_up, 2)
        stor_up[ix, iy] = (mask[ix, iy] == GROUNDED) * inv_dt
    end
    return
end

"""
$(TYPEDSIGNATURES)

Marks, via `s.stor_up = 1/dt` on `GROUNDED` cells, where the ice may be lifted this step. Under [`NoUplift`](@ref) it
zeroes `s.stor_up`, selecting the legacy rows (the kernels read it whatever the option, see
[`set_cavity_storage!`](@ref)).
"""
set_uplift_storage!(s::State, dt, ::NoUplift) = (fill!(s.stor_up, zero(eltype(s.stor_up))); s)
set_uplift_storage!(s::State, dt, ::IceUplift) = (@parallel set_uplift_storage_kernel!(s.stor_up, s.mask, inv(dt)); s)

# Damping of the uplift blisters as a whole (limit_blister_steps!). An uplift blister is a set of cells whose transmissivity
# is so large that their heads differ by 1e-9 to 1e-7 m, while the sources and the pressure of the surrounding sheet move the
# blister's head by 1e-6 to 1e-5 m per iteration. The per-cell oscillation damping (limit_head_step!) then halves the steps of
# some of its cells and not of others, and the cut, 100 times the head differences inside the blister, sends a new flux through
# it that the next iteration reverses. Damped as a whole, the blister keeps its head differences and the damping only acts on
# its common oscillation.

"""
Faces with `K dt / dx^2` above this join their two cells into one blister in [`limit_blister_steps!`](@ref): their head
difference relaxes within the step.
"""
const BLISTER_LINK = 1.0

"""
Iterations of a step in which [`Picard_loop!`](@ref) damps the uplift blisters as a whole ([`limit_blister_steps!`](@ref)).
After them each cell is damped on its own again, from a zero previous step, so that a step whose blisters keep cycling still
converges as it did without the blister damping.
"""
const BLISTER_ITERS = 20

# Host copy of a backend field (the field itself on the CPU backends), and back.
host_buffer(bw::BlisterWork, key::Symbol, x::Array) = x
host_buffer(bw::BlisterWork, key::Symbol, x::AbstractArray) = get!(() -> Array(x), bw.buf, key)::Array{eltype(x), ndims(x)}
host!(bw::BlisterWork, key::Symbol, x::AbstractArray) = (hb = host_buffer(bw, key, x); hb === x || copyto!(hb, x); hb)
device!(x::AbstractArray, hb::Array) = (hb === x || copyto!(x, hb); x)

"""
$(TYPEDSIGNATURES)

Numbers the uplift blisters of the previous iterate `hp` in `bw` and returns how many there are. A blister grows from the
uplifted cells (`GROUNDED`, uplift allowed, `hp` above the overburden head `zb + po/(rho_w g)`) across the faces between two
uplifted cells and across the faces between two `GROUNDED` cells with `K dt/dx^2 >` [`BLISTER_LINK`](@ref) (`cx = dt/dx^2`,
`cy = dt/dy^2`, the transmissivities `K_x`, `K_y` of the last solve). Blisters of a single cell are left out.
"""
function label_blisters!(bw::BlisterWork, hp, zb, po, stor_up, mask, K_x, K_y, rg, cx, cy)
    lab, cells, starts, stack = bw.lab, bw.cells, bw.starts, bw.stack
    nx, ny = size(hp, 1), size(hp, 2)
    fill!(lab, 0); empty!(cells); empty!(starts); empty!(stack)
    up(i) = mask[i] == GROUNDED && stor_up[i] > 0 && hp[i] > zb[i] + po[i] / rg
    ng = 0
    @inbounds for i0 in eachindex(hp)
        (lab[i0] == 0 && up(i0)) || continue
        ng += 1; lab[i0] = ng; push!(starts, length(cells) + 1); push!(stack, i0)
        while !isempty(stack)
            i = pop!(stack); push!(cells, i)
            ix, iy = (i - 1) % nx + 1, (i - 1) ÷ nx + 1
            ui = up(i)
            for (inside, j, k) in ((ix > 1, i - 1, cx * K_x[ix, iy]), (ix < nx, i + 1, cx * K_x[ix + 1, iy]), # the four faces (K_x: nx + 1 by ny)
                                   (iy > 1, i - nx, cy * K_y[ix, iy]), (iy < ny, i + nx, cy * K_y[ix, iy + 1]))
                (inside && lab[j] == 0 && mask[j] == GROUNDED && (ui && up(j) || k > BLISTER_LINK)) || continue
                lab[j] = ng; push!(stack, j)
            end
        end
        if length(cells) == starts[end] # a single cell: damped on its own
            lab[i0] = 0; pop!(cells); pop!(starts); ng -= 1
        end
    end
    push!(starts, length(cells) + 1)
    return ng
end

# Each blister (cells[starts[k]:starts[k+1]-1]) takes the steps h - hp the regime stops left to its cells, scaled as one: a step
# that reverses the blister's last step dl (negative dot product) and is longer than half of it (L2 over the blister) is cut
# to half its length. dl then holds the new steps.
function damp_blisters!(h, dl, hp, cells, starts)
    @inbounds for k in 1:length(starts) - 1
        dd = n2 = l2 = zero(eltype(h))
        for j in starts[k]:starts[k + 1] - 1
            i = cells[j]; d = h[i] - hp[i]
            dd += d * dl[i]; n2 += d * d; l2 += dl[i] * dl[i]
        end
        mu = dd < 0 && n2 > l2 / 4 ? sqrt(l2 / (4 * n2)) : one(dd)
        for j in starts[k]:starts[k + 1] - 1
            i = cells[j]
            h[i] = hp[i] + mu * (h[i] - hp[i]); dl[i] = h[i] - hp[i]
        end
    end
    return h
end

"""
$(TYPEDSIGNATURES)

[`limit_head_step!`](@ref) with each uplift blister ([`label_blisters!`](@ref)) damped as a whole: its cells take the
regime and outflow stops cell by cell, and the oscillation damping then scales the blister's step as one vector, cut to half
the length of its last step when it reverses it. The per-cell damping cuts the steps of some cells of a blister and not of
others, by up to 100 times the head differences that carry its flux, and the next iteration reverses the flux this sends
through the blister. The converged head is the same, since a converged step is zero either way. Called by
[`Picard_loop!`](@ref) in the first [`BLISTER_ITERS`](@ref) iterations of a step under [`IceUplift`](@ref)
(`guard.blisters`). On Helheim at 250 m and `dt` = 30 min it cut the iterations per step over a year from 19.7 to 10.5 and
the run time from 75 to 42 min, with the same water budget and `N` (to 4e-4 of its largest value on any day). Together with
the Newton term of the [`ImplicitUpwind`](@ref) blend ([`blend_newton`](@ref)) the year took 4.4 iterations per step and
15 min, with `N` the same to 1.2e-3 of its largest value on any day.
"""
function limit_blister_steps!(bw::BlisterWork, guard::PicardGuard, s::State, g::Grid, h_prev, p::ModelParameters, dt)
    rg = p.rho_w * p.g
    cx, cy = dt > 0 ? (dt / g.dx^2, dt / g.dy^2) : (zero(rg), zero(rg))
    hp = host!(bw, :hp, h_prev)
    ng = label_blisters!(bw, hp, host!(bw, :zb, s.zb), host!(bw, :po, s.po), host!(bw, :stor_up, s.stor_up), host!(bw, :mask, s.mask),
                         host!(bw, :K_x, s.K_x), host!(bw, :K_y, s.K_y), rg, cx, cy)
    ng == 0 && return limit_head_step!(guard, s, h_prev, p)
    gh = host_buffer(bw, :grp, bw.grp)
    gh .= bw.lab .!= 0
    device!(bw.grp, gh)
    limit_head_step!(guard, s, h_prev, p; grp = bw.grp)
    h, dl = host!(bw, :h, s.h), host!(bw, :dh_it, s.dh_it)
    damp_blisters!(h, dl, hp, bw.cells, bw.starts)
    device!(s.h, h); device!(s.dh_it, dl)
    return s
end
