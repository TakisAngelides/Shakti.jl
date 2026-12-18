# Known hydraulic head at a Dirichlet (OCEAN/LAND) cell -- shared by that
# cell's own row (h_j = g_j) and by any GROUNDED neighbour that needs to fold
# g_j into its rhs instead of coupling to it in the matrix (see the symmetric
# elimination comment in update_SALS_elliptic_kernel!/update_MFLS_elliptic_kernel!).
"""
$(TYPEDSIGNATURES)

Known hydraulic head at a Dirichlet (`OCEAN`/`LAND`) cell -- shared by that cell's own row
(`h_j = g_j`) and by any `GROUNDED` neighbour that needs to fold `g_j` into its rhs instead of
coupling to it in the matrix (see the symmetric-elimination note on `update_SALS_elliptic!`/
[`update_MFLS_elliptic!`](@ref)).
"""
@inline function dirichlet_head(m, zb_ij, p_atm, rho_w, rho_sw, z_sl, ggrav)
    if m == OCEAN
        # Hydrostatic ocean pressure at the bed: zb is elevation (positive up) and
        # z_sl the sea level in the same datum, so a marine bed at zb < z_sl sits
        # at depth z_sl - zb below sea level. pw = p_atm + rho_sw*g*(z_sl - zb)
        # = p_atm - rho_sw*g*(zb - z_sl), using rho_sw (seawater) rather than
        # rho_w (subglacial water) since this is the ocean's own hydrostatic
        # pressure, not the drainage system's. min(zb - z_sl, 0) clamps to p_atm
        # if this OCEAN-masked cell's bed happens to be above sea level, instead
        # of producing a sub-atmospheric pressure. z_sl = 0 gives zb - 0 = zb. The kernels pass the
        # cell's own sea level, s.z_sl[ix, iy] (State.z_sl)
        # exactly, so the default is bit-identical to the sea-level datum.
        pw_bc = p_atm - rho_sw * ggrav * min(zb_ij - z_sl, zero(zb_ij))
        return pw_bc / (rho_w * ggrav) + zb_ij # h = (pw / (rho_w * g)) + zb -- head is always defined w.r.t. rho_w, the drainage system's own water density
    else # m == LAND: pw = p_atm -> h = p_atm/(rho_w*g) + zb
        return p_atm / (rho_w * ggrav) + zb_ij
    end
end

"""
$(TYPEDSIGNATURES)

How the linearized elliptic equation for `h` (one per Picard iteration) is solved -- multiple
dispatch on the concrete subtype picks a direct ([`AbstractDirectSolver`](@ref)) or iterative
([`AbstractIterativeSolver`](@ref)) method, via [`solve_elliptic_linear_system!`](@ref).
"""
abstract type AbstractLinearSolver end

"""
$(TYPEDSIGNATURES)

A direct linear solver: [`CholeskyDirectSolver`](@ref), [`LUDirectSolver`](@ref) or `CUDSSDirectSolver`.
"""
abstract type AbstractDirectSolver <: AbstractLinearSolver end

"""
$(TYPEDSIGNATURES)

An iterative linear solver: [`CGIterativeSolver`](@ref).
"""
abstract type AbstractIterativeSolver <: AbstractLinearSolver end

"""
$(TYPEDSIGNATURES)

Whether `b`'s evolution includes the new channel-wall diffusion term (`∇·(D∇b)`, Felden et al.
2023 -- SUHMO -- Eqs. 9-11, https://doi.org/10.5194/gmd-16-407-2023) -- multiple dispatch on the
concrete subtype ([`NoDiffusion`](@ref)/[`WithDiffusion`](@ref)) picks whether the diffusion
coefficient `D` (`s.D_x`/`s.D_y`, `melt_rate.jl`'s `compute_D!`) is refreshed every Picard
iteration and whether `b`'s own timestep update solves the coupled diffusion system at all, same
"dispatch on a type decided once outside the hot loop" idiom as [`AbstractOpenBySlidingScheme`](@ref)/
[`AbstractCreepLengthScheme`](@ref) (`gap_height.jl`). Defined here (not in `gap_height.jl`, where
those two live) because [`WithDiffusion`](@ref) bundles its own [`AbstractLinearSolver`](@ref) --
`b`'s own diffusion operator needs a second, independent linear solve alongside `h`'s (different
sparsity coefficients: `1` plus face diffusivities vs. `h`'s Newton-linearized creep-closure
reaction term), not a shared one -- and this file (`linear_solver.jl`) is included well before
`elliptic_solver.jl`, whose `refresh_head_dependents!`/`Picard_iteration!` need
`AbstractDiffusionScheme` in scope to type-annotate `ds`.
"""
abstract type AbstractDiffusionScheme end

"""
$(TYPEDSIGNATURES)

Today's behavior: `b`'s evolution has no diffusion term, `D` is never computed (its call is
skipped entirely, not just multiplied by a zero prefactor, same "not just multiplied by zero"
idiom as [`NoOpenBySliding`](@ref)).
"""
struct NoDiffusion <: AbstractDiffusionScheme end

"""
$(TYPEDSIGNATURES)

Includes the channel-wall diffusion term in `b`'s evolution (and the matching `-∇·(D∇b)` source
term in `h`'s RHS): `D` is refreshed every Picard iteration from the current
`q`/`∇h`/`∇P_w` (Eq. 10), and `b`'s own timestep update ([`compute_b!`](@ref)) solves the resulting
coupled linear system using `ls` -- a *second*, independent [`AbstractLinearSolver`](@ref) instance
from whatever solves `h` (`CholeskyDirectSolver`/`CGIterativeSolver`, same types, just built on
`b`'s own operator).

`D_min` (m^2/s, default `0`) floors `D` on every face between two `GROUNDED` cells. SUHMO's own code floors it at
`5e-6` (`Dcoeff = max(b*melt/rho, 5.0e-6)` in its Fortran kernel, not stated in the paper), so a wall spreads by about
`sqrt(D_min*t)` even where the water melts nothing: 5 m in 62 days.
`D_faces = true` evaluates `D` on each face as SUHMO does, the mean gap of the two cells times the mean of their heats, instead
of the mean of the cells' own `D`.
"""
struct WithDiffusion{LS <: AbstractLinearSolver} <: AbstractDiffusionScheme
    ls::LS
    D_min::Float64
    D_faces::Bool
end
WithDiffusion(ls::AbstractLinearSolver; D_min = 0.0, D_faces = false) = WithDiffusion(ls, Float64(D_min), Bool(D_faces))

"""
$(TYPEDSIGNATURES)

How the assembled linear system is represented -- multiple dispatch on the concrete subtype picks
between an explicit sparse matrix ([`SparseAssembledLinearSystem`](@ref), CPU-only, needed by
[`CholeskyDirectSolver`](@ref)) and a matrix-free stencil representation
([`MatrixFreeLinearSystem`](@ref), GPU-capable).
"""
abstract type AbstractLinearSystem end

"""
$(TYPEDSIGNATURES)

The linear system as an explicit sparse matrix `M` (5-point stencil) and dense `rhs`, plus index
arrays (`idxP`/`idxE`/`idxW`/`idxN`/`idxS`) mapping each grid cell to where its diagonal/neighbour
coefficients live in `M.nzval` -- built once (the sparsity pattern never changes across Picard
iterations/timesteps) so `update_SALS_elliptic!` only ever rewrites values, not structure. CPU-only
(`SparseArrays`/CHOLMOD have no GPU path); see [`MatrixFreeLinearSystem`](@ref) for the
GPU-capable alternative.
"""
struct SparseAssembledLinearSystem{F <: AbstractFloat} <: AbstractLinearSystem
    M::SparseMatrixCSC{F, Int}
    rhs::Vector{F}
    idxP::Matrix{Int}
    idxE::Matrix{Int}
    idxW::Matrix{Int}
    idxN::Matrix{Int}
    idxS::Matrix{Int}
end

"""
$(TYPEDSIGNATURES)

The linear system as per-cell stencil coefficients (`aP`/`aE`/`aW`/`aN`/`aS`, one value per grid
cell each) with no sparse matrix ever materialized -- the matvec (`stencil_matvec_kernel!`
via `StencilOperator`) applies the stencil directly. GPU-capable (every array lands on the
active backend, see the constructor below); the alternative to
[`SparseAssembledLinearSystem`](@ref) for backends without a sparse-direct-solver path.
"""
struct MatrixFreeLinearSystem{F <: AbstractFloat, A <: AbstractMatrix{F}, V <: AbstractVector{F}} <: AbstractLinearSystem
    aP::A # diagonal coefficient, one per grid cell
    aE::A # east-neighbor coupling (stored positive; the matvec applies the minus sign)
    aW::A # west-neighbor coupling
    aN::A # north-neighbor coupling
    aS::A # south-neighbor coupling
    rhs::V # flat nx*ny rather than nx, ny, so it can be handed to Krylov.jl directly like SparseAssembledLinearSystem's rhs
end

"""
$(TYPEDSIGNATURES)

Builds an empty (all-zero) [`MatrixFreeLinearSystem`](@ref) on grid `g`, with every array
allocated on `g`'s active backend.
"""
function MatrixFreeLinearSystem(g::Grid{F}) where F

    # @zeros/initialize_center_field (not plain zeros/Array) so these land on
    # the active backend (Threads -> Array, Metal -> MtlArray), matching
    # State's fields -- this is what actually makes "matrix-free" GPU-capable:
    # everything the assembly/matvec kernels touch lives on the same device.
    aP = initialize_center_field(g)
    aE = initialize_center_field(g)
    aW = initialize_center_field(g)
    aN = initialize_center_field(g)
    aS = initialize_center_field(g)
    rhs = @zeros(g.nx * g.ny)

    return MatrixFreeLinearSystem(aP, aE, aW, aN, aS, rhs)

end

"""
$(TYPEDSIGNATURES)

Direct solve via sparse Cholesky factorization (`SparseArrays`/CHOLMOD) of the assembled
[`SparseAssembledLinearSystem`](@ref) -- the fastest CPU solver at every grid size benchmarked so far
(`CUDSSDirectSolver` is faster on a GPU). Refactorizes in place each solve, reusing the symbolic
factorization since the sparsity pattern never changes.
"""
struct CholeskyDirectSolver{FACT, SALS <: SparseAssembledLinearSystem, V <: AbstractVector} <: AbstractDirectSolver
    sals::SALS # holds sparse matrix non-zero values, rhs vector, and indices of where the non-zero values of the matrix are
    fact::FACT # going to hold the decomposition factorization of cholesky
    h_vec::V # buffer the `\`-solve result is copied into (vectorized hydraulic head) before reshaping into s.h
end

"""
$(TYPEDSIGNATURES)

Builds a [`SparseAssembledLinearSystem`](@ref) on grid `g`: a 5-point-stencil sparse matrix `M`
(placeholder zero off-diagonal values, filled in properly by `update_SALS_elliptic!` each solve)
and the index arrays needed to address into `M.nzval` by grid coordinate.
"""
function SparseAssembledLinearSystem(g::Grid{F}) where F

    # Create a sparse matrix M representing the 5-point stencil for the 2D Laplacian operator on a grid of size nx by ny. The matrix is constructed in a way that each grid point corresponds to a row in the matrix, and the non-zero entries correspond to the neighboring points (north, south, east, west) and the point itself (center).
    I, J, V = Int[], Int[], F[]

    # Loop over each grid point (i, j) to fill the sparse matrix M with the appropriate coefficients for the 5-point stencil. The diagonal entry corresponds to the center point, and the off-diagonal entries correspond to the neighboring points. The values are set to zero for the neighbors, and a placeholder value of one is used for the diagonal to ensure that the matrix is non-singular for LU factorization.
    for j in 1:g.ny
        @inbounds for i in 1:g.nx

            row = i + (j - 1) * g.nx # this mapping from i, j to the linear index of the sparse matrix determines why we write row-1, row-g.nx, etc here below

            push!(I, row); push!(J, row); push!(V, one(F)) # diagonal - placeholder value 'one' to get a nonsingular factorization
            i > 1  && (push!(I, row); push!(J, row - 1);  push!(V, zero(F)))  # west
            i < g.nx && (push!(I, row); push!(J, row + 1);  push!(V, zero(F)))  # east
            j > 1  && (push!(I, row); push!(J, row - g.nx); push!(V, zero(F)))  # south
            j < g.ny && (push!(I, row); push!(J, row + g.nx); push!(V, zero(F)))  # north

        end
    end

    # Create the sparse matrix M. The sparse matrix is constructed using the row indices (I), column indices (J), and values (V) collected in the previous loop. The right-hand side vector (rhs) is initialized to zeros, and index arrays (idxP, idxE, idxW, idxN, idxS) are created to map grid points to their corresponding indices in the sparse matrix representation.
    M = sparse(I, J, V, g.nx * g.ny, g.nx * g.ny)
    rhs = zeros(F, g.nx * g.ny)

    # Create index arrays to map grid points to their corresponding indices in the sparse matrix representation. These arrays will be used later to efficiently access the values in the sparse matrix based on the grid coordinates. The idx_map dictionary is used to store the mapping from (row, col) pairs to their corresponding index in the sparse matrix representation. The loop iterates over each grid point and fills the index arrays with the appropriate indices for the center point (idxP) and its neighboring points (idxE, idxW, idxN, idxS).
    idxP = zeros(Int, g.nx, g.ny)
    idxE = zeros(Int, g.nx, g.ny)
    idxW = zeros(Int, g.nx, g.ny)
    idxN = zeros(Int, g.nx, g.ny)
    idxS = zeros(Int, g.nx, g.ny)

    # Create a mapping from (row, col) pairs to their corresponding index in the sparse matrix representation. This mapping allows for quick access to the indices of non-zero entries in the sparse matrix based on their (row, col) coordinates. The idx_map dictionary is used to store this mapping, where the key is a tuple (rows[k], col) representing the (row, col) pair, and the value is k, which is the index in the sparse matrix representation where this non-zero entry is stored. The loop iterates over each column of the sparse matrix and fills the idx_map dictionary with the appropriate mappings for all non-zero entries.
    idx_map = Dict{Tuple{Int, Int}, Int}()
    rows = rowvals(M) # rowvals(M) returns the row indices of the non-zero entries in the sparse matrix M, in the same order as they appear in the nzval array (the array of non-zero values). This is used to map the (row, col) pairs to their corresponding index in the sparse matrix representation.
    for col in 1:g.nx*g.ny
        @inbounds for k in nzrange(M, col) # nzrange(M, col) returns the range of indices in the rowvals and nzval arrays that correspond to the non-zero entries in column col of the sparse matrix M
            idx_map[(rows[k], col)] = k # This line creates a mapping from the (row, col) pair to the index k in the sparse matrix representation. The key is a tuple (rows[k], col), where rows[k] gives the row index of the non-zero entry, and col is the current column being processed. The value is k, which is the index in the sparse matrix representation where this non-zero entry is stored. This mapping allows for quick access to the indices of non-zero entries in the sparse matrix based on their (row, col) coordinates.
        end
    end

    # Fill the index arrays with the appropriate indices for the center point (idxP) and its neighboring points (idxE, idxW, idxN, idxS). The loop iterates over each grid point (i, j) and uses the idx_map dictionary to look up the corresponding indices in the sparse matrix representation. The idxP array stores the index of the center point, while the idxE, idxW, idxN, and idxS arrays store the indices of the east, west, north, and south neighbors, respectively. The conditional checks ensure that only valid neighbor indices are assigned (i.e., not going out of bounds of the grid).
    for j in 1:g.ny
        @inbounds for i in 1:g.nx
            row = i + (j - 1) * g.nx
            idxP[i, j] = idx_map[(row, row)]
            i > 1  && (idxW[i, j] = idx_map[(row, row - 1)]) # where the (i, j)'s west neighbor's value is stored in the sparse matrix
            i < g.nx && (idxE[i, j] = idx_map[(row, row + 1)])
            j > 1  && (idxS[i, j] = idx_map[(row, row - g.nx)])
            j < g.ny && (idxN[i, j] = idx_map[(row, row + g.nx)])
        end
    end

    return SparseAssembledLinearSystem{F}(M, rhs, idxP, idxE, idxW, idxN, idxS)

end

"""
$(TYPEDSIGNATURES)

Builds a [`CholeskyDirectSolver`](@ref) on grid `g`. CPU (`"Threads"` backend) only -- errors at
construction time (rather than deeper in the solve) under any other backend.

`ordering` picks the fill-reducing permutation used for the ONE-TIME initial factorization (every
subsequent solve reuses it via `cholesky!`, since the sparsity pattern never changes -- see
[`solve_elliptic_linear_system!`](@ref)): `:amd` (default) lets CHOLMOD pick its own ordering;
`:metis` computes an explicit METIS nested-dissection permutation instead (`Metis.jl`). Correctness
is confirmed identical to `:amd` (a permutation cannot change the mathematical solution, only
factorization internals -- verified directly, not just assumed).

**Performance is NOT a universal win -- highly grid-dependent, verified on two very different
cases:**
- On large, regular synthetic grids (256x256, 1024x1024; `beyond_solver_choice.tex`):
  `:metis` cuts fill-in ~37% and one-shot factorize time 19-27%, at the cost of a one-time
  multi-second permutation computation (worth it once amortized over a real multi-timestep run's
  many subsequent `cholesky!` calls, not worth it for a single one-shot solve).
- On the real Drang Drung v2 dataset (102x200, an order of magnitude smaller and with a
  real, irregular grounded/ocean/basin mask rather than a uniform rectangle;
  `test/drangdrung/drangdrung_metis_compare.jl`): `:metis` was a clear net LOSS over a real
  30-timestep run -- **2x slower overall**, not faster, despite the identical correct answer.
  METIS's nested-dissection advantage is asymptotic and tied to grid regularity; neither holds as
  cleanly at this smaller, irregular scale.

**Do not enable `:metis` by default or without checking on the specific grid size/shape you
actually care about first** -- it is opt-in for exactly this reason, kept for the case where a
future run's grid is large and regular enough to match the synthetic benchmark's regime, not as a
general recommendation.
"""
function CholeskyDirectSolver(g::Grid{F}; ordering::Symbol = :amd) where F

    # Fail here, at construction time, rather than let a GPU-resident array reach it deeper in the solve
    backend != "Threads" && error("CholeskyDirectSolver is CPU-only (SparseArrays/CHOLMOD has no GPU path); choose an iterative solver under the $backend backend.")
    ordering in (:amd, :metis) || error("Unknown ordering: $ordering (use :amd or :metis)")

    sals = SparseAssembledLinearSystem(g)
    # Symmetric(...) tells CHOLMOD to read only one triangle -- valid now that
    # sals.M is exactly symmetric (Dirichlet neighbours are eliminated
    # symmetrically, see update_SALS_elliptic_kernel!) under every K-face scheme but ImplicitUpwind (refused
    # by Simulation). It is positive definite when every connected group of GROUNDED cells (faces with K > 0)
    # has a positive diagonal excess somewhere: an open OCEAN/LAND face, englacial storage, an unfilled or
    # uplifted cell, or a nonzero gap slope gd. The creep slope is not strictly positive: it is 0 at N = 0
    # and where the clamped gap update is flat in N. Otherwise M is singular and CHOLMOD throws.
    fact = if ordering == :metis
        # Metis.permutation returns (perm, iperm) as Int32 vectors regardless of F's index type;
        # cholesky's perm keyword needs a concrete Vector{<:Integer} matching M's own Ti, hence the
        # explicit Vector{Int} conversion (SparseAssembledLinearSystem always uses Int for indices).
        perm, _ = Metis.permutation(sals.M)
        cholesky(Symmetric(sals.M); perm = Vector{Int}(perm))
    else
        cholesky(Symmetric(sals.M)) # CHOLMOD is SuiteSparse's sparse Cholesky factorization library, exposed in Julia through SparseArrays/LinearAlgebra's cholesky function. In linear_solver.jl, cholesky(Symmetric(sals.M)) calls into CHOLMOD to factorize the sparse SPD matrix from the assembled linear system
    end
    h_vec = zeros(F, g.nx * g.ny)

    return CholeskyDirectSolver(sals, fact, h_vec)

end

"""
$(TYPEDSIGNATURES)

Direct solve via sparse LU factorization of the assembled [`SparseAssembledLinearSystem`](@ref): the
[`CholeskyDirectSolver`](@ref) counterpart for a matrix that is not symmetric, which the head rows assemble under
[`ImplicitUpwind`](@ref) (the Newton terms of the face fluxes' dependence on their donor's water thickness couple
each face to one side only). Refactorizes in place each solve, reusing the symbolic analysis since the sparsity
pattern never changes. CPU-only, like [`CholeskyDirectSolver`](@ref).

Two LU libraries do the factorization. KLU (KLU.jl) refactorizes into the storage of its last factorization and so
allocates nothing per solve. It keeps the pivot sequence of its last full factorization, and pivots afresh when
the reciprocal condition estimate (`KLU.rcond`, the ratio of the smallest to the largest pivot) falls below
`KLU_RCOND_DROP` times its value at that factorization, or when a kept pivot is zero. UMFPACK (`SparseArrays`)
pivots afresh each time and allocates its factors anew, about 0.5 MiB per factorization at 600 cells. On a
five-point matrix KLU refactorizes faster up to about ten thousand cells (six times faster at 600, 1.25 times at
10 000) and UMFPACK faster beyond, where its dense blocks pay off (1.6 times at 40 000).

With `lagged = true` it does not refactorize every solve: it solves with GMRES (Krylov.jl), preconditioned by
the last factorization it made, and refactorizes only when GMRES has not reached `rtol` within `itmax`
iterations. Between Picard iterations, and between quiet time steps, the matrix changes little, so the old
factors are a near-exact preconditioner and GMRES converges in a few iterations, each a triangular solve
and a matrix-vector product, at well under the cost of the numeric factorization. At a regime change
GMRES stalls, the solver refactorizes, and that solve costs `itmax` wasted iterations more than a direct one.
The result agrees with the direct solve to about `rtol` relative to the right-hand side, not bit for bit.
"""
struct LUDirectSolver{FACT, SALS <: SparseAssembledLinearSystem, V <: AbstractVector, WS, F} <: AbstractDirectSolver
    sals::SALS # sparse matrix (both triangles stored), rhs and index maps, as for CholeskyDirectSolver
    fact::FACT # KLU or UMFPACK factorization, refactorized in place each solve (lagged: only when GMRES stalls)
    h_vec::V   # solve-result buffer, reshaped into s.h
    ws::WS     # GMRES workspace under lagged = true; nothing otherwise
    rtol::F    # GMRES relative tolerance (lagged only)
    itmax::Int # GMRES iterations before refactorizing (lagged only)
    factored::Base.RefValue{Bool} # whether fact holds a factorization of an assembled matrix yet (the placeholder's does not count)
    refactorizations::Base.RefValue{Int} # numeric factorizations made (lagged: how often GMRES stalled, plus the first)
    pivotings::Base.RefValue{Int} # KLU only: full factorizations that chose new pivots (the first, then each on a stale pivot sequence)
    rcond_ref::Base.RefValue{F}   # KLU only: rcond at the last full factorization, against which a refactorization's is judged
end

# Cells up to which LUDirectSolver(grid) (factorization = :auto) factorizes with KLU rather than UMFPACK.
const KLU_MAX_CELLS = 10_000
# A KLU refactorization whose rcond falls below this fraction of the last full factorization's pivots afresh.
const KLU_RCOND_DROP = 1e-3

"""
$(TYPEDSIGNATURES)

Builds an [`LUDirectSolver`](@ref) on grid `g`. CPU (`"Threads"` backend) only. `factorization` picks the LU
library, `:klu`, `:umfpack` or `:auto` (KLU up to `KLU_MAX_CELLS` cells, UMFPACK beyond). `lagged = true` solves by
GMRES preconditioned by the last factorization, refactorizing only when GMRES has not reached the relative
tolerance `rtol` within `itmax` iterations.
"""
function LUDirectSolver(g::Grid{F}; lagged::Bool = false, rtol = 1e-10, itmax::Int = 20, factorization::Symbol = :auto) where F
    backend != "Threads" && error("LUDirectSolver is CPU-only (KLU and UMFPACK have no GPU path); use CUDSSDirectSolver(grid) for a GPU LU.")
    itmax >= 1 || error("LUDirectSolver: itmax must be at least 1")
    factorization in (:auto, :klu, :umfpack) || error("LUDirectSolver: factorization must be :auto, :klu or :umfpack, not :$factorization")
    sals = SparseAssembledLinearSystem(g)
    useklu = factorization === :klu || (factorization === :auto && g.nx * g.ny <= KLU_MAX_CELLS)
    # symbolic analysis on the fixed 5-point pattern (the placeholder identity diagonal keeps it nonsingular)
    fact = useklu ? KLU.klu(sals.M) : lu(sals.M)
    # as a preconditioner the old factors solve for an old matrix: UMFPACK's iterative refinement (against that
    # old matrix) would only cost time, the GMRES iterations do the refining (KLU does not refine)
    lagged && !useklu && (fact.control[SparseArrays.UMFPACK.JL_UMFPACK_IRSTEP] = 0)
    ws = lagged ? GmresWorkspace(sals.M, sals.rhs; memory = itmax) : nothing
    return LUDirectSolver(sals, fact, zeros(F, g.nx * g.ny), ws, F(rtol), itmax, Ref(false), Ref(0), Ref(0), Ref(zero(F)))
end

# Factorizes the assembled matrix and solves into ls.h_vec, or, lagged, solves by GMRES from x0 preconditioned
# by the last factorization, refactorizing when GMRES stalls (and solving directly) or needed more than half of itmax
# (for the next solve).
function lu_solve!(ls::LUDirectSolver, x0)
    if ls.ws !== nothing && ls.factored[]
        gmres!(ls.ws, ls.sals.M, ls.sals.rhs, x0; M = ls.fact, ldiv = true, rtol = ls.rtol, atol = zero(ls.rtol), itmax = ls.itmax)
        if ls.ws.stats.solved
            ls.h_vec .= ls.ws.x
            # factors this stale cost more in GMRES iterations than refactorizing saves: refresh them for the next solve
            2 * ls.ws.stats.niter > ls.itmax && refactorize!(ls)
            return ls.h_vec
        end
    end
    refactorize!(ls)
    # ldiv! into the preallocated buffer, unlike CholeskyDirectSolver's `\`: the native-memory leak that made
    # CHOLMOD's ldiv! unusable (SparseArrays.jl#726) never affected UMFPACK or KLU, whose ldiv! keeps resident
    # memory flat over 20 000 solves
    ldiv!(ls.h_vec, ls.fact, ls.sals.rhs)
end

function refactorize!(ls::LUDirectSolver)
    factorize_numeric!(ls.fact, ls)
    ls.factored[] = true
    ls.refactorizations[] += 1
end

factorize_numeric!(fact::SparseArrays.UMFPACK.UmfpackLU, ls::LUDirectSolver) = lu!(fact, ls.sals.M)

# Refactorizes on the kept pivot sequence (no allocation); pivots afresh on the first assembled matrix, on a
# zero kept pivot, or when rcond has dropped KLU_RCOND_DROP below that of the last full factorization.
function factorize_numeric!(K::KLU.KLUFactorization, ls::LUDirectSolver)
    M = ls.sals.M
    if ls.factored[]
        kept = try
            KLU.klu!(K, M)
            true
        catch e
            e isa LinearAlgebra.SingularException || rethrow()
            false
        end
        kept && KLU.rcond(K) >= KLU_RCOND_DROP * ls.rcond_ref[] && return K
    end
    K.nzval = M.nzval
    KLU.klu_factor!(K)
    ls.rcond_ref[] = KLU.rcond(K)
    ls.pivotings[] += 1
    return K
end

"""
$(TYPEDSIGNATURES)

Whether linear solver `ls` can solve a non-symmetric system, as [`ImplicitUpwind`](@ref) assembles:
[`LUDirectSolver`](@ref) and `CUDSSDirectSolver(grid; structure = :general)`.
"""
supports_nonsymmetric(::AbstractLinearSolver) = false
supports_nonsymmetric(::LUDirectSolver) = true

# Gap-evolution terms of a GROUNDED cell's head-equation source, and their Newton diagonal `gd`. The
# steady head equation folds the gap evolution db/dt = mdot/rho_i + beta*|u_b| - creep into the water
# budget, so the source is mdot*(1/rho_w - 1/rho_i) - beta*|u_b| + creep (+ gd*h, the creep's Newton
# term, whose diagonal is gd). Where `b` sits at a bound and the gap would move past it, `compute_b!`
# clamps it, so db/dt = 0 there, which these (explicit-coupling) terms ignore: the water the clamp keeps
# out of the gap is lost (at b_max) or created (at b_min). ConsistentGapCoupling's rows assume the
# clamped gap change (scheme_gap) and close the budget there. The unfilled and uplifted rows of
# cavity_head_terms hold the gap at a bound: their diagonal is the storage (stor, stor_up), which
# holding leaves alone.
# `gd` is the creep slope at the current N, also where compute_N! clamps N to [N_min, N_max] and N cannot
# respond: `gd*h` sits on both sides of the row (gd on the diagonal, gd*h_iterate in the source), so it
# cancels at the fixed point and only damps the iteration there.
# A GROUNDED cell with all four faces closed (frozen bed, OTHER_BASIN, an outflow-only face turned
# away, domain edge) exchanges no water, so its row has no off-diagonal entries and its potential and
# sensible melt terms (built from face fluxes) are zero. Its steady water budget is then a scalar
# equation for N alone: creep must close the gap as fast as sliding and melt open it,
#     A*|N|^(n-1)*N*lc = R,   R = beta*|u_b| - mdot*(1/rho_w - 1/rho_i) - ieb - div(D grad b) term,
# with the exact solution N* = sign(R)*(|R|/(A*lc))^(1/n), clamped to [N_min, N_max] as compute_N!
# clamps N. The elliptic kernels write h* = zb + (po - N*)/(rho_w*g) into that row as a Dirichlet
# value. Linearizing instead fails there: the row's only weight is the creep derivative ~ N^(n-1),
# zero at N = 0 (singular) and tiny near it, where one Newton step on N^n = R overshoots by orders of
# magnitude. Without creep (A*lc = 0) the gap cannot close: N* = po (water pressure 0) when R > 0,
# else 0 (water at overburden). R uses the unclamped gap terms. Rows with englacial storage (e_v > 0) need
# none of this, since englacial storage e_v/dt keeps every row's diagonal positive.
# Not covered: a multi-cell patch with open internal faces but no open OCEAN/LAND face, e_v = 0, and
# gd = 0 in every cell (N = 0 under ExplicitGapCoupling, the gap update clamped flat in N under
# ConsistentGapCoupling) has no head level of its own: its block is singular. The commonest such patch, cells
# whose gap is held at b_min and which are coupled only to each other, has its faces closed under
# ModelParameters(close_shut_gaps = true), so each of its cells is a closed cell here.
@inline closed_cell(aE, aW, aN, aS) = aE + aW + aN + aS <= 0

@inline function closed_cell_head(zb, po, mdot, mo, beta, abs_ub, ieb, dsrc, A, lc, rho_w, rho_i, ggrav, n, N_min, N_max, stor = zero(po), stor_up = zero(po), sempty = zero(po))
    R    = beta * abs_ub - (mdot * (1 / rho_w - 1 / rho_i) + (mdot / rho_i - mo)) - ieb - dsrc + sempty   # creep closure the closed gap needs (sempty: last step's empty volume to be filled first, less its uplift water released first, see cavity_head_terms)
    Alc  = A * lc
    # Unfilled cavity (stor > 0, see unfilled_cavities.jl): closure at N = po cannot balance R, so the gap
    # is partly empty with pw = 0; the cell's own storage stor*(h - zb) takes up the rest of the budget.
    stor > 0 && R > Alc * po^n && return zb - (R - Alc * po^n) / stor
    # Ice uplift (stor_up > 0, see ice_uplift.jl): even without closure (N = 0) the gap cannot take the
    # water (R < 0), so the ice is lifted; the uplift layer stor_up*(h - h_o) takes up the rest.
    stor_up > 0 && R < 0 && return zb + po / (rho_w * ggrav) - R / stor_up
    Nst  = Alc > 0 ? sign(R) * (abs(R) / Alc)^(1 / n) : (R > 0 ? po : zero(po))
    return zb + (po - clamp(Nst, N_min, N_max)) / (rho_w * ggrav)
end

# Last step's empty volume less its uplift layer, per unit time, b - W (b_empty - b_uplift, State.W the water), in the
# rows that mark a cell (stor or stor_up = 1/dt); 0 in the legacy rows.
@inline stored_deficit(b, W, stor, stor_up) = (b - W) * max(stor, stor_up)

# mdot is the water source (mdot/rho_w), mo the melt opening (State.melt_open, mdot/rho_i under gap_opening_melt = :full).
# The bracket mdot*(1/rho_w - 1/rho_i) + (mdot/rho_i - mo) is mdot/rho_w - mo, written so that it is the SHAKTI
# expression bit for bit under :full, where mdot/rho_i - mo is exactly 0 (closed_cell_head the same).
@inline function gap_budget_terms(b, b_min, b_max, mdot, mo, beta, abs_ub, A, N, lc, h, rho_w, rho_i, ggrav, n, n_minus_1)
    An1  = A * pow(abs(N), n_minus_1)
    gd = n * rho_w * ggrav * An1 * lc
    return (mdot * (1 / rho_w - 1 / rho_i) + (mdot / rho_i - mo)) - beta * abs_ub + An1 * N * lc + gd * h, gd
end

# Head-row terms (source `gs`, diagonal `gd`) of a GROUNDED cell with unfilled cavities available
# (unfilled_cavities.jl). `stor` = 1/dt marks such a cell (0 = legacy: this is then exactly
# gap_budget_terms). Water balance of the cell over the step: (W_new - W_old)/dt + div(q) = mdot/rho_w,
# W the water present (State.W), W_new = b_new - max(0, zb - h) with b_new = b_old + dt*rate. A filled cell (h >= zb)
# then reads the legacy row plus the source -(b_old - W_old)/dt = -b_empty_old/dt (the space left empty last step is
# filled first). An unfilled one (h < zb) has pw = 0,
# N = po, closure at the overburden, and a storage term stor*(h - zb) from its empty depth zb - h:
#     div(q) + stor*h = mdot/rho_w - rate0 - b_empty_old/dt + stor*zb,   rate0 = mdot/rho_i + beta*|u_b| - A*po^n*lc.
# The two rows agree at h = zb, so the cell fills continuously and then pressurizes.
# Under IceUplift (`stor_up` = 1/dt, ice_uplift.jl) a cell with h above the overburden head h_o = zb + po/(rho_w g)
# has pw = po, N = 0 and its uplift layer h - h_o as storage:
#     div(q) + stor_up*h = mdot/rho_w - rate_up - b_empty_old/dt + b_uplift_old/dt + stor_up*h_o,   rate_up = mdot/rho_i + beta*|u_b|,
# which agrees with the filled row at h = h_o; every row gets + b_uplift_old/dt (last step's uplift water released first).
@inline function cavity_head_terms(b, b_min, b_max, mdot, mo, beta, abs_ub, A, N, lc, h, zb, po, stor, rho_w, rho_i, ggrav, n, n_minus_1, stor_up = zero(b), W = b)
    sempty = stored_deficit(b, W, stor, stor_up) # last step's empty volume is filled first; last step's uplift water (ice_uplift.jl) is released first
    if stor_up > 0 && h > zb + po / (rho_w * ggrav)
        # Uplifted (ice_uplift.jl): pw = po, N = 0, no creep closure; the uplift layer h - h_o is the storage.
        # A gap held at a bound does not move (unlike the filled row: see gap_budget_terms).
        rate_up = mo + beta * abs_ub
        if (b >= b_max && rate_up > 0) || (b <= b_min && rate_up < 0)
            rate_up = zero(rate_up)
        end
        return mdot / rho_w - rate_up - sempty + stor_up * (zb + po / (rho_w * ggrav)), stor_up
    end
    if stor > 0 && h < zb
        rate0 = mo + beta * abs_ub - A * pow(abs(po), n_minus_1) * po * lc
        # a gap held at b_max (opening blocked) or b_min (closure blocked) by compute_b!'s clamp does not
        # move, so it neither adds empty volume nor takes any up (unlike the filled row: see gap_budget_terms)
        if (b >= b_max && rate0 > 0) || (b <= b_min && rate0 < 0)
            rate0 = zero(rate0)
        end
        return mdot / rho_w - rate0 - sempty + stor * zb, stor
    end
    gs, gd = gap_budget_terms(b, b_min, b_max, mdot, mo, beta, abs_ub, A, N, lc, h, rho_w, rho_i, ggrav, n, n_minus_1)
    return gs - sempty, gd
end

"""
$(TYPEDSIGNATURES)

Which gap change the head rows assume -- multiple dispatch on the concrete subtype ([`ExplicitGapCoupling`](@ref)/
[`ConsistentGapCoupling`](@ref)), chosen once by the caller of `Simulation` (keyword `gap_coupling`). The head equation
eliminates `db/dt` with the water balance, so it must assume how far the gap moves during the step; the gap scheme
([`AbstractGapScheme`](@ref)) then moves it after the head solve.
"""
abstract type AbstractGapCoupling end

"""
$(TYPEDSIGNATURES)

The original equations (the default before [`ConsistentGapCoupling`](@ref) became it wherever available, see
[`Simulation`](@ref)): the head rows assume `db = dt*rate(N, b_old)`, the gap rate at the new effective
pressure and the old gap, with its creep term Newton-linearised in the head (`gap_budget_terms`). That is the
explicit gap update; the implicit and fully implicit gap schemes move the gap by less when creep is fast,
`dt*A*|N|^(n-1)*N > 1`, so the head equation and the gap disagree on the water stored: water is created or lost (under
[`UnfilledCavities`](@ref) the difference stays in the water `W`, and the floor `W >= 0` creates water), and the
explicit closure in the head row overshoots (the gap would close by more than its height). At `N < 0` (water above the
overburden) creep opens the gap, which these schemes grow as `exp(dt*|C|)` while the head rows assume linear growth, so `N`
does not recover; with `b_max = Inf` the gap can run away (`check_gap_height` reports it).
"""
struct ExplicitGapCoupling <: AbstractGapCoupling end

"""
$(TYPEDSIGNATURES)

The head rows assume the gap change the gap scheme itself will make: `db = G(N) - b_old`, with `G` the update of the
scheme in use (explicit, implicit or fully implicit, with the creep-length scheme and the `b_min`/`b_max` clamp), Newton-
linearised in the head through `N` (`dG/dh = -rho_w g dG/dN`, by a central difference). The head equation and the gap
update then store the same water at any `dt` (mass is conserved, the empty-volume bookkeeping of
[`UnfilledCavities`](@ref) stays consistent with the head), and an implicit or fully implicit gap scheme stays implicit in
the head equation too. With the explicit gap scheme it differs from [`ExplicitGapCoupling`](@ref) only by the clamp.
Under [`WithDiffusion`](@ref) the gap update is SUHMO's coupled linear system: the head rows then take the gap that system
gives at each head iterate (`DiffusiveGapUpdate`). The default wherever available (see [`Simulation`](@ref)).
At `N < 0` the head rows see the gap's exponential opening, so `N` recovers where the explicit coupling runs away; at large
enough `dt` the Picard iteration itself stops converging and the gap can still run away (Helheim at 500 m, filled cavities:
5-day steps hold, 10-day steps do not), which `check_gap_height` reports.
"""
struct ConsistentGapCoupling <: AbstractGapCoupling end

"""
$(TYPEDSIGNATURES)

Kernel form of [`ConsistentGapCoupling`](@ref), built every step ([`gap_coupling_terms`](@ref), `run.jl`): the gap scheme
`GS` and creep-length scheme `CLS` as type parameters, the step `dt` and `br`, `lr`, `b_c`. Its gap update
[`gap_update`](@ref) is defined next to `compute_b!` (`run.jl`), from the same per-cell formulas. `dry_floor` is true
under [`FilledCavities`](@ref) without uplift: the volume the `b_min` clamp keeps is then dry ([`scheme_water`](@ref)).
`shut` is `ModelParameters.close_shut_gaps`: a cell whose gap is held at `b_min` then passes no water to another such
cell, so its row keeps the slope of its clamped gap update ([`scheme_head_terms`](@ref)).
"""
struct SchemeGapUpdate{GS, CLS, F} <: AbstractGapCoupling
    dt::F
    br::F
    lr::F
    b_c::F
    dry_floor::Bool
    shut::Bool
    slope_cap::F # held_slope_cap (ModelParameters): Inf = off
end
SchemeGapUpdate{GS, CLS, F}(dt, br, lr, b_c, dry_floor) where {GS, CLS, F} = SchemeGapUpdate{GS, CLS, F}(dt, br, lr, b_c, dry_floor, false)
SchemeGapUpdate{GS, CLS, F}(dt, br, lr, b_c, dry_floor, shut) where {GS, CLS, F} = SchemeGapUpdate{GS, CLS, F}(dt, br, lr, b_c, dry_floor, shut, F(Inf))

"""
$(TYPEDSIGNATURES)

Kernel form of [`ConsistentGapCoupling`](@ref) under [`WithDiffusion`](@ref) (SUHMO), built every step
([`gap_coupling_terms`](@ref), `run.jl`). The gap update is a coupled linear system (creep closure and opening by sliding
implicit on the diagonal, the wall diffusion `dt*div(D grad b)` coupling the cells, `b_diffusion_local_terms`),
so no cell can compute it alone: every Picard iteration solves it at the current head iterate
(`solve_gap_iterate!`) into `State.b_next`, with the local slope of each cell's gap in its own head (the
neighbours' new gaps held) in `State.db_next`. The head rows store exactly `b_next - b` and take the slope as their Newton
term ([`diffusive_head_terms`](@ref)), so at convergence the head equation and the gap update hold the same water. The
explicit coupling assumed `dt*rate(N, b_old)` plus the diffusion of the old gap instead, and at dt = 1 day lost or created
up to 1.8 times the melt input of a step. `br` is the bump height of the cell ([`cell_gap`](@ref)), `lr` the bump
spacing. The transmissivity keeps the start-of-step gap, except under [`ImplicitUpwind`](@ref), where it takes the smaller of
that gap and `b_next` (`DiffusiveCellGap`): with [`UnfilledCavities`](@ref) a draining cell otherwise passed on
water its row no longer held (Picard loops of 500 iterations on a moulin slab at dt = 1 day). That `b_next` is solved with
the melt opening of the start of the step (`melt_open0`, [`solve_gap_iterate!`](@ref)), the head rows' with the iterate's.
"""
struct DiffusiveGapUpdate{F} <: AbstractGapCoupling
    dt::F
    br::F
    lr::F
end

# The coupling of one cell: its bump height `bump` (State.bump, `br` less the uplift layer, compute_beta!) in place of
# `br`, so the fully implicit gap update the head rows assume matches compute_b_fully_implicit_kernel!. A no-op for the
# explicit coupling, and bit for bit `br` without uplift.
@inline cell_gap(gc::AbstractGapCoupling, bump) = gc
@inline cell_gap(gu::SchemeGapUpdate{GS, CLS, F}, bump) where {GS, CLS, F} = SchemeGapUpdate{GS, CLS, F}(gu.dt, F(bump), gu.lr, gu.b_c, gu.dry_floor, gu.shut, gu.slope_cap)
@inline cell_gap(gu::DiffusiveGapUpdate{F}, bump) where F = DiffusiveGapUpdate{F}(gu.dt, F(bump), gu.lr)

# Head-row terms (source `gs`, diagonal `gd`) of a GROUNDED cell with the gap change of the gap scheme (SchemeGapUpdate):
# the counterpart of cavity_head_terms, with rate*dt replaced everywhere by G(N) - b, G the scheme's update with N at its
# value in the regime (N = 0 uplifted, N = po unfilled, N(h) filled, Newton-linearised there).
@inline function scheme_gap(gu, b, b_min, b_max, mo, beta, abs_ub, A, Nv, rho_i, n_minus_1)
    C = A * pow(abs(Nv), n_minus_1) * Nv
    return clamp(gap_update(gu, b, mo, beta, abs_ub, C, rho_i), b_min, b_max)
end

"""
$(TYPEDSIGNATURES)

The water in a filled gap at the end of the step, as the head rows of [`ConsistentGapCoupling`](@ref) store it. With the
dry floor (`gu.dry_floor`, [`FilledCavities`](@ref)) the gap update moves the water `W` (`State.W`) with no lower clamp:
`compute_b!` still holds the gap at `b_min`, but the volume it keeps there holds no water (`b - W`). Held full of
water, that volume made the clamped update flat in `N` wherever creep closes the gap within a step (thick ice): the row
then kept only the transmissivity of the floor, and a cell needing water there (freezing, opening) had no bounded head;
the explicit coupling instead counted the closure the clamp blocked as water expelled (water created). Without the dry
floor: the clamped gap ([`scheme_gap`](@ref)).
"""
@inline function scheme_water(gu, b, W, b_min, b_max, mo, beta, abs_ub, A, Nv, rho_i, n_minus_1)
    gu.dry_floor || return scheme_gap(gu, b, b_min, b_max, mo, beta, abs_ub, A, Nv, rho_i, n_minus_1)
    C = A * pow(abs(Nv), n_minus_1) * Nv
    return clamp(gap_update(gu, W, mo, beta, abs_ub, C, rho_i), zero(b), b_max)
end

# Every regime stores its end-of-step water against the water present W (State.W, at the start of the step): the gap,
# less last step's empty volume, plus last step's uplift layer.
@inline function scheme_head_terms(gu, b, b_min, b_max, mdot, mo, beta, abs_ub, A, N, h, zb, po, stor, rho_w, rho_i, ggrav, n_minus_1, stor_up, W, bh = b, kf = zero(b))
    inv_dt = 1 / gu.dt
    if stor_up > 0 && h > zb + po / (rho_w * ggrav)
        Gu = scheme_gap(gu, b, b_min, b_max, mo, beta, abs_ub, A, zero(N), rho_i, n_minus_1)
        return mdot / rho_w - (Gu - W) * inv_dt + stor_up * (zb + po / (rho_w * ggrav)), stor_up
    end
    if stor > 0 && h < zb
        Ge = scheme_gap(gu, b, b_min, b_max, mo, beta, abs_ub, A, po, rho_i, n_minus_1)
        return mdot / rho_w - (Ge - W) * inv_dt + stor * zb, stor
    end
    δ = oftype(N, 1e-6) * max(abs(N), oftype(N, 1e3)) # [Pa]
    # filled: the water the gap update leaves (scheme_water)
    G0 = scheme_water(gu, b, W, b_min, b_max, mo, beta, abs_ub, A, N, rho_i, n_minus_1)
    Gm = scheme_water(gu, b, W, b_min, b_max, mo, beta, abs_ub, A, N - δ, rho_i, n_minus_1)
    Gp = scheme_water(gu, b, W, b_min, b_max, mo, beta, abs_ub, A, N + δ, rho_i, n_minus_1)
    gd = rho_w * ggrav * max(zero(b), (Gm - Gp) / (2δ)) * inv_dt # dG/dh = -rho_w g dG/dN >= 0 (the gap closes faster as N grows)
    if iszero(gd) && !gu.dry_floor && !(gu.shut && bh <= b_min)
        # The clamp holds the gap at b_min (or b_max) on both sides of N, so G is flat and the row keeps only its faces,
        # whose transmissivity is ~1e-13 m^2/s at b_min = 1e-6: two such cells coupled only to each other form an
        # exactly singular block. The Newton slope then takes the unclamped update's, the slope G has as soon as N leaves
        # the clamp. The source keeps the clamped G0 - W, so a converged step solves the same equations.
        # Not where close_shut_gaps (gu.shut) has closed the cell's side of its faces: bh is the gap the faces were
        # closed by (State.b_next, held_gap!: the end-of-step gap at this N), so no two such cells pass water to each
        # other and the row keeps its own flat slope, with its faces to cells with water. The unclamped slope there only
        # lags the head, a fixed point iteration that closes Kf/(gd + Kf) of the remaining step per iteration (Kf the
        # sum of its face coefficients; Antarctica 4 km, day 120: 0.07 to 0.13, 27 to 81 iterations a step). A test on
        # b alone misses a gap a hair above b_min (1e-9 m) that the update closes to b_min; a test on G0 that the faces
        # do not share leaves two flat cells coupled only to each other (zero pivots, Antarctica 4 km, day 130).
        Um = gap_update(gu, b, mo, beta, abs_ub, A * pow(abs(N - δ), n_minus_1) * (N - δ), rho_i)
        Up = gap_update(gu, b, mo, beta, abs_ub, A * pow(abs(N + δ), n_minus_1) * (N + δ), rho_i)
        gd = rho_w * ggrav * max(zero(b), (Um - Up) / (2δ)) * inv_dt
        # held_slope_cap (ModelParameters, off at Inf): a slope above c*Kf closes less than 1/(1 + c) of the remaining step
        # per iteration. A cell that has to leave the filled regime (go unfilled to feed its freeze-on) then crawls: AIS-16,
        # dt = 1 day, a dry freezing cell 155 m above zb had gd ~ 1e7 Kf and moved 4 mm an iteration (no convergence in 50 000
        # iterations); capped at Kf it converged in 11. kf is the row's whole coupling to its neighbours: the face
        # coefficients plus, under ImplicitUpwind, the Newton terms (newton_coupling). Those reach 1e14 times the face
        # coefficients of a dry cell fed by a wet donor (AIS-16 coupled to Yelmo, day 107), and a cap at the face
        # coefficients alone left that row a diagonal of 3e-15 of its largest entry (cuDSS: perturbed pivot). Capped at the
        # whole coupling, gd > 0 keeps the row diagonally dominant, and the converged step solves the same equations (only
        # the slope changes).
        # Only where the bed does not melt (mdot <= 0): that cell must drain to go unfilled, and the held slope is what stops it
        # (day 58: a cell with mdot = 0 crawled 3 cm an iteration). A
        # melting cell held at b_min fills and releases the clamp, where the unclamped slope is the right one; capped, its
        # head was left all but free and swung between zb and flotation across the release (a chain of melting cells at
        # 1-2 b_min between frozen bed, AIS-16 day 362: a cycle of 100 iterations to the cap, 55 iterations uncapped).
        kf > 0 && mdot <= 0 && isfinite(gu.slope_cap) && (gd = min(gd, gu.slope_cap * kf))
    end
    return mdot / rho_w - (G0 - W) * inv_dt + gd * h, gd
end

# Head of a closed cell (closed_cell_head) with the gap change of the gap scheme: no flux, so the water at the end of the
# step is known, T = W_old + dt*(mdot/rho_w + ieb - dsrc), and G(N) = T is solved for N by bisection (G decreases with N).
# T above G(0) lifts the ice (uplift allowed): h = h_o + (T - G(0)); T below G(po) leaves the gap partly empty (unfilled
# allowed): h = zb - (G(po) - T).
@inline function scheme_closed_cell_head(gu, b, b_min, b_max, mdot, mo, beta, abs_ub, A, zb, po, ieb, dsrc, rho_w, rho_i, ggrav, n_minus_1, N_min, N_max, stor, stor_up, W)
    T = W + gu.dt * (mdot / rho_w + ieb - dsrc)
    if stor_up > 0
        G0 = scheme_gap(gu, b, b_min, b_max, mo, beta, abs_ub, A, zero(po), rho_i, n_minus_1)
        T > G0 && return zb + po / (rho_w * ggrav) + (T - G0)
    end
    if stor > 0
        Gp = scheme_gap(gu, b, b_min, b_max, mo, beta, abs_ub, A, po, rho_i, n_minus_1)
        T < Gp && return zb - (Gp - T)
    end
    lo = max(N_min, stor_up > 0 ? zero(po) : -10 * po)
    hi = min(N_max, stor > 0 ? po : gu.dry_floor ? 1000 * po : 10 * po) # the dry floor's water reaches a small T only at high N
    for _ in 1:60
        mid = (lo + hi) / 2
        scheme_water(gu, b, W, b_min, b_max, mo, beta, abs_ub, A, mid, rho_i, n_minus_1) > T ? (lo = mid) : (hi = mid)
    end
    return zb + (po - (lo + hi) / 2) / (rho_w * ggrav)
end

# One cell's gap after SUHMO's coupled gap solve (update_SALS_b_diffusion_kernel!) at effective pressure N, with the
# neighbours' new gaps held: `nb` their part of the row, sum(dt*D/dx^2 * b_next), `asum` the sum of their coefficients.
@inline function diffusive_gap(gu, b, b_min, b_max, mo, beta, abs_ub, A, N, lc, rho_i, n_minus_1, nb, asum)
    diag, rhs = b_diffusion_local_terms(b, mo, beta, abs_ub, A, N, lc, rho_i, n_minus_1, gu.dt, gu.br, gu.lr)
    return clamp((rhs + nb) / (1 + asum + diag), b_min, b_max) # clamped as solve_b_diffusion! clamps
end

"""
$(TYPEDSIGNATURES)

Head-row terms (source, diagonal) of a GROUNDED cell under `DiffusiveGapUpdate`: the row stores the gap change
`bn - b` of SUHMO's coupled gap solve at the head iterate `h` (`bn = State.b_next`), Newton-linearised in the head with
its slope `gbn = State.db_next` (`W(h') = bn + gbn*(h' - h)`). The wall diffusion is part of `bn`, so the row has no
separate `-div(D grad b)` source ([`diffusion_in_head`](@ref)). As [`scheme_head_terms`](@ref) for the other regimes: an
unfilled cell ([`UnfilledCavities`](@ref), `h < zb`) stores `bn + (h - zb)`, an uplifted one ([`IceUplift`](@ref),
`h > h_o`) `bn + (h - h_o)`, both with total water thickness slope 1, `bn` then being the gap solve's at `N = po` or `N = 0` (`State.N` of
that iterate); every regime stores against the water present `W` (`State.W`), as in [`scheme_head_terms`](@ref).
"""
@inline function diffusive_head_terms(gu, b, mdot, h, zb, po, stor, rho_w, ggrav, stor_up, W, bn, gbn)
    ho = zb + po / (rho_w * ggrav)
    stor_up > 0 && h > ho && return mdot / rho_w - (bn - W) / gu.dt + stor_up * ho, stor_up
    stor > 0 && h < zb && return mdot / rho_w - (bn - W) / gu.dt + stor * zb, stor
    return mdot / rho_w - (bn - W) / gu.dt + gbn / gu.dt * h, gbn / gu.dt
end

# Head of a closed cell (no K face, so no flux and, D following the flux, no wall diffusion either) under
# DiffusiveGapUpdate: the water at the end of the step is known, T = W_old + dt*(mdot/rho_w + ieb - dsrc), and the cell's
# own gap update (diffusive_gap with no neighbours) is solved for N by bisection, as scheme_closed_cell_head, with its
# uplifted and unfilled branches.
@inline function diffusive_closed_cell_head(gu, b, b_min, b_max, zb, po, mdot, mo, beta, abs_ub, ieb, dsrc, A, lc, rho_w, rho_i, ggrav, n_minus_1, N_min, N_max, stor, stor_up, W)
    T = W + gu.dt * (mdot / rho_w + ieb - dsrc)
    G(N) = diffusive_gap(gu, b, b_min, b_max, mo, beta, abs_ub, A, N, lc, rho_i, n_minus_1, zero(b), zero(b))
    if stor_up > 0
        G0 = G(zero(po))
        T > G0 && return zb + po / (rho_w * ggrav) + (T - G0)
    end
    if stor > 0
        Gp = G(po)
        T < Gp && return zb - (Gp - T)
    end
    lo = max(N_min, stor_up > 0 ? zero(po) : -10 * po)
    hi = min(N_max, stor > 0 ? po : 10 * po)
    for _ in 1:60
        mid = (lo + hi) / 2
        G(mid) > T ? (lo = mid) : (hi = mid)
    end
    return zb + (po - (lo + hi) / 2) / (rho_w * ggrav)
end

# Dispatch of the GROUNDED-cell head terms on the gap coupling: ExplicitGapCoupling is the original code, unchanged.
# bn, gbn: State.b_next and State.db_next, read by DiffusiveGapUpdate only.
@inline head_gap_terms(::ExplicitGapCoupling, b, b_min, b_max, mdot, mo, beta, abs_ub, A, N, lc, h, zb, po, stor, rho_w, rho_i, ggrav, n, n_minus_1, stor_up, W, bn, gbn, kf = zero(b)) =
    cavity_head_terms(b, b_min, b_max, mdot, mo, beta, abs_ub, A, N, lc, h, zb, po, stor, rho_w, rho_i, ggrav, n, n_minus_1, stor_up, W)
@inline head_gap_terms(gu::SchemeGapUpdate, b, b_min, b_max, mdot, mo, beta, abs_ub, A, N, lc, h, zb, po, stor, rho_w, rho_i, ggrav, n, n_minus_1, stor_up, W, bn, gbn, kf = zero(b)) =
    scheme_head_terms(gu, b, b_min, b_max, mdot, mo, beta, abs_ub, A, N, h, zb, po, stor, rho_w, rho_i, ggrav, n_minus_1, stor_up, W, gu.shut ? bn : b, kf)
@inline head_gap_terms(gu::DiffusiveGapUpdate, b, b_min, b_max, mdot, mo, beta, abs_ub, A, N, lc, h, zb, po, stor, rho_w, rho_i, ggrav, n, n_minus_1, stor_up, W, bn, gbn, kf = zero(b)) =
    diffusive_head_terms(gu, b, mdot, h, zb, po, stor, rho_w, ggrav, stor_up, W, bn, gbn)

@inline head_closed_cell(::ExplicitGapCoupling, b, b_min, b_max, zb, po, mdot, mo, beta, abs_ub, ieb, dsrc, A, lc, rho_w, rho_i, ggrav, n, n_minus_1, N_min, N_max, stor, stor_up, W) =
    closed_cell_head(zb, po, mdot, mo, beta, abs_ub, ieb, dsrc, A, lc, rho_w, rho_i, ggrav, n, N_min, N_max, stor, stor_up, stored_deficit(b, W, stor, stor_up))
@inline head_closed_cell(gu::SchemeGapUpdate, b, b_min, b_max, zb, po, mdot, mo, beta, abs_ub, ieb, dsrc, A, lc, rho_w, rho_i, ggrav, n, n_minus_1, N_min, N_max, stor, stor_up, W) =
    scheme_closed_cell_head(gu, b, b_min, b_max, mdot, mo, beta, abs_ub, A, zb, po, ieb, dsrc, rho_w, rho_i, ggrav, n_minus_1, N_min, N_max, stor, stor_up, W)
@inline head_closed_cell(gu::DiffusiveGapUpdate, b, b_min, b_max, zb, po, mdot, mo, beta, abs_ub, ieb, dsrc, A, lc, rho_w, rho_i, ggrav, n, n_minus_1, N_min, N_max, stor, stor_up, W) =
    diffusive_closed_cell_head(gu, b, b_min, b_max, zb, po, mdot, mo, beta, abs_ub, ieb, dsrc, A, lc, rho_w, rho_i, ggrav, n_minus_1, N_min, N_max, stor, stor_up, W)

"""
$(TYPEDSIGNATURES)

Whether the head rows add the wall diffusion of the start-of-step gap as a source ([`diffusion_source`](@ref)): under
[`WithDiffusion`](@ref), except with `DiffusiveGapUpdate`, whose gap change already holds the diffusion.
"""
diffusion_in_head(ds::AbstractDiffusionScheme, gc::AbstractGapCoupling) = Val(ds isa WithDiffusion && !(gc isa DiffusiveGapUpdate))

# Englacial storage of the head rows (p.e_v > 0, Sommers et al. 2018 Eq. 13's ∂(e_v(h - zb))/∂t): the water a cell holds in
# the ice above its bed, b_e(h) = e_v*(h - zb), taken between the bed and the overburden head only where the sheet has the
# unfilled (stor > 0) and uplifted (stor_up > 0) regimes, whose water is in the sheet's W instead (the empty depth below
# the bed, the uplift layer above the overburden head). Backward Euler, (b_e(h_new) - be_old)/dt with be_old the englacial
# water at the start of the step (State.b_e, what the last step ended with: not b_e(h_old), since po comes from the
# start-of-step gap and surface and can differ from the last step's, which in an uplifted cell would create or lose
# e_v*dpo/(rho_w g)), Newton-linearised at the iterate h: the row's diagonal gets b_e'(h)/dt and its right-hand side
# (b_e'(h)*h - b_e(h) + be_old)/dt. The storage keeps every row's diagonal positive, so a closed cell needs no exact head
# (closed_cell_head). Nothing for e_v = 0, or without a time step (dt = 0: a head solve called on its own).
storage_e_v(p::ModelParameters, dt) = dt > 0 ? p.e_v : zero(p.e_v)
@inline englacial_water(e_v, h, zb, po, stor, stor_up, rho_w, ggrav) =
    e_v * clamp(h - zb, stor > 0 ? zero(h) : typemin(h), stor_up > 0 ? po / (rho_w * ggrav) : typemax(h))
@inline function englacial_storage_terms(e_v, dt, h, be_old, zb, po, stor, stor_up, rho_w, ggrav)
    e_v > 0 || return zero(h), zero(h)
    x = h - zb
    slope = (stor > 0 && x < 0) || (stor_up > 0 && x > po / (rho_w * ggrav)) ? zero(e_v) : e_v
    return slope / dt, (slope * h - englacial_water(e_v, h, zb, po, stor, stor_up, rho_w, ggrav) + be_old) / dt
end

"""
$(TYPEDSIGNATURES)

Stores the englacial water at the current head, `s.b_e = e_v*clamp(h - zb, 0, po/(rho_w g))` (the clamp only where the
sheet has the unfilled and uplifted regimes), as the start-of-step value of the next step's englacial storage. Called at
the end of every step ([`step!`](@ref)) and at the setup (the first `refresh_state!`, and [`load_checkpoint!`](@ref) for a
checkpoint without it); zero for `p.e_v = 0`.
"""
store_englacial_water!(s::State, p::ModelParameters) =
    (@. s.b_e = englacial_water(p.e_v, s.h, s.zb, s.po, s.stor, s.stor_up, p.rho_w, p.g); s)

"""
$(TYPEDSIGNATURES)

The new `-∇·(D∇b)` source term SUHMO's Eq. 11 adds to `h`'s RHS -- substituting
`b`'s own evolution equation (`gap_height.jl`) into mass conservation to eliminate `∂b/∂t` is
exactly what already puts the melt/closure/opening terms into the RHS (see `update_SALS_elliptic_kernel!`'s
own `rhs` assignment below); this is that same substitution, extended to the new spatial term.
Zero under [`NoDiffusion`](@ref) -- dispatched away entirely, not computed and multiplied by zero,
same idiom as [`MeltTerms`](@ref)'s own terms.

Discretized as a standard 5-point finite-volume divergence, `Σ_neighbours D_face*(b_neighbour -
b_here) / dx2_or_dy2` (summed over whichever of the 4 faces are "active"), negated for the RHS's
own `-∇·(D∇b)` (`acc` below is `+∇·(D∇b)`). A face contributes zero-flux (Neumann) when there's no
neighbour in that direction at all (domain edge, mirroring `aE`/`aW`/`aN`/`aS`'s own bounds checks
just below) or when the neighbour is anything other than `GROUNDED`:

  - `OCEAN`/`LAND`: no physically meaningful `b` to diffuse into/from there -- `b` at those cells
    is a bookkeeping placeholder (forced to `0` in `set_initial_conditions!`), not a real gap
    height (same convention `k_face_scheme.jl`'s own note describes for `K`). Reading it directly
    would create a standing artificial drain toward the domain boundary at every margin cell,
    forever -- not something the physics asked for.
  - `OTHER_BASIN`/`FROZEN_BED`: `D` is already exactly zero at these faces automatically (inherited
    from `compute_D_kernel!`'s own zero-cascade through `dhdx`/`dpwdx`/`q_x`, `melt_rate.jl`), so
    this `GROUNDED`-only check is a no-op restatement for them, not new behaviour.

Dispatches on `Val{true}`/`Val{false}` rather than directly on `WithDiffusion`/`NoDiffusion`
(`ds`) itself: `@parallel` infers a kernel's launch range by inspecting every one of its
arguments, requiring each to be an array, scalar, or other `isbits` type -- true of every other
scheme marker passed into these kernels (`Arithmetic()`, `MeltTerms{...}()`, `StandardCreep()`,
all empty structs), but *not* of `WithDiffusion`, whose `ls` field holds a real
[`AbstractLinearSolver`](@ref) (sparse matrices, factorizations, ...). The wrapper functions below
convert `ds` to `Val(ds isa WithDiffusion)` -- an `isbits`, zero-size flag carrying no more than
the one bit `@parallel` and this dispatch actually need -- right before the kernel call, rather
than threading the heavy `ds` itself all the way into the hot loop.
"""

@inline diffusion_source(::Val{false}, D_x, D_y, mask, b, ix, iy, nx, ny, dx2, dy2) = zero(eltype(b))

@inline function diffusion_source(::Val{true}, D_x, D_y, mask, b, ix, iy, nx, ny, dx2, dy2)
    acc = zero(eltype(b))
    if ix < nx && mask[ix+1, iy] == GROUNDED
        acc += D_x[ix+1, iy] * (b[ix+1, iy] - b[ix, iy]) / dx2
    end
    if ix > 1 && mask[ix-1, iy] == GROUNDED
        acc += D_x[ix, iy] * (b[ix-1, iy] - b[ix, iy]) / dx2
    end
    if iy < ny && mask[ix, iy+1] == GROUNDED
        acc += D_y[ix, iy+1] * (b[ix, iy+1] - b[ix, iy]) / dy2
    end
    if iy > 1 && mask[ix, iy-1] == GROUNDED
        acc += D_y[ix, iy] * (b[ix, iy-1] - b[ix, iy]) / dy2
    end
    return -acc
end

# Under SheetTopPotential (hydraulic_potential.jl) the face flux is q = -K*(dh + db)/dx, with the gap
# jump db = b[i] - b[i-1] known for the whole head solve. Its part K*db moves to the right-hand side of the
# head row: rhs += aE*db_E - aW*db_W + aN*db_N - aS*db_S (a = K_face/dx^2, the row's own coefficients).
# On a face to an OCEAN/LAND neighbour db = +-b of this cell (the boundary's level is its fixed head), and on a
# face to a frozen neighbour a = 0; under BedPotential every db is zero and rhs is left untouched (bit-for-bit).
@inline function add_sheet_top_source!(rhs, row, aE, aW, aN, aS, db_x, db_y, ix, iy)
    src = aE * db_x[ix+1, iy] - aW * db_x[ix, iy] + aN * db_y[ix, iy+1] - aS * db_y[ix, iy]
    iszero(src) || (rhs[row] += src)
    return
end

# Under ImplicitUpwind (k_face_scheme.jl) the outflow of cell P through a face, F = K(W_d)*(phi_P - phi_nb)/dx^2, depends
# on the head of the face's donor d through its water thickness W_d. Its Newton term at the iterate h^k,
#     dF/dh_d * (h_d - h_d^k),   dF/dh_d = +J/dx when P is the donor, -J/dx when the neighbour is,
# with J >= 0 from s.Jw_x/s.Jw_y (water_depth_newton_kernel!, water_flux.jl; signed there by donor side). P as donor
# adds J/dx to the diagonal and J/dx*h_P^k to the rhs; a GROUNDED neighbour as donor subtracts J/dx from P's
# coupling to it and J/dx*h_nb^k from the rhs (an OCEAN/LAND donor has J = 0). The diagonal grows and the
# off-diagonal entries stay <= 0, so the matrix keeps the M-matrix sign pattern of implicit upwind advection, but
# it is no longer symmetric. Val{false} (every other K-face scheme): nothing, compiled away.
# The coupling of row P to its neighbours through the ImplicitUpwind Newton terms (add_water_depth_newton!,
# add_blend_newton!): the sum over its faces of |Jw|/dx and Jg/dx^2, an upper bound of what they add to the row's
# off-diagonal entries. Zero without them (Val{false}). Read by held_slope_cap only (scheme_head_terms).
@inline newton_coupling(::Val{false}, Jw_x, Jw_y, Jg_x, Jg_y, ix, iy, nx, ny, dx, dy, dx2, dy2) = zero(dx)

@inline function newton_coupling(::Val{true}, Jw_x, Jw_y, Jg_x, Jg_y, ix, iy, nx, ny, dx, dy, dx2, dy2)
    c = zero(dx)
    ix < nx && (c += abs(Jw_x[ix+1, iy]) / dx + max(Jg_x[ix+1, iy], zero(dx)) / dx2)
    ix > 1  && (c += abs(Jw_x[ix, iy]) / dx   + max(Jg_x[ix, iy], zero(dx)) / dx2)
    iy < ny && (c += abs(Jw_y[ix, iy+1]) / dy + max(Jg_y[ix, iy+1], zero(dy)) / dy2)
    iy > 1  && (c += abs(Jw_y[ix, iy]) / dy   + max(Jg_y[ix, iy], zero(dy)) / dy2)
    return c
end

@inline add_water_depth_newton!(::Val{false}, nzval, rhs, row, idxP, idxE, idxW, idxN, idxS, Jw_x, Jw_y, h, ix, iy, nx, ny, dx, dy) = nothing

@inline function add_water_depth_newton!(::Val{true}, nzval, rhs, row, idxP, idxE, idxW, idxN, idxS, Jw_x, Jw_y, h, ix, iy, nx, ny, dx, dy)
    dP = zero(eltype(rhs)); acc = zero(eltype(rhs))
    if ix < nx # east face: P at the low index
        J = Jw_x[ix+1, iy] / dx
        J < 0 && (dP -= J; acc -= J * h[ix, iy])
        J > 0 && (nzval[idxE[ix, iy]] -= J; acc -= J * h[ix+1, iy])
    end
    if ix > 1 # west face: P at the high index
        J = Jw_x[ix, iy] / dx
        J > 0 && (dP += J; acc += J * h[ix, iy])
        J < 0 && (nzval[idxW[ix, iy]] += J; acc += J * h[ix-1, iy])
    end
    if iy < ny # north face
        J = Jw_y[ix, iy+1] / dy
        J < 0 && (dP -= J; acc -= J * h[ix, iy])
        J > 0 && (nzval[idxN[ix, iy]] -= J; acc -= J * h[ix, iy+1])
    end
    if iy > 1 # south face
        J = Jw_y[ix, iy] / dy
        J > 0 && (dP += J; acc += J * h[ix, iy])
        J < 0 && (nzval[idxS[ix, iy]] += J; acc += J * h[ix, iy-1])
    end
    nzval[idxP[ix, iy]] += dP
    rhs[row] += acc
    return
end

# Under ImplicitUpwind the blend's Newton term (blend_newton, water_flux.jl): the outflow of P through a face moves with
# the head difference across it by Jg/dx^2 on top of the face's K/dx^2, so the row takes Jg/dx^2 (h_P - h_nb) and its known
# part Jg/dx^2 (h_P^k - h_nb^k) on the right-hand side, which cancel at the converged head. Jg >= 0 and is nonzero only
# between two GROUNDED cells, so the matrix keeps its M-matrix sign pattern. Val{false}: nothing, compiled away.
@inline add_blend_newton!(::Val{false}, nzval, rhs, row, idxP, idxE, idxW, idxN, idxS, Jg_x, Jg_y, h, ix, iy, nx, ny, dx2, dy2) = nothing

@inline function add_blend_newton!(::Val{true}, nzval, rhs, row, idxP, idxE, idxW, idxN, idxS, Jg_x, Jg_y, h, ix, iy, nx, ny, dx2, dy2)
    dP = zero(eltype(rhs)); acc = zero(eltype(rhs)); hP = h[ix, iy]
    ix < nx && (a = Jg_x[ix+1, iy] / dx2; a > 0 && (dP += a; nzval[idxE[ix, iy]] -= a; acc += a * (hP - h[ix+1, iy])))
    ix > 1  && (a = Jg_x[ix, iy] / dx2;   a > 0 && (dP += a; nzval[idxW[ix, iy]] -= a; acc += a * (hP - h[ix-1, iy])))
    iy < ny && (a = Jg_y[ix, iy+1] / dy2; a > 0 && (dP += a; nzval[idxN[ix, iy]] -= a; acc += a * (hP - h[ix, iy+1])))
    iy > 1  && (a = Jg_y[ix, iy] / dy2;   a > 0 && (dP += a; nzval[idxS[ix, iy]] -= a; acc += a * (hP - h[ix, iy-1])))
    nzval[idxP[ix, iy]] += dP
    rhs[row] += acc
    return
end

# The same Newton terms for MatrixFreeLinearSystem, whose couplings aE/aW/aN/aS are stored positive (the matvec
# subtracts them), so a neighbour donor's -J on the matrix entry is +J on the coupling.
@inline add_water_depth_newton_mf!(::Val{false}, aP, aE, aW, aN, aS, rhs, row, Jw_x, Jw_y, h, ix, iy, nx, ny, dx, dy) = nothing

@inline function add_water_depth_newton_mf!(::Val{true}, aP, aE, aW, aN, aS, rhs, row, Jw_x, Jw_y, h, ix, iy, nx, ny, dx, dy)
    dP = zero(eltype(rhs)); acc = zero(eltype(rhs))
    if ix < nx
        J = Jw_x[ix+1, iy] / dx
        J < 0 && (dP -= J; acc -= J * h[ix, iy])
        J > 0 && (aE[ix, iy] += J; acc -= J * h[ix+1, iy])
    end
    if ix > 1
        J = Jw_x[ix, iy] / dx
        J > 0 && (dP += J; acc += J * h[ix, iy])
        J < 0 && (aW[ix, iy] -= J; acc += J * h[ix-1, iy])
    end
    if iy < ny
        J = Jw_y[ix, iy+1] / dy
        J < 0 && (dP -= J; acc -= J * h[ix, iy])
        J > 0 && (aN[ix, iy] += J; acc -= J * h[ix, iy+1])
    end
    if iy > 1
        J = Jw_y[ix, iy] / dy
        J > 0 && (dP += J; acc += J * h[ix, iy])
        J < 0 && (aS[ix, iy] -= J; acc += J * h[ix, iy-1])
    end
    aP[ix, iy] += dP
    rhs[row] += acc
    return
end

@inline add_blend_newton_mf!(::Val{false}, aP, aE, aW, aN, aS, rhs, row, Jg_x, Jg_y, h, ix, iy, nx, ny, dx2, dy2) = nothing

@inline function add_blend_newton_mf!(::Val{true}, aP, aE, aW, aN, aS, rhs, row, Jg_x, Jg_y, h, ix, iy, nx, ny, dx2, dy2)
    dP = zero(eltype(rhs)); acc = zero(eltype(rhs)); hP = h[ix, iy]
    ix < nx && (a = Jg_x[ix+1, iy] / dx2; a > 0 && (dP += a; aE[ix, iy] += a; acc += a * (hP - h[ix+1, iy])))
    ix > 1  && (a = Jg_x[ix, iy] / dx2;   a > 0 && (dP += a; aW[ix, iy] += a; acc += a * (hP - h[ix-1, iy])))
    iy < ny && (a = Jg_y[ix, iy+1] / dy2; a > 0 && (dP += a; aN[ix, iy] += a; acc += a * (hP - h[ix, iy+1])))
    iy > 1  && (a = Jg_y[ix, iy] / dy2;   a > 0 && (dP += a; aS[ix, iy] += a; acc += a * (hP - h[ix, iy-1])))
    aP[ix, iy] += dP
    rhs[row] += acc
    return
end

# Every assembly kernel here is launched with an explicit (1:nx, 1:ny) range
# (`@parallel (1:g.nx, 1:g.ny) kernel!(...)`): ParallelStencil otherwise infers the
# range from the elementwise max size over ALL array arguments, and the flat
# length-(nx*ny) nzval/rhs vectors would make that (nx*ny, ny) -- nx*ny^2
# iterations, almost all failing the bounds check (measured 19x slower at 512x512).
@parallel_indices (ix, iy) function update_SALS_elliptic_kernel!(dsrc_dh, mask, nzval, rhs, idxP, idxE, idxW, idxN, idxS, zb, h, K_x, K_y, A_visc, N, lc, mdot, melt_open, beta, abs_ub, ieb, dx2, dy2, p_atm, rho_w, rho_sw, z_sl, rho_i, ggrav, n, n_minus_1, b, b_min, b_max, D_x, D_y, diffusion_on, po, N_min, N_max, stor, db_x, db_y, stor_up, Jw_x, Jw_y, Jg_x, Jg_y, newton_on, dx, dy, W, gc, bump, b_next, db_next, be_old, e_v, dt)

    nx, ny = size(mask, 1), size(mask, 2)

    if ix <= nx && iy <= ny

        row = ix + (iy - 1) * nx # linear index of 2D domain with column major order i.e. rows change faster than columns

        m = mask[ix, iy] # mask specifies if a cell is grounded ice, ocean, land, or other basin

        if m == OCEAN || m == LAND # Dirichlet BC

            nzval[idxP[ix, iy]] = 1 # set the diagonal value of that row to 1 and the rhs to the value of h we want that row - which represents an i, j grid point - to have
            rhs[row] = dirichlet_head(m, zb[ix, iy], p_atm, rho_w, rho_sw, z_sl[ix, iy], ggrav)

        elseif m == OTHER_BASIN || m == FROZEN_BED # Dirichlet BC

            # Not part of this domain's solve: frozen/inert row. h is held at whatever it currently
            # is (its initial value, unless a FROZEN_BED cell's pw/h was explicitly reset at the
            # moment it froze -- see mask.jl's FROZEN_BED docstring); via valid_x/valid_y every
            # gradient/flux/melt - in compute_dhdx!, compute_dhdy!, compute_dpwdx!, compute_dpwdy! -
            # computation touching this cell from a GROUNDED neighbour is zeroed, so this frozen value never leaks in.
            nzval[idxP[ix, iy]] = 1
            rhs[row] = h[ix, iy] # frozen at whatever value it currently holds

        else
            # m == GROUNDED: dynamic hydrology.

            # Face transmissivities from compute_face_flux! (water_flux.jl) -- the same numbers q is
            # built from, so the solve and every flux diagnostic agree. They are already 0 on a
            # domain-edge face (natural zero-flux Neumann) and on a face touching OTHER_BASIN/
            # FROZEN_BED, and at an OCEAN/LAND face carry the grounded cell's own transmissivity
            # (face_conductance, k_face_scheme.jl).
            aE = (ix < nx) ? K_x[ix+1, iy] / dx2 : zero(dx2)
            aW = (ix > 1)  ? K_x[ix, iy] / dx2 : zero(dx2)
            aN = (iy < ny) ? K_y[ix, iy+1] / dy2 : zero(dy2)
            aS = (iy > 1)  ? K_y[ix, iy] / dy2 : zero(dy2)

            # Last aP term comes from Newton linearization of the creep closing term - appendix of doi: 10.1017/jog.2018.59.
            # pow(..., n_minus_1) (n_minus_1 = p.n_minus_1_exp, canonicalized once at
            # ModelParameters construction) rather than abs(N)^(n-1): see
            # model_parameters.jl's pow/canonical_exponent note -- n-1 is an Int for
            # the standard Glen's-law n=3, hitting the fast power-by-squaring path.
            # `lc` (not `b` directly) is the ice-creep length scale -- lagged like `beta`,
            # see AbstractCreepLengthScheme (gap_height.jl); equals `b` under StandardCreep.
            if !(e_v > 0) && closed_cell(aE, aW, aN, aS)
                # All faces closed and no englacial storage: no neighbours, exact head from the cell's own budget (closed_cell_head)
                nzval[idxP[ix, iy]] += 1
                rhs[row] = head_closed_cell(cell_gap(gc, bump[ix, iy]), b[ix, iy], b_min, b_max, zb[ix, iy], po[ix, iy], mdot[ix, iy], melt_open[ix, iy], beta[ix, iy], abs_ub[ix, iy], ieb[ix, iy],
                                            diffusion_source(diffusion_on, D_x, D_y, mask, b, ix, iy, nx, ny, dx2, dy2),
                                            A_visc[ix, iy], lc[ix, iy], rho_w, rho_i, ggrav, n, n_minus_1, N_min, N_max, stor[ix, iy], stor_up[ix, iy], W[ix, iy])
            else
                gs, gd = head_gap_terms(cell_gap(gc, bump[ix, iy]), b[ix, iy], b_min, b_max, mdot[ix, iy], melt_open[ix, iy], beta[ix, iy], abs_ub[ix, iy], A_visc[ix, iy], N[ix, iy], lc[ix, iy], h[ix, iy], zb[ix, iy], po[ix, iy], stor[ix, iy], rho_w, rho_i, ggrav, n, n_minus_1, stor_up[ix, iy], W[ix, iy], b_next[ix, iy], db_next[ix, iy], (aE + aW + aN + aS) + newton_coupling(newton_on, Jw_x, Jw_y, Jg_x, Jg_y, ix, iy, nx, ny, dx, dy, dx2, dy2))
                gs, gd = gs + dsrc_dh[ix, iy] * h[ix, iy], gd + dsrc_dh[ix, iy] # melt_newton: the source's response to the head through the melt opening, Newton-linearised (compute_b_w_iterate!)
                sd, srhs = englacial_storage_terms(e_v, dt, h[ix, iy], be_old[ix, iy], zb[ix, iy], po[ix, iy], stor[ix, iy], stor_up[ix, iy], rho_w, ggrav)
                aP = (aE + aW + aN + aS) + sd + gd # diffusion + englacial storage (zero for e_v = 0) + the gap terms' diagonal (the Newton-linearised creep closure)

                # Update the non-zero values of the M sparse matrix. A GROUNDED
                # neighbour couples symmetrically (handled below in the else
                # branch). An OCEAN/LAND neighbour's head is already known, so
                # rather than coupling to it through a matrix entry that its own
                # row (a bare identity row, see above) would never reciprocate --
                # which is what breaks symmetry -- its contribution is folded (added)
                # straight into rhs instead, matching the symmetric elimination
                # of Dirichlet dofs (fold known value into the coupled rows' rhs,
                # zero both the row and the column for that dof).
                nzval[idxP[ix, iy]] += aP
                dirichlet_rhs = zero(eltype(rhs))
                if ix < nx
                    mE = mask[ix+1, iy]
                    (mE == OCEAN || mE == LAND) ? (dirichlet_rhs += aE * dirichlet_head(mE, zb[ix+1, iy], p_atm, rho_w, rho_sw, z_sl[ix+1, iy], ggrav)) : (nzval[idxE[ix, iy]] -= aE) # so again first case here is adding the known value to the rhs and the second case is adding a non-diagonal element to the row
                end
                if ix > 1
                    mW = mask[ix-1, iy]
                    (mW == OCEAN || mW == LAND) ? (dirichlet_rhs += aW * dirichlet_head(mW, zb[ix-1, iy], p_atm, rho_w, rho_sw, z_sl[ix-1, iy], ggrav)) : (nzval[idxW[ix, iy]] -= aW)
                end
                if iy < ny
                    mN = mask[ix, iy+1]
                    (mN == OCEAN || mN == LAND) ? (dirichlet_rhs += aN * dirichlet_head(mN, zb[ix, iy+1], p_atm, rho_w, rho_sw, z_sl[ix, iy+1], ggrav)) : (nzval[idxN[ix, iy]] -= aN)
                end
                if iy > 1
                    mS = mask[ix, iy-1]
                    (mS == OCEAN || mS == LAND) ? (dirichlet_rhs += aS * dirichlet_head(mS, zb[ix, iy-1], p_atm, rho_w, rho_sw, z_sl[ix, iy-1], ggrav)) : (nzval[idxS[ix, iy]] -= aS)
                end

                # Update the rhs vector
                rhs[row] = gs + # gap-evolution terms and melt, see gap_budget_terms
                            ieb[ix, iy] +
                            diffusion_source(diffusion_on, D_x, D_y, mask, b, ix, iy, nx, ny, dx2, dy2) + # -div(D*grad(b)) (SUHMO Eq. 11), zero under NoDiffusion
                            srhs + # englacial storage at the start of the step, zero for e_v = 0
                            dirichlet_rhs
                add_sheet_top_source!(rhs, row, aE, aW, aN, aS, db_x, db_y, ix, iy) # SheetTopPotential: the known part of -div(K grad(b)), zero otherwise
                add_water_depth_newton!(newton_on, nzval, rhs, row, idxP, idxE, idxW, idxN, idxS, Jw_x, Jw_y, h, ix, iy, nx, ny, dx, dy) # ImplicitUpwind: Newton terms of the donors' water thicknesses, nothing otherwise
                add_blend_newton!(newton_on, nzval, rhs, row, idxP, idxE, idxW, idxN, idxS, Jg_x, Jg_y, h, ix, iy, nx, ny, dx2, dy2) # ImplicitUpwind: Newton terms of the blend, nothing otherwise
            end
        end

    end

    return
end

"""
$(TYPEDSIGNATURES)

Rebuilds `sals.M`/`sals.rhs` in place from the current `s`/`p` (mask, head, transmissivity, ...):
`GROUNDED` cells get the diffusion + Newton-linearized creep-closure stencil, `OCEAN`/`LAND` cells
get a Dirichlet row, `OTHER_BASIN`/`FROZEN_BED` cells get a frozen (`h` held at its current value)
row. `M` stays exactly symmetric: a `GROUNDED` cell's Dirichlet neighbours are eliminated by
folding their known head into `rhs` rather than left as a one-sided matrix coupling, and the
identity rows of `OTHER_BASIN`/`FROZEN_BED` and closed cells have zero columns too (their faces have
`K = 0`). Under [`ImplicitUpwind`](@ref) the rows also get the Newton terms of the donors' water thicknesses
(`add_water_depth_newton!`), and `M` is no longer symmetric ([`LUDirectSolver`](@ref)).
"""
function update_SALS_elliptic!(sals::SparseAssembledLinearSystem, s::State, g::Grid, p::ModelParameters, kfs::AbstractKFaceScheme, ds::AbstractDiffusionScheme = NoDiffusion(), gc::AbstractGapCoupling = ExplicitGapCoupling(), dt = 0, be_old = s.b_e)

    # Unpack the solver's preallocated matrix/rhs/index-map workspace (see CholeskyDirectSolver's docstring)
    rhs = sals.rhs
    nzval = sals.M.nzval
    idxP, idxE, idxW, idxN, idxS = sals.idxP, sals.idxE, sals.idxW, sals.idxN, sals.idxS

    # We have a new linear system so we refresh the M and rhs that we will now re-build with new values
    fill!(nzval, 0)
    fill!(rhs, 0)

    @parallel (1:g.nx, 1:g.ny) update_SALS_elliptic_kernel!(s.dsrc_dh, s.mask, nzval, rhs, idxP, idxE, idxW, idxN, idxS, s.zb, s.h, s.K_x, s.K_y, s.A_visc, s.N, s.lc, s.mdot, s.melt_open, s.beta, s.abs_ub, s.ieb, g.dx2, g.dy2, p.p_atm, p.rho_w, p.rho_sw, s.z_sl, p.rho_i, p.g, p.n, p.n_minus_1_exp, s.b, p.b_min, p.b_max, s.D_x, s.D_y, diffusion_in_head(ds, gc), s.po, p.N_min, p.N_max, s.stor, s.db_x, s.db_y, s.stor_up, s.Jw_x, s.Jw_y, s.Jg_x, s.Jg_y, Val(kfs isa ImplicitUpwind), g.dx, g.dy, s.W, gc, s.bump, s.b_next, s.db_next, be_old, storage_e_v(p, dt), floattype(dt))

    return

end

# Sibling of update_SALS_elliptic_kernel! for the matrix-free representation: fills
# per-cell coefficients directly (aP/aE/aW/aN/aS), no nzval/idx* scatter
# needed since there's no sparse matrix to address into. aE/aW/aN/aS are
# stored as the raw positive face transmissivities -- stencil_matvec_kernel!
# below applies the minus sign when it uses them, matching the sign
# convention update_SALS_elliptic_kernel! bakes directly into nzval.
@parallel_indices (ix, iy) function update_MFLS_elliptic_kernel!(dsrc_dh, mask, aP, aE, aW, aN, aS, rhs, zb, h, K_x, K_y, A_visc, N, lc, mdot, melt_open, beta, abs_ub, ieb, dx2, dy2, p_atm, rho_w, rho_sw, z_sl, rho_i, ggrav, n, n_minus_1, b, b_min, b_max, D_x, D_y, diffusion_on, po, N_min, N_max, stor, db_x, db_y, stor_up, Jw_x, Jw_y, Jg_x, Jg_y, newton_on, dx, dy, W, gc, bump, b_next, db_next, be_old, e_v, dt)

    nx, ny = size(mask, 1), size(mask, 2)

    if ix <= nx && iy <= ny

        row = ix + (iy - 1) * nx # rhs stays flat (see MatrixFreeLinearSystem), so it still needs a linear index

        m = mask[ix, iy]

        if m == OCEAN || m == LAND # Dirichlet BC

            aP[ix, iy] = 1
            rhs[row] = dirichlet_head(m, zb[ix, iy], p_atm, rho_w, rho_sw, z_sl[ix, iy], ggrav)

        elseif m == OTHER_BASIN || m == FROZEN_BED # Dirichlet BC

            aP[ix, iy] = 1
            rhs[row] = h[ix, iy]

        else
            # m == GROUNDED: dynamic hydrology. Same face/aP logic as update_SALS_elliptic_kernel!.

            aE_ij = (ix < nx) ? K_x[ix+1, iy] / dx2 : zero(dx2)
            aW_ij = (ix > 1)  ? K_x[ix, iy] / dx2 : zero(dx2)
            aN_ij = (iy < ny) ? K_y[ix, iy+1] / dy2 : zero(dy2)
            aS_ij = (iy > 1)  ? K_y[ix, iy] / dy2 : zero(dy2)

            if !(e_v > 0) && closed_cell(aE_ij, aW_ij, aN_ij, aS_ij)
                # All faces closed and no englacial storage: no neighbours, exact head from the cell's own budget (closed_cell_head)
                aP[ix, iy] = 1
                rhs[row] = head_closed_cell(cell_gap(gc, bump[ix, iy]), b[ix, iy], b_min, b_max, zb[ix, iy], po[ix, iy], mdot[ix, iy], melt_open[ix, iy], beta[ix, iy], abs_ub[ix, iy], ieb[ix, iy],
                                            diffusion_source(diffusion_on, D_x, D_y, mask, b, ix, iy, nx, ny, dx2, dy2),
                                            A_visc[ix, iy], lc[ix, iy], rho_w, rho_i, ggrav, n, n_minus_1, N_min, N_max, stor[ix, iy], stor_up[ix, iy], W[ix, iy])
            else
                gs, gd = head_gap_terms(cell_gap(gc, bump[ix, iy]), b[ix, iy], b_min, b_max, mdot[ix, iy], melt_open[ix, iy], beta[ix, iy], abs_ub[ix, iy], A_visc[ix, iy], N[ix, iy], lc[ix, iy], h[ix, iy], zb[ix, iy], po[ix, iy], stor[ix, iy], rho_w, rho_i, ggrav, n, n_minus_1, stor_up[ix, iy], W[ix, iy], b_next[ix, iy], db_next[ix, iy], (aE_ij + aW_ij + aN_ij + aS_ij) + newton_coupling(newton_on, Jw_x, Jw_y, Jg_x, Jg_y, ix, iy, nx, ny, dx, dy, dx2, dy2))
                gs, gd = gs + dsrc_dh[ix, iy] * h[ix, iy], gd + dsrc_dh[ix, iy] # melt_newton: the source's response to the head through the melt opening, Newton-linearised (compute_b_w_iterate!)
                sd, srhs = englacial_storage_terms(e_v, dt, h[ix, iy], be_old[ix, iy], zb[ix, iy], po[ix, iy], stor[ix, iy], stor_up[ix, iy], rho_w, ggrav)
                aP[ix, iy] = (aE_ij + aW_ij + aN_ij + aS_ij) + sd + gd

                # As in update_SALS_elliptic_kernel!: an OCEAN/LAND neighbour's known head
                # is folded into rhs instead of being wired up as a matrix
                # coupling (aE/aW/aN/aS stay at their fill!-ed 0 for that
                # direction), so the operator stays symmetric (up to ImplicitUpwind's Newton terms below).
                dirichlet_rhs = zero(eltype(rhs))
                if ix < nx
                    mE = mask[ix+1, iy]
                    (mE == OCEAN || mE == LAND) ? (dirichlet_rhs += aE_ij * dirichlet_head(mE, zb[ix+1, iy], p_atm, rho_w, rho_sw, z_sl[ix+1, iy], ggrav)) : (aE[ix, iy] = aE_ij)
                end
                if ix > 1
                    mW = mask[ix-1, iy]
                    (mW == OCEAN || mW == LAND) ? (dirichlet_rhs += aW_ij * dirichlet_head(mW, zb[ix-1, iy], p_atm, rho_w, rho_sw, z_sl[ix-1, iy], ggrav)) : (aW[ix, iy] = aW_ij)
                end
                if iy < ny
                    mN = mask[ix, iy+1]
                    (mN == OCEAN || mN == LAND) ? (dirichlet_rhs += aN_ij * dirichlet_head(mN, zb[ix, iy+1], p_atm, rho_w, rho_sw, z_sl[ix, iy+1], ggrav)) : (aN[ix, iy] = aN_ij)
                end
                if iy > 1
                    mS = mask[ix, iy-1]
                    (mS == OCEAN || mS == LAND) ? (dirichlet_rhs += aS_ij * dirichlet_head(mS, zb[ix, iy-1], p_atm, rho_w, rho_sw, z_sl[ix, iy-1], ggrav)) : (aS[ix, iy] = aS_ij)
                end

                rhs[row] = gs + # gap-evolution terms and melt, see gap_budget_terms
                            ieb[ix, iy] +
                            diffusion_source(diffusion_on, D_x, D_y, mask, b, ix, iy, nx, ny, dx2, dy2) + # -div(D*grad(b)) (SUHMO Eq. 11), zero under NoDiffusion
                            srhs + # englacial storage at the start of the step, zero for e_v = 0
                            dirichlet_rhs
                add_sheet_top_source!(rhs, row, aE_ij, aW_ij, aN_ij, aS_ij, db_x, db_y, ix, iy) # SheetTopPotential: the known part of -div(K grad(b)), zero otherwise
                add_water_depth_newton_mf!(newton_on, aP, aE, aW, aN, aS, rhs, row, Jw_x, Jw_y, h, ix, iy, nx, ny, dx, dy) # ImplicitUpwind: Newton terms of the donors' water thicknesses, nothing otherwise
                add_blend_newton_mf!(newton_on, aP, aE, aW, aN, aS, rhs, row, Jg_x, Jg_y, h, ix, iy, nx, ny, dx2, dy2) # ImplicitUpwind: Newton terms of the blend, nothing otherwise
            end
        end

    end

    return
end

"""
$(TYPEDSIGNATURES)

Rebuilds `mfls.aP`/`aE`/`aW`/`aN`/`aS`/`rhs` in place from the current `s`/`p` -- the
[`MatrixFreeLinearSystem`](@ref) counterpart of `update_SALS_elliptic!` (same per-cell logic, no
sparse matrix to address into).
"""
function update_MFLS_elliptic!(mfls::MatrixFreeLinearSystem, s::State, g::Grid, p::ModelParameters, kfs::AbstractKFaceScheme, ds::AbstractDiffusionScheme = NoDiffusion(), gc::AbstractGapCoupling = ExplicitGapCoupling(), dt = 0, be_old = s.b_e)

    fill!(mfls.aP, 0)
    fill!(mfls.aE, 0)
    fill!(mfls.aW, 0)
    fill!(mfls.aN, 0)
    fill!(mfls.aS, 0)
    fill!(mfls.rhs, 0)

    @parallel (1:g.nx, 1:g.ny) update_MFLS_elliptic_kernel!(s.dsrc_dh, s.mask, mfls.aP, mfls.aE, mfls.aW, mfls.aN, mfls.aS, mfls.rhs, s.zb, s.h, s.K_x, s.K_y, s.A_visc, s.N, s.lc, s.mdot, s.melt_open, s.beta, s.abs_ub, s.ieb, g.dx2, g.dy2, p.p_atm, p.rho_w, p.rho_sw, s.z_sl, p.rho_i, p.g, p.n, p.n_minus_1_exp, s.b, p.b_min, p.b_max, s.D_x, s.D_y, diffusion_in_head(ds, gc), s.po, p.N_min, p.N_max, s.stor, s.db_x, s.db_y, s.stor_up, s.Jw_x, s.Jw_y, s.Jg_x, s.Jg_y, Val(kfs isa ImplicitUpwind), g.dx, g.dy, s.W, gc, s.bump, s.b_next, s.db_next, be_old, storage_e_v(p, dt), floattype(dt))

    return

end

# =============================================================================
# b's own implicit diffusion solve (SUHMO Eq. 17, WithDiffusion only)
# =============================================================================
# Unlike h's operator, b's has no real Dirichlet boundary: every GROUNDED cell
# solves the diffusion-coupled equation below, every non-GROUNDED cell gets a
# frozen identity row (b held at its current value) -- the same "not evolved
# here" convention compute_b_explicit_kernel!/etc. already use (they only
# ever touch GROUNDED cells), just expressed as a solvable row instead of a
# skipped one, since every cell needs SOME row in a system sized (nx*ny).
# Face coupling uses the exact same "neighbour must be GROUNDED" Neumann rule
# as diffusion_source above (not just the domain edge) -- see that function's
# own docstring for why OCEAN/LAND get the same treatment as OTHER_BASIN/
# FROZEN_BED here, unlike h's operator.
#
# Local terms: melt is explicit, as in Eq. 17. Creep closure (C > 0) and
# opening by sliding are implicit on the diagonal, unlike Eq. 17, which takes
# them at the old b (see b_diffusion_local_terms below).
"""
$(TYPEDSIGNATURES)

The local (non-diffusive) part of `b`'s diffusion solve for one `GROUNDED` cell: returns the
extra diagonal entry and the full right-hand side. Felden et al. (2023)'s Eq. 17 evaluates melt,
opening-by-sliding and creep closure all explicitly at the old `b`; here the two terms linear in
the new `b` are moved onto the diagonal instead, matching the stability of
[`FullyImplicitGapScheme`](@ref) (it only ever adds non-negative
diagonal entries, so the operator stays SPD):

- creep closure `C*l_c` with `C > 0`: `dt*C*(l_c/b)` on the diagonal (`l_c/b` from the lagged
  `lc`, `1` under [`StandardCreep`](@ref)). With `C <= 0` (`N <= 0`) the term opens the gap, and
  stays explicit on the right-hand side, where it can only add a non-negative amount;
- opening by sliding while `b < br` (`beta > 0`): `beta*|u_b| = gamma*(br - b)` with
  `gamma = |u_b|/lr`, i.e. `dt*gamma` on the diagonal and `dt*gamma*br` on the right-hand side.
"""
@inline function b_diffusion_local_terms(b, mo, beta, abs_ub, A_visc, N, lc, rho_i, n_minus_1, dt, br, lr)
    C = A_visc * pow(abs(N), n_minus_1) * N
    diag = zero(b)
    src = mo
    if C > zero(C)
        diag += dt * C * (b > zero(b) ? lc / b : one(b))
    else
        src -= C * lc
    end
    if beta > zero(beta)
        gamma = abs_ub / lr
        diag += dt * gamma
        src += gamma * br
    end
    return diag, b + dt * src
end

"""
$(TYPEDSIGNATURES)

Builds `b`'s own diffusion operator `(I - dt*∇·D∇)` and RHS (SUHMO Eq. 17) into `sals` -- see the
module-level note just above for the boundary convention and the local-term treatment. `aP = 1 +
dt*(D_E+D_W)/dx2 + dt*(D_N+D_S)/dy2` (the `1` is the equation's own "`I`"), each face coupling
`dt*D_face/dx2_or_dy2` if that neighbour is `GROUNDED`, else `0` -- symmetric by construction (a
shared face's `D` value is read identically from both sides, same reasoning as `h`'s own operator).
"""
@parallel_indices (ix, iy) function update_SALS_b_diffusion_kernel!(mask, nzval, rhs, idxP, idxE, idxW, idxN, idxS, b, melt_open, beta, abs_ub, A_visc, N, lc, D_x, D_y, rho_i, n_minus_1, dx2, dy2, dt, bump, lr)

    nx, ny = size(mask, 1), size(mask, 2)

    if ix <= nx && iy <= ny

        row = ix + (iy - 1) * nx
        m = mask[ix, iy]

        if m == GROUNDED

            aE = (ix < nx && mask[ix+1, iy] == GROUNDED) ? dt * D_x[ix+1, iy] / dx2 : zero(dt)
            aW = (ix > 1  && mask[ix-1, iy] == GROUNDED) ? dt * D_x[ix, iy]   / dx2 : zero(dt)
            aN = (iy < ny && mask[ix, iy+1] == GROUNDED) ? dt * D_y[ix, iy+1] / dy2 : zero(dt)
            aS = (iy > 1  && mask[ix, iy-1] == GROUNDED) ? dt * D_y[ix, iy]   / dy2 : zero(dt)

            local_diag, local_rhs = b_diffusion_local_terms(b[ix, iy], melt_open[ix, iy], beta[ix, iy], abs_ub[ix, iy], A_visc[ix, iy], N[ix, iy], lc[ix, iy], rho_i, n_minus_1, dt, bump[ix, iy], lr) # bump: br less the uplift layer (compute_beta!)
            nzval[idxP[ix, iy]] = one(aE) + aE + aW + aN + aS + local_diag
            ix < nx && (nzval[idxE[ix, iy]] = -aE)
            ix > 1  && (nzval[idxW[ix, iy]] = -aW)
            iy < ny && (nzval[idxN[ix, iy]] = -aN)
            iy > 1  && (nzval[idxS[ix, iy]] = -aS)

            rhs[row] = local_rhs

        else # not evolved: frozen at its current value, same convention as compute_b_explicit_kernel!'s own GROUNDED-only guard

            nzval[idxP[ix, iy]] = 1
            rhs[row] = b[ix, iy]

        end

    end

    return
end

"""
$(TYPEDSIGNATURES)

Rebuilds `sals.M`/`sals.rhs` in place for `b`'s own diffusion solve from the current `s`/`p`/`dt`
-- see [`update_SALS_b_diffusion_kernel!`](@ref).
"""
function update_SALS_b_diffusion!(sals::SparseAssembledLinearSystem, s::State, g::Grid, p::ModelParameters, dt, melt = s.melt_open)

    rhs = sals.rhs
    nzval = sals.M.nzval
    idxP, idxE, idxW, idxN, idxS = sals.idxP, sals.idxE, sals.idxW, sals.idxN, sals.idxS

    fill!(nzval, 0)
    fill!(rhs, 0)

    @parallel (1:g.nx, 1:g.ny) update_SALS_b_diffusion_kernel!(s.mask, nzval, rhs, idxP, idxE, idxW, idxN, idxS, s.b, melt, s.beta, s.abs_ub, s.A_visc, s.N, s.lc, s.D_x, s.D_y, p.rho_i, p.n_minus_1_exp, g.dx2, g.dy2, dt, s.bump, p.lr)

    return

end

# MatrixFreeLinearSystem counterpart of update_SALS_b_diffusion_kernel! -- same per-cell logic, no
# sparse matrix to address into (see update_MFLS_elliptic_kernel!'s own note on this pairing).
@parallel_indices (ix, iy) function update_MFLS_b_diffusion_kernel!(mask, aP, aE, aW, aN, aS, rhs, b, melt_open, beta, abs_ub, A_visc, N, lc, D_x, D_y, rho_i, n_minus_1, dx2, dy2, dt, bump, lr)

    nx, ny = size(mask, 1), size(mask, 2)

    if ix <= nx && iy <= ny

        row = ix + (iy - 1) * nx
        m = mask[ix, iy]

        if m == GROUNDED

            aE_ij = (ix < nx && mask[ix+1, iy] == GROUNDED) ? dt * D_x[ix+1, iy] / dx2 : zero(dt)
            aW_ij = (ix > 1  && mask[ix-1, iy] == GROUNDED) ? dt * D_x[ix, iy]   / dx2 : zero(dt)
            aN_ij = (iy < ny && mask[ix, iy+1] == GROUNDED) ? dt * D_y[ix, iy+1] / dy2 : zero(dt)
            aS_ij = (iy > 1  && mask[ix, iy-1] == GROUNDED) ? dt * D_y[ix, iy]   / dy2 : zero(dt)

            local_diag, local_rhs = b_diffusion_local_terms(b[ix, iy], melt_open[ix, iy], beta[ix, iy], abs_ub[ix, iy], A_visc[ix, iy], N[ix, iy], lc[ix, iy], rho_i, n_minus_1, dt, bump[ix, iy], lr)
            aP[ix, iy] = one(aE_ij) + aE_ij + aW_ij + aN_ij + aS_ij + local_diag
            ix < nx && (aE[ix, iy] = aE_ij)
            ix > 1  && (aW[ix, iy] = aW_ij)
            iy < ny && (aN[ix, iy] = aN_ij)
            iy > 1  && (aS[ix, iy] = aS_ij)

            rhs[row] = local_rhs

        else

            aP[ix, iy] = 1
            rhs[row] = b[ix, iy]

        end

    end

    return
end

"""
$(TYPEDSIGNATURES)

Rebuilds `mfls.aP`/`aE`/`aW`/`aN`/`aS`/`rhs` in place for `b`'s own diffusion solve -- the
[`MatrixFreeLinearSystem`](@ref) counterpart of `update_SALS_b_diffusion!`.
"""
function update_MFLS_b_diffusion!(mfls::MatrixFreeLinearSystem, s::State, g::Grid, p::ModelParameters, dt, melt = s.melt_open)

    fill!(mfls.aP, 0)
    fill!(mfls.aE, 0)
    fill!(mfls.aW, 0)
    fill!(mfls.aN, 0)
    fill!(mfls.aS, 0)
    fill!(mfls.rhs, 0)

    @parallel (1:g.nx, 1:g.ny) update_MFLS_b_diffusion_kernel!(s.mask, mfls.aP, mfls.aE, mfls.aW, mfls.aN, mfls.aS, mfls.rhs, s.b, melt, s.beta, s.abs_ub, s.A_visc, s.N, s.lc, s.D_x, s.D_y, p.rho_i, p.n_minus_1_exp, g.dx2, g.dy2, dt, s.bump, p.lr)

    return

end

# Slope of each GROUNDED cell's new gap in its own head under DiffusiveGapUpdate, rho_w g |dG/dN|: the cell's row of the
# gap solve (diffusive_gap) with the neighbours' new gaps b_next held, by a central difference in N as scheme_head_terms.
@parallel_indices (ix, iy) function gap_iterate_slope_kernel!(db_next, b_next, mask, b, melt_open, beta, abs_ub, A_visc, N, lc, D_x, D_y, rho_i, rho_w, ggrav, n_minus_1, dx2, dy2, b_min, b_max, gu, bump)
    nx, ny = size(mask, 1), size(mask, 2)
    if ix <= nx && iy <= ny
        if mask[ix, iy] == GROUNDED
            dt = gu.dt
            aE = (ix < nx && mask[ix+1, iy] == GROUNDED) ? dt * D_x[ix+1, iy] / dx2 : zero(dt)
            aW = (ix > 1  && mask[ix-1, iy] == GROUNDED) ? dt * D_x[ix, iy]   / dx2 : zero(dt)
            aN = (iy < ny && mask[ix, iy+1] == GROUNDED) ? dt * D_y[ix, iy+1] / dy2 : zero(dt)
            aS = (iy > 1  && mask[ix, iy-1] == GROUNDED) ? dt * D_y[ix, iy]   / dy2 : zero(dt)
            nb = (aE > 0 ? aE * b_next[ix+1, iy] : zero(dt)) + (aW > 0 ? aW * b_next[ix-1, iy] : zero(dt)) +
                 (aN > 0 ? aN * b_next[ix, iy+1] : zero(dt)) + (aS > 0 ? aS * b_next[ix, iy-1] : zero(dt))
            gcc = cell_gap(gu, bump[ix, iy])
            Nv = N[ix, iy]
            δ = 1e-6 * max(abs(Nv), oftype(Nv, 1e3)) # [Pa]
            args = (melt_open[ix, iy], beta[ix, iy], abs_ub[ix, iy], A_visc[ix, iy])
            Gm = diffusive_gap(gcc, b[ix, iy], b_min, b_max, args..., Nv - δ, lc[ix, iy], rho_i, n_minus_1, nb, aE + aW + aN + aS)
            Gp = diffusive_gap(gcc, b[ix, iy], b_min, b_max, args..., Nv + δ, lc[ix, iy], rho_i, n_minus_1, nb, aE + aW + aN + aS)
            db_next[ix, iy] = rho_w * ggrav * max(zero(Gm), (Gm - Gp) / (2δ)) # dG/dh = -rho_w g dG/dN >= 0
        else
            db_next[ix, iy] = zero(eltype(db_next))
        end
    end
    return
end

"""
$(TYPEDSIGNATURES)

The gap at the end of the step that the head rows of `DiffusiveGapUpdate` store, from the current head iterate:
solves SUHMO's coupled gap system ([`solve_b_diffusion!`](@ref), with the current `N`, `melt_open` and `D`) into `s.b_next`,
leaving the start-of-step gap `s.b` as it is, and each cell's slope in its own head into `s.db_next`
(`gap_iterate_slope_kernel!`). Called by [`refresh_head_dependents!`](@ref) (at the initial guess, or by
[`Picard_loop!`](@ref) itself outside `step!`, and after each head solve), once the melt and `D` are updated (with the melt of the previous iterate the head rows and the gap disagreed:
Helheim at 500 m took 31 to 274 iterations per step instead of 6 to 19), and under [`ImplicitUpwind`](@ref) also right
after `N`, for the transmissivity (Helheim with unfilled cavities: 106 iterations in 5 days instead of 227); a no-op for every
other gap coupling. The last call is at the converged head, so the step's own gap update ([`compute_b!`](@ref)) takes
`b_next` without solving again. A step of `K` iterations solves the gap system `K + 1` times, `2K + 2` under
`ImplicitUpwind`.

`melt` is the melt opening the gap system takes (default `s.melt_open`, the iterate's). The transmissivity's call passes
the start-of-step melt `s.melt_open0` (see [`store_start_of_step_melt!`](@ref)): with the iterate's melt the loop
melt -> gap -> K -> q -> melt closed inside the Picard iteration, with a gain of about `1.5 dt mdot/(rho_i W)`, and where
that exceeds 1 the iteration cycles instead of converging (Felden et al. Fig. 4 at dx = 0.125 m: a 7-iteration cycle at
the outlet cell on day 18.8). The head rows' call keeps the iterate's melt, so the water they store and the gap update
are unchanged.
"""
solve_gap_iterate!(::AbstractGapCoupling, ::AbstractDiffusionScheme, s::State, g::Grid, p::ModelParameters; melt = nothing) = s
function solve_gap_iterate!(gu::DiffusiveGapUpdate, ds::WithDiffusion, s::State, g::Grid, p::ModelParameters; melt = s.melt_open)
    solve_b_diffusion!(ds.ls, s, g, p, gu.dt, s.b_next, melt)
    @parallel gap_iterate_slope_kernel!(s.db_next, s.b_next, s.mask, s.b, melt, s.beta, s.abs_ub, s.A_visc, s.N, s.lc, s.D_x, s.D_y, p.rho_i, p.rho_w, p.g, p.n_minus_1_exp, g.dx2, g.dy2, p.b_min, p.b_max, gu, s.bump)
    return s
end

# The matrix-free matvec: y = A*x computed directly from the stencil
# coefficients, with no sparse matrix ever materialized. x/y arrive as flat
# Vectors (Krylov.jl's calling convention); reshape is a zero-copy view for a
# plain Vector/Matrix, so this costs nothing over indexing a Matrix directly.
@parallel_indices (ix, iy) function stencil_matvec_kernel!(y, aP, aE, aW, aN, aS, x)

    nx, ny = size(aP, 1), size(aP, 2)

    if ix <= nx && iy <= ny

        # remember the a's are matrix column entries for a given row so for a given row of the flat vector y, we have row (of matrix) times column (which is the flat x column vector) and this is what is represented here below
        yij = aP[ix, iy] * x[ix, iy]
        ix < nx && (yij -= aE[ix, iy] * x[ix+1, iy])
        ix > 1  && (yij -= aW[ix, iy] * x[ix-1, iy])
        iy < ny && (yij -= aN[ix, iy] * x[ix, iy+1])
        iy > 1  && (yij -= aS[ix, iy] * x[ix, iy-1])
        y[ix, iy] = yij

    end

    return
end

"""
$(TYPEDSIGNATURES)

Wraps a [`MatrixFreeLinearSystem`](@ref)'s stencil coefficients as a `LinearAlgebra`-compatible
linear operator (`eltype`, `size`, `mul!` are implemented below), so Krylov.jl's `cg!` can use it
directly without ever materializing a matrix.
"""
struct StencilOperator{F <: AbstractFloat, A <: AbstractMatrix{F}}
    aP::A
    aE::A
    aW::A
    aN::A
    aS::A
    nx::Int
    ny::Int
end

"""
$(TYPEDSIGNATURES)

Builds a `StencilOperator` view of `mfls`'s current coefficients.
"""
StencilOperator(mfls::MatrixFreeLinearSystem) = StencilOperator(mfls.aP, mfls.aE, mfls.aW, mfls.aN, mfls.aS, size(mfls.aP, 1), size(mfls.aP, 2))

# These four functions below are required by the cg! from Krylov.jl 
Base.eltype(::StencilOperator{F}) where F = F
Base.size(op::StencilOperator) = (op.nx * op.ny, op.nx * op.ny)
Base.size(op::StencilOperator, i::Int) = size(op)[i]

function LinearAlgebra.mul!(y::AbstractVector, op::StencilOperator, x::AbstractVector)
    x2 = reshape(x, op.nx, op.ny)
    y2 = reshape(y, op.nx, op.ny)
    @parallel stencil_matvec_kernel!(y2, op.aP, op.aE, op.aW, op.aN, op.aS, x2)
    return y
end

# Jacobi (diagonal) preconditioner: refresh a preallocated diagonal vector
# from whichever linear-system representation is in use. Passed to Krylov.jl
# as `M = Diagonal(d), ldiv = true`, so Krylov calls ldiv!(y, Diagonal(d), x)
# i.e. y = x ./ d -- LinearAlgebra.Diagonal already implements this, no
# custom preconditioner type needed.
"""
$(TYPEDSIGNATURES)

Refreshes the Jacobi (diagonal) preconditioner vector `d` from `sals`'s current diagonal
(`sals.M.nzval[sals.idxP]`). Passed to Krylov.jl as `M = Diagonal(d), ldiv = true`.
"""
function update_diag_precond!(d::AbstractVector, sals::SparseAssembledLinearSystem)
    nzval = sals.M.nzval
    idxP = sals.idxP
    @inbounds for i in eachindex(idxP)
        d[i] = nzval[idxP[i]]
    end
    return d
end

"""
$(TYPEDSIGNATURES)

Refreshes the Jacobi (diagonal) preconditioner vector `d` from `mfls`'s current `aP`, the
[`MatrixFreeLinearSystem`](@ref) counterpart of the `SparseAssembledLinearSystem` method above.
"""
function update_diag_precond!(d::AbstractVector, mfls::MatrixFreeLinearSystem)
    d .= vec(mfls.aP)
    return d
end

"""
$(TYPEDSIGNATURES)

Solves the linearized head equation for `h`, storing the result in `s.h` -- the
[`CholeskyDirectSolver`](@ref) method: rebuilds the system (`update_SALS_elliptic!`),
refactorizes in place, and solves via `\\` (see the module note on why not `ldiv!`). With `p.e_v > 0` the rows store
englacial water over the time step `dt` from `be_old`, the englacial water at its start (`englacial_storage_terms`); the
`dt = 0` default leaves the storage out (every solver method takes the same two arguments).
"""
function solve_elliptic_linear_system!(ls::CholeskyDirectSolver, s::State, g::Grid, p::ModelParameters, kfs::AbstractKFaceScheme, ds::AbstractDiffusionScheme = NoDiffusion(), gc::AbstractGapCoupling = ExplicitGapCoupling(), dt = 0, be_old = s.b_e)

    update_SALS_elliptic!(ls.sals, s, g, p, kfs, ds, gc, dt, be_old) # prepare the new linear system sparse matrix M and rhs

    cholesky!(ls.fact, Symmetric(ls.sals.M)) # refactorizes in-place, reusing ls.fact's symbolic factorization since the sparsity pattern never changes across Picard iterations/timesteps

    # NOT ldiv!(ls.h_vec, ls.fact, ls.sals.rhs): CHOLMOD's in-place ldiv! leaks native (non-GC-tracked)
    # memory on every call, regardless of whether the output buffer is reused or fresh -- confirmed
    # directly (JuliaSparse/SparseArrays.jl#726, unfixed as of Julia 1.12.7: RSS climbs ~56KB/call,
    # unrecoverable via GC.gc(), identical rate whether ls.h_vec is reused or a fresh vector is
    # passed each time). `\` avoids the leaky path entirely (confirmed flat RSS over 20k calls), at
    # the cost of one small ordinary (GC'd) Vector allocation per solve instead of an unbounded leak.
    ls.h_vec .= ls.fact \ ls.sals.rhs

    s.h .= reshape(ls.h_vec, g.nx, g.ny) # update h

end

"""
$(TYPEDSIGNATURES)

Solves `b`'s own coupled diffusion system (SUHMO Eq. 17) via `ls`, storing the (clamped to
`p.b_min`/`p.b_max`, same convention every other `compute_b!` method uses) result in `s.b` -- the
[`CholeskyDirectSolver`](@ref) method. `ls` here is the *second*, independent solver instance
bundled in [`WithDiffusion`](@ref) (built the same way as `h`'s own, e.g. a second
`CholeskyDirectSolver(grid)`) -- reuses `ls.h_vec` as a generic solve-result scratch buffer despite
its name; this instance never actually solves for `h`. `out` (default `s.b`) receives the result; `solve_gap_iterate!`
passes `s.b_next`, keeping the start-of-step gap. The CG methods warm-start from `s.b` either way.
"""
function solve_b_diffusion!(ls::CholeskyDirectSolver, s::State, g::Grid, p::ModelParameters, dt, out = s.b, melt = s.melt_open)

    update_SALS_b_diffusion!(ls.sals, s, g, p, dt, melt)

    cholesky!(ls.fact, Symmetric(ls.sals.M))

    ls.h_vec .= ls.fact \ ls.sals.rhs

    out .= clamp.(reshape(ls.h_vec, g.nx, g.ny), p.b_min, p.b_max)

end

"""
$(TYPEDSIGNATURES)

Solves SUHMO's gap system with an [`LUDirectSolver`](@ref), as the [`CholeskyDirectSolver`](@ref) method does. The
system is symmetric positive definite, so Cholesky is the cheaper choice; this method lets one LU solver type serve
both the (non-symmetric, [`ImplicitUpwind`](@ref)) head solve and the gap solve.
"""
function solve_b_diffusion!(ls::LUDirectSolver, s::State, g::Grid, p::ModelParameters, dt, out = s.b, melt = s.melt_open)
    update_SALS_b_diffusion!(ls.sals, s, g, p, dt, melt)
    lu_solve!(ls, vec(s.b))
    out .= clamp.(reshape(ls.h_vec, g.nx, g.ny), p.b_min, p.b_max)
end

"""
$(TYPEDSIGNATURES)

Solves the linearized elliptic equation for `h` with an [`LUDirectSolver`](@ref): rebuilds the system
(`update_SALS_elliptic!`), refactorizes in place and solves (lagged: by GMRES on the last factors, see the type).
"""
function solve_elliptic_linear_system!(ls::LUDirectSolver, s::State, g::Grid, p::ModelParameters, kfs::AbstractKFaceScheme, ds::AbstractDiffusionScheme = NoDiffusion(), gc::AbstractGapCoupling = ExplicitGapCoupling(), dt = 0, be_old = s.b_e)
    update_SALS_elliptic!(ls.sals, s, g, p, kfs, ds, gc, dt, be_old)
    lu_solve!(ls, vec(s.h))
    s.h .= reshape(ls.h_vec, g.nx, g.ny)
end

"""
Default relative tolerance of the Krylov head solves ([`CGIterativeSolver`](@ref), [`BiCGStabIterativeSolver`](@ref)):
`1e-4`, with absolute tolerance `0`.

Krylov.jl stops at `‖r‖ <= atol + rtol*‖r₀‖`, in the preconditioned residual norm (CG: `sqrt(r'M⁻¹r)`; BiCGStab:
`‖M⁻¹r‖₂`), where `r₀` is the residual of the warm start, the previous Picard iterate. The relative part therefore
asks for a fixed fraction of the current Picard update, so it tightens by itself as Picard converges, and it does
not need tying to the Picard tolerance. The absolute part is in the units of the rows (m/s on grounded rows, scaled
by the preconditioner), not in metres of head. With Krylov.jl's default `atol = sqrt(eps)` it dominated on Drang
Drung (100 m, 8 one-day steps, Picard `tol = 1e-6`). In Float64 it left the CG heads 0.2 mm from Cholesky's, and the
water-budget error 13 times Cholesky's. In Float32 (`sqrt(eps) = 3.5e-4`) it stopped CG almost at the warm start: the
Picard test then passed on a head 2-7 m off. With `atol = 0`, `rtol = 1e-3` and `1e-4` matched Cholesky to 0.1 mm
and 1e-6 mm, in fewer iterations than the old default. `1e-2` moved the heads by mm and raised the budget error
tenfold, and `1e-1` (BiCGStab, default sheet) failed 5 of 8 steps.
"""
const KRYLOV_RTOL = 1e-4

"""
$(TYPEDSIGNATURES)

Warns (at most 20 times per session) when Krylov.jl's `cg!` stopped without reaching its
tolerance -- the Picard loop cannot tell an unconverged linear solve from a converged one, so
without this it silently iterates to a wrong fixed point. Costs a single `Bool` read when the solve
converged; the warning itself sits in a separate `@noinline` function so it adds no code to the
hot path.
"""
@inline check_cg_converged(ws) = (ws.stats.solved || _warn_cg_not_converged(ws.stats); nothing)

@noinline _warn_cg_not_converged(stats) =
    @warn "CGIterativeSolver: CG stopped before converging -- the head solution is inaccurate (check the preconditioner or raise itmax)" niter = stats.niter status = stats.status maxlog = 20

# check_cg_converged's counterpart for BiCGStabIterativeSolver.
@inline check_krylov_converged(ws) = (ws.stats.solved || _warn_krylov_not_converged(ws.stats); nothing)

@noinline _warn_krylov_not_converged(stats) =
    @warn "BiCGStabIterativeSolver: BiCGStab stopped before converging -- the head solution is inaccurate (raise itmax or loosen rtol)" niter = stats.niter status = stats.status maxlog = 20

"""
$(TYPEDSIGNATURES)

Iterative solve via preconditioned conjugate gradient (Krylov.jl's `cg!`) -- valid for the
symmetric head matrix of every face scheme but [`ImplicitUpwind`](@ref) (`Simulation` refuses CG there).
Diffusion with one transmissivity per face plus a diagonal that is never negative (open OCEAN/LAND faces,
storage, the gap slope), with Dirichlet neighbours eliminated symmetrically, makes it positive
semidefinite. It is positive definite when each connected group of grounded cells has a positive
diagonal entry somewhere (see "Linear solvers" in Numerical details). Works over either linear-system representation
([`SparseAssembledLinearSystem`](@ref) or [`MatrixFreeLinearSystem`](@ref), chosen via the `LSy`
type parameter at construction, see the constructors below) and warm-starts from the previous
head each solve.

# Notes

`precond` picks the preconditioner: `nothing` for plain Jacobi, or an `AMGPreconditioner`/
`ChebyshevPreconditioner` (see `preconditioner.jl`) or [`AggregationMultigrid`](@ref) for a much
faster-converging one. AMG is the default for `SparseAssembledLinearSystem` (near mesh-independent CG
iteration counts; measured to consistently beat both plain Jacobi and Chebyshev) but is CPU/`SparseMatrixCSC`-only,
so `MatrixFreeLinearSystem` defaults to `AggregationMultigrid`, which runs on the GPU: on the filled sheet's test
case it needs 9-18 CG iterations from 80 x 20 to 800 x 200 cells, where Jacobi needs 190-1900, and a quiet step
takes 0.07-0.08 s on an A100 from 800 x 200 to 1600 x 400 cells (CUDSS: 0.10-0.24 s).

`rtol`/`atol` are CG's relative and absolute tolerances (defaults `Shakti.KRYLOV_RTOL` and `0`, see there for the
norm they apply to and why), `itmax` its iteration cap (`0`: Krylov.jl's default, twice the number of cells). The same
tolerances apply to `b`'s diffusion solve.
"""
struct CGIterativeSolver{LSy <: AbstractLinearSystem, WS, V <: AbstractVector, P, F <: AbstractFloat} <: AbstractIterativeSolver
    lsy::LSy # linear system can be SALS or MFLS (sparse assembled matrix or matrix free linear system)
    ws::WS # workspace
    precond_diag::V # Jacobi (diagonal) preconditioner, refreshed every solve -- same array type as lsy's rhs (Vector for SALS, backend-native for MatrixFreeLinearSystem)
    precond::P # `nothing` -> plain Jacobi (Diagonal(precond_diag)); ChebyshevPreconditioner/AMGPreconditioner -> see preconditioner.jl; AggregationMultigrid -> see multigrid.jl
    rtol::F    # CG relative tolerance, on the preconditioned residual norm of the warm start (see the constructors)
    atol::F    # CG absolute tolerance, in the same norm
    itmax::Int # CG iteration cap (0: Krylov.jl's default, twice the number of cells)
end

# Representation is chosen at construction time by passing the AbstractLinearSystem
# subtype itself, e.g. CGIterativeSolver(g, SparseAssembledLinearSystem) or
# CGIterativeSolver(g, MatrixFreeLinearSystem) -- same struct either way,
# dispatch on LSy in solve_elliptic_linear_system! picks the right solve path.
#
# CG is valid here because the assembled operator (every K-face scheme but
# ImplicitUpwind) is symmetric: diffusion with one transmissivity per face (see
# compute_K_face), and Dirichlet (OCEAN/LAND) neighbours are eliminated
# symmetrically (folded into rhs, see update_SALS_elliptic_kernel!/
# update_MFLS_elliptic_kernel!) rather than left as a one-sided matrix coupling.
# Its diagonal excess (open OCEAN/LAND faces, englacial storage, unfilled/uplifted
# cells, the gap slope gd) is never negative, so it is positive semidefinite, and
# positive definite when every connected group of GROUNDED cells has a positive
# excess somewhere. gd is 0 at N = 0 and where the clamped gap update is flat in N.
#
# amg = true (default) opts into AMGPreconditioner -- near mesh-independent
# CG iteration counts, at the cost of a hierarchy rebuild every amg_refresh_every
# solves (default 5; 1 rebuilds every solve) -- see preconditioner.jl's
# module-level note on AMGPreconditioner for the measured tradeoff and why
# reusing the hierarchy is safe, not just cheap. Measured to consistently beat both plain Jacobi and ChebyshevPreconditioner, from a
# near-initial-condition state (4.5-6.8 CG iterations from 64x64 to 512x512 vs
# Jacobi's 190-1587) all the way through peak seasonal channelization (24
# iterations vs Jacobi's 199 and Chebyshev's 71, at K max/min ratio ~14000;
# that Chebyshev figure predates the second-step fix in its ldiv!, which cut
# its iterations by ~8% elsewhere, and was not re-measured) -- hence the default.
# Passing chebyshev_degree an Int opts into ChebyshevPreconditioner instead
# -- see preconditioner.jl for why (GPU host-sync overhead) and how (Saad's
# Chebyshev semi-iteration, layered on top of the same Jacobi scaling); amg
# and chebyshev_degree are mutually exclusive (both are full replacements
# for Jacobi, not composable with each other). amg = false and
# chebyshev_degree = nothing together give plain Jacobi. amg is SALS-only
# (AlgebraicMultigrid.jl has no GPU array support), hence defaulting to
# false and not offered at all on the MatrixFreeLinearSystem constructor below,
# which defaults to AggregationMultigrid (multigrid.jl) instead: its V-cycle is
# symmetric (Galerkin coarsening with R = P', palindromic red-black sweeps), so
# it is a valid SPD preconditioner for CG.
"""
$(TYPEDSIGNATURES)

Builds a [`CGIterativeSolver`](@ref) over a [`SparseAssembledLinearSystem`](@ref) on grid `g`.
`amg = true` (default) opts into `AMGPreconditioner`; `chebyshev_degree` (an `Int`) opts into
`ChebyshevPreconditioner` instead (mutually exclusive with `amg`); both `false`/`nothing` gives
plain Jacobi. CPU-only, same reasoning as [`CholeskyDirectSolver`](@ref). `amg_refresh_every`
(default `5`; `1` rebuilds every solve) is forwarded to [`AMGPreconditioner`](@ref) -- see its
docstring and the module-level note in `preconditioner.jl` for the lagged-hierarchy amortization
it controls.
"""
function CGIterativeSolver(g::Grid{F}, ::Type{SparseAssembledLinearSystem}; chebyshev_degree::Union{Nothing, Int} = nothing, chebyshev_nsteps_estimate::Int = 15, chebyshev_bounds::Symbol = :gershgorin, chebyshev_eig_ratio = 30, amg::Bool = true, amg_refresh_every::Int = 5,rtol = KRYLOV_RTOL, atol = 0, itmax::Int = 0) where F

    # Krylov.jl's sparse matvec (SparseArrays.mul!) is CPU-only, same reasoning as CholeskyDirectSolver.
    backend != "Threads" && error("CGIterativeSolver(g, SparseAssembledLinearSystem) is CPU-only; use CGIterativeSolver(g, MatrixFreeLinearSystem) under the $backend backend.")

    (chebyshev_degree !== nothing && amg) && error("chebyshev_degree and amg are mutually exclusive preconditioner choices for CGIterativeSolver; pick one.")

    sals = SparseAssembledLinearSystem(g)
    ws = CgWorkspace(sals.M, sals.rhs)
    precond_diag = zeros(F, g.nx * g.ny)
    precond = if amg
        AMGPreconditioner(sals.M; refresh_every = amg_refresh_every)
    elseif chebyshev_degree !== nothing
        ChebyshevPreconditioner(sals.M, precond_diag, chebyshev_degree; nsteps_estimate = chebyshev_nsteps_estimate, bounds = chebyshev_bounds, eig_ratio = chebyshev_eig_ratio)
    else
        nothing
    end

    return CGIterativeSolver(sals, ws, precond_diag, precond, F(rtol), F(atol), itmax)

end

"""
$(TYPEDSIGNATURES)

Builds a [`CGIterativeSolver`](@ref) over a [`MatrixFreeLinearSystem`](@ref) on grid `g`
(GPU-capable). `multigrid = true` (default) preconditions with an [`AggregationMultigrid`](@ref) V-cycle
(`nsmooth`, `coarse_scale` are forwarded to it); `chebyshev_degree` (an `Int`, with `multigrid = false`) opts
into `ChebyshevPreconditioner`; `multigrid = false` alone gives plain Jacobi. `amg = true` errors --
`AMGPreconditioner` needs a `SparseMatrixCSC`, use the [`CGIterativeSolver`](@ref) constructor over
[`SparseAssembledLinearSystem`](@ref) instead.
"""
function CGIterativeSolver(g::Grid{F}, ::Type{MatrixFreeLinearSystem}; multigrid::Bool = true, nsmooth::Int = 2, coarse_scale = 2.0, chebyshev_degree::Union{Nothing, Int} = nothing, chebyshev_nsteps_estimate::Int = 15, chebyshev_bounds::Symbol = :gershgorin, chebyshev_eig_ratio = 30, amg::Bool = false, rtol = KRYLOV_RTOL, atol = 0, itmax::Int = 0) where F

    amg && error("AMGPreconditioner is CPU/SparseMatrixCSC-only (AlgebraicMultigrid.jl has no GPU array support); use CGIterativeSolver(g, SparseAssembledLinearSystem; amg = true) instead, or the default multigrid preconditioner here.")
    (chebyshev_degree !== nothing && multigrid) && error("chebyshev_degree and multigrid are mutually exclusive preconditioner choices for CGIterativeSolver; pass multigrid = false to use Chebyshev.")

    mfls = MatrixFreeLinearSystem(g)
    ws = CgWorkspace(g.nx * g.ny, g.nx * g.ny, typeof(mfls.rhs)) # storage type matches mfls.rhs, so it lands on the active backend (Array under Threads, MtlArray under Metal)
    precond_diag = @zeros(g.nx * g.ny)
    precond = if multigrid
        AggregationMultigrid(mfls; nsmooth, coarse_scale)
    elseif chebyshev_degree !== nothing
        ChebyshevPreconditioner(StencilOperator(mfls), precond_diag, chebyshev_degree; nsteps_estimate = chebyshev_nsteps_estimate, bounds = chebyshev_bounds, eig_ratio = chebyshev_eig_ratio)
    else
        nothing
    end

    return CGIterativeSolver(mfls, ws, precond_diag, precond, F(rtol), F(atol), itmax)

end

# One method per precond choice, made once at construction time (ls.precond's
# type), not re-decided per solve. Each `where` clause has to restate
# CGIterativeSolver's own parameter bounds (LSy <: AbstractLinearSystem,
# V <: AbstractVector) -- omitting them (or using bare `<:Any`) makes these
# ambiguous with each other instead of each strictly most-specific for its
# own P, and Julia silently picks the wrong one rather than erroring.
_cg_precond!(ls::CGIterativeSolver{LSy, WS, V, Nothing}) where {LSy <: AbstractLinearSystem, WS, V <: AbstractVector} = Diagonal(ls.precond_diag)

function _cg_precond!(ls::CGIterativeSolver{LSy, WS, V, <:ChebyshevPreconditioner}) where {LSy <: AbstractLinearSystem, WS, V <: AbstractVector}
    update_chebyshev_bounds!(ls.precond, ls.lsy.rhs) # cheap (nsteps_estimate matvecs), but real -- see preconditioner.jl for why this can't just be done once at construction
    return ls.precond
end

function _cg_precond!(ls::CGIterativeSolver{<:SparseAssembledLinearSystem, WS, V, <:AMGPreconditioner}) where {WS, V <: AbstractVector}
    update_amg!(ls.precond, ls.lsy.M) # hierarchy rebuild, not free -- see preconditioner.jl for why this can't just be done once at construction
    return ls.precond
end

"""
$(TYPEDSIGNATURES)

Solves the linearized elliptic equation for `h`, storing the result in `s.h` -- the
[`CGIterativeSolver`](@ref) over [`SparseAssembledLinearSystem`](@ref) method: rebuilds the
system, refreshes the preconditioner, and runs `cg!` warm-started from the current `s.h`.
"""
function solve_elliptic_linear_system!(ls::CGIterativeSolver{<:SparseAssembledLinearSystem}, s::State, g::Grid, p::ModelParameters, kfs::AbstractKFaceScheme, ds::AbstractDiffusionScheme = NoDiffusion(), gc::AbstractGapCoupling = ExplicitGapCoupling(), dt = 0, be_old = s.b_e)

    update_SALS_elliptic!(ls.lsy, s, g, p, kfs, ds, gc, dt, be_old) # prepare the new linear system sparse matrix M and rhs
    update_diag_precond!(ls.precond_diag, ls.lsy)
    precond_matrix = _cg_precond!(ls)

    # vec(s.h) as x0 warm-starts from the previous head instead of 0: cheap (Krylov just
    # copies it into its own Δx buffer) and correctness-neutral (Krylov converges to the
    # same solution regardless of x0), but the residual it starts from is usually much
    # smaller once h is already close to converged (late Picard iterations, or consecutive
    # time steps), so it typically needs fewer Krylov iterations.
    cg!(ls.ws, ls.lsy.M, ls.lsy.rhs, vec(s.h); M = precond_matrix, ldiv = true, rtol = ls.rtol, atol = ls.atol, itmax = ls.itmax) # solves in place, storing the result in the preallocated workspace ls.ws
    check_cg_converged(ls.ws)

    s.h .= reshape(ls.ws.x, g.nx, g.ny) # update h

end

"""
$(TYPEDSIGNATURES)

Solves `b`'s own coupled diffusion system (SUHMO Eq. 17), storing the (clamped) result in `s.b` --
the [`CGIterativeSolver`](@ref) over [`SparseAssembledLinearSystem`](@ref) method, warm-started
from the current `s.b` (a good starting guess: `b`'s own value from the previous timestep).
"""
function solve_b_diffusion!(ls::CGIterativeSolver{<:SparseAssembledLinearSystem}, s::State, g::Grid, p::ModelParameters, dt, out = s.b, melt = s.melt_open)

    update_SALS_b_diffusion!(ls.lsy, s, g, p, dt, melt)
    update_diag_precond!(ls.precond_diag, ls.lsy)
    precond_matrix = _cg_precond!(ls)

    cg!(ls.ws, ls.lsy.M, ls.lsy.rhs, vec(s.b); M = precond_matrix, ldiv = true, rtol = ls.rtol, atol = ls.atol, itmax = ls.itmax)
    check_cg_converged(ls.ws)

    out .= clamp.(reshape(ls.ws.x, g.nx, g.ny), p.b_min, p.b_max)

end

"""
$(TYPEDSIGNATURES)

Solves the linearized elliptic equation for `h`, storing the result in `s.h` -- the
[`CGIterativeSolver`](@ref) over [`MatrixFreeLinearSystem`](@ref) method, using
`StencilOperator` as `cg!`'s matvec.
"""
function solve_elliptic_linear_system!(ls::CGIterativeSolver{<:MatrixFreeLinearSystem}, s::State, g::Grid, p::ModelParameters, kfs::AbstractKFaceScheme, ds::AbstractDiffusionScheme = NoDiffusion(), gc::AbstractGapCoupling = ExplicitGapCoupling(), dt = 0, be_old = s.b_e)

    update_MFLS_elliptic!(ls.lsy, s, g, p, kfs, ds, gc, dt, be_old)
    update_diag_precond!(ls.precond_diag, ls.lsy)
    precond_matrix = _cg_precond!(ls)

    cg!(ls.ws, StencilOperator(ls.lsy), ls.lsy.rhs, vec(s.h); M = precond_matrix, ldiv = true, rtol = ls.rtol, atol = ls.atol, itmax = ls.itmax)
    check_cg_converged(ls.ws)

    s.h .= reshape(ls.ws.x, g.nx, g.ny) # update h

end

"""
$(TYPEDSIGNATURES)

Solves `b`'s own coupled diffusion system (SUHMO Eq. 17), storing the (clamped) result in `s.b` --
the [`CGIterativeSolver`](@ref) over [`MatrixFreeLinearSystem`](@ref) method, using
`StencilOperator` as `cg!`'s matvec, warm-started from the current `s.b`.
"""
function solve_b_diffusion!(ls::CGIterativeSolver{<:MatrixFreeLinearSystem}, s::State, g::Grid, p::ModelParameters, dt, out = s.b, melt = s.melt_open)

    update_MFLS_b_diffusion!(ls.lsy, s, g, p, dt, melt)
    update_diag_precond!(ls.precond_diag, ls.lsy)
    precond_matrix = _cg_precond!(ls)

    cg!(ls.ws, StencilOperator(ls.lsy), ls.lsy.rhs, vec(s.b); M = precond_matrix, ldiv = true, rtol = ls.rtol, atol = ls.atol, itmax = ls.itmax)
    check_cg_converged(ls.ws)

    out .= clamp.(reshape(ls.ws.x, g.nx, g.ny), p.b_min, p.b_max)

end

"""
$(TYPEDSIGNATURES)

Matrix-free BiCGStab (Krylov.jl's `bicgstab!`) over a [`MatrixFreeLinearSystem`](@ref), preconditioned by an
[`AggregationMultigrid`](@ref) V-cycle (or Jacobi with `multigrid = false`): the GPU-resident solver for the
non-symmetric head matrix of [`ImplicitUpwind`](@ref) (the default sheet), which [`CGIterativeSolver`](@ref) cannot
solve. Every array lives on the active backend and the solve warm-starts from the current head.

# Notes

BiCGStab rather than GMRES: on the default sheet's head matrix GMRES with Jacobi needed 6-10 times BiCGStab's
iterations even with 100 vectors kept, and its memory grows with the restart length. Jacobi leaves the iteration count
growing with the grid (about 750 at 400 x 100 cells, 1500-1900 at 800 x 200), and on a GPU each iteration costs about
0.5 ms of kernel launches and reductions whatever the grid size, so a quiet 800 x 200 step took 3 s on an A100. The
multigrid V-cycle holds the count at 5-12 from 80 x 20 to 1600 x 400 cells (8-11 on Helheim, against Jacobi's 290) for
about 1.5 ms per application: on an A100 a quiet step took 0.16 s at 800 x 200 and 0.19 s at 1600 x 400, against 2.4 s
for [`LUDirectSolver`](@ref) on the CPU at 800 x 200 and 0.12 s / 0.45 s for `CUDSSDirectSolver` (fields on the CPU,
the factorization on the GPU). `nsmooth` and `coarse_scale` are passed to [`AggregationMultigrid`](@ref); the defaults
(2 sweeps, scale 2) gave the fewest iterations. `rtol`/`atol` are the relative and absolute residual tolerances
(defaults `Shakti.KRYLOV_RTOL` and `0`),
`itmax` the iteration cap (`0`: Krylov.jl's default, twice the number of cells). A solve that
stops before its tolerance warns, as [`CGIterativeSolver`](@ref)'s does.
"""
struct BiCGStabIterativeSolver{LSy <: MatrixFreeLinearSystem, WS, P, F <: AbstractFloat} <: AbstractIterativeSolver
    lsy::LSy
    ws::WS
    precond::P # AggregationMultigrid (the default) or a Jacobi Diagonal, refreshed every solve
    rtol::F
    atol::F
    itmax::Int
end

"""
$(TYPEDSIGNATURES)

Builds a [`BiCGStabIterativeSolver`](@ref) on grid `g`, every array on the active backend.
"""
function BiCGStabIterativeSolver(g::Grid{F}, ::Type{MatrixFreeLinearSystem} = MatrixFreeLinearSystem; multigrid::Bool = true, nsmooth::Int = 2, coarse_scale = 2.0, rtol = KRYLOV_RTOL, atol = 0, itmax::Int = 0) where F
    itmax >= 0 || error("itmax must be >= 0 (0: Krylov.jl's default), got $itmax")
    mfls = MatrixFreeLinearSystem(g)
    ws = BicgstabWorkspace(g.nx * g.ny, g.nx * g.ny, typeof(mfls.rhs))
    precond = multigrid ? AggregationMultigrid(mfls; nsmooth, coarse_scale) : Diagonal(@zeros(g.nx * g.ny))
    return BiCGStabIterativeSolver(mfls, ws, precond, F(rtol), F(atol), itmax)
end

refresh_precond!(P::Diagonal, mfls::MatrixFreeLinearSystem) = update_diag_precond!(P.diag, mfls)

supports_nonsymmetric(::BiCGStabIterativeSolver) = true

"""
$(TYPEDSIGNATURES)

Solves the linearized head equation for `h`, storing the result in `s.h` -- the [`BiCGStabIterativeSolver`](@ref)
method: rebuilds the stencil coefficients (with the water-depth Newton terms under [`ImplicitUpwind`](@ref)) and runs
`bicgstab!` warm-started from the current `s.h`.
"""
function solve_elliptic_linear_system!(ls::BiCGStabIterativeSolver, s::State, g::Grid, p::ModelParameters, kfs::AbstractKFaceScheme, ds::AbstractDiffusionScheme = NoDiffusion(), gc::AbstractGapCoupling = ExplicitGapCoupling(), dt = 0, be_old = s.b_e)

    update_MFLS_elliptic!(ls.lsy, s, g, p, kfs, ds, gc, dt, be_old)
    refresh_precond!(ls.precond, ls.lsy)

    bicgstab!(ls.ws, StencilOperator(ls.lsy), ls.lsy.rhs, vec(s.h); M = ls.precond, ldiv = true, rtol = ls.rtol, atol = ls.atol, itmax = ls.itmax)
    check_krylov_converged(ls.ws)

    s.h .= reshape(ls.ws.x, g.nx, g.ny)

end
