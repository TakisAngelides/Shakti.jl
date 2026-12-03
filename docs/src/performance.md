# [Performance](@id Performance)

Wall times of the example runs, from `docs/make_figures.jl`.

* GPU: one NVIDIA A100, `CUDSSDirectSolver(grid; structure = :general)`.
* CPU: 8 threads on a 128-core node, `LUDirectSolver(grid)`.
* Both with `PicardSolver(500, 1e-6, ...)` and four output fields written at the first and last step.
* Total is the wall time of `run!` for the whole simulation, all steps; per step is total divided by
  the number of steps. Compilation is excluded: each run does a one-step warm-up first.

Options:

* defaults: `UnfilledCavities()`, `IceUplift()`, `SheetTopPotential()`, `"implicit_upwind"` faces,
  `ConsistentGapCoupling()`, `b_min = 1e-6`, `b_max = Inf`.
* Shakti: the original equations, `FilledCavities()`, `NoUplift()`, `BedPotential()`,
  `ExplicitGapCoupling()`, `b_min = 1e-3`, and `"arithmetic"` faces (the default without unfilled
  cavities or uplift). Drang Drung and the ice sheets also use `b_max = 1`, the cap of ISSM. Without it
  the Greenland runs stop with a gap runaway.
* Helheim and Drang Drung use the physical constants of their ISSM runs (see their pages); the ice
  sheets use the default constants.

| Example | Options | Grid | Grounded cells | Steps | `dt` | Simulated | GPU total | GPU per step | CPU total | CPU per step |
|---|---|---|---|---|---|---|---|---|---|---|
| Greenland 16 km | defaults | 106 x 181 | 7 632 | 365 | 1 day | 1 year | 8.3 s | 23 ms | 39.5 s | 108 ms |
| Greenland 16 km | Shakti | 106 x 181 | 7 632 | 365 | 1 day | 1 year | 12.7 s | 35 ms | 1.3 min | 215 ms |
| Greenland 8 km | defaults | 211 x 361 | 29 724 | 365 | 1 day | 1 year | 32.4 s | 89 ms | 4.8 min | 784 ms |
| Greenland 8 km | Shakti | 211 x 361 | 29 724 | 365 | 1 day | 1 year | 38.8 s | 106 ms | 8.5 min | 1.4 s |
| Antarctica 32 km | defaults | 191 x 191 | 11 853 | 365 | 1 day | 1 year | 17.6 s | 48 ms | 2.2 min | 356 ms |
| Antarctica 32 km | Shakti | 191 x 191 | 11 853 | 365 | 1 day | 1 year | 17.8 s | 49 ms | 3.0 min | 488 ms |
| Antarctica 16 km | defaults | 381 x 381 | 47 263 | 365 | 1 day | 1 year | 70.4 s | 193 ms | 15.3 min | 2.5 s |
| Antarctica 16 km | Shakti | 381 x 381 | 47 263 | 365 | 1 day | 1 year | 86.3 s | 236 ms | 20.2 min | 3.3 s |
| Thwaites | defaults | 288 x 345 | 51 672 | 365 | 1 day | 1 year | 43.7 s | 120 ms | 8.3 min | 1.4 s |
| Thwaites | Shakti | 288 x 345 | 51 672 | 365 | 1 day | 1 year | 27.7 s | 76 ms | 4.8 min | 795 ms |
| Drang Drung | defaults | 102 x 200 | 2 695 | 8 760 | 1 h | 1 year | 1.3 min | 8.7 ms | 6.5 min | 45 ms |
| Drang Drung | Shakti | 102 x 200 | 2 695 | 8 760 | 1 h | 1 year | 55.0 s | 6.3 ms | 5.2 min | 35 ms |
| Helheim | defaults | 134 x 104 | 8 199 | 17 520 | 30 min | 1 year | 2.7 min | 9.3 ms | 14.0 min | 48 ms |
| Helheim | Shakti | 134 x 104 | 8 199 | 17 520 | 30 min | 1 year | 1.4 min | 4.8 ms | 7.6 min | 26 ms |

* Every step of every run converges.
* The cost is set by the number of Picard iterations a step, times one sparse direct solve of the
  head system. At the end of the year the defaults need one to four iterations a step on the ice
  sheets, the original equations five to nine.
* On Helheim the defaults need 1.8 Picard iterations a step on average over the year, the original
  equations 1.1. At the end both take one.
* The GPU is 5 to 14 times faster than the CPU here, more on the larger grids.
