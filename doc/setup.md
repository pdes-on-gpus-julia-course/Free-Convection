# Running the code

Use Julia 1.12 from the repository root. The examples use Bash; in PowerShell set variables with
`$env:USE_GPU = "true"`. We used CUDA.jl 6.5, ParallelStencil 0.17, ImplicitGlobalGrid 0.18 and MPI.jl 0.20.

## Short run on a laptop

The `test/e2e` environment contains MPI and the VTK writer but no CUDA or plotting packages.

```bash
julia --project=test/e2e -e 'using Pkg; Pkg.instantiate()'
julia --project=test/e2e -t 2 examples/run_convection.jl
```

Three steps on a 40³ grid write `out/cpu_1r_bottom_40x40x40_3/convection.pvd`.
With two MPI processes:

```bash
julia --project=test/e2e -e 'using MPI; run(`$(MPI.mpiexec()) -n 2 $(Base.julia_cmd()) --project=test/e2e -t 2 examples/run_convection.jl`)'
```

Grid sizes are per process, so two processes along x give a 78 × 40 × 40 global grid.

## One GPU

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
USE_GPU=true NX=96 NY=48 NZ=48 NT=300 NOUT=10 julia --project=. examples/run_convection.jl
```

| Variable | Default | Meaning |
|---|---|---|
| `USE_GPU` | `false` | CUDA instead of CPU threads |
| `NX`, `NY`, `NZ` | 40 | local grid size, including the overlap |
| `NT`, `NOUT` | 3, 20 | number of time steps and output interval |
| `HEATING` | `bottom` | `bottom`, `internal` or `mixed` |
| `HSTAR` | 0 or 2 | dimensionless heat source (0 for bottom heating) |
| `HIDE_COMM` | `true` | overlap the velocity exchange with the interior update (needs NX > 32, NY > 8, NZ > 8) |
| `OUTPUT_DIR` | automatic | output folder under `out/` |
| `PROFILE` | `false` | only time the Stokes kernels and halo exchange |

## Viewing the result

```bash
python -m pip install pyvista pyvistaqt PySide6-Essentials
python scripts/view_pvd.py out/cpu_1r_bottom_40x40x40_3/convection.pvd
```

The viewer shows three movable slices or a band between two isotherms. Add
`--step -1 --screenshot out/snapshot.png` for a non-interactive image.

## Daint

[scripts/slurm/sbatch_mpi_gpu.sh](../scripts/slurm/sbatch_mpi_gpu.sh) uses the course allocation and the Julia
uenv with one task per GPU and CUDA-aware MPI. The solver assumes each rank sees exactly one GPU.

```bash
USE_GPU=true NT=30 NOUT=10 sbatch --nodes=2 --ntasks-per-node=4 scripts/slurm/sbatch_mpi_gpu.sh examples/run_convection.jl
```

The benchmark commands are listed in [results/README.md](../results/README.md).

## Tests

These are the commands CI runs. Run the two `smoke_decomp.jl` lines in this order, because the first saves the
single-process field that the second compares against.

```bash
julia --project=test -e 'using Pkg; Pkg.instantiate()'
julia --project=test/e2e -e 'using Pkg; Pkg.instantiate()'
julia --project=test -t 2 test/runtests.jl
julia --project=test/e2e -t 2 test/smoke_single.jl
julia --project=test/e2e -t 2 test/smoke_mpi.jl
julia --project=test/e2e -t 2 test/smoke_smooth.jl
julia --project=test/e2e -t 2 test/smoke_decomp.jl
julia --project=test/e2e -e 'using MPI; run(`$(MPI.mpiexec()) -n 2 $(Base.julia_cmd()) --project=test/e2e -t 2 test/smoke_decomp.jl`)'
```

On a CUDA machine, `julia --project=. test/smoke_gpu.jl` checks the GPU solver against the same reference.

What each test checks is described in [validation.md](validation.md), together with the commands for the two benchmark verifications.

## Documentation

The pages in `doc/md/` are generated from the source files with Literate.jl. After changing a source file run

```bash
julia --project=doc/literate -e 'using Pkg; Pkg.instantiate()'
julia --project=doc/literate doc/literate/make.jl
```

and commit the updated pages; CI checks that they are up to date.

The website is built from README.md, `doc/` and `doc/md/` with Documenter.jl and deployed by
`.github/workflows/docs.yml` on every push to main. To build it locally (deployment is skipped):

```bash
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```
