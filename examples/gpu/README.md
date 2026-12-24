# GPU acceleration

Three decks that check the GPU backend and measure what it is worth. Nothing
here is specific to a backend: the same decks and the same sweep drive the
NVIDIA and the Apple Silicon builds, and the binary names its own in the lines
that are compared. The full documentation is in
[manual/GPU.md](../../manual/GPU.md); this is the short version.

The binary has to be built with a backend compiled in:

```sh
cmake -S ../.. -B ../../build-cuda \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DENABLE_CUDA=ON
cmake --build ../../build-cuda -j8
```

Substitute `-DENABLE_METAL=ON` and `build-metal` on a Mac; everything below is
otherwise unchanged.

## 1. Does it work?

```sh
export FI_PROVIDER=tcp
../../build-cuda/genesis4 validate.in
```

A steady-state run with the shot noise off, which tracks the GPU and the CPU
side by side and compares them every step. Takes a few seconds. The last line
is the answer:

```
CUDA  vs CPU over 1104 steps: max relative error, field 0.000212, beam 3.18e-06
Metal vs CPU over 1104 steps: max relative error, field 0.000207, beam 3.18e-06
```

That is the FP32 round-off level accumulated over the whole undulator. The two
backends land within a few percent of each other because they are the same
arithmetic; they are not identical to the last bit, because their block
reductions fold a warp in a different order. Anything above about `1e-3` means
the backend is broken on your machine rather than merely less precise.

## 2. What is it worth?

`sase_cpu.in` and `sase_gpu.in` are the same 500-slice SASE run, 10 m of
ARAMIS at `ngrid = 256`, with the same shot-noise seed. They differ only in the
`gpu` flag.

```sh
export FI_PROVIDER=tcp
mpirun -n 8 ../../build-cuda/genesis4 sase_cpu.in
mpirun -n 8 ../../build-cuda/genesis4 sase_gpu.in
python3 compare.py sase_cpu.out.h5 sase_gpu.out.h5
```

**Use the same number of ranks for both**, or rank counts that give the same
number of slices. The shot noise does not depend on the rank count, but Genesis
pads the slice count to a multiple of it, so this deck has 500 slices at one
rank and 504 at eight. The slices they share are the same, but `compare.py` skips
arrays whose shapes differ, and the averages under `Global` cover a different
window.

Wall clock end to end, on a Core Ultra 9 285K with 24 cores and an RTX 5080,
and on an M3 Max with 12 performance cores and a 40-core GPU:

| ranks | 285K, CPU | RTX 5080 | M3 Max, CPU | M3 Max GPU |
|---:|---:|---:|---:|---:|
| 1 | 268.0 s | 3.6 s | 309.1 s | 5.2 s |
| 8 | 35.8 s | 2.2 s | | |
| 12 | | | 35.2 s | 4.4 s |
| 16 | 25.6 s | | | |

So the RTX 5080 is worth about 17x all sixteen cores and about 190x one of them,
on the tracking loop alone. **Extra MPI ranks against one card do not help**:
the line printed at the end of the run reports the device already saturated at
one rank, so the ranks only divide up work they then queue for. Several *cards*
do help, and are used by running one rank against each — see
[manual/GPU.md](../../manual/GPU.md#running-on-more-than-one-gpu).

A steady-state deck is worth trying too, since that is where an interactive
parameter scan usually lives. `validate.in` with `gpu_validate` switched off is
one slice over 1104 steps.

`export FI_PROVIDER=tcp` is not optional *if* your MPICH talks through
libfabric, which conda's macOS build does by default. Its default provider
busy-polls while it waits, and the faster the compute the more of the machine
that wastes: a factor of four even on a serial run with no MPI communication in
it at all.

Check before assuming it applies to you, because the variable is a libfabric
one and a build configured `ch4:ucx` never reaches libfabric:

```sh
mpichversion | grep Device      # ch4:ofi -> set it; ch4:ucx -> it does nothing
```

On a UCX build the equivalent knob is `UCX_TLS`, and `UCX_TLS=self,sm` keeps a
single-node run out of the InfiniBand path. `UCX_LOG_LEVEL=error` silences the
RoCE probe warnings UCX emits at startup on a cluster, which are harmless.

`compare.py` needs `h5py` and `numpy`, which the conda environment used to
*build* Genesis will not have unless you add them
(`conda install -c conda-forge h5py numpy`). Any environment that can read the
output files will do. It reports amplitudes, centroids and phases separately,
because a plain relative error is misleading for the last two — see
[manual/GPU.md](../../manual/GPU.md#what-agreement-to-expect).

## 3. Is it right for *my* deck?

`validate.in` checks one configuration. `sweep.py` checks seventy-three, which
is what you want before trusting the backend with something you care about:

```sh
python3 sweep.py --genesis ../../build-cuda/genesis4 --workdir /tmp/g4sweep
```

It writes every deck itself, so it needs nothing but the binary and an
interpreter with `h5py`. `--only` takes a regular expression if you want a
subset, and `--tier step` or `--tier run` selects one of the two main kinds of
check.

The **step** tier runs `gpu_validate = true`, so the CPU and the GPU take the
same step from the same state and the difference is reported before it can
grow. This isolates the error of a single step, and it is the tier that will
name the physics you have got wrong. It cannot see a residency bug, because it
copies the GPU state back to the host every step and so silently repairs
anything that should have been transferred and was not.

The **run** tier therefore runs the whole undulator twice, once on each device,
and compares the output files. An end-to-end difference cannot be judged
against a fixed tolerance, because it depends on how many steps the deck takes
and on how much round-off each one contributes. On a 10 m ARAMIS deck the
on-axis intensity difference grows smoothly from 5.5e-08 at the entrance to
2.9e-02 at the exit, five orders of magnitude, with no step anywhere along the
way, and raising `npart` sixteenfold does not move it.

Nor can it be judged against a small perturbation of the input. Scaling the
seed power by one part in 1e7 moves the answer by only one part in 1e6, because
a uniform scale is very nearly an eigenmode of the amplifier and so is barely
amplified — a tempting control that measures nothing.

Each case is therefore run a third time under `gpu_validate`, which reports the
largest single-step difference and the number of steps. Their product is what
would result if every step's round-off added coherently, which is the worst
that round-off alone can do, and the end-to-end difference has to stay under
it. A missed transfer is a finite error rather than a round-off one, so it goes
straight through the bound.

Both tiers compare the GPU against the CPU, which cannot police a quantity
whose CPU value is itself too small or too chaotic to compare against. A
bunching factor at a high harmonic is both: early in a run it is a cancelling
sum near zero, where two correct answers differ relatively by order one, and
late in a saturating run it is chaotic, so it exceeds any round-off bound
however the deck is arranged.

A **paired** case therefore runs the same deck twice on the GPU with one option
changed, and requires the datasets that option cannot legitimately reach to
come out the same. No CPU reference is involved. `aux_slot_layout` uses this on
the diagnostic buffer, where the bunching factors and the auxiliary beam
extrema are neighbours and the extrema are skipped entirely when their output
is switched off: turning them off has to leave every bunching factor exactly
where it was. The tolerance is 1e-6 rather than zero because the source
deposition uses atomic adds, so a long run is not bit-reproducible even against
itself; a paired deck is kept short enough to stay clear of that.

Every case is checked against what it is supposed to do, so the runs that are
*expected* to fail count as passes: the `refuse_*` cases must each die with the
error message that names the keyword at fault. Every other case must stay
on the GPU for the whole run, and a fallback to the CPU is a failure, since it
would otherwise hide an unported element behind a correct answer.
