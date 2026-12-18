# [GPU programming](@id gpu_lecture)

::: info 

**Setup used for the measurements**

All timings in this lecture were measured on an **Apple M4 Pro** (20-core GPU, 273 GB/s unified memory, 14-core CPU) with Julia 1.13.5, Metal.jl 1.13.0, KernelAbstractions.jl 0.10.9 and Atomix.jl 1.7.0. The CPU baselines are single-threaded unless said otherwise; BLAS used 10 threads.

The **KernelAbstractions** code was run on this machine with `MetalBackend()`. If you switch the backend to `CUDABackend()` (or `ROCBackend()`, `oneAPIBackend()`, `CPU()`), the same code runs on other hardware. The **CUDA** code shows the same algorithms written with CUDA.jl directly. We did not re-run it for this version, so it has no timings.

GPU timings on the M4 Pro vary a lot between runs: the median is often 1.5–2× the minimum, because the GPU clocks down between launches. We therefore report the **minimum** time, measured with `@belapsed` around a synchronized call.

:::

GPU code is written either directly against a vendor package (`CUDA.jl`, `AMDGPU.jl`, `Metal.jl`, `oneAPI.jl`) or once against **KernelAbstractions.jl**, which compiles the same kernel for any of them. Throughout the lecture we show both side by side.

## How a GPU differs from a CPU

### Two design goals: latency vs. throughput

A **CPU** is built to finish *one* stream of instructions as fast as possible. Most of a CPU core's area therefore goes to hiding latency, not to arithmetic units:

![cpu die](skylake_core_die.png)

* **superscalar, out-of-order execution** with register renaming and a reorder buffer, so that independent instructions run in parallel;
* **branch prediction and speculative execution**, so that the pipeline does not wait for a branch to resolve. When the prediction is wrong, the speculative work is thrown away, but it still leaves traces in the caches. This is what side-channel attacks such as Spectre[^spectre] exploit;
* **large, automatically managed caches** (three levels), kept coherent across all cores;
* a memory management unit, interrupts, privilege levels: everything an operating system needs.

A **GPU** is built for *throughput*. The original workload was rendering: a 4K image (3840 × 2160 = 8.3 M pixels) at 60 fps means computing about 0.5 G pixels per second, roughly as

```julia
for (i, j) in Iterators.product(1:2160, 1:3840)
    image[i, j] = compute_intensity(i, j)
end
```

where every iteration is independent and contains few branches. Instead of making one thread fast, a GPU runs *many* simple threads and keeps enough of them in flight that some are always ready to compute. The difficult parts (scheduling the work, using the memory well) are left to the programmer and the compiler.

### The hardware

![nvidia-gpu](nvidia-gpu.jpg)

The schematic above is an older (Fermi-generation) NVIDIA GPU, but the structure has not changed:

1. The chip consists of many **streaming multiprocessors (SMs)**, which share an **L2 cache** and DRAM. A modern data-centre GPU has about 100–140 SMs. Apple calls the same unit a "GPU core", and the M4 Pro has 20 of them.
2. Threads are executed in groups of 32 called **warps** (Apple: *SIMD-group*, KernelAbstractions: *sub-group*). One instruction is issued for a whole warp at a time, and all 32 threads run it on their own data. NVIDIA calls this model **SIMT** (single instruction, multiple threads). A modern SM has four warp schedulers, so it issues instructions for four warps per cycle, not one instruction for the whole SM.
3. SIMT vs. the SIMD units of a CPU:
    * The programming model of SIMT is *scalar*: you write code for one thread, and the hardware groups the threads. In SIMD you write vector code (or hope that the compiler vectorizes it).
    * SIMT threads may read *any* addresses. But if the 32 addresses of a warp are not adjacent, the load is split into many memory transactions and becomes slow (see [coalescing](@ref gpu_coalescing) below).
4. Each SM has a large **register file**: 64 K 32-bit registers (256 KB) on every NVIDIA GPU since Kepler. It is shared by all threads resident on the SM. With the maximum of 2048 resident threads (A100, H100) a thread can use 32 registers. A kernel that needs more registers lowers the number of threads that fit on the SM: its **occupancy**.
5. Each SM has its own **shared memory**, a small (up to 228 KB on H100, 32 KB per threadgroup on the M4 Pro) scratchpad that the *programmer* manages explicitly. Shared memory is split into **32 banks**: 32 threads accessing 32 different banks are served in one step, but two threads hitting the same bank are served one after the other (a *bank conflict*). Besides shared memory there are ordinary hardware caches (L1 per SM, L2 shared by all SMs). L1 caches of different SMs are *not* kept coherent, which keeps the hardware simple.
6. Switching between warps costs nothing, because every resident warp keeps its own registers. This is the basis of **latency hiding** (below).
7. GPUs do have virtual memory and an MMU (that is how unified memory works). What they lack is everything else an OS needs: interrupts, system calls, access to devices.

A few limits you run into when writing kernels:

| | NVIDIA (compute capability 8.0 / 9.0) | Apple M4 Pro |
|:--|:--:|:--:|
| threads per warp / SIMD-group | 32 | 32 |
| max threads per block / threadgroup | 1024 | 1024 |
| max resident threads per SM | 2048 | — |
| 32-bit registers per SM | 65 536 | — |
| shared memory per block / threadgroup | up to 163 KB / 227 KB | 32 KB |
| memory bandwidth | 1.6–2 TB/s (A100), 3.35 TB/s (H100) | 273 GB/s |

### Execution model

The work is described as a **kernel**, the body of a parallel `for` loop:

```julia
for i in 1:N
    kernel!(result, i)
end
```

`kernel!` cannot return a value: it writes its result into a preallocated array. Every iteration is a **thread**. Threads are grouped into **blocks** (KernelAbstractions: *workgroups*, Metal: *threadgroups*), and all blocks together form the **grid** (KernelAbstractions: *ndrange*).

![grid block thread](grid_block_thread.png)

(The figure uses CUDA C's 0-based indices. In Julia, `threadIdx().x`, `blockIdx().x` and `@index` start at 1.)

* A block always runs on a single SM. Its threads can therefore share the SM's shared memory and wait for each other at a barrier (`sync_threads()` / `@synchronize`).
* Different blocks cannot synchronize with each other within a kernel. The only way to combine their results is atomics, or a second kernel.
* A block is executed as warps of 32 threads, so a block size that is a multiple of 32 avoids half-empty warps. It is a recommendation, not a requirement.
* The number of items `N` is usually not a multiple of the block size. The last block then contains threads that must do nothing, hence the `if i <= N` that you will see in every CUDA kernel.

| CUDA.jl | KernelAbstractions.jl | Metal | meaning |
|:--|:--|:--|:--|
| thread | work-item | thread | one iteration |
| warp | sub-group | SIMD-group | 32 threads executed together |
| block | workgroup | threadgroup | runs on one SM, can synchronize |
| grid | ndrange | grid | all threads of one launch |
| `threadIdx().x` | `@index(Local)` | `thread_position_in_threadgroup` | index within the block |
| `blockIdx().x` | `@index(Group)` | `threadgroup_position_in_grid` | index of the block |
| `blockDim().x` | `@groupsize()[1]` | `threads_per_threadgroup` | size of the block |
| `sync_threads()` | `@synchronize()` | `threadgroup_barrier` | barrier within the block |
| `CuStaticSharedArray` | `@localmem` | threadgroup memory | shared memory |

**Divergence.** All threads of a warp share one instruction stream. If they take different branches of an `if`, the warp executes *both* branches one after the other, with the threads of the other branch masked out:

![simt](simt-divergence.png)

Since Volta, every thread has its own program counter, so diverged threads may be interleaved and reconverge more flexibly. This is also why warp-level intrinsics take an explicit mask of participating threads (`shfl_down_sync(0xffffffff, ...)`). The cost is unchanged: a divergent warp does the work of both branches.

**Latency hiding.** A load from GPU memory takes hundreds of cycles. Instead of waiting, the scheduler switches to another warp whose operands are ready. Because the switch is free, it can happen every cycle:

![latency hiding](latency-hiding.jpg)

[image taken from](https://iq.opengenus.org/key-ideas-that-makes-graphics-processing-unit-gpu-so-fast/)

This only works if there are *enough* warps resident on each SM. A GPU needs tens of thousands of threads in flight to be busy, and this is one of the main reasons why small problems run slowly on a GPU. We will measure it below.

**Asynchronous execution.** Launching a kernel only *enqueues* it. Control returns to the CPU immediately, and the CPU waits only when it needs the result (copying it back, or an explicit `synchronize()`). When benchmarking, always wrap the GPU code in `CUDA.@sync` / `Metal.@sync`, otherwise you measure only how long it takes to enqueue the work.

### Memory bandwidth and arithmetic intensity

For most kernels the question is not how many FLOP/s the GPU has, but how fast data can be moved. A useful model is the **roofline**: a kernel performing `F` floating-point operations per `B` bytes of memory traffic (its *arithmetic intensity* `F/B`) cannot run faster than

```math
\text{performance} \le \min\left(\text{peak FLOP/s},\; \frac{F}{B} \times \text{peak bandwidth}\right).
```

* Summing an array of `Float32` performs 1 addition per 4 bytes read, an intensity of 0.25 FLOP/byte. On the M4 Pro that limits it to 0.25 × 273 GB/s ≈ 68 GFLOP/s, a tiny fraction of the GPU's compute. Reduction, `map`, broadcasting and copying are **memory bound**: the best we can hope for is to read the data at full bandwidth.
* Multiplying two `n × n` matrices performs `2n³` operations on `3n²` numbers, so its intensity grows with `n`. Matrix multiplication is **compute bound**, and it is the operation where GPUs shine (and which tensor cores accelerate further).

Throughout the lecture we will therefore report the **effective bandwidth** of our kernels (bytes that must be read ÷ time) and compare it with the 273 GB/s of the M4 Pro.

## [Using the GPU without writing kernels](@id gpu_lecture_no_kernel)

Thanks to multiple dispatch, many programs run on a GPU unchanged, once the data are moved there: convert `Array` to `CuArray` (CUDA), `MtlArray` (Metal), `ROCArray` (AMD) or `oneArray` (Intel). Operations on these arrays dispatch to GPU implementations.

::: tabs

== CUDA

```julia
using CUDA, BenchmarkTools

x = randn(Float32, 1000, 1000)
y = randn(Float32, 1000, 1000)
cx = CuArray(x)
cy = CuArray(y)
x * y ≈ Array(cx * cy)

@btime $x * $y
@btime $cx * $cy                # only enqueues the work!
@btime CUDA.@sync $cx * $cy
@btime Array(CuArray($x) * CuArray($y))
```

== KernelAbstractions

```julia
using Metal, BenchmarkTools     # or CUDA, AMDGPU, oneAPI

x = randn(Float32, 1000, 1000)
y = randn(Float32, 1000, 1000)
cx = MtlArray(x)
cy = MtlArray(y)
x * y ≈ Array(cx * cy)

@btime $x * $y
@btime $cx * $cy                # only enqueues the work!
@btime Metal.@sync $cx * $cy
@btime Array(MtlArray($x) * MtlArray($y))
```

:::

| | time | throughput |
|:--|--:|--:|
| CPU (OpenBLAS, 10 threads) | 2.10 ms | 0.95 TFLOP/s |
| GPU, without synchronization | 5.7 μs | — |
| GPU, `Metal.@sync` | 0.65 ms | 3.1 TFLOP/s |
| GPU including both transfers | 2.23 ms | |
| `Array(MtlArray(x))` (round trip of one matrix) | 0.21 ms | |

* The unsynchronized 5.7 μs is the time to *enqueue* the multiplication, not to compute it.
* On the GPU the multiplication itself is about 3× faster than on the 10-threaded CPU. Including the transfers there is no gain at all. Data should be moved to the GPU once, and as much of the computation as possible should happen there. (On the M4 Pro, CPU and GPU share the same memory, but `MtlArray(x)` still allocates a new buffer and copies `x` into it.)

Because kernels are compiled from Julia code, operations parametrized by *your* function also run on the GPU: broadcasting, `map`, `reduce`, `mapreduce`, `accumulate`, `sort`, ...

```julia
sin.(cx) .^ 2 .+ cos.(cx) .^ 2
map(x -> sin(x)^2 + cos(x)^2, cx)
reduce(max, cx)
reduce(max, cx, dims = 1)
```

The function passed to `map` or to a broadcast *becomes* a kernel, so it has to obey the rules of kernel code (no allocations, no dynamic dispatch, see [below](@ref gpu_lecture_inspect)). The library also chooses the launch configuration for you, and it may not be the best for your problem.

How you write an expression decides how many kernels run. The following example is adapted from [Tim Besard's talk at JuliaCon 2023](https://www.youtube.com/watch?v=Q8fj8QbVpZM):

```julia
l2(x, y)  = sqrt(sum((x - y) .^ 2))
l2b(x, y) = sqrt(sum((x .- y) .^ 2))
l2m(x, y) = sqrt(mapreduce((xᵢ, yᵢ) -> (xᵢ - yᵢ)^2, +, x, y))
```

| | GPU | CPU |
|:--|--:|--:|
| `l2`: `x - y`, then `.^2`, then `sum` | 615 μs | 191 μs |
| `l2b`: fused `(x .- y) .^ 2`, then `sum` | 393 μs | 130 μs |
| `l2m`: one `mapreduce` | 122 μs | 137 μs |

`l2` launches three kernels and allocates two temporary arrays. `l2b` fuses the broadcast into one kernel and one temporary. `l2m` is a single kernel with no temporary. On a 1000 × 1000 matrix the arithmetic is negligible, and the time is dominated by kernel launches and memory allocation. Only the fused version beats the CPU.

Where the GPU shines is a lot of independent work per element, which is exactly the rendering workload it was designed for. Take the Julia set from the lecture on multi-threading, with all types forced to 32 bits (GPUs are much slower at `Float64`, and Apple GPUs do not support it at all):

```julia
function juliaset_pixel(i, j, n)
  c = ComplexF32(-0.79f0, 0.15f0)
  z = ComplexF32(-2f0 + (j-1)*4f0/(n-1), -2f0 + (i-1)*4f0/(n-1))
  for k in UnitRange{Int32}(0:255)
    abs2(z) > 4f0 && return k % UInt8
    z = z*z + c
  end
  return UInt8(255)
end

n = Int32(1000)
is = collect(Int32, 1:n)'
js = collect(Int32, 1:n)
img = juliaset_pixel.(is, js, n)                    # CPU

gis, gjs = MtlArray(is), MtlArray(js)               # or CuArray
gimg = juliaset_pixel.(gis, gjs, n)                 # GPU: the same function
Array(gimg) == img
```

| | time |
|:--|--:|
| CPU, single thread | 21.5 ms |
| GPU (`Metal.@sync`) | 454 μs |
| GPU including both transfers | 498 μs |

The GPU is 47× faster, and we did not write anything GPU-specific: `juliaset_pixel` is an ordinary Julia function, compiled once for the CPU and once for the GPU.

### When the GPU is not worth it

A kernel launch has a fixed cost. On the M4 Pro, launching an *empty* kernel and waiting for it takes **83 μs**. Launching 100 empty kernels and waiting once takes 246 μs, that is about 1.6 μs per kernel once the queue is full. This fixed cost decides from which size the GPU pays off:

| `N` (`Float32`) | `sum` on CPU | `sum` on GPU |
|--:|--:|--:|
| 2¹⁶ (256 KB) | 2.6 μs | 125 μs |
| 2²⁰ (4 MB) | 41.5 μs | 137 μs |
| 2²² (16 MB) | 172 μs | 173 μs |
| 2²⁴ (64 MB) | 765 μs | 389 μs |
| 2²⁶ (256 MB) | 3.29 ms | 1.16 ms |
| 2²⁸ (1 GB) | 13.6 ms | 4.25 ms |

On this machine the GPU wins only for arrays above about 16 MB. The CPU's single-threaded `sum` reaches about 80–100 GB/s, which is not so far from the 273 GB/s that both processors share. (A discrete GPU has its own, much faster memory, so the gap is larger there, but you pay for copying the data over PCIe.)

The same fixed cost makes code that launches *many small* kernels slow. Consider a "segmented sum", which sums columns of a matrix within each of 1110 bags (consecutive ranges of columns) of very different lengths:

```julia
using Random
Random.seed!(1)
lens = vcat(rand(1:10, 1000), rand(11:100, 100), rand(101:1000, 10))
offs = cumsum(vcat(0, lens))
bags = [offs[i]+1:offs[i+1] for i in eachindex(lens)]
x = randn(Float32, 128, offs[end])

function segsum(x, bags)
  o = similar(x, size(x, 1), length(bags))
  for (i, b) in enumerate(bags)
    o[:, i] .= vec(sum(@view(x[:, b]), dims = 2))
  end
  o
end

gx = MtlArray(x)                                  # or CuArray(x)
segsum(x, bags)                                   # CPU: 234 μs
Metal.@sync segsum(gx, bags)                      # GPU: 8.9 ms
Metal.@sync MtlArray(segsum(Array(gx), bags))     # GPU → CPU → GPU: 379 μs
```

The same generic code runs on the GPU, but 38× slower than on the CPU. A profiler shows why:

::: tabs

== CUDA

```julia
CUDA.@profile segsum(gx, bags)
```

== KernelAbstractions

```julia
Metal.@profile segsum(gx, bags)
```

:::

```
Device-side activity: GPU was busy 17.66 ms (6.44% of wall-clock)
┌──────────┬────────────┬───────┬──────────────────────────────────────┬────────────────────────────┐
│ Time (%) │ Total time │ Calls │ Time distribution                    │ Name                       │
├──────────┼────────────┼───────┼──────────────────────────────────────┼────────────────────────────┤
│    3.50% │     9.6 ms │   932 │   10.3 µs ± 7.46   (   3.5 ‥ 144.63) │ gpu_by_thread_kernel!      │
│    2.80% │    7.68 ms │  1110 │   6.92 µs ± 12.07  (  2.87 ‥ 382.46) │ broadcast_cartesian_static │
│    0.21% │  579.24 µs │    92 │    6.3 µs ± 3.38   (  2.63 ‥ 12.79)  │ gpu_foreachindex_kernel!   │
│    0.17% │  457.92 µs │    77 │   5.95 µs ± 0.89   (  4.08 ‥ 8.5)    │ gpu_tiled_strided_kernel!  │
│    0.03% │   94.17 µs │     9 │  10.46 µs ± 3.55   (  5.62 ‥ 14.25)  │ gpu_by_block_kernel!       │
└──────────┴────────────┴───────┴──────────────────────────────────────┴────────────────────────────┘
```

2220 tiny kernels are launched, two per bag, and the GPU is busy for only 6 % of the time. Copying the data to the CPU, computing there and copying back is 23× faster, even though it sounds like a bad idea. The real fix is to write *one* kernel for the whole operation, which we do [below](@ref gpu_segsum).

::: info 

**Profilers**

Both `CUDA.jl` and `Metal.jl` ship an **integrated profiler** (`CUDA.@profile` / `Metal.@profile`). It prints a table of host-side API calls and of device-side kernels, as above. Add `trace=true` to get a chronological trace.

For more detail, use the vendor tools: **NVIDIA Nsight Systems** (timeline of the whole application: kernel launches, transfers, CPU/GPU utilization), **NVIDIA Nsight Compute** (a single kernel in depth: occupancy, registers per thread, memory throughput, bank conflicts) and **Xcode Instruments** for Metal. Start Julia under the profiler, e.g. `nsys launch --trace=cuda,nvtx julia`, then use `CUDA.@profile external=true ...` (Metal: `Metal.@profile external=true ...`). Mark regions of your code with `NVTX.@range "name" ...` to find them in the timeline (see [this example](profile_nn.jl)). Profile a function at least twice, so that compilation does not show up in the trace.

:::

### Scalar indexing

Accessing a single element of a GPU array from the CPU (`cx[1]`) means a full round trip for one number. In a loop it is disastrous, so GPU arrays throw an error on scalar indexing outside the REPL. When you really need it (for example to read a single result), allow it explicitly:

```julia
CUDA.@allowscalar cb[1]        # or GPUArrays.@allowscalar, Metal.@allowscalar
```

or copy the whole (small) array back with `Array(cb)`.

## [Writing your own kernels](@id gpu_lecture_yes_kernel)

When no combination of array operations does what you need efficiently, you write a kernel. A kernel is the body of the loop; inside it, each thread first computes which iteration it is:

::: tabs

== CUDA

```julia
using CUDA

function vadd!(c, a, b)
  i = threadIdx().x + (blockIdx().x - 1) * blockDim().x
  if i <= length(c)
    @inbounds c[i] = a[i] + b[i]
  end
  return
end

a = CUDA.rand(Float32, 10_000)
b = CUDA.rand(Float32, 10_000)
c = similar(a)
@cuda threads=256 blocks=cld(length(c), 256) vadd!(c, a, b)
c ≈ a .+ b
```

== KernelAbstractions

```julia
using KernelAbstractions, Metal     # or CUDA, AMDGPU, oneAPI

@kernel function vadd!(c, @Const(a), @Const(b))
  i = @index(Global)
  @inbounds c[i] = a[i] + b[i]
end

a = MtlArray(rand(Float32, 10_000))
b = MtlArray(rand(Float32, 10_000))
c = similar(a)
backend = get_backend(a)            # MetalBackend(); CUDABackend(), CPU(), ...
vadd!(backend, 256)(c, a, b, ndrange = length(c))
c ≈ a .+ b
```

:::

* The kernel returns `nothing`; the result is written into the preallocated `c`.
* `@cuda threads=256 blocks=...` launches the kernel: 256 threads per block and as many blocks as needed to cover `c`. Like any launch, it is asynchronous.
* `10_000` is not divisible by 256, so the last block contains threads past the end of the arrays. In CUDA we have to skip them with `if i <= length(c)`. KernelAbstractions does this check for us: work-items outside of `ndrange` do not execute the body.
* In KernelAbstractions, the kernel is first instantiated for a backend and a workgroup size, `vadd!(backend, 256)`, and then called with the `ndrange`. The same kernel runs on any backend, including `CPU()`, which is handy for debugging. `@Const` marks an argument as read-only, which lets the backend use read-only caches.

**Choosing the block size.** The best block size depends on the kernel (registers, shared memory) and on the GPU. CUDA.jl can ask the driver for a configuration that maximizes occupancy:

::: tabs

== CUDA

```julia
kernel = @cuda launch=false vadd!(c, a, b)
config = launch_configuration(kernel.fun)
threads = min(length(c), config.threads)
blocks = cld(length(c), threads)
kernel(c, a, b; threads, blocks)
```

== KernelAbstractions

```julia
vadd!(backend)(c, a, b, ndrange = length(c))  # no workgroup size: chosen at launch
```

:::

### [Memory coalescing](@id gpu_coalescing)

When the 32 threads of a warp load 32 *adjacent* 4-byte numbers, the hardware serves them with a few wide memory transactions. When the addresses are far apart, each thread needs its own transaction, and most of the bytes transferred are wasted. The rule is: **adjacent threads should access adjacent memory.**

In Julia, arrays are column-major, so the *first* index should be the one that varies between neighbouring threads. The two kernels below both copy an 8192 × 8192 matrix, and differ only in which index varies fastest between threads:

::: tabs

== CUDA

```julia
function copy_coalesced!(B, A)
  i = threadIdx().x + (blockIdx().x - 1) * blockDim().x   # i varies fastest
  j = threadIdx().y + (blockIdx().y - 1) * blockDim().y
  @inbounds B[i, j] = A[i, j]
  return
end

function copy_strided!(B, A)
  j = threadIdx().x + (blockIdx().x - 1) * blockDim().x   # j varies fastest
  i = threadIdx().y + (blockIdx().y - 1) * blockDim().y
  @inbounds B[i, j] = A[i, j]
  return
end

n = 8192                    # divisible by the block size, so no bounds check is needed
A = CUDA.rand(Float32, n, n); B = similar(A)
CUDA.@sync @cuda threads=(256, 1) blocks=(n ÷ 256, n) copy_coalesced!(B, A)
CUDA.@sync @cuda threads=(256, 1) blocks=(n ÷ 256, n) copy_strided!(B, A)
CUDA.@sync @cuda threads=(16, 16) blocks=(n ÷ 16, n ÷ 16) copy_strided!(B, A)
```

== KernelAbstractions

```julia
@kernel function copy_coalesced!(B, @Const(A))
  i, j = @index(Global, NTuple)   # i varies fastest
  @inbounds B[i, j] = A[i, j]
end

@kernel function copy_strided!(B, @Const(A))
  j, i = @index(Global, NTuple)   # j varies fastest
  @inbounds B[i, j] = A[i, j]
end

n = 8192
A = MtlArray(rand(Float32, n, n)); B = similar(A)
backend = get_backend(A)
Metal.@sync copy_coalesced!(backend, (256, 1))(B, A, ndrange = size(A))
Metal.@sync copy_strided!(backend, (256, 1))(B, A, ndrange = size(A))
```

:::

| workgroup shape | coalesced | strided |
|:--|--:|--:|
| (256, 1) | 2.55 ms (211 GB/s) | 5.59 ms (96 GB/s) |
| (16, 16) | 2.62 ms (205 GB/s) | 2.62 ms (205 GB/s) |

(Bandwidth counts both the read and the write.) With a 256 × 1 workgroup the strided version is 2.2× slower. With a 16 × 16 workgroup the difference disappears: the 16 threads that read neighbouring rows of the same column now share cache lines, and the cache absorbs the strided pattern. Coalescing is a property of *which* addresses the threads of a warp touch, so it depends on both the indexing and the launch shape.

::: warning 

**Measure, do not assume** 
The "obvious" demonstration of coalescing, where each thread sums one *row* (coalesced) or one *column* (strided) of the matrix, gives the opposite result on the M4 Pro. Row sums take 2.66 ms and column sums 1.63 ms. Each thread reads its column sequentially, so a cache line fetched for one iteration serves the next 31. Rules of thumb tell you where to look; the profiler tells you what happens.

:::

### [Example: segmented sum as one kernel](@id gpu_segsum)

Back to the segmented sum. One kernel replaces the 2220 launches: thread `(r, k)` sums row `r` of bag `k`. Neighbouring threads differ in `r`, so they read neighbouring elements `x[r, j]`, and the loads are coalesced.

::: tabs

== CUDA

```julia
function segsum_kernel!(o, x, starts, stops)
  r = threadIdx().x          # row, 1:128
  k = blockIdx().x           # bag
  acc = zero(eltype(o))
  for j in starts[k]:stops[k]
    @inbounds acc += x[r, j]
  end
  @inbounds o[r, k] = acc
  return
end

Random.seed!(1)
lens = vcat(rand(1:10, 1000), rand(11:100, 100), rand(101:1000, 10))
offs = cumsum(vcat(0, lens))
bags = [offs[i]+1:offs[i+1] for i in eachindex(lens)]
x = randn(Float32, 128, offs[end])

starts = CuArray(Int32.(offs[1:end-1] .+ 1)); stops = CuArray(Int32.(offs[2:end]))
o = CUDA.zeros(Float32, 128, length(bags))
@cuda threads=128 blocks=length(bags) segsum_kernel!(o, gx, starts, stops)
```

== KernelAbstractions

```julia
@kernel function segsum_kernel!(o, @Const(x), @Const(starts), @Const(stops))
  r, k = @index(Global, NTuple)        # row, bag
  acc = zero(eltype(o))
  for j in starts[k]:stops[k]
    @inbounds acc += x[r, j]
  end
  @inbounds o[r, k] = acc
end

Random.seed!(1)
lens = vcat(rand(1:10, 1000), rand(11:100, 100), rand(101:1000, 10))
offs = cumsum(vcat(0, lens))
bags = [offs[i]+1:offs[i+1] for i in eachindex(lens)]
x = randn(Float32, 128, offs[end])
gx = MtlArray(x)

starts = MtlArray(Int32.(offs[1:end-1] .+ 1)); stops = MtlArray(Int32.(offs[2:end]))
o = Metal.zeros(Float32, 128, length(bags))
segsum_kernel!(get_backend(o), (128, 1))(o, gx, starts, stops, ndrange = size(o))
```

:::

This takes **333 μs**: 27× faster than the generic version, but no faster than the round trip to the CPU. The reason is **load imbalance**. Most bags have fewer than 10 columns, but the 10 longest ones have up to 1000. The threads of a long bag perform up to 1000 *dependent* loads one after another, and the whole kernel waits for them. There are too few such threads to hide the latency of each load.

The fix is to split long bags into chunks of at most `L` columns. Each chunk becomes its own group of threads, and the partial sums are added to the output with an **atomic** addition (several chunks write to the same `o[r, k]`, see below):

::: tabs

== CUDA

```julia
function segsum_chunks!(o, x, bag, starts, stops)
  r = threadIdx().x
  c = blockIdx().x           # chunk
  acc = zero(eltype(o))
  for j in starts[c]:stops[c]
    @inbounds acc += x[r, j]
  end
  CUDA.@atomic o[r, bag[c]] += acc
  return
end


L = 16
chunks = [(k, first(r), last(r)) for (k, b) in enumerate(bags) for r in Iterators.partition(b, L)]

```

== KernelAbstractions

```julia
using Atomix

@kernel function segsum_chunks!(o, @Const(x), @Const(bag), @Const(starts), @Const(stops))
  r, c = @index(Global, NTuple)      # row, chunk
  acc = zero(eltype(o))
  for j in starts[c]:stops[c]
    @inbounds acc += x[r, j]
  end
  @inbounds Atomix.@atomic o[r, bag[c]] += acc
end

L = 16
chunks = [(k, first(r), last(r)) for (k, b) in enumerate(bags) for r in Iterators.partition(b, L)]

bag = MtlArray([c[1] for c in chunks])
starts = MtlArray([c[2] for c in chunks])
stops = MtlArray([c[3] for c in chunks])
gx = MtlArray(x)
segsum_chunks!(get_backend(o), (128, 1))(o, gx, bag, starts, stops, ndrange = size(o))
```

:::


| version | time |
|:--|--:|
| CPU, single thread | 234 μs |
| generic code on GPU (2220 kernels) | 8.9 ms |
| GPU → CPU → GPU | 379 μs |
| one kernel, one group per bag | 333 μs |
| one kernel, chunks of ≤ 16 columns (incl. zeroing `o`) | 131 μs |

Chunks of 8 to 64 columns all take 130–165 μs. About 83 μs of each GPU time is the fixed cost of launching and waiting.

## Case study: reduction

`vadd!` and the copies are "embarrassingly parallel": every thread works alone. **Reduction**, computing a single number such as `sum(x)` from all elements, is the simplest operation where threads have to *cooperate*. Writing it well uses every level of the hierarchy: threads, warps, blocks and the grid. The exposition follows the [JuliaCon 2021 GPU workshop](https://github.com/maleadt/juliacon21-gpu_workshop/blob/main/deep_dive/CUDA.ipynb).

We sum `N = 2²⁶` `Float32` numbers (256 MB). Each element has to be read once, so the time is bounded below by `4N` bytes / 273 GB/s = **0.98 ms**. We will see how close we get.

::: tabs

== CUDA

```julia
using CUDA, BenchmarkTools
x = rand(Float32, 2^26)
cx = CuArray(x)
cb = CUDA.zeros(Float32, 1)
```

== KernelAbstractions

```julia
using KernelAbstractions, Metal, Atomix, BenchmarkTools
x = rand(Float32, 2^26)
cx = MtlArray(x)
cb = Metal.zeros(Float32, 1)
backend = get_backend(cx)
```

:::

### Single thread

::: tabs

== CUDA

```julia
function reduce_singlethread!(op, b, a)
  acc = b[1]
  for i in eachindex(a)
    @inbounds acc = op(acc, a[i])
  end
  b[1] = acc
  return
end

@cuda threads=1 reduce_singlethread!(+, cb, cx)
```

== KernelAbstractions

```julia
@kernel function reduce_singlethread!(op, b, @Const(a))
  acc = b[1]
  for i in eachindex(a)
    @inbounds acc = op(acc, a[i])
  end
  b[1] = acc
end

reduce_singlethread!(backend, 1)(+, cb, cx, ndrange = 1)
```

:::

This is correct but uses one thread out of tens of thousands: on 2²⁰ elements (4 MB) it takes 75 ms, about 1800× slower than the CPU. Notice also that the result differs from `sum(x)` in the last digits. The kernel adds the numbers left to right, like `foldl(+, x)`, while `sum` adds them pairwise. Floating-point addition is not associative, so *every* parallel reduction changes the result slightly.

### Atomics

An **atomic** operation reads, modifies and writes a memory location as one indivisible step, so that concurrent updates from many threads are not lost. The simplest parallel reduction lets every thread add its element to the result atomically:

::: tabs

== CUDA

```julia
function reduce_atomic!(b, a)
  i = threadIdx().x + (blockIdx().x - 1) * blockDim().x
  if i <= length(a)
    CUDA.@atomic b[1] += a[i]
  end
  return
end

@cuda threads=256 blocks=cld(length(cx), 256) reduce_atomic!(cb, cx)
```

== KernelAbstractions

```julia
@kernel function reduce_atomic!(b, @Const(a))
  i = @index(Global)
  @inbounds Atomix.@atomic b[1] += a[i]
end

reduce_atomic!(backend, 256)(cb, cx, ndrange = length(cx))
```

:::

Atomics to a single address are serialized by the hardware, so this approach is usually very slow. In the previous version of this lecture, on an RTX 2080 Ti, it was 90× slower than the best kernel. On the M4 Pro it is surprisingly good: 3.64 ms, 74 GB/s, only about 3× slower than the best kernel below. Atomic addition is fixed to `+` here. Atomics exist only for a few operators and types.

### Parallel tree reduction

To use many threads *and* avoid contention, we reduce pairwise in a tree, halving the number of active threads in each step:

![parallel reduction](parallel_reduction.png)

[^reduction]

Each block reduces its own `2 × blockDim` elements, overwriting the input array (make a copy first if you need it). Before every level the threads of the block wait for each other at a barrier, so that the results of the level below are complete. To see what happens, we print the operations of a single block of 8 threads reducing 16 numbers:

::: tabs

== CUDA

```julia
function reduce_block_print!(a)
  elements = 2 * blockDim().x
  t = threadIdx().x
  d = 1
  while d < elements
    sync_threads()
    index = 2d * (t - 1) + 1
    if index + d <= elements
      @cuprintln("d=$d thread $t: a[$index] += a[$(index + d)]")
      a[index] += a[index + d]
    end
    d *= 2
  end
  return
end

a = CuArray(1:16)
@cuda threads=8 reduce_block_print!(a)
CUDA.@allowscalar a[1]         # 136
```

== KernelAbstractions

```julia
@kernel function reduce_block_print!(a)
  elements = 2 * prod(@groupsize())
  t = @index(Local)
  d = 1
  while d < elements
    @synchronize()
    index = 2d * (t - 1) + 1
    if index + d <= elements
      @print("d=", d, " thread ", t, ": a[", index, "] += a[", index + d, "]\n")
      a[index] += a[index + d]
    end
    d *= 2
  end
end

a = MtlArray(collect(1:16))
reduce_block_print!(get_backend(a), 8)(a, ndrange = 8)
Array(a)[1]                    # 136
```

:::

```
d=1 thread 1: a[1] += a[2]
d=1 thread 2: a[3] += a[4]
...
d=1 thread 8: a[15] += a[16]
d=2 thread 1: a[1] += a[3]
d=2 thread 2: a[5] += a[7]
d=2 thread 3: a[9] += a[11]
d=2 thread 4: a[13] += a[15]
d=4 thread 1: a[1] += a[5]
d=4 thread 2: a[9] += a[13]
d=8 thread 1: a[1] += a[9]
```

* There are `log₂(16) = 4` levels, and in each one half of the remaining threads go idle. This is unavoidable in a reduction.
* The barrier must be reached by *all* threads of the block. A `sync_threads()` inside an `if` that only some threads enter hangs or gives wrong results.
* `@cuprintln` / `@print` print from inside a kernel, which is useful for debugging small examples.

With several blocks, every block reduces its part of the array, and its first thread adds the block's result to the output atomically. Now there is one atomic operation per block instead of one per element:

::: tabs

== CUDA

```julia
function reduce_block_global!(op, b, a)
  elements = 2 * blockDim().x
  offset = 2 * (blockIdx().x - 1) * blockDim().x
  t = threadIdx().x
  d = 1
  while d < elements
    sync_threads()
    index = 2d * (t - 1) + 1
    @inbounds if index + d <= elements && offset + index + d <= length(a)
      a[offset + index] = op(a[offset + index], a[offset + index + d])
    end
    d *= 2
  end
  if t == 1
    CUDA.@atomic b[1] += a[offset + 1]
  end
  return
end

ca = copy(cx)                  # the kernel overwrites its input
@cuda threads=1024 blocks=cld(length(ca), 2048) reduce_block_global!(+, cb, ca)
```

== KernelAbstractions

```julia
@kernel function reduce_block_global!(op, b, a)
  elements = 2 * prod(@groupsize())
  offset = 2 * (@index(Group) - 1) * prod(@groupsize())
  t = @index(Local)
  d = 1
  while d < elements
    @synchronize()
    index = 2d * (t - 1) + 1
    @inbounds if index + d <= elements && offset + index + d <= length(a)
      a[offset + index] = op(a[offset + index], a[offset + index + d])
    end
    d *= 2
  end
  if t == 1
    @inbounds Atomix.@atomic b[1] += a[offset + 1]
  end
end

ca = copy(cx)                  # the kernel overwrites its input
gs = 1024
reduce_block_global!(backend, gs)(+, cb, ca, ndrange = gs * cld(length(ca), 2gs))
```

:::

::: warning 

**Partial workgroups and `@synchronize`**
Notice the `ndrange = gs * cld(...)`: we round the number of work-items up to a multiple of the workgroup size and let the kernel itself check the bounds. If the last workgroup is only partially inside `ndrange`, its work-items outside the range skip the body, but `@synchronize` needs every work-item of the group to arrive. With KernelAbstractions 0.10.9 on Metal, such a launch failed with an `UndefVarError` thrown inside the kernel.

:::

This takes 3.70 ms, *no faster than the atomic version*. The whole reduction runs in global memory: every level reads and writes the array again.

### Shared memory and sequential addressing

Two changes make the block-level tree cheaper:

1. Each thread loads its two elements from global memory **once**, adds them, and stores the sum in **shared memory**. The tree then works entirely in shared memory, and the input array is not modified.
2. **Sequential addressing**: in each step, thread `t` adds element `t + s` to element `t`, with `s` halving each time. In the tree above, the active threads access elements `2d` apart, so at `d = 1, 2, 4, …` they hit the same shared-memory banks (bank conflicts), and the active threads are scattered over all warps. With sequential addressing the active threads are always the first `s` threads (whole warps), and they access consecutive elements (different banks).

::: tabs

== CUDA

```julia
function reduce_localmem!(op, b, a, neutral)
  gs = blockDim().x            # has to be a power of two, at most 1024
  t = threadIdx().x
  i = (blockIdx().x - 1) * 2gs + t
  shmem = CuStaticSharedArray(eltype(b), 1024)
  v1 = i <= length(a) ? @inbounds(a[i]) : neutral
  v2 = i + gs <= length(a) ? @inbounds(a[i + gs]) : neutral
  @inbounds shmem[t] = op(v1, v2)
  sync_threads()
  s = gs ÷ 2
  while s > 0
    if t <= s
      @inbounds shmem[t] = op(shmem[t], shmem[t + s])
    end
    sync_threads()
    s ÷= 2
  end
  if t == 1
    CUDA.@atomic b[1] += shmem[1]
  end
  return
end

@cuda threads=1024 blocks=cld(length(cx), 2048) reduce_localmem!(+, cb, cx, 0f0)
```

== KernelAbstractions

```julia
@kernel function reduce_localmem!(op, b, @Const(a), neutral)
  gs = prod(@groupsize())      # has to be a power of two, at most 1024
  t = @index(Local)
  i = (@index(Group) - 1) * 2gs + t
  shmem = @localmem eltype(b) (1024,)
  v1 = i <= length(a) ? @inbounds(a[i]) : neutral
  v2 = i + gs <= length(a) ? @inbounds(a[i + gs]) : neutral
  @inbounds shmem[t] = op(v1, v2)
  @synchronize()
  s = gs ÷ 2
  while s > 0
    if t <= s
      @inbounds shmem[t] = op(shmem[t], shmem[t + s])
    end
    @synchronize()
    s ÷= 2
  end
  if t == 1
    @inbounds Atomix.@atomic b[1] += shmem[1]
  end
end

gs = 1024
reduce_localmem!(backend, gs)(+, cb, cx, 0f0, ndrange = gs * cld(length(cx), 2gs))
```

:::

The **neutral element** `neutral` of the operator (0 for `+`, 1 for `*`, `-Inf` for `max`) pads the reduction when the array length is not a multiple of the block size. Note also that the two loads, `a[i]` and `a[i + gs]`, are coalesced: neighbouring threads read neighbouring elements.

Time: **2.74 ms** (98 GB/s), 26 % faster than the version in global memory. With 256 threads per block it is only 3.42 ms.

### Fewer blocks, more work per thread

The kernels so far launch one thread per two elements, 33 million threads in total. Each block does a full tree reduction and an atomic add for just 2048 numbers, and the setup, barriers and idle threads of the tree cost more than the additions. The most effective improvement is therefore to give each thread more work. Every thread first sums many elements *sequentially*, in registers, and only then do the threads of a block cooperate. To keep the loads coalesced, thread `i` reads elements `i, i + stride, i + 2stride, …`, where `stride` is the total number of threads (a **grid-stride loop**):

::: tabs

== CUDA

```julia
function reduce_gridstride!(op, b, a, neutral)
  gs = blockDim().x
  t = threadIdx().x
  acc = neutral
  i = threadIdx().x + (blockIdx().x - 1) * blockDim().x
  stride = blockDim().x * gridDim().x
  while i <= length(a)
    @inbounds acc = op(acc, a[i])
    i += stride
  end
  shmem = CuStaticSharedArray(eltype(b), 1024)
  @inbounds shmem[t] = acc
  sync_threads()
  s = gs ÷ 2
  while s > 0
    if t <= s
      @inbounds shmem[t] = op(shmem[t], shmem[t + s])
    end
    sync_threads()
    s ÷= 2
  end
  if t == 1
    CUDA.@atomic b[1] += shmem[1]
  end
  return
end

@cuda threads=1024 blocks=1280 reduce_gridstride!(+, cb, cx, 0f0)
```

== KernelAbstractions

```julia
@kernel function reduce_gridstride!(op, b, @Const(a), neutral)
  gs = prod(@groupsize())
  t = @index(Local)
  acc = neutral
  i = @index(Global)
  stride = prod(@ndrange())
  while i <= length(a)
    @inbounds acc = op(acc, a[i])
    i += stride
  end
  shmem = @localmem eltype(b) (1024,)
  @inbounds shmem[t] = acc
  @synchronize()
  s = gs ÷ 2
  while s > 0
    if t <= s
      @inbounds shmem[t] = op(shmem[t], shmem[t + s])
    end
    @synchronize()
    s ÷= 2
  end
  if t == 1
    @inbounds Atomix.@atomic b[1] += shmem[1]
  end
end

reduce_gridstride!(backend, 1024)(+, cb, cx, 0f0, ndrange = 1024 * 1280)
```

:::

With 1280 blocks of 1024 threads (51 elements per thread) the kernel takes **1.17 ms**, 230 GB/s, already 84 % of the peak bandwidth. The number of threads matters a lot:

| blocks × threads | total threads | time | bandwidth |
|:--|--:|--:|--:|
| 20 × 256 | 5 120 | 3.92 ms | 68 GB/s |
| 80 × 256 | 20 480 | 1.27 ms | 212 GB/s |
| 1280 × 256 | 327 680 | 1.19 ms | 225 GB/s |
| 1280 × 1024 | 1 310 720 | 1.17 ms | 230 GB/s |

With only 5120 threads (one block of 256 per GPU core), every core has just 8 warps. While they wait for memory, there is nothing else to run, and **latency hiding** fails. As soon as there are enough threads in flight, the kernel is memory bound and more threads do not help.

### Warp-level reduction with shuffles

The 32 threads of a warp can read each other's *registers* directly with **shuffle** instructions. `shfl_down(val, offset)` returns the value of `val` held by the thread `offset` lanes further. After five steps with offsets 16, 8, 4, 2, 1 (or 1, 2, 4, 8, 16), the first thread of the warp holds the sum of all 32 values. This needs neither shared memory nor barriers.

A block then reduces in two stages:

1. every warp reduces its values with shuffles, and its first thread writes the result to shared memory (at most 1024 / 32 = 32 values);
2. after one barrier, the first warp loads these values and reduces them with shuffles again.

The grid-level step stays an atomic add per block.

::: tabs

== CUDA

```julia
@inline function warp_reduce(op, val)
  offset = 1
  while offset < warpsize()
    val = op(val, shfl_down_sync(0xffffffff, val, offset))
    offset <<= 1
  end
  return val
end

function reduce_shuffle!(op, b, a, neutral)  # blockDim().x has to be a multiple of 32
  acc = neutral
  i = threadIdx().x + (blockIdx().x - 1) * blockDim().x
  stride = blockDim().x * gridDim().x
  while i <= length(a)
    @inbounds acc = op(acc, a[i])
    i += stride
  end
  acc = warp_reduce(op, acc)                  # 1. within each warp
  shmem = CuStaticSharedArray(eltype(b), 32)
  wid, lane = fldmod1(threadIdx().x, warpsize())
  if lane == 1
    @inbounds shmem[wid] = acc
  end
  sync_threads()
  if wid == 1                                 # 2. the first warp reduces the warps
    acc = lane <= cld(blockDim().x, warpsize()) ? @inbounds(shmem[lane]) : neutral
    acc = warp_reduce(op, acc)
    if lane == 1
      CUDA.@atomic b[1] += acc
    end
  end
  return
end

@cuda threads=1024 blocks=1280 reduce_shuffle!(+, cb, cx, 0f0)
```

== KernelAbstractions

```julia
const KI = KernelAbstractions.KernelInterface

@inline function subgroup_reduce(op, val)
  offset = 1
  while offset < KI.get_max_sub_group_size()
    val = op(val, KI.shfl_down(val, offset))
    offset <<= 1
  end
  return val
end

@kernel function reduce_shuffle!(op, b, @Const(a), neutral)
  acc = neutral
  i = @index(Global)
  stride = prod(@ndrange())
  while i <= length(a)
    @inbounds acc = op(acc, a[i])
    i += stride
  end
  acc = subgroup_reduce(op, acc)              # 1. within each sub-group
  shmem = @localmem eltype(b) (32,)
  sg, lane = KI.get_sub_group_id(), KI.get_sub_group_local_id()
  if lane == 1
    @inbounds shmem[sg] = acc
  end
  @synchronize()
  if sg == 1                                  # 2. the first sub-group reduces the sub-groups
    acc = lane <= KI.get_num_sub_groups() ? @inbounds(shmem[lane]) : neutral
    acc = subgroup_reduce(op, acc)
    if lane == 1
      @inbounds Atomix.@atomic b[1] += acc
    end
  end
end

reduce_shuffle!(backend, 1024)(+, cb, cx, 0f0, ndrange = 1024 * 1280)
```

:::

All threads of a warp have to execute the shuffle together. That is why `warp_reduce` is called outside of any branch in step 1, and in step 2 only inside `if wid == 1`, which the first warp enters as a whole.

Time: **1.13 ms**, 238 GB/s. That is only 4 % faster than the grid-stride version. Once a kernel is memory bound, making the arithmetic part faster hardly matters.

KernelAbstractions also provides the block-level reduction ready-made. `@groupreduce` uses sub-group shuffles when the backend supports them, and shared memory otherwise:

```julia
@kernel function reduce_groupreduce!(op, b, @Const(a), neutral)
  acc = neutral
  i = @index(Global)
  stride = prod(@ndrange())
  while i <= length(a)
    @inbounds acc = op(acc, a[i])
    i += stride
  end
  res = @groupreduce(op, acc, neutral; groupsize = 1024)
  if @index(Local) == 1
    @inbounds Atomix.@atomic b[1] += res
  end
end

reduce_groupreduce!(backend, 1024)(+, cb, cx, 0f0, ndrange = 1024 * 1280)
```

### Summary

`N = 2²⁶` `Float32` (256 MB) on the M4 Pro, KernelAbstractions on Metal. Bandwidth is `4N` bytes ÷ time, and the peak is 273 GB/s.

| kernel | launch | time | bandwidth | % of peak |
|:--|:--|--:|--:|--:|
| atomic add per element | 256 × 262 144 | 3.64 ms | 74 GB/s | 27 % |
| tree in global memory | 1024 × 32 768 | 3.70 ms | 73 GB/s | 27 % |
| tree in shared memory | 1024 × 32 768 | 2.74 ms | 98 GB/s | 36 % |
| grid-stride + shared-memory tree | 1024 × 1280 | 1.17 ms | 230 GB/s | 84 % |
| grid-stride + shuffles | 1024 × 1280 | 1.13 ms | 238 GB/s | 87 % |
| grid-stride + `@groupreduce` | 1024 × 1280 | 1.12 ms | 239 GB/s | 87 % |
| `sum(cx)` (Metal.jl) | | 1.16 ms | 232 GB/s | 85 % |
| `sum(x)` on the CPU (1 thread) | | 3.30 ms | 81 GB/s | |

* The biggest step (2.3×) came from giving each thread more work, not from clever use of the hardware. Avoid launching far more threads than needed to fill the GPU.
* The last three kernels are within 5 % of each other, and also match the library's `sum`. Close to the bandwidth limit, there is little left to gain.
* On **2²⁰ elements** (4 MB), every GPU version takes between 96 and 170 μs, and the CPU needs 42 μs. The 83 μs of launching and waiting dominates, and the differences between the kernels disappear.

## Tile-based programming: cuTile.jl

Look back at the reduction. Everything that happened *inside a block* (loading into shared memory, the tree, the barriers, the warp shuffles) was bookkeeping around one simple idea: "sum the numbers this block is responsible for". The interesting decisions were at the block level: how much data each block handles, and how block results are combined.

The bookkeeping gets much worse for matrix multiplication. Modern GPUs do most of their arithmetic in **tensor cores**, units that multiply small matrices (e.g. 16 × 8 × 16) in one instruction. Such an instruction is executed by a whole warp together, with every thread holding a few elements of the operands in a layout fixed by the hardware. Newer GPUs add asynchronous copy engines (TMA on Hopper and Blackwell) and clusters of cooperating blocks. All of this is very awkward to express in code written for one thread. CUDA.jl has a low-level `WMMA` interface for it, but almost nobody uses it directly.

**Tile-based programming** moves the programmer one level up. You write the kernel for a whole **block**, which works on **tiles**: small sub-arrays of fixed size, held as values. The compiler decides how the tile is spread over threads, registers and shared memory, when to synchronize, and when to use tensor cores. The idea was popularized by OpenAI's [Triton](https://triton-lang.org) in Python. NVIDIA's version is **CUDA Tile**: a tile instruction set, *Tile IR* (built on MLIR; NVIDIA presents it as the tile counterpart of PTX), with cuTile Python released with CUDA 13.1 in December 2025, and **cuTile.jl** for Julia since March 2026.

| | array programming | SIMT kernels | tile kernels |
|:--|:--|:--|:--|
| you write code for | whole arrays | one thread | one block |
| index | — | `threadIdx()`, `blockIdx()` | `ct.bid()` |
| threads, shared memory, barriers | library | you | compiler |
| tensor cores | through libraries (cuBLAS) | `WMMA` intrinsics | `muladd` on tiles |
| runs on | any GPU | any GPU (KernelAbstractions) | NVIDIA, compute capability ≥ 8.0 |

::: info

** Setup**
The cuTile.jl examples were run with cuTile.jl 1.2.0 and CUDA.jl 6.6 on an NVIDIA A100 and a B200. cuTile.jl needs an NVIDIA GPU with compute capability 8.0 or newer (Ampere, Ada, Hopper, Blackwell) and a driver supporting CUDA 13 (version 580 or newer). There is no KernelAbstractions version: tiles are not (yet) available for other vendors.

:::

### Vector addition

```julia
using CUDA
using cuTile: cuTile
import cuTile as ct

function vadd_tile(a, b, c, tile::Int)
    i = ct.bid(1)
    ta = ct.load(a; index=i, shape=(tile,))
    tb = ct.load(b; index=i, shape=(tile,))
    ct.store(c; index=i, tile=ta + tb)
    return
end

N = 2^27
a, b = CUDA.rand(Float32, N), CUDA.rand(Float32, N)
c = similar(a)
tile = 1024
@cuda backend=cuTile blocks=cld(N, tile) vadd_tile(a, b, c, ct.Constant(tile))
c == a .+ b
```

* `ct.bid(1)` is the index of the block. There is no thread index: the kernel describes what the block as a whole does.
* `ct.load(a; index=i, shape=(tile,))` loads the `i`-th tile of `a`. The index counts *tiles*, not elements. The result is a tile, an immutable value that we can add like an array.
* The launch has `blocks` but no `threads`: how many threads execute a block is the compiler's decision.
* The tile shape has to be known at compile time, because the compiler generates different code for every shape. We pass it as `ct.Constant(tile)`, which moves the value into the *type* of the argument. This is the same trick as `Val` or the size parameter of a `StaticArray`, and every different tile size compiles a new kernel.

| version | A100 | B200 |
|:--|--:|--:|
| cuTile, tile 1024 | TODO | TODO |
| SIMT `vadd!`, 256 threads | TODO | TODO |
| broadcast `c .= a .+ b` | TODO | TODO |

### Reduction

The whole block-level part of our reduction case study becomes `sum` of a tile. The grid level stays the same as in the best SIMT kernel: a grid-stride loop, then one atomic addition per block.

```julia
function reduce_tile_gridstride(a, b, tile::Int)
    acc = zeros(Float32, tile)
    k = ct.bid(1)
    ntiles = ct.num_tiles(a, 1, (tile,))
    while k <= ntiles
        acc = acc .+ ct.load(a; index=k, shape=(tile,), padding_mode=ct.PaddingMode.Zero)
        k += ct.num_blocks(1)
    end
    ct.atomic_add(b, 1, sum(acc))
    return
end

b = CUDA.zeros(Float32, 1)
@cuda backend=cuTile blocks=4 * 108 reduce_tile_gridstride(a, b, ct.Constant(4096))   # 108 SMs on an A100
```

* `padding_mode=ct.PaddingMode.Zero` fills the part of the last tile that lies outside the array with zeros: the **neutral element** of `+` again.
* `acc` is a tile of 4096 partial sums. Each block adds tile after tile to it, element-wise, and reduces it only once at the end.
* `sum(acc)` is the block-level tree reduction. The compiler decides how to do it: shuffles, shared memory, or both.

| `N = 2²⁶` `Float32` | A100 | B200 |
|:--|--:|--:|
| cuTile, one tile per block | TODO | TODO |
| cuTile, grid-stride over tiles | TODO | TODO |
| SIMT, grid-stride + shuffles | TODO | TODO |
| `sum(a)` (CUDA.jl) | TODO | TODO |

### Matrix multiplication

Here tiles pay off. Block `(m, n)` computes the `tm × tn` tile of `C`. It walks along the shared dimension, loads a `tm × tk` tile of `A` and a `tk × tn` tile of `B`, and accumulates their product:

```julia
function matmul_tile(A::ct.TileArray{T,2}, B::ct.TileArray{T,2}, C::ct.TileArray{T,2},
                     tm::Int, tn::Int, tk::Int) where {T}
    m, n = ct.bid(1), ct.bid(2)
    acc = zeros(Float32, tm, tn)
    for k in Int32(1):ct.num_tiles(A, 2, (tm, tk))
        a = ct.load(A; index=(m, k), shape=(tm, tk), padding_mode=ct.PaddingMode.Zero)
        b = ct.load(B; index=(k, n), shape=(tk, tn), padding_mode=ct.PaddingMode.Zero)
        if T === Float32            # use tensor cores in TF32 precision
            a = convert(ct.Tile{ct.TFloat32}, a)
            b = convert(ct.Tile{ct.TFloat32}, b)
        end
        acc = muladd(a, b, acc)
    end
    ct.store(C; index=(m, n), tile=convert(ct.Tile{T}, acc))
    return
end

n = 4096
A, B = CUDA.rand(Float32, n, n), CUDA.rand(Float32, n, n)
C = similar(A)
tm, tn, tk = 128, 128, 32
@cuda backend=cuTile blocks=(cld(n, tm), cld(n, tn)) matmul_tile(A, B, C, ct.Constant(tm), ct.Constant(tn), ct.Constant(tk))
```

* `muladd(a, b, acc)` on tiles is a *matrix* multiply-accumulate, `acc + a * b`, and it is what maps onto tensor cores.
* Tensor cores do not compute in `Float32`. For `Float32` inputs we convert the tiles to **TF32** (8 exponent bits like `Float32`, but only 10 mantissa bits), and accumulate in `Float32`. For `BFloat16` or `Float16` inputs no conversion is needed.
* `T === Float32` is decided at compile time, so the `if` costs nothing.

| `n = 4096` | A100 | B200 |
|:--|--:|--:|
| SIMT, one thread per element of `C` (FP32) | TODO | TODO |
| cuBLAS, FP32 | TODO | TODO |
| cuTile `matmul_tile`, TF32 | TODO | TODO |
| cuBLAS, TF32 | TODO | TODO |
| cuTile `matmul_tile`, BF16 | TODO | TODO |
| cuBLAS, BF16 | TODO | TODO |

### What the compiler does, and when to use it

You can inspect every stage, as with SIMT kernels: `ct.code_structured(f, argtypes)` shows the typed Julia code after cuTile's passes, `ct.@device_code_tiled` the Tile IR. In the structured code of `reduce_tile_gridstride`, the `while` loop is a structured loop with explicit loop-carried values, and each tile operation is a single intrinsic. Note `addf` on a whole `FloatTile{Tuple{4096}, Float32}`, and `reduce` with `+`:

```
%50 = while init(%arg1 = %4::IntTile{Tuple{}, Int32}, %arg2 = %2::FloatTile{Tuple{4096}, Float32}, ...)
├ before(...):
│   %13 = Intrinsics.cmpi(%arg1, %10, ComparisonPredicate.LessThanOrEqual, Signedness.Signed)
│   condition(%13) %arg1, %arg2, %arg5
├ do(...):
│   %26 = Intrinsics.load_partition_view(%23, ...)::FloatTile{Tuple{4096}, Float32}
│   %31 = Intrinsics.addf(%arg4, %26, ...)::FloatTile{Tuple{4096}, Float32}
│   %34 = Intrinsics.addi(%arg3, %33)::IntTile{Tuple{}, Int32}
└   yield %34, %31, %53
%37 = Intrinsics.reduce(%36, 0, +, (0.0f0,), ...)::Tuple{FloatTile{Tuple{1}, Float32}}
%47 = Intrinsics.atomic_add(%45, %40, nothing, MemoryOrder.AcqRel, MemScope.Device, %55)
```

When should you use it? The authors' own advice (Tim Besard, on the Julia Discourse) is that there is currently no reason to move general-purpose kernels away from CUDA.jl or KernelAbstractions. cuTile.jl is meant for very high-performance kernels such as matrix multiplication, attention or FFT, where the code itself is simple. Keep in mind that:

* it runs only on recent NVIDIA GPUs;
* it has its own compiler from Julia to Tile IR, and not all of Julia is supported in kernels (for example, `for` loops over general iterators are not, or are slow);
* it is young: the API changed between the first releases (0.1 in March 2026, 1.0 in August 2026).

How far it gets you on a real workload is shown by [TileInfer.jl](https://antoinebut.github.io/blog/tileinfer/), a toy LLM inference engine whose kernels are written in cuTile.jl. On an RTX 4080 SUPER, its author reports decoding Qwen3-4B at 78.7 tokens/s, within about 3 % of vLLM, SGLang and llama.cpp on the same card. The biggest step (6.5× for decoding) came from an algorithmic change, a paged flash-attention kernel, not from tuning. The post also shows the performance cliffs that profiling still uncovers. A matrix product with 8 rows, smaller than the 16-row tensor-core shape, took 115 μs, while the same product padded to 16 rows took 14 μs. A kernel with more than 32 parameters fell back to a slow, allocating launch path.

## [Inspecting and debugging kernels](@id gpu_lecture_inspect)

A kernel can call only code that the GPU compiler can turn into straight-line device code. Practically, this means:

* the kernel and everything it calls has to be **type stable**: there is no dynamic dispatch on the GPU;
* **no heap allocations**: no `Array`s, no `String`s, no boxed values. Use tuples, `StaticArrays`, or preallocated arrays passed as arguments;
* **no non-constant globals**;
* exceptions only in a reduced form (a bounds error stops the kernel; there is no `try`/`catch`);
* the kernel returns `nothing`.

When these are violated, the compiler refuses the kernel with an `InvalidIRError` that says why:

```julia
scale = 2.0f0   # a non-constant global

@kernel function bad_global!(y, @Const(x))
  i = @index(Global)
  @inbounds y[i] = scale * x[i]
end
bad_global!(backend, 256)(y, x, ndrange = length(x))
```

```
InvalidIRError: compiling MethodInstance for gpu_bad_global!(...) resulted in invalid LLVM IR
Reason: unsupported use of a non-constant global (Main.scale)
Reason: unsupported dynamic function invocation (call to *)
Reason: unsupported dynamic function invocation (call to convert)
Hint: to introspect the erroneous code with Cthulhu.jl, wrap the failing call in
`@device_code_typed only_failed=true interactive=true` ...
```

A kernel that allocates an array whose size is known only at runtime fails with `unsupported call to an unknown function (call to jl_alloc_genericmemory_unchecked)`. A small array of fixed size, such as `v = [x[i], 2x[i]]`, compiled without error in our test, because the compiler removed the allocation. Do not rely on this.

To see what the compiler made of a kernel, prefix the launch with one of the `@device_code_*` macros. They are the device-side analogues of `@code_warntype`, `@code_llvm` and `@code_native`:

::: tabs

== CUDA

```julia
@device_code_warntype @cuda vadd!(c, a, b)
@device_code_llvm @cuda vadd!(c, a, b)
@device_code_ptx @cuda vadd!(c, a, b)     # PTX: NVIDIA's virtual ISA
@device_code_sass @cuda vadd!(c, a, b)    # SASS: the machine code
```

== KernelAbstractions

```julia
@device_code_warntype vadd!(backend, 256)(c, a, b, ndrange = length(c))
@device_code_llvm vadd!(backend, 256)(c, a, b, ndrange = length(c))
Metal.@device_code_air vadd!(backend, 256)(c, a, b, ndrange = length(c))  # Apple's IR
```

:::

For a kernel computing `y[i] = sin(x[i])^2`, the LLVM code on Metal contains `call float @llvm.sin.f32(float %9)`. On CUDA, the same `sin` becomes a call to `__nv_sinf` from NVIDIA's `libdevice`. How does Julia's `sin` turn into these? That is the topic of the last section.

## How Julia compiles GPU kernels

`CUDAnative.jl`, the predecessor of `CUDA.jl`[^besard18], was the first package to make Julia generate native code for a processor other than the host. Its compiler was later split out into **GPUCompiler.jl**, which is now shared by `CUDA.jl` (NVIDIA), `AMDGPU.jl`, `oneAPI.jl` (Intel), `Metal.jl` (Apple) and others. Kernel development in Julia is *interactive*: you can redefine a kernel in the REPL and run it again immediately, which is rarely possible with CUDA C++.

![cuda native toolchain](cudanative.png)

When you call `@cuda threads=... f(args...)` (or a KernelAbstractions kernel), roughly the following happens:

1. **Converting the arguments.** A `CuArray` lives on the host and cannot be passed to the GPU. `cudaconvert` (built on Adapt.jl) converts every argument to its device counterpart: a `CuArray` becomes a `CuDeviceArray`, an `isbits` struct holding a pointer and the dimensions. You saw the Metal equivalents, `MtlDeviceVector` and `Metal.Const` (from `@Const`), in the signatures printed by `@device_code_warntype` above.
2. **Looking up the cache.** The compiled kernel is cached per function, argument types and world age. If the kernel was compiled before and no method it depends on was redefined since, skip to step 5.
3. **Front end: Julia → LLVM.** GPUCompiler runs Julia's own type inference and optimizer, using a custom `AbstractInterpreter`. This is the same machinery we met in the lecture on the compiler's IR. Two hooks make the code fit for a GPU:
    * an **overlay method table**: methods defined with `@device_override` replace the host methods. This is how `sin(::Float32)` becomes `__nv_sinf` on CUDA, and how `throw` becomes a trap;
    * code generation **without the Julia runtime**: no garbage collector, no dynamic dispatch, no task-local state. Instead of emitting calls into the runtime that would fail later, GPUCompiler checks the generated LLVM IR and raises the `InvalidIRError` we saw above.
4. **Back end: LLVM → machine code.** The LLVM IR is optimized and compiled by the LLVM shipped with Julia, accessed through `LLVM.jl`: to **PTX** for NVIDIA (which the CUDA driver assembles into SASS), to AMD GCN code, to SPIR-V for Intel, and to **AIR** for Apple (packed into a `metallib`; because Apple's toolchain expects an older LLVM, the IR is first rewritten by `LLVMDowngrader`). No external compiler is needed except the vendor's final assembler.
5. **Launch.** The kernel is launched through the vendor's driver API: `cuLaunchKernel` for CUDA, `dispatchThreadgroups` on a Metal command encoder (you can see it in the `Metal.@profile` output above).

Because steps 3 and 4 are just Julia's compiler with a different target, everything you know about writing fast Julia code (type stability, specialization on argument types, inlining) carries over directly to kernels.

**cuTile.jl takes a different route after step 3.** It reuses Julia's front end: parsing, macro expansion, and type inference with its own interpreter, which maps `+`, `sum`, `muladd` or `reshape` on tiles to Tile IR operations. It does *not* go through LLVM. Julia's IR is a list of statements with `goto`s, but Tile IR, like all MLIR dialects, needs *structured* control flow. cuTile.jl therefore first recovers loops and branches from the gotos (this is the `while … before … do … yield` form shown above). It then emits Tile IR bytecode, the same binary format that cuTile Python produces. NVIDIA's `tileiras` compiles that bytecode to machine code, and the scheduling, tensor-core and memory decisions are made there. So one Julia function can end up as PTX through LLVM (`@cuda`) or as Tile IR through `tileiras` (`@cuda backend=cuTile`).

## Sources
* [SIMD < SIMT < SMT: parallelism in NVIDIA GPUs](http://yosefk.com/blog/simd-simt-smt-parallelism-in-nvidia-gpus.html)
* [CUDA C++ Programming Guide: hardware implementation and compute capabilities](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
* [Using CUDA Warp-Level Primitives](https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/)
* [Mark Harris: Optimizing Parallel Reduction in CUDA](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf)
* [Tutorial on GPU programming at JuliaCon 2021](https://www.youtube.com/watch?v=Hz9IMJuW5hU) and [its notebooks](https://github.com/maleadt/juliacon21-gpu_workshop)
* [Tim Besard: GPU programming in Julia, JuliaCon 2023](https://www.youtube.com/watch?v=Q8fj8QbVpZM)
* [Kernels without borders: Parallel programming with KernelAbstractions.jl](https://www.youtube.com/watch?v=F4S6LpLPO7A&list=PLP8iPy9hna6TJMLEiZZiWAXlyGtOyJSL7&index=21)
* [Mike Innes: GPU programming and gradients for free](http://mikeinnes.github.io/2017/08/24/cudanative.html)
* [How to think about GPUs (vs. TPUs)](https://jax-ml.github.io/scaling-book/gpus/)
* [cuTile.jl brings NVIDIA CUDA tile-based programming to Julia](https://developer.nvidia.com/blog/cutile-jl-brings-nvidia-cuda-tile-based-programming-to-julia), [cuTile.jl on GitHub](https://github.com/JuliaGPU/cuTile.jl) and [its documentation](https://juliagpu.github.io/cuTile.jl/stable/)
* [NVIDIA CUDA Tile and the Tile IR specification](https://docs.nvidia.com/cuda/tile-ir/)
* [Antoine Buttier: Building an LLM inference engine in Julia to try out cuTile.jl](https://antoinebut.github.io/blog/tileinfer/)
* [oneAPI.jl announcement](https://juliagpu.org/post/2020-11-05-oneapi_0.1/)

[^spectre]: [Spectre (security vulnerability)](https://en.wikipedia.org/wiki/Spectre_(security_vulnerability)) on Wikipedia.
[^reduction]: Figure taken from [riptutorial.com](https://riptutorial.com/cuda/topic/6566/parallel-reduction--e-g--how-to-sum-an-array-).
[^besard18]: Besard, Tim, Christophe Foket, and Bjorn De Sutter. "Effective extensible programming: unleashing Julia on GPUs." IEEE Transactions on Parallel and Distributed Systems 30.4 (2018): 827-841.
