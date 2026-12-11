# Parallel programming with Julia

Julia offers several levels of parallelism:

- **Task switching** (concurrency): many tasks share one thread and take turns, typically while waiting for IO. This is not true parallelism, but it is the foundation of everything below.
- **Multi-threading**: tasks of a single process run on several threads and share memory.
- **Distributed processing**: the work is split among several Julia *processes*, possibly on different machines, which do not share memory and communicate by messages.
- **SIMD instructions**: one instruction operates on several numbers at once. This is mostly the business of the compiler and of authors of low-level libraries (such as BLAS), so we will not cover it here.

**The most important lesson: before you jump into parallelism, make sure your sequential code is as fast as possible.** A 10× speed-up of the serial code (type stability, no unnecessary allocations, good memory access) is usually easier to obtain and is multiplied by whatever parallelism gives you later.

## How much can we gain?

Suppose that a fraction ``f`` of the running time of a program can be parallelized and the rest has to run serially. With ``p`` workers, the best achievable speed-up is given by **Amdahl's law**

```math
S(p) = \frac{1}{(1 - f) + \frac{f}{p}} \le \frac{1}{1 - f}.
```

With ``f = 0.95`` we can never get more than ``20\times``, no matter how many cores we have, and with ``p = 8`` we get at most ``5.9\times``. Real programs fall below this bound, because parallel execution has its own overheads: starting tasks, moving data, waiting for the slowest worker (*load imbalance*), and contention for shared resources (memory bandwidth, locks, the garbage collector). The goal of this lecture is to learn how to recognize and reduce these overheads.

Speed-up measured on a fixed problem with a growing number of workers is called *strong scaling*. If we grow the problem together with the number of workers (e.g. each worker gets an image of the same size), we talk about *weak scaling*, which is usually much easier to achieve.

::: info Setup used for measurements

All timings below were measured on an Apple M4 Pro (10 performance + 4 efficiency cores) with Julia 1.13.5, using **8 threads** (`julia -t 8`) and **8 worker processes** (`addprocs(8)`). Numbers on your machine will be different, but the relative differences should be similar. The serial baseline varies by about ±1 ms between Julia sessions, so speed-ups are always computed against the serial time measured in the same session.

:::

## Running example: Julia sets

Our running example is the computation of the Julia set fractal, adapted from [Eric Aubanel](http://www.cs.unb.ca/~aubanel/JuliaMultithreadingNotes.html). For a complex constant ``c``, every pixel ``z_0`` of the complex plane is iterated as ``z_{k+1} = z_k^2 + c``, and we count how many iterations it takes until ``|z_k| > 2`` (at most 255). The number of iterations is mapped to the colour of the pixel.

```julia
function juliaset_pixel(z₀, c)
    z = z₀
    for i in 1:255
        abs2(z) > 4.0 && return (i - 1) % UInt8
        z = z * z + c
    end
    return UInt8(255)
end
```

The value of each pixel is independent of all others, which makes the problem embarrassingly parallel. Computing a single pixel is so fast that the overhead of scheduling it on a different thread or process would dominate, so the smallest unit of work will be one column of the image.

```julia
function juliaset_column!(img, c, n, j)
    x = -2.0 + (j - 1) * 4.0 / (n - 1)
    for i in 1:n
        y = -2.0 + (i - 1) * 4.0 / (n - 1)
        @inbounds img[i, j] = juliaset_pixel(x + im * y, c)
    end
    nothing
end

function juliaset(x, y, n = 1000)
    c = x + y * im
    img = Array{UInt8,2}(undef, n, n)
    for j in 1:n
        juliaset_column!(img, c, n, j)
    end
    return img
end
```

We can look at the result

```julia
using GLMakie   # or: using Plots; heatmap(frac, color = :Spectral)
frac = juliaset(-0.79, 0.15)
heatmap(frac)
```

and measure the serial version

```julia
julia> using BenchmarkTools

julia> @btime juliaset(-0.79, 0.15);
  22.970 ms (3 allocations: 976.67 KiB)
```

Notice that the pixels in the middle of the image need many iterations, while those near the border escape almost immediately. This will be important.

## Tasks

Before we run anything in parallel, we need to understand Julia's unit of work: the **task** (also called a coroutine or green thread). A `Task` wraps a function without arguments, which can be started, suspended while waiting for something (IO, a timer, a lock, a channel), and resumed later. A scheduler decides which task runs on which thread.

```julia
julia> t = @async (sleep(1); "hello")   # create and schedule a task, return immediately
Task (runnable) @0x...

julia> istaskdone(t)
false

julia> fetch(t)                    # wait until the task finishes and return its result
"hello"
```

`@sync` waits for all tasks created lexically inside its block. Since a sleeping task does not occupy the thread, ten tasks sleeping for a second finish in about one second, even with a single thread:

```julia
julia> @elapsed @sync for i in 1:10
           @async sleep(1)
       end
1.014
```

This is concurrency, not parallelism: it helps when tasks wait (downloading files, talking to a database), but not when they compute.

Tasks communicate through a `Channel`, a thread-safe first-in first-out queue. `put!` adds an item (and blocks when the channel is full), `take!` removes one (and blocks when it is empty), and a closed channel can be iterated until it is drained.

```julia
julia> ch = Channel{Int}(10);   # buffer for 10 items

julia> @async begin
           for i in 1:5
               put!(ch, i^2)
           end
           close(ch)
       end;

julia> collect(ch)
5-element Vector{Int64}:
  1
  4
  9
 16
 25
```

The difference between `@async` and `Threads.@spawn` is where the task may run:

- `@async` creates a task that stays on the thread of its parent. It is useful for IO and for code that is not thread safe.
- `Threads.@spawn` creates a task that the scheduler can run on **any** thread, and can even move between threads when it is resumed. This is how we get parallelism.

Both return a `Task`, which can be `wait`ed for or `fetch`ed, and both are tracked by `@sync`.

## Multi-threading

Julia is started with `n` threads by `julia -t n` (or `-t auto`, or by setting the environment variable `JULIA_NUM_THREADS`). It is recommended to use at most the number of *physical* cores: two hyper-threads share the arithmetic units of one core, which are usually saturated by numerical code.

Since Julia 1.9 threads are divided into two *threadpools*. `julia -t 8,1` starts 8 threads in the `:default` pool, which runs the computation, and 1 thread in the `:interactive` pool, which is reserved for short tasks that need low latency (the REPL, a GUI, a web server answering requests). Since Julia 1.12, `julia -t 8` adds the one interactive thread automatically (use `-t 8,0` to avoid it), and the REPL runs on it. `Threads.@spawn :interactive f()` places a task into the interactive pool.

```julia
julia> Threads.nthreads()            # threads in the :default pool
8

julia> Threads.nthreads(:interactive)
1
```

### `@threads` and load imbalance

The simplest way to parallelize a loop is to prepend it with `Threads.@threads`. With the `:static` scheduler, the range `1:n` is cut into `nthreads()` equally long contiguous pieces and each thread computes one of them.

```julia
function juliaset_static(x, y, n = 1000)
    c = x + y * im
    img = Array{UInt8,2}(undef, n, n)
    Threads.@threads :static for j in 1:n
        juliaset_column!(img, c, n, j)
    end
    return img
end
```

```julia
julia> @btime juliaset_static(-0.79, 0.15);
  6.08 ms
```

That is a speed-up of ``22.97 / 6.08 = 3.8\times`` with 8 threads. The threads share memory, so nothing needs to be copied. Where did the rest go? We can measure how long each thread was busy:

```julia
using ChunkSplitters: chunks

function static_busy(x, y, n = 1000)
    c = x + y * im
    img = Array{UInt8,2}(undef, n, n)
    busy = zeros(Threads.nthreads())
    Threads.@threads :static for k in 1:Threads.nthreads()
        t0 = time_ns()
        for j in chunks(1:n; n = Threads.nthreads())[k]
            juliaset_column!(img, c, n, j)
        end
        busy[k] = (time_ns() - t0) / 1e6
    end
    busy
end
```

```julia
julia> static_busy(-0.79, 0.15)    # milliseconds per thread
8-element Vector{Float64}:
 0.15
 1.70
 3.89
 6.24
 6.05
 3.78
 1.69
 0.15
```

The threads computing the border of the image finish after 0.15 ms and then sit idle, while the two threads with the middle of the image work for over 6 ms. The total time is set by the slowest thread. The number of iterations in each band confirms that the work is very unevenly distributed (from 66 thousand iterations in the outer bands to 2.7 million in the middle ones). This is **load imbalance**, one of the most common reasons for poor parallel performance.

The remedy is to split the work into more pieces than there are threads and give a new piece to each thread as soon as it finishes the previous one (*dynamic scheduling*). `@threads` supports three schedulers:

- `:static` makes `nthreads()` pieces, pinned to threads.
- `:dynamic` (the default) also makes `nthreads()` pieces, but they are tasks which may migrate between threads. It therefore suffers from the same imbalance: we measured **6.10 ms**, the same as `:static`.
- `:greedy` (since Julia 1.11) starts `nthreads()` tasks which take *individual iterations* from a shared channel as they become free. This balances the load almost perfectly and is good for non-uniform work, but the channel adds overhead per iteration, so it is not suitable for very cheap iterations. We measured **3.50 ms** (6.6×).

### Spawning tasks ourselves

With `Threads.@spawn` we control the granularity explicitly. A classic pattern is the recursive *fork-join*: split the range in half, spawn a task for one half, process the other half in the current task, and wait.

```julia
function juliaset_recspawn!(img, c, n, lo = 1, hi = n, ntasks = 128)
    if hi - lo > n / ntasks - 1
        mid = (lo + hi) >>> 1
        finish = Threads.@spawn juliaset_recspawn!(img, c, n, lo, mid, ntasks)
        juliaset_recspawn!(img, c, n, mid + 1, hi, ntasks)
        wait(finish)
        return
    end
    for j in lo:hi
        juliaset_column!(img, c, n, j)
    end
    nothing
end

function juliaset_forkjoin(x, y, n = 1000, ntasks = 16)
    c = x + y * im
    img = Array{UInt8,2}(undef, n, n)
    juliaset_recspawn!(img, c, n, 1, n, ntasks)
    return img
end
```

A flat alternative is to cut the range into chunks (here with [ChunkSplitters.jl](https://github.com/JuliaFolds2/ChunkSplitters.jl)) and spawn one task per chunk:

```julia
using ChunkSplitters: chunks

function juliaset_chunks(x, y, n = 1000, ntasks = 4 * Threads.nthreads())
    c = x + y * im
    img = Array{UInt8,2}(undef, n, n)
    @sync for cols in chunks(1:n; n = ntasks)
        Threads.@spawn for j in cols
            juliaset_column!(img, c, n, j)
        end
    end
    return img
end
```

The number of tasks controls the trade-off between load balancing (more tasks) and scheduling overhead (fewer tasks):

| tasks | fork-join | chunks |
|------:|----------:|-------:|
|     8 |  6.09 ms (3.8×) | 6.09 ms (3.8×) |
|    16 |  4.24 ms (5.4×) | 4.39 ms (5.2×) |
|    32 |  3.11 ms (7.4×) | 3.14 ms (7.3×) |
|    64 |  3.06 ms (7.5×) | 3.10 ms (7.4×) |
|   128 |  3.04 ms (7.6×) | 3.04 ms (7.5×) |
|   256 |  3.08 ms (7.5×) |        |
|   512 |  3.17 ms (7.3×) |        |

With 8 tasks we are back at the static schedule. From about 4 tasks per thread on, we get a 7.5× speed-up on 8 threads, and the overhead of more tasks starts to show only at hundreds of tasks.

### OhMyThreads.jl

Writing the chunking by hand gets repetitive. [OhMyThreads.jl](https://juliafolds2.github.io/OhMyThreads.jl/stable/) provides thread-parallel versions of common higher-order functions (`tmap`, `tforeach`, `tmapreduce`, `tcollect`, …) with a selectable scheduler:

```julia
using OhMyThreads

function juliaset_omt(x, y, n = 1000; scheduler = :dynamic)
    c = x + y * im
    img = Array{UInt8,2}(undef, n, n)
    tforeach(1:n; scheduler) do j
        juliaset_column!(img, c, n, j)
    end
    return img
end
```

```julia
julia> @btime juliaset_omt(-0.79, 0.15; scheduler = :dynamic);   # nthreads() chunks
  6.11 ms

julia> @btime juliaset_omt(-0.79, 0.15; scheduler = DynamicScheduler(; ntasks = 64));
  3.08 ms

julia> @btime juliaset_omt(-0.79, 0.15; scheduler = :greedy);
  2.98 ms
```

## Data races and synchronization

Threads share memory, and that is both their strength and their danger. In the Julia set every task writes to *different* columns of the image, so no synchronization is needed. Things are different as soon as tasks update the same memory:

```julia
function sum_race(xs)
    s = 0
    Threads.@threads for x in xs
        s += x
    end
    s
end
```

```julia
julia> xs = collect(1:1_000_000); sum(xs)
500000500000

julia> [sum_race(xs) for _ in 1:3]
3-element Vector{Int64}:
 85937562500
 23457813985
 39062568386
```

The result is wrong and different every time. `s += x` is a read followed by a write. Two threads may read the same old value, and one of the updates is then lost. Such a **data race** is a bug even if it happens to give the correct result on your machine. (There is also a performance problem: since `s` is captured by the closure created by `@threads` and reassigned, it is boxed and the loop is type-unstable.)

There are three ways to fix it:

```julia
function sum_atomic(xs)                    # 1. atomic operations
    s = Threads.Atomic{Int}(0)
    Threads.@threads for x in xs
        Threads.atomic_add!(s, x)
    end
    s[]
end

function sum_lock(xs)                      # 2. a lock around the critical section
    s = 0
    l = ReentrantLock()
    Threads.@threads for x in xs
        @lock l s += x
    end
    s
end

function sum_tasks(xs; ntasks = Threads.nthreads())   # 3. no sharing at all
    tasks = map(chunks(xs; n = ntasks)) do chunk
        Threads.@spawn sum(chunk)
    end
    sum(fetch.(tasks))
end
```

All three return the correct result, but the cost is very different:

| version | time |
|---|---:|
| serial `sum(xs)` | 0.075 ms |
| `sum_race` (wrong) | 22.5 ms |
| `sum_atomic` | 12.6 ms |
| `sum_lock` | 48.0 ms |
| `sum_tasks` | 0.015 ms |
| `tmapreduce(identity, +, xs)` (OhMyThreads) | 0.015 ms |

The atomic and locked versions are correct, but 170× and 640× *slower than the serial code*: all threads fight over the same memory location, so they effectively run one after another, with the cost of synchronization added. The fast version gives each task its own private state and combines the results at the end. Use atomics and locks to protect occasional updates of shared state (a counter of processed files, appending to a log), not in the inner loop. The best synchronization is the one you do not need.

Mutable structs can also have atomic fields, declared as `@atomic x::Int` and updated by `@atomic s.x += 1`. See the [multi-threading manual](https://docs.julialang.org/en/v1/manual/multi-threading/) for details.

::: warning Containers are not thread-safe

`push!` to a `Vector`, or inserting into a `Dict` from several threads at the same time, can corrupt the container or crash Julia. Protect it with a lock, or better, let each task build its own container and merge them at the end.

:::

### Per-thread state and `threadid()`

A pattern found in a lot of older code allocates one buffer per thread and indexes it by `Threads.threadid()`:

```julia
states = [initial_value for _ in 1:Threads.nthreads()]
Threads.@threads for x in data
    tid = Threads.threadid()
    states[tid] = op(states[tid], f(x))   # WRONG
end
```

This is **incorrect** on current Julia. The pattern assumes that a thread runs only one task at a time, until the task finishes. But a task can be suspended (e.g. when `f` does IO, takes a lock, or allocates and triggers GC) while another task runs on the same thread with the same `threadid()`. Also, a task can resume on a different thread, so its `threadid()` can change during its execution. The bug appears even with a single thread:

```julia
$ julia --threads=1

julia> f(i) = (sleep(0.001); i);

julia> let state = [0], N = 100
           @sync for i in 1:N
               Threads.@spawn begin
                   tid = Threads.threadid()    # always 1
                   old = state[tid]            # all 100 tasks read 0 here...
                   new = old + f(i)            # ...because sleep suspends each of them
                   state[tid] = new            # and then each writes its own i
               end
           end
           sum(state), sum(1:N)
       end
(100, 5050)
```

The fix is the same as for the sum above: let each task create and return its own state (`sum_tasks`, `tmapreduce`). If the per-task state is an expensive buffer that should be reused across iterations, use a `TaskLocalValue`, which lazily creates one value per task:

```julia
using OhMyThreads: tmap, TaskLocalValue

buf = TaskLocalValue{Vector{Float64}}(() -> Vector{Float64}(undef, 100))
tmap(1:1000) do i
    b = buf[]        # this task's own buffer, created on first use
    b .= i
    sum(b)
end
```

For a more detailed discussion, see the blog post [PSA: Thread-local state is no longer recommended](https://julialang.org/blog/2023/07/PSA-dont-use-threadid/).

Even correctly separated state can be slow if the values of different threads lie next to each other in memory. A CPU core always loads a whole *cache line* (usually 64 bytes; 128 bytes on Apple silicon), and when two cores keep writing to the same line, it has to bounce between their caches. This is called **false sharing**. Accumulating into a local variable and writing to the shared array only once at the end, as `sum_tasks` does, avoids it. (The compiler can often keep the accumulator in a register even when you write `acc[k] += …` in a loop, so a small benchmark may not show the effect. Real code with more complex loop bodies often does.)

## Memory allocation and the garbage collector

All threads of a process share one heap and one garbage collector (GC). When it runs, *all* threads have to stop. Since Julia 1.10 the mark phase of the GC is parallel (`--gcthreads=N`, by default as many GC threads as compute threads), and since 1.11 the sweep can optionally run concurrently with the program (`--gcthreads=N,1`). Nevertheless, a workload that allocates a lot scales worse on threads than one that does not. Separate processes each have their own heap and GC, at the price of serializing data between them.

As an example, we count words in 64 batches of 200 000 randomly generated short strings. Every iteration allocates a new `String`:

```julia
using Random

function wordcount(seed; nwords = 200_000)
    rng = Random.Xoshiro(seed)
    h = Dict{String,Int}()
    for _ in 1:nwords
        w = String(rand(rng, 'a':'e', rand(rng, 1:6)))  # a fresh small heap object
        h[w] = get(h, w, 0) + 1
    end
    h
end

jobs = 1:64
mapreduce(wordcount, mergewith(+), jobs)                  # serial
tmapreduce(wordcount, mergewith(+), jobs)                 # 8 threads (OhMyThreads)
reduce(mergewith(+), pmap(wordcount, jobs))               # 8 processes (wordcount defined @everywhere)
```

| version | time | share of time in GC (main process) |
|---|---:|---:|
| serial | 0.800 s | 6 % |
| 8 threads | 0.168 s (4.8×) | 28 % |
| 8 processes | 0.222 s (3.6×) | 2 % |

Threads still win on Julia 1.13, but the share of time spent in GC grows from 6 % to 28 %, and the speed-up (4.8×) is well below the 7.5× of the Julia set, which does not allocate. With older versions of Julia (single-threaded GC), the same kind of workload was often faster with processes. The practical lessons:

- Reducing allocations in the hot loop helps the parallel code even more than the serial code.
- If a threaded program scales poorly, check the GC time (`@time` reports it) before blaming the scheduler.
- When allocation cannot be avoided and the tasks are independent, processes are a reasonable alternative.

## Oversubscription

Parallel libraries do not know about each other. BLAS (used by `*` of matrices, `\`, `eigen`, …) runs its own thread pool, independent of `julia -t` (10 threads on the test machine, one per performance core). If 8 Julia threads each call a matrix multiplication, 80 threads compete for 14 cores, and the result can be *slower* than running serially. The same happens if each of 8 worker processes uses a multithreaded BLAS. (Workers started by `addprocs` use a single BLAS thread by default: `remotecall_fetch(BLAS.get_num_threads, 2)` returns `1`, while the main process uses 10. Keep this in mind when comparing linear algebra on workers with the main process.)

When you parallelize at a higher level, set the lower level to serial:

```julia
using LinearAlgebra
BLAS.set_num_threads(1)
```

Likewise, if you combine processes and threads, make sure that `workers × threads per worker` does not exceed the number of cores.

## Process-level parallelism

Process-level parallelism means running several Julia processes that communicate through *inter-process communication* (IPC). The processes can run on one machine or on many machines connected by a network, which is the only way to use more cores than a single computer has. Different processes **share neither code nor data**. Every worker starts clean, and it is up to us to load the code and send the data it needs.

The standard library `Distributed` implements a model with a single *main* process (`myid() == 1`) controlling several *workers* (ids 2, 3, …). Workers can be started together with Julia

```bash
julia -p 8
```

or later from a running session:

```julia
using Distributed
addprocs(8)
workers()     # [2, 3, 4, 5, 6, 7, 8, 9]
rmprocs(9)
```

When Julia is started with `-p`, `Distributed` is loaded automatically in the main process. Workers on other machines can be started by `addprocs` over SSH, and [ClusterManagers.jl](https://github.com/JuliaParallel/ClusterManagers.jl) integrates with cluster schedulers such as Slurm.

To evaluate code on all processes, including the main one, use `@everywhere`:

```julia
@everywhere @show myid()
```

Workers do not see packages loaded in the main process:

```julia
using Statistics
@everywhere begin
    using InteractiveUtils
    println(InteractiveUtils.varinfo(; imported = true))
end
```

shows `Statistics` only in the main process. With `@everywhere` we define functions and variables and load packages on every process:

```julia
@everywhere begin
    foo(x, y) = x * y + sin(y)
    foo(x) = foo(x, myid())
    x = rand()
end
@everywhere @show foo(1.0)
@everywhere @show x
```

Every process prints a different value of `x`, which again shows that the processes are independent.

### Remote calls and futures

Julia's multi-processing is based on message passing, but the interface looks like a function call. We ask a worker to execute a function, and get control back immediately. The low-level function is `remotecall(f, worker_id, args...)`:

```julia
@everywhere function delayed_foo(x, y, n)
    sleep(n)
    println("woke up")
    foo(x, y)
end
r = remotecall(delayed_foo, 2, 1, 1, 60)
```

returns immediately, even though the function takes at least 60 seconds. `r` is not the result, but a `Future`: a *remote reference* to a value which will appear on worker 2. `isready(r)` checks whether the value is available, and `fetch(r)` blocks until it is and copies it to the calling process.

```julia
isready(r)
fetch(r) == foo(1, 1)
```

A remote reference can be passed to other processes, and the result can be fetched by a different process than the one that issued the call:

```julia
r = remotecall(delayed_foo, 2, 1, 1, 60)
remotecall(r -> println("value: ", fetch(r), " retrieved on ", myid()), 3, r)
```

Exceptions thrown on a worker are re-thrown (wrapped in a `RemoteException`) by `fetch`:

```julia
@everywhere exfoo() = throw("Exception from $(myid())")
r = @spawnat 2 exfoo()
fetch(r)     # throws in the main process
```

`@spawnat p expr` is a convenient macro which wraps `expr` into a closure and calls it on worker `p` by `remotecall`. With `@spawnat :any expr`, Julia picks the worker itself. `remotecall_fetch(f, p, args...)` is a shorthand for `fetch(remotecall(f, p, args...))`, which is more efficient. `remote_do(f, p, args...)` executes `f` on `p` without creating a `Future`, so there is no way to get its result.

### Julia set with processes

First, all functions have to be defined on all workers. Each worker will compute a band of columns and return it, so `juliaset_column!` gets an extra argument `colj`, the column in the (smaller) output array:

```julia
@everywhere begin
    function juliaset_pixel(z₀, c)
        z = z₀
        for i in 1:255
            abs2(z) > 4.0 && return (i - 1) % UInt8
            z = z * z + c
        end
        return UInt8(255)
    end

    function juliaset_column!(img, c, n, colj, j)
        x = -2.0 + (j - 1) * 4.0 / (n - 1)
        for i in 1:n
            y = -2.0 + (i - 1) * 4.0 / (n - 1)
            @inbounds img[i, colj] = juliaset_pixel(x + im * y, c)
        end
        nothing
    end

    function juliaset_columns(c, n, columns)
        img = Array{UInt8,2}(undef, n, length(columns))
        for (colj, j) in enumerate(columns)
            juliaset_column!(img, c, n, colj, j)
        end
        img
    end
end

splitcols(n, np) = Iterators.partition(1:n, cld(n, np))   # np bands of (almost) equal size
```

The most direct approach spawns one band on each worker and concatenates the results:

```julia
function juliaset_spawn(x, y, n = 1000)
    c = x + y * im
    columns = splitcols(n, nworkers())
    r_bands = [@spawnat w juliaset_columns(c, n, cols) for (w, cols) in zip(workers(), columns)]
    slices = map(fetch, r_bands)
    reduce(hcat, slices)
end
```

::: tip Pair work with worker ids, not with `enumerate`

It is tempting to write `for (w, cols) in enumerate(columns)`, but worker ids start at 2. Band 1 would then be computed by the main process and the last worker would stay idle.

:::

```julia
julia> @btime juliaset(-0.79, 0.15);
  22.43 ms

julia> @btime juliaset_spawn(-0.79, 0.15);
  6.91 ms
```

That is 3.2×, slightly less than `@threads :static` (3.8×), with exactly the same load-imbalance problem plus the cost of sending the bands back. Spawning one function per worker and collecting the results is a `map` over bands, for which `Distributed` provides a parallel `pmap`. `pmap` hands out the next item to whichever worker is free, so it balances the load if there are more items than workers:

```julia
function juliaset_pmap(x, y, n = 1000, np = nworkers())
    c = x + y * im
    slices = pmap(cols -> juliaset_columns(c, n, cols), splitcols(n, np))
    reduce(hcat, slices)
end
```

| bands `np` | time | speed-up |
|---:|---:|---:|
|   8 | 6.50 ms | 3.5× |
|  16 | 5.18 ms | 4.3× |
|  32 | 4.61 ms | 4.9× |
|  64 | 6.38 ms | 3.5× |
| 128 | 10.45 ms | 2.1× |

Unlike tasks, each `pmap` item costs a round trip between processes, so the optimum is at a much coarser granularity (32 bands) than for threads (≥128 tasks), and the best speed-up is lower.

### Shared memory

When all workers run on the same machine, `SharedArrays` allows them to write directly into one array in memory shared by the processes, so the results do not need to be sent back. `@distributed for` splits the loop into `nworkers()` contiguous parts, and `@sync` waits until all of them are done:

```julia
@everywhere using SharedArrays

@everywhere function juliaset_columns!(img, c, n, columns)
    for j in columns
        juliaset_column!(img, c, n, j, j)
    end
end

function juliaset_shared(x, y, n = 1000)
    c = x + y * im
    img = SharedArray{UInt8,2}((n, n))
    @sync @distributed for j in 1:n
        juliaset_column!(img, c, n, j, j)
    end
    return img
end
```

```julia
julia> @btime juliaset_shared(-0.79, 0.15);
  7.71 ms
```

Allocating a `SharedArray` (about 0.7 ms) is much more expensive than allocating an ordinary array, so it pays off to allocate it once. `@distributed` does not let us choose the number of parts, so to fix the load imbalance we use `pmap` again:

```julia
function juliaset_shared!(img, x, y, n = 1000, np = nworkers())
    c = x + y * im
    pmap(cols -> juliaset_columns!(img, c, n, cols), splitcols(n, np))
    return img
end

img = SharedArray{UInt8,2}((1000, 1000))
```

```julia
julia> @btime juliaset_shared!(img, -0.79, 0.15, 1000, 32);
  4.57 ms
```

This is the same as `pmap` without shared memory (4.61 ms): for a 1 MB image, the time to send results back is negligible on a single machine. Shared arrays pay off for large outputs or when the workers need to read large shared inputs.

### Channels: producer and consumer

For more complex orchestration, such as long-running workers that process a stream of jobs, `Distributed` offers the *producer/consumer* pattern. The main process puts job descriptions into one queue, and workers take them, compute, and put results into another queue. Within one process, the queue is a `Channel`, as we have seen with tasks. Between processes, a `Channel` is wrapped in a `RemoteChannel`: `RemoteChannel(() -> Channel{T}(capacity), pid)` creates the channel on process `pid` (by default the current one) and returns a handle that can be passed to any process. `put!` and `take!` on a channel are atomic, so no extra synchronization is needed.

A worker loops forever, taking jobs. Since Julia has no clean way to stop a remote computation (`interrupt(pid)` sends the equivalent of Ctrl-C), we extend the jobs with a *stop token*:

```julia
@everywhere function juliaset_channel_worker(instructions, results)
    while true
        job = take!(instructions)
        job === :stop && break
        c, n, cols = job
        put!(results, (cols, juliaset_columns(c, n, cols)))
    end
end
```

::: warning Do not test `isready` before `take!`

A tempting way to stop a worker is `while isready(instructions); take!(instructions); …; end`. This contains a race: two workers can both see one remaining job, and the one that loses blocks in `take!` forever. Checking emptiness and taking an item have to be one atomic operation, which `take!` with a stop token (or a closed channel) provides.

:::

Workers are started once with `remote_do` and keep running between computations. We keep the two channels in a small struct:

```julia
struct JuliaSetPool
    instructions::RemoteChannel{Channel{Any}}
    results::RemoteChannel{Channel{Any}}
end

function JuliaSetPool(capacity = 64)
    pool = JuliaSetPool(RemoteChannel(() -> Channel{Any}(capacity)),
                        RemoteChannel(() -> Channel{Any}(capacity)))
    foreach(p -> remote_do(juliaset_channel_worker, p, pool.instructions, pool.results), workers())
    pool
end

function compute(pool::JuliaSetPool, x, y, n = 1000, np = nworkers())
    c = x + y * im
    columns = splitcols(n, np)
    @async foreach(cols -> put!(pool.instructions, (c, n, cols)), columns)  # feed jobs while collecting
    img = Array{UInt8,2}(undef, n, n)
    for _ in columns
        cols, impart = take!(pool.results)
        img[:, cols] .= impart
    end
    img
end

Base.close(pool::JuliaSetPool) = foreach(_ -> put!(pool.instructions, :stop), workers())
```

```julia
julia> pool = JuliaSetPool();

julia> @btime compute(pool, -0.79, 0.15, 1000, 32);
  4.53 ms

julia> close(pool)
```

This is as fast as `pmap`, which is not surprising: `pmap` also keeps every worker busy by handing it the next item as soon as it finishes the previous one. Creating the channels and starting the workers for every call costs only about 0.6 ms more here. The pattern pays off when the jobs are generated dynamically or when the workers keep expensive state (loaded data, a model) between jobs. Note that the jobs are put into the channel by a separate `@async` task: if the main task put all jobs before taking any results, both channels could fill up and the program would deadlock.

The channels hold `Any`, since jobs can be either tuples or `:stop`. The resulting type instability costs very little here, because each job takes much longer than the dynamic dispatch.

### Sending data

Every argument of a remote call and every result is serialized, sent, and deserialized.

1. **Avoid moving data you can create where it is needed.** On a single machine, the difference is small. Summing an 8 MB matrix sent to a worker took 0.57 ms, while creating it on the worker and summing it took 0.51 ms. Fetching the matrix back took 1.39 ms, though, compared to 0.42 ms for creating and summing it locally. Over a network, the transfer costs grow by orders of magnitude.

2. **The cost depends on the structure of the data, not only on the number of bytes.** Fetching 1000 short strings from a worker:

   ```julia
   @everywhere begin
       using Random
       v = [randstring(rand(1:20)) for i in 1:1000]
       p = [i => v[i] for i in 1:1000]
       d = Dict(p)
       send_vec() = v
       send_dict() = d
       send_pairs() = p
       custom_serialization() = (length.(v), join(v))
   end
   @btime remotecall_fetch(send_vec, 2);              # 190 μs
   @btime remotecall_fetch(send_dict, 2);             # 258 μs
   @btime remotecall_fetch(send_pairs, 2);            # 575 μs
   @btime remotecall_fetch(custom_serialization, 2);  #  75 μs
   ```

   Packing the strings into one long string plus a vector of lengths is 2.5× faster than sending the vector of strings and almost 8× faster than sending the vector of pairs.

3. **Sent data is a copy.** Aliasing *within* one message is preserved, but the received object has no connection to the original:

   ```julia
   a = rand(3)
   y = remotecall_fetch(identity, 2, (a, a))
   y[1] === y[2]    # true: both elements are still the same array
   y[1] === a       # false: it is a copy
   y[1][1] = -1.0   # does not change a
   ```

   Mutating an argument on a worker therefore never changes the caller's data. Results have to be returned explicitly (or written to a `SharedArray`).

4. **Global variables on workers.** To set a global variable on a worker, define a setter function, as you would in a single process:

   ```julia
   @everywhere begin
       g = rand()
       show_secret() = println("secret of ", myid(), " is ", g)
       function set_g(x)
           global g = x
           nothing
       end
   end

   @everywhere show_secret()
   remote_do(set_g, 2, 2.0)
   @everywhere show_secret()
   ```

   An `eval` sent to the worker (`remotecall_fetch(v -> eval(:(g = $v)), 2, 1.0)`, which is what `ParallelDataTransfer.jl` wraps) also works, but global mutable state shared like this is hard to reason about and should be avoided where possible.

### Practical advice

Recall that workers start as clean processes, and that remote workers may not even have the same directory structure or the same package environment as the main process. You can check the environment of each process:

```julia
@everywhere begin
    using Pkg
    println(myid(), ": ", Pkg.project().path)
end
```

From experience:

- Use a shared directory (e.g. a shared home) for the code and the package depot on all machines.
- Put all code for the workers into one file, say `worker.jl`. (The author puts the code of the main process there too.)
- Make every process use the same environment. Either start the workers with `addprocs(n; exeflags = "--project=$(Base.active_project())")`, export `JULIA_PROJECT="$PWD"` before starting Julia, or put this at the beginning of `worker.jl`:

  ```julia
  using Pkg
  Pkg.activate(@__DIR__)
  Pkg.instantiate()   # optionally
  ```

- Run Julia as

  ```bash
  julia -p 8 -L worker.jl main.jl
  ```

  where `-L` loads `worker.jl` on all processes and `main.jl` is the script to execute in the main process, or as

  ```bash
  julia -p 8 -L worker.jl -e "main()"
  ```

  where `main()` is defined in `worker.jl`.

A complete example is in [`juliaset_p.jl`](juliaset_p.jl).

Beyond `Distributed`:

- [Malt.jl](https://github.com/JuliaPluto/Malt.jl) provides sandboxed worker processes that can be reliably interrupted and killed.
- [MPI.jl](https://github.com/JuliaParallel/MPI.jl) gives access to MPI, the standard for HPC clusters with fast interconnects. It is the right tool for tightly coupled simulations on hundreds of nodes.
- [Dagger.jl](https://github.com/JuliaParallel/Dagger.jl) schedules a graph of dependent tasks over threads and processes.

## Summary of the Julia set experiments

8 threads / 8 workers, Julia 1.13.5, Apple M4 Pro. Speed-ups are relative to the serial time of the same session (22.97 ms for threads, 22.43 ms for processes).

| method | time | speed-up |
|---|---:|---:|
| serial | 22.97 ms | 1.0× |
| `@threads :static` | 6.08 ms | 3.8× |
| `@threads :dynamic` (default) | 6.10 ms | 3.8× |
| `@threads :greedy` | 3.50 ms | 6.6× |
| fork-join, 128 tasks | 3.04 ms | 7.6× |
| chunks + `@spawn`, 128 tasks | 3.04 ms | 7.5× |
| OhMyThreads, `:greedy` | 2.98 ms | 7.7× |
| `@spawnat` one band per worker | 6.91 ms | 3.2× |
| `pmap`, 32 bands | 4.61 ms | 4.9× |
| `SharedArray` + `@distributed` | 7.71 ms | 2.9× |
| `SharedArray` (preallocated) + `pmap`, 32 bands | 4.57 ms | 4.9× |
| channels, persistent workers, 32 bands | 4.53 ms | 5.0× |

## Take-away message

- Make the serial code fast first, and estimate with Amdahl's law what parallelism can give you.
- Load balancing matters more than the choice of API: split the work into more pieces than workers (with threads, about 4–16 tasks per thread is a good start), or use a greedy scheduler for non-uniform work.
- For computation over shared data within one machine, threads are usually the better choice: there is nothing to copy, and tasks are cheap.
- Avoid shared mutable state. Let each task build its own result and combine the results at the end. Never index per-task state by `threadid()`.
- Heavy allocation limits how well threads scale because the GC is shared. Allocate less, or use processes, which have independent GCs.
- Avoid oversubscription: when you parallelize at a high level, keep BLAS (and other libraries) serial.
- Processes are needed to go beyond one machine. Minimize the data sent and keep it simple to serialize.
- Getting all cores busy with near-linear speed-up takes experience and measurement. Tools for profiling parallel code are still limited, so measure per-task busy time yourself when in doubt.

### Materials

- Julia manual: [Multi-threading](https://docs.julialang.org/en/v1/manual/multi-threading/) and [Distributed computing](https://docs.julialang.org/en/v1/manual/distributed-computing/)
- [OhMyThreads.jl documentation](https://juliafolds2.github.io/OhMyThreads.jl/stable/), including a good discussion of task-local state
- [PSA: Thread-local state is no longer recommended](https://julialang.org/blog/2023/07/PSA-dont-use-threadid/)
- Complexity of thread scheduling: [https://www.youtube.com/watch?v=YdiZa0Y3F3c](https://www.youtube.com/watch?v=YdiZa0Y3F3c)
- [Gallery of processor cache effects](http://igoro.com/archive/gallery-of-processor-cache-effects/)
- [http://cecileane.github.io/computingtools/pages/notes1209.html](http://cecileane.github.io/computingtools/pages/notes1209.html)
- [https://lucris.lub.lu.se/ws/portalfiles/portal/61129522/julia_parallel.pdf](https://lucris.lub.lu.se/ws/portalfiles/portal/61129522/julia_parallel.pdf)
- [https://www.csd.uwo.ca/~mmorenom/cs2101a_moreno/Parallel_computing_with_Julia.pdf](https://www.csd.uwo.ca/~mmorenom/cs2101a_moreno/Parallel_computing_with_Julia.pdf)
- Threads: [https://juliahighperformance.com/code/Chapter09.html](https://juliahighperformance.com/code/Chapter09.html)
- Processes: [https://juliahighperformance.com/code/Chapter10.html](https://juliahighperformance.com/code/Chapter10.html)
- Examples (e.g. the heat equation): [Introduction to Parallel Computing Tutorial, LLNL](https://hpc.llnl.gov/documentation/tutorials/introduction-parallel-computing-tutorial)
