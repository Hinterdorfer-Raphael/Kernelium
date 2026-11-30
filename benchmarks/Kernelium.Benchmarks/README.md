# Kernelium benchmarks

This .NET 10 project uses BenchmarkDotNet to compare vector addition and Mandelbrot
at three sizes. It builds Kernelium from the same checkout, so each benchmark measures the
source at the checked-out commit. [Historical results](../results/2026-11-28.md)

| Side | Elements per vector or image |
|---:|---:|
| 256 | 65,536 |
| 1,024 | 1,048,576 |
| 4,096 | 16,777,216 |

The full suite reports a single-threaded C# baseline for each size and workload.
The 4096 × 4096 cases take longer to run and each integer array or device buffer
for a full workload at that size uses 64 MiB. Each of the two batches uses
32 MiB per integer buffer.

## Open in Visual Studio

Open `Kernelium.Benchmarks.slnx` to load the benchmark and the Kernelium library
together. Set `Kernelium.Benchmarks` as the startup project, select **Release**,
and start without debugging (**Ctrl+F5**). BenchmarkDotNet rejects Debug builds.

## Run

From the repository root, run the full suite in Release:

```powershell
cd benchmarks/Kernelium.Benchmarks
dotnet run -c Release -- --filter "*"
```

BenchmarkDotNet runs warm-up and measurement iterations in separate benchmark
processes and exports results to `BenchmarkDotNet.Artifacts/results`. CUDA and
OpenCL cases run when ILGPU detects a compatible device. To check setup and
correctness quickly, add `--job Dry`. Use the full run for timing comparisons.
The console progress bar advances after each benchmark case. Its time estimate
uses completed cases and can shift as the suite reaches larger workloads.

## What is measured

| Case | Measured work |
|---|---|
| `CSharpSingleThread` | A plain C# loop on the benchmark thread |
| `CSharpNativeThreads` | The same loop split across dedicated `System.Threading.Thread` workers, including synchronization |
| `KerneliumCpu`, `KerneliumOpenCL`, `KerneliumCuda` | Kernel launch, synchronization, and readback into a reused host array |
| `RawIlgpuCpu`, `RawIlgpuOpenCL`, `RawIlgpuCuda` | The same kernel, synchronization, and readback using ILGPU directly |

Raw ILGPU uses a typed launcher and decides group dimensions during setup.
Kernelium uses its public `Execute(workItems, ...)` path, which caches the
preferred group size per compiled kernel and computes the grid dimensions for
each launch. Both use the same kernels, persistent device
buffers, and device index 0. Compare rows for the same workload, size, and
backend when measuring the cost of the wrapper API.

Workers, arrays, device buffers, and input uploads are set up before measurement.
Every case checks all results against the single-threaded C# calculation before
benchmarking. `CSharpNativeThreads` uses the logical CPU count available to the process.
BenchmarkDotNet's allocation results cover managed memory.

## Compare async and multithreaded submission

The batch cases split the same workload into two equal parts. Each part has its
own reusable device buffers and host output array. All three cases time both
launches and both downloads, in the same download order. Each variant uses one accelerator instance.

| Case suffix | How the two kernels are submitted |
|---|---|
| `SerialBatches` | Two synchronous launches in sequence. Use this row as the reference for split workloads. |
| `AsyncBatches` | One host thread submits both launches and awaits them with `Task.WhenAll`. |
| `ThreadedAsyncBatches` | Two dedicated host threads each submit an async launch and wait for it. Worker synchronization is included. |

From the benchmark project directory, run the batch comparison on available
backends or restrict it to the CPU:

```powershell
dotnet run -c Release -- --filter "*Batches"
dotnet run -c Release -- --filter "*KerneliumCpu*Batches"
```

Compare the `Mean` values for the same backend, workload, and size. In the full
suite the `Ratio` column uses the single-threaded C# baseline.
Comparing `SerialBatches` with `AsyncBatches` shows the effect of async submission
for the same split. Comparing the two async rows shows the cost or benefit of
submitting from dedicated host threads. The original single-launch Kernelium
row shows the cost of running the complete workload without splitting it.
CUDA and OpenCL may overlap the kernels when the device and driver support it.
ILGPU runs one kernel at a time per CPU accelerator.

## Recheck the two large synchronous CUDA cases

From the benchmark project directory, run:

```powershell
dotnet run -c Release -- --cuda-recheck
```

This selects only the synchronous `KerneliumCuda` VectorAdd and Mandelbrot
cases at 4096 × 4096. Each case runs in three separate processes with four warmup
iterations and 20 measured iterations per process. Each measured iteration
executes the benchmark four times, for 240 timed launch-and-download calls per
case. Review the mean, median, and standard deviation in
`BenchmarkDotNet.Artifacts/CudaRecheck/results`.

## Diagnose CUDA launch and readback costs

```powershell
dotnet run -c Release -- --cuda-breakdown
```

This compares Kernelium and raw ILGPU at 4096 × 4096 for VectorAdd and
Mandelbrot. It times launch through completion and readback from an existing
device buffer as separate benchmarks. Setup checks the full result before
either phase is measured. The eight cases use the same repetition settings
as the recheck and write to `BenchmarkDotNet.Artifacts/CudaBreakdown/results`.

## Run the GPU cases only

```powershell
dotnet run -c Release -- --gpu-only
```

This runs the Kernelium and raw ILGPU CUDA and OpenCL cases, including
Kernelium's serial and async batch variants. The sweep covers both workloads at
all three sizes. The C# and ILGPU CPU cases are excluded. OpenCL runs when the
benchmark's device at index 0 is a GPU. Reports go to
`BenchmarkDotNet.Artifacts/GpuOnly/results`.

Add `--filter "*Batches"` after `--gpu-only` to focus on batch execution. Compare
the `Mean` column for matching cases. The single-threaded C# baseline is part of
the full suite.

## Measure CUDA async throughput without readback

```powershell
dotnet run -c Release -- --cuda-async-throughput
```

This runs eight cases covering VectorAdd and Mandelbrot at 256 × 256 and
4096 × 4096. Each operation completes the same two independent kernels using
either sequential `Execute` calls or `Task.WhenAll` over two `ExecuteAsync`
calls. Inputs and outputs stay on the device during measurement. Setup uploads
the inputs and downloads and validates the outputs from one untimed operation.

Compare the mean and managed allocation columns for serial and async at the
same size and workload. The mean measures time to complete two kernels. Each
case uses two benchmark processes with 12 measured iterations each. Reports go
to `BenchmarkDotNet.Artifacts/CudaAsyncThroughput/results`.
