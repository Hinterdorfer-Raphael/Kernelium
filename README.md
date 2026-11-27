# Kernelium

**A simple, lightweight abstraction over ILGPU for GPU programming in C#.**

Kernelium provides an easy-to-use API for GPU computing in .NET without the need to manually manage low-level GPU resources. Built on top of [ILGPU](https://github.com/m4rs-mt/ILGPU), it simplifies kernel compilation, memory management, execution configuration and result retrieval while maintaining access to advanced GPU functionality.

The goal of Kernelium is simplicity without sacrificing control.

## Features

- Simple, instance-based GPU API
- CUDA, OpenCL and CPU backend support
- Reusable kernel instances
- Lazy and eager kernel compilation
- Kernel caching
- Automatic GPU memory management
- Automatic block and warp configuration
- Manual execution configuration
- Persistent GPU buffers
- Automatic resource cleanup

> **Development status** — Kernelium is in preview. The package targets .NET 10.

## Getting Started

### Initialize a GPU

Automatically select an available accelerator:

```csharp
using ILGPU;
using Kernelium;
using Kernelium.Enums;

using var gpu = new GPU(new()
{
    HardwareType = HardwareType.Auto,
    DeviceIndex = 0
});
```

### Supported Backends

| Backend | Hardware |
|---|---|
| `Auto` | Automatic device selection |
| `Cuda` | NVIDIA GPUs |
| `OpenCL` | Compatible AMD, Intel and NVIDIA GPUs |
| `Cpu` | CPU execution and debugging |

### Define a Kernel

```csharp
static void VectorAdd(
    ArrayView<float> a,
    ArrayView<float> b,
    ArrayView<float> result)
{
    int i = Grid.GlobalIndex.X;

    if (i < a.Length && i < b.Length && i < result.Length)
        result[i] = a[i] + b[i];
}
```

## API Documentation

### GPU

The `GPU` class represents an accelerator instance and manages kernel compilation, execution, caching and GPU memory.

#### GenerateKernel

Creates a reusable kernel associated with the GPU instance.

```csharp
var kernel = gpu.GenerateKernel(VectorAdd);
```

Optionally compile the kernel immediately:

```csharp
var kernel = gpu.GenerateKernel(VectorAdd, precompile: true);
```

#### IsCompiled

Checks whether a kernel is present in the Kernelium compilation cache.

```csharp
bool compiled = gpu.IsCompiled(VectorAdd);
```

#### ClearKernelCache

Clears Kernelium's internal kernel cache.

```csharp
gpu.ClearKernelCache();
```

#### Dispose

Releases the accelerator and its associated resources.

```csharp
gpu.Dispose();
```

Using a `using` statement is recommended.

### Kernel

A `Kernel` represents a reusable GPU-compatible delegate associated with a specific GPU instance.

Kernel instances can be passed between classes without requiring direct access to the underlying GPU object.

#### Compile

Compiles the kernel or retrieves it from the compilation cache.

```csharp
kernel.Compile();
```

#### IsCompiled

Indicates whether the kernel is currently cached.

```csharp
bool compiled = kernel.IsCompiled;
```

## Execute a Kernel

Pass host arrays directly for a one-off launch.

```csharp
float[] a = [1f, 2f, 3f];
float[] b = [10f, 20f, 30f];
var result = new float[a.Length];

var add = gpu.GenerateKernel(VectorAdd);
add.Execute(result.Length, a, b, result);
// result contains [11f, 22f, 33f].
```

Each array argument gets its own temporary device allocation. Kernelium uploads every
array before launch and copies every array back after a successful launch, including
arrays used only as inputs. Passing the same array to multiple parameters gives each
parameter a separate allocation. `Execute` is synchronous and returns after the
kernel and any copy-back complete.

### Launch dimensions

`Execute(workItems, ...)` chooses a group size and rounds the launch up to whole
groups. Guard accesses using the relevant view lengths. If the logical workload is
smaller than the buffers, pass its length as a separate scalar and check it in the
kernel too.

Use `Execute(new KernelConfig(blocks, threadsPerBlock), ...)` to specify the grid and
group dimensions directly. Both dimensions must fit the selected accelerator's limits.

### Reuse device buffers

Upload once when the same data is used by multiple launches, and download the result
when the host needs it.

```csharp
using var deviceA = gpu.Upload(a);
using var deviceB = gpu.Upload(b);
using var deviceResult = gpu.Allocate<float>(result.Length);

add.Execute(result.Length, deviceA, deviceB, deviceResult);
float[] values = deviceResult.Download();
```

`Allocate<T>` creates a zero-initialized buffer. Use `buffer.Upload(data)` to replace
its contents or `buffer.Download(destination)` to copy into an existing array. Both
arrays must match the buffer length. A launch with a `GPUBuffer<T>` uses its existing
device allocation and leaves the result there until you download it.

Use a buffer or its `View` with the `GPU` instance that created it. Keep that instance
and its buffers alive through the launch, and dispose the buffers when finished.

## Architecture

```text
Application
    |
    v
Kernelium
    |
    +-- GPU
    +-- Kernel
    +-- GPUBuffer
    +-- Memory Management
    +-- Kernel Cache
    +-- Kernel Execution
    |
    v
ILGPU
    |
    +-- CUDA
    +-- OpenCL
    +-- CPU
```

## Limitations

Kernelium inherits the kernel restrictions of ILGPU. GPU kernels must be compatible with ILGPU's supported subset of C#.

In particular:

- Kernels must return `void`.
- Results are written to GPU memory.
- Managed objects and arbitrary .NET APIs cannot be used directly inside kernels.
- Hardware capabilities may differ between backends.

Kernelium handles result retrieval and resource management on the CPU side.

## Dependencies

- [ILGPU](https://github.com/m4rs-mt/ILGPU)
- [ILGPU.Algorithms](https://www.nuget.org/packages/ILGPU.Algorithms/)

## Resources

- [ILGPU Documentation](https://ilgpu.net/docs/)
- [ILGPU GitHub Repository](https://github.com/m4rs-mt/ILGPU)
- [ILGPU NuGet Package](https://www.nuget.org/packages/ILGPU)

## Project Goal

Kernelium aims to make GPU programming in C# as straightforward as invoking an ordinary delegate, while preserving the performance and flexibility of ILGPU.

**Simple API. Parallel execution. Full control.**
