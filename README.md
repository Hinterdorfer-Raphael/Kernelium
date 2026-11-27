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
- Asynchronous execution
- Persistent GPU buffers
- Automatic resource cleanup

> **Development status:** Kernelium is currently under active development. Parts of the API described below are planned and subject to change.

## Getting Started

### Initialize a GPU

Automatically select an available accelerator:

```csharp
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

    if (i < result.Length)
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

## Planned Execution API

### Direct Execution

Execute a kernel without creating a reusable kernel instance.

```csharp
float[] result = await gpu.RunAsync<float[]>(VectorAdd, a, b);
```

### Reusable Kernels

Configure a kernel once and execute it multiple times.

```csharp
var kernel = gpu.GenerateKernel<float[]>(VectorAdd);

float[] result1 = await kernel.RunAsync(a, b);
float[] result2 = await kernel.RunAsync(c, d);
```

### Manual Execution Configuration

Explicitly configure GPU execution parameters.

```csharp
kernel.Configuration.AutoOptimize = false;
kernel.Configuration.Blocks = 128;
kernel.Configuration.WarpsPerBlock = 8;

float[] result = await kernel.RunAsync(a, b);
```

### Automatic Optimization

Allow Kernelium to determine suitable execution parameters based on the selected accelerator, compiled kernel and workload.

```csharp
kernel.Configuration.AutoOptimize = true;
```

### GPU Memory Management

Transfer data to GPU memory and reuse it across multiple kernel executions.

```csharp
using var gpuA = await gpu.CopyAsync(a);
using var gpuB = await gpu.CopyAsync(b);

float[] result = await kernel.RunAsync(gpuA, gpuB);
```

### Persistent GPU Results

Keep intermediate results on the GPU to avoid unnecessary memory transfers.

```csharp
using var result = await kernel.RunOnDeviceAsync<float>(gpuA, gpuB);

float[] data = await result.DownloadAsync();
```

### Asynchronous Execution

Execute multiple independent operations asynchronously.

```csharp
var taskA = kernel.RunAsync(a, b);
var taskB = kernel.RunAsync(c, d);

await Task.WhenAll(taskA, taskB);
```

Actual concurrent GPU execution depends on the selected backend, hardware capabilities and stream configuration.

### Automatic Cleanup

Temporary GPU allocations are automatically released after execution. Explicitly allocated GPU buffers remain available until disposed.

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
    +-- Launch Optimizer
    +-- Execution Scheduler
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
- [ILGPU.Algorithms](https://www.nuget.org/packages/ILGPU.Algorithms/) — optional extended mathematical functionality

## Resources

- [ILGPU Documentation](https://ilgpu.net/docs/)
- [ILGPU GitHub Repository](https://github.com/m4rs-mt/ILGPU)
- [ILGPU NuGet Package](https://www.nuget.org/packages/ILGPU)

## Project Goal

Kernelium aims to make GPU programming in C# as straightforward as invoking an ordinary delegate, while preserving the performance and flexibility of ILGPU.

**Simple API. Parallel execution. Full control.**
