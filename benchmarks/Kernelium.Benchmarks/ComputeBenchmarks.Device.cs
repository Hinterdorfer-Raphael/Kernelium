using BenchmarkDotNet.Attributes;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using ILGPU.Runtime.Cuda;
using ILGPU.Runtime.OpenCL;
using Kernelium;
using Kernelium.Enums;

public partial class ComputeBenchmarks
{
    private Action launchDevice = null!;
    private Action downloadDevice = null!;

    [GlobalSetup(Target = nameof(KerneliumCpu))]
    public void SetupKerneliumCpu() => Prepare(KerneliumCpu, () => PrepareKernelium(ComputeBackend.Cpu));

    [GlobalSetup(Target = nameof(KerneliumOpenCL))]
    public void SetupKerneliumOpenCL() => Prepare(KerneliumOpenCL, () => PrepareKernelium(ComputeBackend.OpenCL));

    [GlobalSetup(Target = nameof(KerneliumCuda))]
    public void SetupKerneliumCuda() => Prepare(KerneliumCuda, () => PrepareKernelium(ComputeBackend.Cuda));

    [GlobalSetup(Target = nameof(RawIlgpuCpu))]
    public void SetupRawIlgpuCpu() => Prepare(RawIlgpuCpu, () => PrepareRawIlgpu(ComputeBackend.Cpu));

    [GlobalSetup(Target = nameof(RawIlgpuOpenCL))]
    public void SetupRawIlgpuOpenCL() => Prepare(RawIlgpuOpenCL, () => PrepareRawIlgpu(ComputeBackend.OpenCL));

    [GlobalSetup(Target = nameof(RawIlgpuCuda))]
    public void SetupRawIlgpuCuda() => Prepare(RawIlgpuCuda, () => PrepareRawIlgpu(ComputeBackend.Cuda));

    [Benchmark]
    public void KerneliumCpu() => RunDevice();

    [Benchmark]
    public void KerneliumOpenCL() => RunDevice();

    [Benchmark]
    public void KerneliumCuda() => RunDevice();

    [Benchmark]
    public void RawIlgpuCpu() => RunDevice();

    [Benchmark]
    public void RawIlgpuOpenCL() => RunDevice();

    [Benchmark]
    public void RawIlgpuCuda() => RunDevice();

    [GlobalSetup(Target = nameof(KerneliumCudaLaunchOnly))]
    public void SetupKerneliumCudaLaunchOnly() => Prepare(RunDevice, () => PrepareKernelium(ComputeBackend.Cuda));

    [GlobalSetup(Target = nameof(KerneliumCudaDownloadOnly))]
    public void SetupKerneliumCudaDownloadOnly() => Prepare(RunDevice, () => PrepareKernelium(ComputeBackend.Cuda));

    [GlobalSetup(Target = nameof(RawIlgpuCudaLaunchOnly))]
    public void SetupRawIlgpuCudaLaunchOnly() => Prepare(RunDevice, () => PrepareRawIlgpu(ComputeBackend.Cuda));

    [GlobalSetup(Target = nameof(RawIlgpuCudaDownloadOnly))]
    public void SetupRawIlgpuCudaDownloadOnly() => Prepare(RunDevice, () => PrepareRawIlgpu(ComputeBackend.Cuda));

    [Benchmark]
    public void KerneliumCudaLaunchOnly() => launchDevice();

    [Benchmark]
    public void KerneliumCudaDownloadOnly() => downloadDevice();

    [Benchmark]
    public void RawIlgpuCudaLaunchOnly() => launchDevice();

    [Benchmark]
    public void RawIlgpuCudaDownloadOnly() => downloadDevice();

    private void PrepareKernelium(ComputeBackend hardware)
    {
        var gpu = Own(new GPU(new() { ComputeBackend = hardware }));
        var output = Own(gpu.Allocate<int>(elementCount));
        Console.WriteLine($"Kernelium device: {gpu.Device.Name} ({gpu.Device.AcceleratorType})");

        if (Workload == ComputeWorkload.VectorAdd)
        {
            var inputLeft = Own(gpu.Upload(left));
            var inputRight = Own(gpu.Upload(right));
            var add = gpu.CreateKernel(AddKernel);
            launchDevice = () => add.Execute(elementCount, inputLeft, inputRight, output);
        }
        else
        {
            var render = gpu.CreateKernel(MandelbrotKernel);
            launchDevice = () => render.Execute(elementCount, sideShift, output);
        }
        downloadDevice = () => output.Download(result);
    }

    private void PrepareRawIlgpu(ComputeBackend hardware)
    {
        var context = Own(Context.CreateDefault());
        var accelerator = Own(hardware switch
        {
            ComputeBackend.Cpu => (Accelerator)context.CreateCPUAccelerator(0),
            ComputeBackend.OpenCL => context.CreateCLAccelerator(0),
            ComputeBackend.Cuda => context.CreateCudaAccelerator(0),
            _ => throw new ArgumentOutOfRangeException(nameof(hardware))
        });
        Console.WriteLine($"Raw ILGPU device: {accelerator.Name} ({accelerator.AcceleratorType})");

        var output = Own(accelerator.Allocate1D<int>(elementCount));
        ArrayView<int> outputView = output.View;
        var stream = accelerator.DefaultStream;
        Action launch;
        if (Workload == ComputeWorkload.VectorAdd)
        {
            var inputLeft = Own(accelerator.Allocate1D<int>(elementCount));
            var inputRight = Own(accelerator.Allocate1D<int>(elementCount));
            inputLeft.CopyFromCPU(left);
            inputRight.CopyFromCPU(right);
            ArrayView<int> leftView = inputLeft.View;
            ArrayView<int> rightView = inputRight.View;

            var code = AddKernel;
            var kernel = accelerator.LoadKernel(code.Method);
            var config = GetLaunchConfig(accelerator, kernel);
            var add = kernel.CreateLauncherDelegate<
                Action<AcceleratorStream, KernelConfig, ArrayView<int>, ArrayView<int>, ArrayView<int>>>();
            launch = () => add(stream, config, leftView, rightView, outputView);
        }
        else
        {
            var code = MandelbrotKernel;
            var kernel = accelerator.LoadKernel(code.Method);
            var config = GetLaunchConfig(accelerator, kernel);
            var render = kernel.CreateLauncherDelegate<
                Action<AcceleratorStream, KernelConfig, int, ArrayView<int>>>();
            launch = () => render(stream, config, sideShift, outputView);
        }

        launchDevice = () =>
        {
            launch();
            accelerator.Synchronize();
        };
        downloadDevice = () => output.CopyToCPU(result);
    }

    private void RunDevice()
    {
        launchDevice();
        downloadDevice();
    }

    private KernelConfig GetLaunchConfig(Accelerator accelerator, ILGPU.Runtime.Kernel kernel)
    {
        int threads = accelerator.EstimateGroupSize(kernel);
        int blocks = (int)((elementCount + (long)threads - 1) / threads);
        return new KernelConfig(blocks, threads);
    }
}
