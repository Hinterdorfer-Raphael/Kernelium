using BenchmarkDotNet.Attributes;
using Kernelium;
using Kernelium.Enums;

public partial class ComputeBenchmarks
{
    private const int BatchCount = 2;
    private KerneliumBatch[]? batches;
    private NativeThreads? submissionWorkers;
    private readonly Exception?[] submissionErrors = new Exception?[BatchCount];

    private sealed record KerneliumBatch(Action Execute, Func<Task> ExecuteAsync, Action Download, int[] Result);

    [GlobalSetup(Target = nameof(KerneliumCpuSerialBatches))]
    public void SetupKerneliumCpuSerialBatches() => PrepareBatches(ComputeBackend.Cpu, KerneliumCpuSerialBatches);

    [GlobalSetup(Target = nameof(KerneliumCpuAsyncBatches))]
    public void SetupKerneliumCpuAsyncBatches() => PrepareBatches(ComputeBackend.Cpu, () => KerneliumCpuAsyncBatches().GetAwaiter().GetResult());

    [GlobalSetup(Target = nameof(KerneliumCpuThreadedAsyncBatches))]
    public void SetupKerneliumCpuThreadedAsyncBatches() => PrepareBatches(ComputeBackend.Cpu, KerneliumCpuThreadedAsyncBatches, threaded: true);

    [GlobalSetup(Target = nameof(KerneliumOpenCLSerialBatches))]
    public void SetupKerneliumOpenCLSerialBatches() => PrepareBatches(ComputeBackend.OpenCL, KerneliumOpenCLSerialBatches);

    [GlobalSetup(Target = nameof(KerneliumOpenCLAsyncBatches))]
    public void SetupKerneliumOpenCLAsyncBatches() => PrepareBatches(ComputeBackend.OpenCL, () => KerneliumOpenCLAsyncBatches().GetAwaiter().GetResult());

    [GlobalSetup(Target = nameof(KerneliumOpenCLThreadedAsyncBatches))]
    public void SetupKerneliumOpenCLThreadedAsyncBatches() => PrepareBatches(ComputeBackend.OpenCL, KerneliumOpenCLThreadedAsyncBatches, threaded: true);

    [GlobalSetup(Target = nameof(KerneliumCudaSerialBatches))]
    public void SetupKerneliumCudaSerialBatches() => PrepareBatches(ComputeBackend.Cuda, KerneliumCudaSerialBatches);

    [GlobalSetup(Target = nameof(KerneliumCudaAsyncBatches))]
    public void SetupKerneliumCudaAsyncBatches() => PrepareBatches(ComputeBackend.Cuda, () => KerneliumCudaAsyncBatches().GetAwaiter().GetResult());

    [GlobalSetup(Target = nameof(KerneliumCudaThreadedAsyncBatches))]
    public void SetupKerneliumCudaThreadedAsyncBatches() => PrepareBatches(ComputeBackend.Cuda, KerneliumCudaThreadedAsyncBatches, threaded: true);

    [Benchmark]
    public void KerneliumCpuSerialBatches() => RunSerialBatches();

    [Benchmark]
    public Task KerneliumCpuAsyncBatches() => RunAsyncBatches();

    [Benchmark]
    public void KerneliumCpuThreadedAsyncBatches() => RunThreadedBatches();

    [Benchmark]
    public void KerneliumOpenCLSerialBatches() => RunSerialBatches();

    [Benchmark]
    public Task KerneliumOpenCLAsyncBatches() => RunAsyncBatches();

    [Benchmark]
    public void KerneliumOpenCLThreadedAsyncBatches() => RunThreadedBatches();

    [Benchmark]
    public void KerneliumCudaSerialBatches() => RunSerialBatches();

    [Benchmark]
    public Task KerneliumCudaAsyncBatches() => RunAsyncBatches();

    [Benchmark]
    public void KerneliumCudaThreadedAsyncBatches() => RunThreadedBatches();

    [GlobalSetup(Target = nameof(KerneliumCudaSerialBatchesLaunchOnly))]
    public void SetupKerneliumCudaSerialBatchesLaunchOnly() =>
        PrepareCudaBatchLaunches(KerneliumCudaSerialBatchesLaunchOnly);

    [GlobalSetup(Target = nameof(KerneliumCudaAsyncBatchesLaunchOnly))]
    public void SetupKerneliumCudaAsyncBatchesLaunchOnly() =>
        PrepareCudaBatchLaunches(() => KerneliumCudaAsyncBatchesLaunchOnly().GetAwaiter().GetResult());

    [Benchmark]
    public void KerneliumCudaSerialBatchesLaunchOnly() => LaunchSerialBatches();

    [Benchmark]
    public Task KerneliumCudaAsyncBatchesLaunchOnly() => LaunchAsyncBatches();

    private void PrepareCudaBatchLaunches(Action launch) =>
        PrepareBatches(ComputeBackend.Cuda, () =>
        {
            launch();
            DownloadBatches();
        });

    private void PrepareBatches(ComputeBackend hardware, Action benchmark, bool threaded = false) =>
        Prepare(benchmark, () =>
        {
            var gpu = Own(new GPU(new() { ComputeBackend = hardware }));
            Console.WriteLine($"Kernelium device: {gpu.Device.Name} ({gpu.Device.AcceleratorType})");
            var kernel = Workload == ComputeWorkload.VectorAdd
                ? gpu.CreateKernel(AddKernel)
                : gpu.CreateKernel(MandelbrotBatchKernel);

            batches = new KerneliumBatch[BatchCount];
            for (int i = 0; i < batches.Length; i++)
            {
                int start = i * elementCount / batches.Length;
                int end = (i + 1) * elementCount / batches.Length;
                int length = end - start;
                var output = Own(gpu.Allocate<int>(length));
                var hostResult = new int[length];
                object[] parameters = Workload == ComputeWorkload.VectorAdd
                    ? [Own(gpu.Upload(left[start..end])), Own(gpu.Upload(right[start..end])), output]
                    : [sideShift, start, output];
                batches[i] = new KerneliumBatch(
                    () => kernel.Execute(length, parameters),
                    () => kernel.ExecuteAsync(length, parameters),
                    () => output.Download(hostResult),
                    hostResult
                );
            }

            if (threaded)
                submissionWorkers = new NativeThreads(BatchCount, BatchCount, (index, _) => SubmitBatch(index));
        }, usesBatches: true);

    private void RunSerialBatches()
    {
        LaunchSerialBatches();
        DownloadBatches();
    }

    private async Task RunAsyncBatches()
    {
        await LaunchAsyncBatches().ConfigureAwait(false);
        DownloadBatches();
    }

    private void LaunchSerialBatches()
    {
        foreach (var batch in batches!)
            batch.Execute();
    }

    private Task LaunchAsyncBatches() =>
        Task.WhenAll(batches![0].ExecuteAsync(), batches[1].ExecuteAsync());

    private void RunThreadedBatches()
    {
        submissionWorkers!.Run();
        foreach (var error in submissionErrors)
        {
            if (error is not null)
                throw new AggregateException(submissionErrors.OfType<Exception>());
        }
        DownloadBatches();
    }

    private void SubmitBatch(int index)
    {
        try
        {
            batches![index].ExecuteAsync().GetAwaiter().GetResult();
        }
        catch (Exception error)
        {
            submissionErrors[index] = error;
        }
    }

    private void DownloadBatches()
    {
        foreach (var batch in batches!)
            batch.Download();
    }
}
