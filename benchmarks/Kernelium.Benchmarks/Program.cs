using BenchmarkDotNet.Configs;
using BenchmarkDotNet.Filters;
using BenchmarkDotNet.Running;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.OpenCL;

bool interactive = args.Length == 0 && !Console.IsInputRedirected && !Console.IsOutputRedirected;
try
{
#if DEBUG
    Console.Error.WriteLine("BenchmarkDotNet requires a Release build.");
    Console.Error.WriteLine("In Visual Studio, select Release and run without debugging (Ctrl+F5).");
    return 1;
#else
    bool cudaRecheck = args is ["--cuda-recheck"];
    bool cudaBreakdown = args is ["--cuda-breakdown"];
    bool cudaAsyncThroughput = args is ["--cuda-async-throughput"];
    bool gpuOnly = args is ["--gpu-only", ..];
    using var context = Context.CreateDefault();
    bool hasCuda = context.Devices.Any(device => device.AcceleratorType == AcceleratorType.Cuda);
    var openClDevice = context.Devices.OfType<CLDevice>().FirstOrDefault();
    bool hasOpenCl = openClDevice is not null;
    bool hasOpenClGpu = openClDevice?.DeviceType.HasFlag(CLDeviceType.CL_DEVICE_TYPE_GPU) == true;

    if (!hasCuda)
        Console.WriteLine("CUDA unavailable. Its benchmarks will be skipped.");
    if (!hasOpenCl)
        Console.WriteLine("OpenCL unavailable. Its benchmarks will be skipped.");

    var config = ManualConfig.Create(DefaultConfig.Instance)
        .AddEventProcessor(new BenchmarkProgress())
        .AddFilter(new SimpleFilter(benchmark => benchmark.Descriptor.WorkloadMethod.Name switch
        {
            var name when name.StartsWith(nameof(ComputeBenchmarks.KerneliumCuda), StringComparison.Ordinal)
                || name == nameof(ComputeBenchmarks.RawIlgpuCuda) => hasCuda,
            var name when name.StartsWith(nameof(ComputeBenchmarks.KerneliumOpenCL), StringComparison.Ordinal)
                || name == nameof(ComputeBenchmarks.RawIlgpuOpenCL) => gpuOnly ? hasOpenClGpu : hasOpenCl,
            _ => !gpuOnly
        }));

    config.AddFilter(new SimpleFilter(benchmark => IsCudaBreakdown(benchmark.Descriptor.WorkloadMethod.Name)
        == cudaBreakdown));
    config.AddFilter(new SimpleFilter(benchmark => IsCudaAsyncThroughput(benchmark.Descriptor.WorkloadMethod.Name)
        == cudaAsyncThroughput));

    if (gpuOnly)
    {
        if (hasOpenCl && !hasOpenClGpu)
            Console.WriteLine("OpenCL device 0 is not a GPU. Its benchmarks will be skipped.");
        if (!hasCuda && !hasOpenClGpu)
            return 1;

        var options = args.Skip(1).ToList();
        if (!options.Any(option => option is "--filter" or "-f" || option.StartsWith("--filter=", StringComparison.Ordinal)))
            options.AddRange(["--filter", "*"]);
        if (!options.Any(option => option is "--artifacts" or "-a" || option.StartsWith("--artifacts=", StringComparison.Ordinal)))
            options.AddRange(["--artifacts", "BenchmarkDotNet.Artifacts/GpuOnly"]);
        args = options.ToArray();
    }

    if (cudaRecheck || cudaBreakdown)
    {
        if (!hasCuda)
            return 1;

        config.AddFilter(new SimpleFilter(benchmark =>
            (cudaBreakdown || benchmark.Descriptor.WorkloadMethod.Name == nameof(ComputeBenchmarks.KerneliumCuda))
            && benchmark.Parameters.Items.Any(parameter =>
                parameter.Name == nameof(ComputeBenchmarks.Side) && parameter.Value is 4096)));
        args =
        [
            "--filter", "*",
            "--launchCount", "3",
            "--warmupCount", "4",
            "--iterationCount", "20",
            "--invocationCount", "4",
            "--unrollFactor", "1",
            "--artifacts", cudaBreakdown ? "BenchmarkDotNet.Artifacts/CudaBreakdown" : "BenchmarkDotNet.Artifacts/CudaRecheck"
        ];
    }

    if (cudaAsyncThroughput)
    {
        if (!hasCuda)
            return 1;

        config.AddFilter(new SimpleFilter(benchmark => benchmark.Parameters.Items.Any(parameter =>
            parameter.Name == nameof(ComputeBenchmarks.Side) && parameter.Value is 256 or 4096)));
        args =
        [
            "--filter", "*",
            "--launchCount", "2",
            "--warmupCount", "4",
            "--iterationCount", "12",
            "--artifacts", "BenchmarkDotNet.Artifacts/CudaAsyncThroughput"
        ];
    }

    var summaries = BenchmarkSwitcher.FromAssembly(typeof(ComputeBenchmarks).Assembly).Run(args, config);
    return summaries.Any(summary => summary.HasCriticalValidationErrors ||
        summary.Reports.Any(report => !report.Success)) ? 1 : 0;
#endif
}
catch (Exception error)
{
    Console.Error.WriteLine(error);
    return 1;
}
finally
{
    if (interactive)
    {
        Console.WriteLine("Press any key to exit.");
        Console.ReadKey(intercept: true);
    }
}

#if !DEBUG
static bool IsCudaBreakdown(string method) => method is
    nameof(ComputeBenchmarks.KerneliumCudaLaunchOnly) or
    nameof(ComputeBenchmarks.KerneliumCudaDownloadOnly) or
    nameof(ComputeBenchmarks.RawIlgpuCudaLaunchOnly) or
    nameof(ComputeBenchmarks.RawIlgpuCudaDownloadOnly);

static bool IsCudaAsyncThroughput(string method) => method is
    nameof(ComputeBenchmarks.KerneliumCudaSerialBatchesLaunchOnly) or
    nameof(ComputeBenchmarks.KerneliumCudaAsyncBatchesLaunchOnly);
#endif
