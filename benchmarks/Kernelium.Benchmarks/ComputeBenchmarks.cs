using System.Numerics;
using BenchmarkDotNet.Attributes;
using ILGPU;

public enum ComputeWorkload
{
    VectorAdd,
    Mandelbrot
}

[MemoryDiagnoser]
public partial class ComputeBenchmarks
{
    private int elementCount;
    private int sideShift;

    private int[] left = null!;
    private int[] right = null!;
    private int[] result = null!;
    private Action<int, int, int[]> computeRange = null!;
    private NativeThreads? workers;
    private readonly List<IDisposable> deviceResources = new();

    [Params(256, 1024, 4096)]
    public int Side { get; set; }

    [Params(ComputeWorkload.VectorAdd, ComputeWorkload.Mandelbrot)]
    public ComputeWorkload Workload { get; set; }

    [GlobalSetup(Target = nameof(CSharpSingleThread))]
    public void SetupSingleThread() => Prepare(CSharpSingleThread);

    [GlobalSetup(Target = nameof(CSharpNativeThreads))]
    public void SetupNativeThreads() => Prepare(CSharpNativeThreads, useNativeThreads: true);

    [Benchmark(Baseline = true)]
    public void CSharpSingleThread() => computeRange(0, elementCount, result);

    [Benchmark]
    public void CSharpNativeThreads() => workers!.Run();

    private void Prepare(Action benchmark, Action? prepareDevice = null, bool useNativeThreads = false, bool usesBatches = false)
    {
        elementCount = Side * Side;
        if (!usesBatches)
        {
            result = new int[elementCount];
            Array.Fill(result, int.MinValue);
        }

        if (Workload == ComputeWorkload.VectorAdd)
        {
            left = new int[elementCount];
            right = new int[elementCount];
            for (int i = 0; i < elementCount; i++)
            {
                left[i] = i % 127 - 63;
                right[i] = i % 61 - 30;
            }

            computeRange = AddRange;
        }
        else
        {
            sideShift = BitOperations.Log2((uint)Side);
            computeRange = MandelbrotRange;
        }

        try
        {
            if (useNativeThreads)
            {
                int threadCount = Math.Min(Environment.ProcessorCount, elementCount);
                workers = new NativeThreads(threadCount, elementCount, (start, end) => computeRange(start, end, result));
                Console.WriteLine($"Dedicated C# workers: {threadCount}");
            }

            prepareDevice?.Invoke();

            var expected = new int[elementCount];
            computeRange(0, elementCount, expected);
            benchmark();
            if (!MatchesExpected(expected))
                throw new InvalidOperationException($"Incorrect output for {Workload}.");
        }
        catch
        {
            Cleanup();
            throw;
        }
    }

    private bool MatchesExpected(int[] expected)
    {
        if (batches is null)
            return result.AsSpan().SequenceEqual(expected);

        int start = 0;
        foreach (var batch in batches)
        {
            if (!batch.Result.AsSpan().SequenceEqual(expected.AsSpan(start, batch.Result.Length)))
                return false;
            start += batch.Result.Length;
        }

        return true;
    }

    private T Own<T>(T resource) where T : IDisposable
    {
        deviceResources.Add(resource);
        return resource;
    }

    [GlobalCleanup]
    public void Cleanup()
    {
        workers?.Dispose();
        submissionWorkers?.Dispose();
        for (int i = deviceResources.Count - 1; i >= 0; i--)
            deviceResources[i].Dispose();
        deviceResources.Clear();
    }

    private void AddRange(int start, int end, int[] output)
    {
        for (int i = start; i < end; i++)
            output[i] = left[i] + right[i];
    }

    private void MandelbrotRange(int start, int end, int[] output)
    {
        int shift = sideShift;
        for (int i = start; i < end; i++)
            output[i] = EscapeIterations(i, shift);
    }

    private static void AddKernel(ArrayView<int> a, ArrayView<int> b, ArrayView<int> output)
    {
        int index = Grid.GlobalIndex.X;
        if (index < output.Length)
            output[index] = a[index] + b[index];
    }

    private static void MandelbrotKernel(int shift, ArrayView<int> output)
    {
        int index = Grid.GlobalIndex.X;
        if (index < output.Length)
            output[index] = EscapeIterations(index, shift);
    }

    private static void MandelbrotBatchKernel(int shift, int start, ArrayView<int> output)
    {
        int index = Grid.GlobalIndex.X;
        if (index < output.Length)
            output[index] = EscapeIterations(start + index, shift);
    }

    private static int EscapeIterations(int index, int shift)
    {
        const int scale = 4096;
        const int escapeRadiusSquared = 4 * scale * scale;
        const int maxIterations = 256;

        int x = index & ((1 << shift) - 1);
        int y = index >> shift;
        int real = ((3 * scale * x) >> shift) - 2 * scale;
        int imaginary = ((3 * scale * y) >> shift) - 3 * scale / 2;
        int zr = 0;
        int zi = 0;

        for (int iteration = 0; iteration < maxIterations; iteration++)
        {
            int realSquared = zr * zr;
            int imaginarySquared = zi * zi;
            if (realSquared + imaginarySquared > escapeRadiusSquared)
                return iteration;

            zi = DivideByScale(2 * zr * zi) + imaginary;
            zr = DivideByScale(realSquared - imaginarySquared) + real;
        }

        return maxIterations;
    }

    // Use identical fixed-point rounding on the host and in the kernel.
    private static int DivideByScale(int value) =>
        (value + ((value >> 31) & 4095)) >> 12;
}
