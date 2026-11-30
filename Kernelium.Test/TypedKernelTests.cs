using System.Collections.Concurrent;
using ILGPU;
using Kernelium.DataTypes;
using Kernelium.Enums;
using Kernelium.Execution;

namespace Kernelium.Test;

internal static class TypedKernelTests
{
	[Test]
	public static void IsCompiledRejectsNullDelegate()
	{
		using var gpu = new GPU(new() { ComputeBackend = ComputeBackend.Cpu });
		var error = Assert.Throws<ArgumentNullException>(() => gpu.IsCompiled(null!));
		Assert.That(error!.ParamName, Is.EqualTo("kernel"));
	}

	[Test]
	public static void TypedExtentExtensionsRejectNullReceivers()
	{
		TypedKernel<Index2D> kernel = null!;
		TypedKernel<Index2D, int, int, int, int, int> kernelWithArguments = null!;
		var extent = new Index2D(1, 1);

		Assert.That(Assert.Throws<ArgumentNullException>(() => kernel.Execute2D(extent))!.ParamName,
			Is.EqualTo("kernel"));
		Assert.That(Assert.Throws<ArgumentNullException>(() => kernel.Execute2DAsync(extent))!.ParamName,
			Is.EqualTo("kernel"));
		Assert.That(Assert.Throws<ArgumentNullException>(() => kernelWithArguments.Execute2D(extent, 1, 2, 3, 4, 5))!.ParamName,
			Is.EqualTo("kernel"));
		Assert.That(Assert.Throws<ArgumentNullException>(() => kernelWithArguments.Execute2DAsync(extent, 1, 2, 3, 4, 5))!.ParamName,
			Is.EqualTo("kernel"));
	}

	[Test]
	public static void UntypedLaunchRejectsIncorrectScalarAndArrayTypesBeforeCompilation()
	{
		using var gpu = new GPU(new() { ComputeBackend = ComputeBackend.Cpu });
		var kernel = gpu.CreateKernel(Add, CompilationStrategy.Lazy);
		var scalar = Assert.Throws<ArgumentException>(() => kernel.Execute(1, 1L, new int[1], new int[1]));
		var array = Assert.ThrowsAsync<ArgumentException>(() =>
			kernel.ExecuteAsync(1, 1, ArrayArgument.Input(new long[1]), new int[1]));

		Assert.That(scalar!.Message, Does.Contain("'offset'").And.Contain("System.Int64"));
		Assert.That(array!.Message, Does.Contain("'input'").And.Contain("System.Int64[]"));
		Assert.That(kernel.IsCompiled, Is.False);
	}

	[TestCase(13, 4, 3)]
	[TestCase(int.MaxValue, 3, int.MaxValue)]
	public static void LaunchSizingRejectsGridAndPaddedIndexOverflow(int workItems, int groupSize, int gridLimit)
	{
		var error = Assert.Throws<ArgumentOutOfRangeException>(() =>
			LaunchSizing.GetBlockCount(workItems, groupSize, gridLimit, nameof(workItems)));
		Assert.That(error!.ParamName, Is.EqualTo(nameof(workItems)));
	}

	[Test]
	public static void DisposedGpuRejectsCompilationAndCacheAccess()
	{
		using var gpu = new GPU(new() { ComputeBackend = ComputeBackend.Cpu });
		var kernel = gpu.CreateKernel(Add, CompilationStrategy.Lazy);
		gpu.Dispose();

		Assert.Throws<ObjectDisposedException>(() => gpu.CreateKernel(Add, CompilationStrategy.Lazy));
		Assert.Throws<ObjectDisposedException>(() => new Kernel(gpu, Add));
		Assert.Throws<ObjectDisposedException>(() => gpu.IsCompiled(Add));
		Assert.Throws<ObjectDisposedException>(gpu.ClearKernelCache);
		Assert.Throws<ObjectDisposedException>(kernel.Compile);
	}

	[Test]
	public static async Task TypedLaunchesAcceptScalarsAndArrayAdapters()
	{
		using var gpu = new GPU(new() { ComputeBackend = ComputeBackend.Cpu });
		var kernel = gpu.CreateTypedKernel<int, ArrayView<int>, ArrayView<int>>(Add, CompilationStrategy.Lazy);
		int[] input = [1, 2, 3];
		int[] result = new int[input.Length];

		Assert.That(kernel.IsCompiled, Is.False);
		await kernel.ExecuteAsync(result.Length, 4, KernelArgument.Input(input), KernelArgument.Output(result));
		Assert.That(kernel.IsCompiled, Is.True);
		Assert.That(result, Is.EqualTo(new[] { 5, 6, 7 }));

		using var buffer = gpu.Upload(result);
		kernel.Execute2D(result.Length, 1, 3, buffer.View, KernelArgument.ReadWrite(result));
		Assert.That(result, Is.EqualTo(new[] { 8, 9, 10 }));

		kernel.Execute(new KernelConfig(1, result.Length), -1, KernelArgument.Input(input), KernelArgument.Buffer(buffer));
		Assert.That(buffer.Download(), Is.EqualTo(new[] { 0, 1, 2 }));
	}

	[Test]
	public static async Task TypedDefaultUsesTheDefaultScalarValue()
	{
		using var gpu = new GPU(new() { ComputeBackend = ComputeBackend.Cpu });
		var kernel = gpu.CreateTypedKernel<int, ArrayView<int>, ArrayView<int>>(Add);
		int[] input = [1, 2, 3];
		int[] result = new int[input.Length];

		await kernel.ExecuteAsync(result.Length, default, KernelArgument.Input(input), KernelArgument.Output(result));

		Assert.That(result, Is.EqualTo(input));
	}

	[Test]
	public static void InvalidTypedArgumentFaultsTheTaskAndReportsTheError()
	{
		KernelExecutionInfo? report = null;
		using var gpu = new GPU(new()
		{
			ComputeBackend = ComputeBackend.Cpu,
			ExecutionDiagnostics = info => report = info
		});
		var kernel = gpu.CreateTypedKernel<string>(UnusedReference, CompilationStrategy.Lazy);

		Task execution = kernel.ExecuteAsync(1, default);
		var error = Assert.ThrowsAsync<ArgumentNullException>(() => execution);

		Assert.That(report?.Error, Is.SameAs(error));
		Assert.That(kernel.IsCompiled, Is.False);
	}

	[Test]
	public static async Task DiagnosticsReportLaunchesAndPreserveFailuresWhenTheCallbackThrows()
	{
		var reports = new ConcurrentQueue<KernelExecutionInfo>();
		using var gpu = new GPU(new()
		{
			ComputeBackend = ComputeBackend.Cpu,
			ExecutionDiagnostics = info =>
			{
				reports.Enqueue(info);
				throw new InvalidOperationException("Observer failure.");
			}
		});
		var kernel = gpu.CreateKernel(Add, CompilationStrategy.Lazy);
		int[] input = [1, 2, 3];
		int[] result = new int[input.Length];

		await kernel.ExecuteAsync(result.Length, 4, ArrayArgument.Input(input), ArrayArgument.Output(result));
		var error = Assert.Throws<ArgumentException>(() => kernel.Execute(1, 4));

		var zeroWork = Assert.ThrowsAsync<ArgumentOutOfRangeException>(() =>
			kernel.ExecuteAsync(0, 4, ArrayArgument.Input(input), ArrayArgument.Output(result)));
		var invalidHeight = Assert.Throws<ArgumentOutOfRangeException>(() =>
			kernel.Execute2D(1, -1, 4, ArrayArgument.Input(input), ArrayArgument.Output(result)));

		var entries = reports.ToArray();
		Assert.That(entries, Has.Length.EqualTo(4));
		Assert.Multiple(() =>
		{
			Assert.That(entries[0].Kernel, Is.EqualTo(kernel.Method.Method));
			Assert.That(entries[0].Backend, Is.EqualTo(ComputeBackend.Cpu));
			Assert.That(entries[0].DeviceName, Is.EqualTo(gpu.Device.Name));
			Assert.That(entries[0].IsAsync, Is.True);
			Assert.That(entries[0].LaunchConfig, Is.Not.Null);
			Assert.That(entries[0].Elapsed, Is.GreaterThanOrEqualTo(TimeSpan.Zero));
			Assert.That(entries[0].UploadBytes, Is.EqualTo(12L));
			Assert.That(entries[0].DownloadBytes, Is.EqualTo(12L));
			Assert.That(entries[0].Error, Is.Null);
			Assert.That(entries[1].IsAsync, Is.False);
			Assert.That(entries[1].LaunchConfig, Is.Null);
			Assert.That(entries[1].Error, Is.SameAs(error));
			Assert.That(entries[2].IsAsync, Is.True);
			Assert.That(entries[2].LaunchConfig, Is.Null);
			Assert.That(entries[2].Error, Is.SameAs(zeroWork));
			Assert.That(entries[3].IsAsync, Is.False);
			Assert.That(entries[3].LaunchConfig, Is.Null);
			Assert.That(entries[3].Error, Is.SameAs(invalidHeight));
			Assert.That(result, Is.EqualTo(new[] { 5, 6, 7 }));
		});
	}

	[Test]
	public static async Task ExtentOverloadForwardsTheSameShapeToAFiveArgumentKernel()
	{
		KernelExecutionInfo? report = null;
		using var gpu = new GPU(new()
		{
			ComputeBackend = ComputeBackend.Cpu,
			ExecutionDiagnostics = info => report = info
		});
		var method = Apply;
		var kernel = gpu.CreateTypedKernel(method);
		int[] input = [1, 2, 3, 4, 5, 6];
		int[] output = new int[input.Length];
		await kernel.Execute2DAsync(new Index2D(2, 3), 2, 1,
			KernelArgument.Input(input), KernelArgument.Output(output));

		Assert.That(output, Is.EqualTo(new[] { 3, 5, 7, 9, 11, 13 }));
		Assert.That(report?.KernelName, Is.EqualTo(nameof(Apply)));

		static void Apply(Index2D extent, int multiplier, int offset, ArrayView<int> input, ArrayView<int> output)
		{
			var index = Grid.GlobalIndex.XY;
			if (index.X < extent.X && index.Y < extent.Y)
			{
				int i = index.Y * extent.X + index.X;
				output[i] = input[i] * multiplier + offset;
			}
		}
	}

	[Test]
	public static void ExplicitBufferTransfersReportBytesAndFailures()
	{
		var reports = new List<BufferTransferInfo>();
		using var gpu = new GPU(new()
		{
			ComputeBackend = ComputeBackend.Cpu,
			BufferTransferDiagnostics = info =>
			{
				reports.Add(info);
				throw new InvalidOperationException("Observer failure.");
			}
		});

		using var buffer = gpu.Upload(new[] { 1, 2 });
		buffer.Upload([3, 4]);
		Assert.That(buffer.Download(), Is.EqualTo(new[] { 3, 4 }));
		int[] destination = new int[2];
		buffer.Download(destination);
		Assert.That(destination, Is.EqualTo(new[] { 3, 4 }));
		var error = Assert.Throws<ArgumentException>(() => buffer.Download(new int[1]));

		Assert.That(reports.Select(report => report.IsUpload), Is.EqualTo(new[] { true, true, false, false, false }));
		Assert.That(reports.Select(report => report.Bytes), Is.EqualTo(new long[] { 8, 8, 8, 8, 4 }));
		Assert.That(reports.Select(report => report.Backend), Is.All.EqualTo(ComputeBackend.Cpu));
		Assert.That(reports.Take(4).Select(report => report.Error), Is.All.Null);
		Assert.That(reports[4].Error, Is.SameAs(error));
	}

	[Test]
	public static async Task ManualCompilationUsesTheSharedCacheWithoutCompilingOnLaunch()
	{
		using var gpu = new GPU(new() { ComputeBackend = ComputeBackend.Cpu });
		var method = Add;
		var manual = gpu.CreateTypedKernel(method, CompilationStrategy.Manual);
		int[] input = [2];
		int[] output = [0];

		Assert.That(manual.IsCompiled, Is.False);
		Assert.ThrowsAsync<InvalidOperationException>(() =>
			manual.ExecuteAsync(1, 3, KernelArgument.Input(input), KernelArgument.Output(output)));
		Assert.That(manual.IsCompiled, Is.False);
		Assert.That(output[0], Is.Zero);

		manual.Compile();
		await manual.ExecuteAsync(1, 3, KernelArgument.Input(input), KernelArgument.Output(output));
		Assert.That(output[0], Is.EqualTo(5));

		gpu.ClearKernelCache();
		Assert.That(manual.IsCompiled, Is.False);
		Assert.Throws<InvalidOperationException>(() =>
			manual.Execute(1, 3, KernelArgument.Input(input), KernelArgument.Output(output)));

		var eager = gpu.CreateKernel(Add);
		Assert.That(eager.IsCompiled, Is.True);
		manual.Execute(1, 4, KernelArgument.Input(input), KernelArgument.Output(output));
		Assert.That(output[0], Is.EqualTo(6));
	}

	[Test]
	public static void LazyCompilationCompilesOnFirstLaunch()
	{
		using var gpu = new GPU(new() { ComputeBackend = ComputeBackend.Cpu });
		var kernel = gpu.CreateKernel(Add, CompilationStrategy.Lazy);
		Assert.That(kernel.IsCompiled, Is.False);
		int[] result = [0];

		kernel.Execute(1, 3, ArrayArgument.Input(new[] { 1 }), ArrayArgument.Output(result));

		Assert.That(kernel.IsCompiled, Is.True);
		Assert.That(result[0], Is.EqualTo(4));
	}

	[Test]
	public static void NegativeStagingBudgetIsRejected()
	{
		Assert.Throws<ArgumentOutOfRangeException>(() => new GPU(new()
		{
			ComputeBackend = ComputeBackend.Cpu,
			CudaPinnedStagingCacheBytes = -1
		}));
	}

	private static void UnusedReference(string value) { }

	private static void Add(int offset, ArrayView<int> input, ArrayView<int> output)
	{
		int index = Grid.GlobalIndex.X;
		if (index < output.Length)
			output[index] = input[index] + offset;
	}
}
