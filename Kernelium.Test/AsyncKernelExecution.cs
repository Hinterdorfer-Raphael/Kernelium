using ILGPU;
using ILGPU.Runtime;
using Kernelium.Enums;
using Kernelium.Execution;

namespace Kernelium.Test;

[TestFixture]
public static class AsyncKernelExecution
{
	[Test]
	public static async Task OneDimensionalAndExplicitLaunchesCopyBackBeforeCompletion()
	{
		using var gpu = CreateCpu();
		var copy = gpu.CreateKernel(CopyAndClear);
		var increment = gpu.CreateKernel(TestHelper.Increment, CompilationStrategy.Lazy);
		int[] source = [2, 3, 4];
		int[] output = new int[source.Length];
		int[] readWrite = [5, 6, 7];

		await Task.WhenAll(
			copy.ExecuteAsync(source.Length, ArrayArgument.Input(source), ArrayArgument.Output(output)),
			increment.ExecuteAsync(new KernelConfig(readWrite.Length, 1), readWrite));

		Assert.That(output, Is.EqualTo(source));
		Assert.That(source, Is.EqualTo(new[] { 2, 3, 4 }));
		Assert.That(readWrite, Is.EqualTo(new[] { 6, 7, 8 }));
	}

	[Test]
	public static async Task TwoDimensionalLaunchCopiesEveryCoordinate()
	{
		using var gpu = CreateCpu();
		var kernel = gpu.CreateKernel(WritePixel);
		const int width = 19;
		const int height = 17;
		var output = new int[width * height];

		await kernel.Execute2DAsync(width, height, width, height, ArrayArgument.Output(output));

		Assert.That(output, Is.EqualTo(Enumerable.Range(1, output.Length)));
	}

	[Test]
	public static async Task DuplicateHostArgumentsUseSeparateDeviceAllocations()
	{
		using var gpu = CreateCpu();
		var kernel = gpu.CreateKernel(ClearThenCopy);
		int[] data = [3, 4];

		await kernel.ExecuteAsync(data.Length, ArrayArgument.Input(data), data, ArrayArgument.Output(data));

		Assert.That(data, Is.EqualTo(new[] { 3, 4 }));
	}

	[Test]
	public static async Task CapturesParameterEntriesAndOrdersHostWritesAcrossGpuInstances()
	{
		using var firstGpu = CreateCpu();
		using var secondGpu = CreateCpu();
		var square = firstGpu.CreateKernel(TestHelper.Square);
		var increment = secondGpu.CreateKernel(TestHelper.Increment);
		int[] data = [2, 3];
		int[] replacement = [8, 9];
		object[] parameters = [data];

		Task first;
		Task second;
		using (Hold(data))
		{
			first = square.ExecuteAsync(data.Length, parameters);
			parameters[0] = replacement;
			second = increment.ExecuteAsync(data.Length, data);
			Assert.That(first.IsCompleted, Is.False);
			Assert.That(second.IsCompleted, Is.False);
		}

		await Task.WhenAll(first, second).WaitAsync(TimeSpan.FromSeconds(10));
		Assert.That(data, Is.EqualTo(new[] { 5, 10 }));
		Assert.That(replacement, Is.EqualTo(new[] { 8, 9 }));
	}

	[Test]
	public static async Task BufferAliasesAndDefaultStreamTransfersUseSubmissionOrder()
	{
		using var gpu = CreateCpu();
		using var buffer = gpu.Upload(new[] { 1, 2, 3, 4 });
		var increment = gpu.CreateKernel(TestHelper.Increment);
		var square = gpu.CreateKernel(TestHelper.Square);
		var nested = gpu.CreateKernel(IncrementNested);

		var first = increment.ExecuteAsync(4, buffer);
		var second = nested.ExecuteAsync(2, new NestedView(buffer.View.SubView(1, 2)));
		square.Execute(4, buffer.View);
		Assert.That(buffer.Download(), Is.EqualTo(new[] { 4, 16, 25, 25 }));

		buffer.Upload(new[] { 7, 8, 9, 10 });
		var third = increment.ExecuteAsync(4, buffer.View.SubView(0, 4));
		int[] destination = new int[4];
		buffer.Download(destination);
		await Task.WhenAll(first, second, third);
		Assert.That(destination, Is.EqualTo(new[] { 8, 9, 10, 11 }));
	}

	[Test]
	public static async Task ConcurrentHostSubmissionsCompleteOnOneCpuAccelerator()
	{
		using var gpu = CreateCpu();
		var increment = gpu.CreateKernel(TestHelper.Increment, CompilationStrategy.Lazy);
		int[] shared = new int[13];
		var independent = Enumerable.Range(0, 16).Select(value => new[] { value }).ToArray();
		var submissions = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
		var calls = independent.Select(async array =>
		{
			await submissions.Task;
			await Task.WhenAll(increment.ExecuteAsync(shared.Length, shared), increment.ExecuteAsync(1, array));
		}).ToArray();

		submissions.SetResult();
		await Task.WhenAll(calls).WaitAsync(TimeSpan.FromSeconds(10));
		Assert.That(shared, Is.All.EqualTo(independent.Length));
		Assert.That(independent.Select(array => array[0]), Is.EqualTo(Enumerable.Range(1, independent.Length)));
	}

	[Test]
	public static async Task AsyncFailureFaultsItsTaskAndLaterConflictCanProceed()
	{
		using var gpu = CreateCpu();
		var increment = gpu.CreateKernel(TestHelper.Increment);
		int[] data = [4];
		var oversized = new KernelConfig(new Index3D(1_024, 1_024, 4_096), new Index3D(1, 1, 1));
		Task invalid = increment.ExecuteAsync(oversized, data);
		Task valid = increment.ExecuteAsync(1, data);

		Assert.ThrowsAsync<ArgumentOutOfRangeException>(async () => await invalid);
		Assert.ThrowsAsync<ArgumentOutOfRangeException>(async () => await increment.ExecuteAsync(0, data));
		Assert.ThrowsAsync<ArgumentNullException>(async () => await increment.ExecuteAsync(1, null!));
		await valid;
		Assert.That(data[0], Is.EqualTo(5));
	}

	[Test]
	public static async Task BufferDisposalWaitsForAcceptedViewUses()
	{
		using var gpu = CreateCpu();
		using var buffer = gpu.Upload(new[] { 11 });
		var copy = gpu.CreateKernel(TestHelper.Copy<int>);
		var alias = buffer.View.SubView(0, 1);
		var allocation = OperationScheduler.For(buffer.Allocation);
		int[] output = new int[1];
		Task pending;
		Task dispose;
		using (Hold(output))
		{
			pending = copy.ExecuteAsync(1, alias, ArrayArgument.Output(output));
			dispose = Task.Run(buffer.Dispose);
			using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(10));
			while (!OperationScheduler.IsClosed(allocation))
			{
				timeout.Token.ThrowIfCancellationRequested();
				await Task.Yield();
			}
			Assert.That(dispose.IsCompleted, Is.False);
			Assert.ThrowsAsync<ObjectDisposedException>(async () => await copy.ExecuteAsync(1, alias, output));
		}

		await Task.WhenAll(pending, dispose).WaitAsync(TimeSpan.FromSeconds(10));
		Assert.That(output[0], Is.EqualTo(11));
	}

	[Test]
	public static async Task GpuDisposalDrainsQueuedWork()
	{
		using var gpu = CreateCpu();
		using var buffer = gpu.Upload(new[] { 13 });
		var copy = gpu.CreateKernel(TestHelper.Copy<int>);
		int[] output = new int[1];
		Task pending;
		Task dispose;
		using (Hold(output))
		{
			pending = copy.ExecuteAsync(1, buffer, ArrayArgument.Output(output));
			dispose = Task.Run(gpu.Dispose);
			using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(10));
			while (CanGetView(buffer))
			{
				timeout.Token.ThrowIfCancellationRequested();
				await Task.Yield();
			}
			Assert.That(dispose.IsCompleted, Is.False);
			Assert.ThrowsAsync<ObjectDisposedException>(async () => await copy.ExecuteAsync(1, buffer, output));
		}

		await Task.WhenAll(pending, dispose).WaitAsync(TimeSpan.FromSeconds(10));
		Assert.That(output[0], Is.EqualTo(13));
	}

	[TestCase(ComputeBackend.Cuda, AcceleratorType.Cuda)]
	[TestCase(ComputeBackend.OpenCL, AcceleratorType.OpenCL)]
	public static async Task AsyncStreamsAndDefaultStreamInterop(ComputeBackend hardware, AcceleratorType accelerator)
	{
		using var context = GPU.CreateContext(hardware);
		if (!context.Devices.Any(device => device.AcceleratorType == accelerator))
			Assert.Ignore($"{accelerator} accelerator unavailable.");

		using var gpu = new GPU(new() { ComputeBackend = hardware });
		using var buffer = gpu.Upload(new[] { 3, 4 });
		var raw = gpu.Accelerator.LoadStreamKernel<ArrayView<int>>(TestHelper.Increment);
		var square = gpu.CreateKernel(TestHelper.Square);
		var increment = gpu.CreateKernel(TestHelper.Increment);
		int[] first = [5, 6];
		int[] second = [7, 8];

		raw(new KernelConfig(2, 1), buffer.View);
		square.Execute(2, buffer);
		await Task.WhenAll(increment.ExecuteAsync(2, buffer),
			increment.ExecuteAsync(2, first), increment.ExecuteAsync(2, second));
		raw(new KernelConfig(2, 1), buffer.View);
		Assert.That(buffer.Download(), Is.EqualTo(new[] { 18, 27 }));
		Assert.That(first, Is.EqualTo(new[] { 6, 7 }));
		Assert.That(second, Is.EqualTo(new[] { 8, 9 }));
	}

	[Test]
	public static void CudaBufferTransfersReuseStagingAcrossSizesAndTypes()
	{
		using var context = Context.CreateDefault();
		if (!context.Devices.Any(device => device.AcceleratorType == AcceleratorType.Cuda))
			Assert.Ignore("CUDA accelerator unavailable.");

		using var gpu = new GPU(new() { ComputeBackend = ComputeBackend.Cuda });
		using var small = gpu.Allocate<byte>(3);
		using var large = gpu.Allocate<long>(4);

		small.Upload([1, 2, 3]);
		Assert.That(small.Download(), Is.EqualTo(new byte[] { 1, 2, 3 }));
		large.Upload([10, 20, 30, 40]);
		Assert.That(large.Download(), Is.EqualTo(new long[] { 10, 20, 30, 40 }));
		small.Upload([5, 6, 7]);
		Assert.That(small.Download(), Is.EqualTo(new byte[] { 5, 6, 7 }));
		Assert.That(large.Download(), Is.EqualTo(new long[] { 10, 20, 30, 40 }));
	}

	[TestCase(0L)]
	[TestCase(240L)] // Each stream can cache one of the three 68-byte arguments.
	[TestCase(384L * 1024 * 1024)]
	public static async Task CudaHostArrayLaunchesPreserveAliasedArgumentsAcrossRepeatedSubmissions(long cacheBytes)
	{
		using var context = Context.CreateDefault();
		if (!context.Devices.Any(device => device.AcceleratorType == AcceleratorType.Cuda))
			Assert.Ignore("CUDA accelerator unavailable.");

		using var gpu = new GPU(new()
		{
			ComputeBackend = ComputeBackend.Cuda,
			CudaPinnedStagingCacheBytes = cacheBytes
		});
		var copy = gpu.CreateKernel(ClearThenCopy);
		for (int length = 17; length >= 1; length -= 8)
		{
			int[] expected = Enumerable.Range(1, length).ToArray();
			int[] sync = (int[])expected.Clone();
			int[] first = (int[])expected.Clone();
			int[] second = expected.Select(value => -value).ToArray();

			copy.Execute(length, ArrayArgument.Input(sync), sync, ArrayArgument.Output(sync));
			await Task.WhenAll(
				copy.ExecuteAsync(length, ArrayArgument.Input(first), first, ArrayArgument.Output(first)),
				copy.ExecuteAsync(length, ArrayArgument.Input(second), second, ArrayArgument.Output(second)));

			Assert.That(sync, Is.EqualTo(expected));
			Assert.That(first, Is.EqualTo(expected));
			Assert.That(second, Is.EqualTo(expected.Select(value => -value)));
		}
	}

	[Test]
	public static void CudaStagingCacheEnforcesBudgetAndReusesExistingRegions()
	{
		using var context = Context.CreateDefault();
		if (!context.Devices.Any(device => device.AcceleratorType == AcceleratorType.Cuda))
			Assert.Ignore("CUDA accelerator unavailable.");

		using var gpu = new GPU(new() { ComputeBackend = ComputeBackend.Cuda });
		var pool = new CudaStagingPool(gpu.Accelerator, byteBudget: 64);
		var first = pool.TryRent(0, 32);
		var second = pool.TryRent(1, 16);

		Assert.That(first, Is.Not.Null);
		Assert.That(second, Is.Not.Null);
		Assert.That(pool.TryRent(2, 32), Is.Null);
		Assert.That(pool.TryRent(0, 64), Is.Null);
		Assert.That(pool.TryRent(0, 16), Is.SameAs(first));
		Assert.That(pool.TryRent(1, 32)!.Capacity, Is.EqualTo(32));
		Assert.That(pool.TryRent(2, 1), Is.Null);
	}

	[Test]
	public static async Task LaunchesAcceptCovariantParamsArraysWithoutReplacingCallerEntries()
	{
		using var gpu = CreateCpu();
		using var buffer = gpu.Upload(new[] { 4 });
		var increment = gpu.CreateKernel(TestHelper.Increment);
		var bufferParameters = new[] { buffer };
		int[] data = [7];
		int[][] hostParameters = [data];

		await increment.ExecuteAsync(1, bufferParameters);
		increment.Execute(1, hostParameters);

		Assert.That(bufferParameters[0], Is.SameAs(buffer));
		Assert.That(hostParameters[0], Is.SameAs(data));
		Assert.That(buffer.Download(), Is.EqualTo(new[] { 5 }));
		Assert.That(data, Is.EqualTo(new[] { 8 }));
	}

	private static GPU CreateCpu() => new(new() { ComputeBackend = ComputeBackend.Cpu });

	private static OperationScheduler.Reservation Hold(int[] data)
	{
		var claims = new OperationScheduler.Claims();
		claims.Add(OperationScheduler.For(data), write: true);
		return OperationScheduler.Reserve(claims);
	}

	private static bool CanGetView(Memory.GPUBuffer<int> buffer)
	{
		try
		{
			_ = buffer.View;
			return true;
		}
		catch (ObjectDisposedException)
		{
			return false;
		}
	}

	private static void CopyAndClear(ArrayView<int> input, ArrayView<int> output)
	{
		int index = Grid.GlobalIndex.X;
		if (index < output.Length)
		{
			output[index] = input[index];
			input[index] = 0;
		}
	}

	private static void ClearThenCopy(ArrayView<int> input, ArrayView<int> other, ArrayView<int> output)
	{
		int index = Grid.GlobalIndex.X;
		if (index < output.Length)
		{
			other[index] = 0;
			output[index] = input[index];
		}
	}

	private static void WritePixel(int width, int height, ArrayView<int> output)
	{
		int x = Grid.GlobalIndex.X;
		int y = Grid.GlobalIndex.Y;
		if (x < width && y < height)
			output[y * width + x] = y * width + x + 1;
	}

	private static void IncrementNested(NestedView data)
	{
		int index = Grid.GlobalIndex.X;
		if (index < data.View.Length)
			data.View[index]++;
	}

	public readonly struct NestedView(ArrayView<int> view)
	{
		public readonly ArrayView<int> View = view;
	}
}
