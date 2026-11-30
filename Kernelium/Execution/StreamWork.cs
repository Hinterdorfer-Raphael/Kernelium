using System.Collections.Concurrent;
using System.Runtime.ExceptionServices;
using ILGPU;
using ILGPU.Runtime;
using Kernelium.Memory;

namespace Kernelium.Execution;

internal sealed class StreamWork(
	AcceleratorStream stream,
	ConcurrentBag<object> retained,
	MemoryBuffer[] allocations,
	CudaStagingPool? cudaStaging = null) : IArrayTransfers
{
	private readonly List<IDisposable> temporary = new();
	private readonly List<object> held = new();
	private IDisposable? ownedUntilSuccess;
	private int stagingCount;
	private readonly List<Action> downloads = new();
	private readonly List<Action> copyBack = new();

	internal AcceleratorStream Stream => stream;
	internal bool Retired { get; private set; }
	internal bool MeasureTransfers { get; set; }
	internal long UploadBytes { get; private set; }
	internal long DownloadBytes { get; private set; }
	internal void Own(IDisposable resource) => temporary.Add(resource);

	internal void KeepAlive(object resource) => held.Add(resource);

	internal void OwnUntilSuccess(IDisposable resource) => ownedUntilSuccess = resource;

	internal void Upload<T>(ArrayView<T> view, T[] data) where T : unmanaged
	{
		if (data.Length == 0)
			return;

		if (stream.Accelerator.AcceleratorType == AcceleratorType.CPU)
		{
			view.CopyFromCPU(stream, data);
		}
		else if (stream.Accelerator.AcceleratorType == AcceleratorType.Cuda)
		{
			var staging = GetCudaStaging<T>(data.Length);
			UploadCuda(staging, view, data);
		}
		else
		{
			var staging = GC.AllocateUninitializedArray<T>(data.Length, pinned: true);
			KeepAlive(staging);
			data.CopyTo(staging, 0);
			view.CopyFromCPUUnsafeAsync(stream, ref staging[0], data.Length);
		}
	}

	void IArrayTransfers.TransferArray<T>(MemoryBuffer1D<T, Stride1D.Dense> buffer, T[] data, bool copyIn, bool copyOut)
	{
		Own(buffer);
		ArrayView<T> view = buffer.View;
		if (MeasureTransfers)
		{
			long bytes = CudaStaging.ByteCount<T>(data.Length);
			if (copyIn)
				UploadBytes += bytes;
			if (copyOut)
				DownloadBytes += bytes;
		}
		if (data.Length == 0)
			return;

		if (stream.Accelerator.AcceleratorType == AcceleratorType.Cuda)
		{
			var staging = GetCudaStaging<T>(data.Length);
			if (copyIn)
				UploadCuda(staging, view, data);
			if (copyOut)
				downloads.Add(() => DownloadCuda(staging, view, data));
			return;
		}

		if (copyIn)
			Upload(view, data);
		if (copyOut)
			downloads.Add(() => Download(view, data));
	}

	internal void Download<T>(ArrayView<T> view, T[] data) where T : unmanaged
	{
		if (data.Length == 0)
			return;

		if (stream.Accelerator.AcceleratorType == AcceleratorType.CPU)
		{
			copyBack.Add(() => view.CopyToCPU(stream, data));
		}
		else if (stream.Accelerator.AcceleratorType == AcceleratorType.Cuda)
		{
			if (CudaReadback.IsSupported)
			{
				// Explicit downloads run on the default stream. Drain it before
				// the blocking copy so it sees earlier work on that stream.
				copyBack.Add(() => CudaReadback.Copy(view, data));
			}
			else
			{
				var staging = GetCudaStaging<T>(data.Length);
				DownloadCuda(staging, view, data);
			}
		}
		else
		{
			var staging = GC.AllocateUninitializedArray<T>(data.Length, pinned: true);
			KeepAlive(staging);
			view.CopyToCPUUnsafeAsync(stream, ref staging[0], data.Length);
			copyBack.Add(() => staging.CopyTo(data, 0));
		}
	}

	internal void Run(Action action)
	{
		Exception? operationError = null;
		try
		{
			action();
			foreach (var download in downloads)
				download();
		}
		catch (Exception error)
		{
			operationError = error;
		}

		try
		{
			stream.Synchronize();
		}
		catch (Exception drainError)
		{
			RetainUndrainedResources();
			if (operationError is not null)
				throw new AggregateException("The operation and stream drain both failed.", operationError, drainError);
			throw;
		}

		if (operationError is null)
		{
			try
			{
				foreach (var copy in copyBack)
					copy();
			}
			catch (Exception error)
			{
				operationError = error;
			}
		}

		try
		{
			Cleanup(completed: operationError is null);
		}
		catch (Exception cleanupError) when (operationError is not null)
		{
			throw new AggregateException("The operation and temporary resource cleanup both failed.",
				operationError, cleanupError);
		}

		if (operationError is not null)
			ExceptionDispatchInfo.Throw(operationError);
	}

	private void RetainUndrainedResources()
	{
		Retired = true;
		foreach (var allocation in allocations)
		{
			OperationScheduler.For(allocation).UnsafeToUse = true;
			retained.Add(allocation);
		}
		if (ownedUntilSuccess is not null)
			retained.Add(ownedUntilSuccess);
		foreach (var resource in temporary)
			retained.Add(resource);
		foreach (var resource in held)
			retained.Add(resource);
	}

	private void Cleanup(bool completed)
	{
		List<Exception>? errors = null;
		for (int i = temporary.Count - 1; i >= 0; i--)
			Release(temporary[i]);
		if (ownedUntilSuccess is not null && (!completed || errors is not null))
			Release(ownedUntilSuccess);
		if (errors is not null)
			throw new AggregateException("Temporary device resource cleanup failed.", errors);

		void Release(IDisposable resource)
		{
			try
			{
				resource.Dispose();
			}
			catch (Exception error)
			{
				(errors ??= new()).Add(error);
			}
		}
	}

	private void UploadCuda<T>(CudaStaging staging, ArrayView<T> view, T[] data) where T : unmanaged
	{
		data.AsSpan().CopyTo(staging.AsSpan<T>(data.Length));
		staging.Copy(stream, view, data.Length, upload: true);
	}

	private void DownloadCuda<T>(CudaStaging staging, ArrayView<T> view, T[] data) where T : unmanaged
	{
		staging.Copy(stream, view, data.Length, upload: false);
		copyBack.Add(() => staging.AsSpan<T>(data.Length).CopyTo(data));
	}

	private CudaStaging GetCudaStaging<T>(int length) where T : unmanaged
	{
		long bytes = CudaStaging.ByteCount<T>(length);
		if (cudaStaging?.TryRent(stagingCount++, bytes) is { } cached)
			return cached;

		var staging = new CudaStaging(stream.Accelerator, bytes);
		Own(staging);
		return staging;
	}
}
