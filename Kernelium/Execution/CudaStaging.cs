using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;

namespace Kernelium.Execution;

// A dedicated CUDA host allocation avoids registering overlapping pages
// when small managed staging arrays are allocated by concurrent launches.
internal sealed class CudaStaging : AcceleratorObject
{
	private readonly IntPtr pointer;
	internal long Capacity { get; }

	internal CudaStaging(Accelerator accelerator, long capacity) : base(accelerator)
	{
		Capacity = capacity;
		CudaException.ThrowIfFailed(CudaAPI.CurrentAPI.AllocateHostMemory(out pointer, new IntPtr(capacity)));
	}

	internal static long ByteCount<T>(int length) where T : unmanaged => (long)length * Unsafe.SizeOf<T>();

	internal unsafe Span<T> AsSpan<T>(int length) where T : unmanaged => new(pointer.ToPointer(), length);

	internal void Copy<T>(AcceleratorStream stream, ArrayView<T> view, int length, bool upload) where T : unmanaged
	{
		var bytes = new IntPtr(ByteCount<T>(length));
		IntPtr device = view.LoadEffectiveAddressAsPtr();
		CudaException.ThrowIfFailed(upload
			? CudaAPI.CurrentAPI.MemcpyAsync(device, pointer, bytes, stream)
			: CudaAPI.CurrentAPI.MemcpyAsync(pointer, device, bytes, stream));
	}

	protected override void DisposeAcceleratorObject(bool disposing)
	{
		if (pointer == IntPtr.Zero)
			return;

		var result = CudaAPI.CurrentAPI.FreeHostMemory(pointer);
		if (disposing)
			CudaException.ThrowIfFailed(result);
	}
}

// A stream owns this pool until it drains. Each operation starts at index zero
// and rents a distinct region for each argument before enqueueing its transfers.
internal sealed class CudaStagingPool(Accelerator accelerator, long byteBudget = 128L * 1024 * 1024)
{
	private readonly List<CudaStaging?> regions = new();
	private long cachedBytes;

	internal CudaStaging? TryRent(int index, long bytes)
	{
		if (index == regions.Count)
			regions.Add(null);

		var previous = regions[index];
		if (previous is not null && previous.Capacity >= bytes)
			return previous;

		long previousBytes = previous?.Capacity ?? 0;
		if (bytes > byteBudget - (cachedBytes - previousBytes))
			return null;

		regions[index] = null;
		cachedBytes -= previousBytes;
		previous?.Dispose();

		var staging = new CudaStaging(accelerator, bytes);
		regions[index] = staging;
		cachedBytes += bytes;
		return staging;
	}
}
