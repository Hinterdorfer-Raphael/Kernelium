using ILGPU;
using ILGPU.Runtime;

namespace Kernelium.Memory
{
	public sealed class GPUBuffer<T> : IDisposable, IGPUBuffer where T : unmanaged
	{
		private readonly MemoryBuffer1D<T, Stride1D.Dense> buffer;
		public long Length => buffer.Length;
		/// <summary>Gets a view that is valid for the lifetime of the buffer.</summary>
		public ArrayView<T> View
		{
			get
			{
				ThrowIfDisposed();
				return buffer.View;
			}
		}
		internal GPUBuffer(Accelerator accelerator, int length)
		{
			ArgumentOutOfRangeException.ThrowIfNegativeOrZero(length);
			ObjectDisposedException.ThrowIf(accelerator.IsDisposed, accelerator);
			buffer = accelerator.Allocate1D<T>(length);
		}
		IArrayView IGPUBuffer.GetView() => View;
		public void Upload(T[] data)
		{
			ArgumentNullException.ThrowIfNull(data);
			ThrowIfDisposed();
			if (data.LongLength != Length)
				throw new ArgumentException("Array length mismatch.", nameof(data));
			buffer.CopyFromCPU(data);
		}
		public T[] Download()
		{
			ThrowIfDisposed();
			return buffer.GetAsArray1D();
		}
		public void Download(T[] destination)
		{
			ArgumentNullException.ThrowIfNull(destination);
			ThrowIfDisposed();
			if (destination.LongLength != Length)
				throw new ArgumentException("Array length mismatch.", nameof(destination));

			buffer.CopyToCPU(destination);
		}
		private void ThrowIfDisposed()
		{
			ObjectDisposedException.ThrowIf(buffer.IsDisposed || buffer.Accelerator.IsDisposed, this);
		}

		public void Dispose()
		{
			buffer.Dispose();
		}
	}
}
