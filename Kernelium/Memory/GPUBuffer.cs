using ILGPU;
using ILGPU.Runtime;
using Kernelium.Execution;

namespace Kernelium.Memory
{
	public sealed class GPUBuffer<T> : IDisposable, IGPUBuffer where T : unmanaged
	{
		private readonly MemoryBuffer1D<T, Stride1D.Dense> buffer;
		private readonly DeviceOperations operations;
		private readonly OperationScheduler.Resource lifetime;

		internal ArrayView<T> NativeView { get; }
		internal MemoryBuffer Allocation { get; }

		public long Length => buffer.Length;

		/// <summary>Gets a view that is valid for the lifetime of the buffer.</summary>
		public ArrayView<T> View
		{
			get
			{
				ThrowIfDisposed();
				lifetime.ThrowIfUnsafe();
				return NativeView;
			}
		}

		internal GPUBuffer(Accelerator accelerator, DeviceOperations operations, int length)
		{
			ArgumentOutOfRangeException.ThrowIfNegativeOrZero(length);
			this.operations = operations;
			buffer = accelerator.Allocate1D<T>(length);
			// ILGPU clears buffer.View on disposal. Keep the allocation identity
			// stable so admission rejects a view captured during a concurrent close.
			NativeView = buffer.View;
			Allocation = ((IArrayView)NativeView).Buffer;
			lifetime = OperationScheduler.For(Allocation);
		}

		IArrayView IGPUBuffer.GetView() => View;

		public void Upload(T[] data)
		{
			ArgumentNullException.ThrowIfNull(data);
			operations.ObserveTransfer<T, bool>(data.Length, upload: true, () => Transfer(data, upload: true));
		}

		public T[] Download()
		{
			return operations.ObserveTransfer<T, T[]>(checked((int)Length), upload: false, () =>
			{
				ThrowIfDisposed();
				var result = new T[Length];
				Transfer(result, upload: false);
				return result;
			});
		}

		public void Download(T[] destination)
		{
			ArgumentNullException.ThrowIfNull(destination);
			operations.ObserveTransfer<T, bool>(destination.Length, upload: false,
				() => Transfer(destination, upload: false));
		}

		private bool Transfer(T[] data, bool upload)
		{
			var view = View;
			if (data.LongLength != Length)
				throw new ArgumentException("Array length mismatch.", upload ? nameof(data) : "destination");

			var claims = operations.GetClaims(useDefaultStream: true);
			claims.Add(lifetime, write: upload);
			claims.Add(OperationScheduler.For(data), write: !upload);
			return operations.Run(claims, [Allocation], work =>
			{
				if (upload)
					work.Upload(view, data);
				else
					work.Download(view, data);
				return true;
			});
		}

		private void ThrowIfDisposed() =>
			ObjectDisposedException.ThrowIf(
				OperationScheduler.IsClosed(lifetime) || OperationScheduler.IsClosed(operations.Lifetime) ||
				buffer.IsDisposed || buffer.Accelerator.IsDisposed, this);

		public void Dispose() => OperationScheduler.Close(lifetime, () =>
		{
			if (!lifetime.UnsafeToUse)
				buffer.Dispose();
		}, operations.Lifetime);
	}
}
