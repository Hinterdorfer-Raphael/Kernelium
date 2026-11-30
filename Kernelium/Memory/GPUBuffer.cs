using ILGPU;
using ILGPU.Runtime;
using Kernelium.Execution;

namespace Kernelium.Memory
{
	/// <summary>An owned device allocation that can be reused across kernel launches.</summary>
	/// <typeparam name="T">The unmanaged element type.</typeparam>
	/// <remarks>Use this buffer with the GPU that created it. Dispose it when no longer needed. Coordinate direct ILGPU access separately from Kernelium launches and transfers.</remarks>
	public sealed class GPUBuffer<T> : IDisposable, IGPUBuffer where T : unmanaged
	{
		private readonly MemoryBuffer1D<T, Stride1D.Dense> buffer;
		private readonly DeviceOperations operations;
		private readonly OperationScheduler.Resource lifetime;

		internal ArrayView<T> NativeView { get; }
		internal MemoryBuffer Allocation { get; }

		/// <summary>The element count of the allocation.</summary>
		public long Length => buffer.Length;

		/// <summary>Gets a view that is valid for the lifetime of the buffer.</summary>
		/// <remarks>The view borrows the allocation. Keep this buffer and its owning GPU alive until work using the view completes.</remarks>
		/// <exception cref="ObjectDisposedException">The buffer or its owning GPU has been disposed.</exception>
		/// <exception cref="InvalidOperationException">The allocation is unsafe after an earlier failure.</exception>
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

		/// <summary>Copies a host array into the existing allocation and waits for the transfer.</summary>
		/// <param name="data">The source array. Its length must equal <see cref="Length"/>.</param>
		/// <exception cref="ArgumentNullException"><paramref name="data"/> is null.</exception>
		/// <exception cref="ArgumentException">The source length differs from the buffer length.</exception>
		/// <exception cref="ObjectDisposedException">The buffer or its owning GPU has been disposed.</exception>
		public void Upload(T[] data)
		{
			ArgumentNullException.ThrowIfNull(data);
			operations.ObserveTransfer<T, bool>(data.Length, upload: true, () => Transfer(data, upload: true));
		}

		/// <summary>Copies the allocation to a new host array and waits for the transfer.</summary>
		/// <returns>An independent array containing all buffer elements.</returns>
		/// <exception cref="ObjectDisposedException">The buffer or its owning GPU has been disposed.</exception>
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

		/// <summary>Copies the allocation to an existing host array and waits for the transfer.</summary>
		/// <param name="destination">The destination array. Its length must equal <see cref="Length"/>.</param>
		/// <exception cref="ArgumentNullException"><paramref name="destination"/> is null.</exception>
		/// <exception cref="ArgumentException">The destination length differs from the buffer length.</exception>
		/// <exception cref="ObjectDisposedException">The buffer or its owning GPU has been disposed.</exception>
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

		/// <summary>Closes the buffer to new work and waits for accepted uses before releasing the allocation.</summary>
		/// <remarks>Concurrent and repeated calls report the same cleanup outcome. The GPU retains allocations that cannot safely be released.</remarks>
		public void Dispose() => OperationScheduler.Close(lifetime, () =>
		{
			if (!lifetime.UnsafeToUse)
				buffer.Dispose();
		}, operations.Lifetime);
	}
}
