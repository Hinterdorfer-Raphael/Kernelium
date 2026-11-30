using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using Kernelium.DataTypes;
using Kernelium.Enums;
using ILGPU.Runtime;

namespace Kernelium.Execution;

internal sealed class DeviceOperations
{
	// A driver may still hold native pointers after a failed drain. Keep the
	// accelerator and its retained resources rooted until process exit.
	private static readonly ConcurrentBag<DeviceOperations> undrainedDevices = new();

	private sealed class Slot(long stagingBudget)
	{
		internal AcceleratorStream? Stream;
		internal CudaStagingPool? Staging;
		internal long StagingBudget = stagingBudget;
	}

	private readonly Accelerator accelerator;
	private readonly bool isCpu;
	private readonly Action<BufferTransferInfo>? transferDiagnostics;
	internal ComputeBackend Backend { get; }
	internal string DeviceName { get; }
	private readonly OperationScheduler.Resource defaultStream = new();
	private readonly ConcurrentQueue<Slot> slots = new();
	private readonly SemaphoreSlim available;
	private readonly ConcurrentBag<object> retained = new();
	private readonly Slot defaultSlot;

	internal OperationScheduler.Resource Lifetime { get; } = new();

	internal DeviceOperations(Accelerator accelerator, long cudaStagingBudget = 0,
		Action<BufferTransferInfo>? transferDiagnostics = null)
	{
		this.accelerator = accelerator;
		this.transferDiagnostics = transferDiagnostics;
		Backend = accelerator.AcceleratorType switch
		{
			AcceleratorType.Cuda => ComputeBackend.Cuda,
			AcceleratorType.OpenCL => ComputeBackend.OpenCL,
			_ => ComputeBackend.Cpu
		};
		DeviceName = accelerator.Device.Name;
		isCpu = accelerator.AcceleratorType == AcceleratorType.CPU;
		int count = isCpu ? 1 : 2;
		available = new(count, count);
		long perStreamBudget = cudaStagingBudget / (count + 1);
		defaultSlot = new Slot(perStreamBudget + cudaStagingBudget % (count + 1));
		for (int i = 0; i < count; i++)
			slots.Enqueue(new Slot(perStreamBudget));
	}

	internal OperationScheduler.Claims GetClaims(bool useDefaultStream)
	{
		var claims = new OperationScheduler.Claims();
		claims.Add(Lifetime, write: false);
		if (useDefaultStream || isCpu)
			claims.Add(defaultStream, write: true);
		return claims;
	}

	internal T Run<T>(OperationScheduler.Claims claims, MemoryBuffer[] allocations,
		Func<StreamWork, T> action)
	{
		using var reservation = OperationScheduler.Reserve(claims);
		reservation.Predecessors.GetAwaiter().GetResult();
		if (isCpu)
			available.Wait();
		try
		{
			reservation.CheckResources();
			using var binding = accelerator.BindScoped();
			return RunOnStream(defaultSlot, accelerator.DefaultStream, allocations, action,
				() => defaultStream.UnsafeToUse = true);
		}
		finally
		{
			if (isCpu)
				available.Release();
		}
	}

	internal async Task RunAsync(OperationScheduler.Claims claims, MemoryBuffer[] allocations, Action<StreamWork> action)
	{
		using var reservation = OperationScheduler.Reserve(claims);
		await reservation.Predecessors.ConfigureAwait(false);
		await available.WaitAsync().ConfigureAwait(false);

		if (!slots.TryDequeue(out var slot))
		{
			available.Release();
			throw new InvalidOperationException("No execution slot was available after acquiring a permit.");
		}

		try
		{
			await Task.Run(() =>
			{
				reservation.CheckResources();
				using var binding = accelerator.BindScoped();
				var stream = isCpu ? accelerator.DefaultStream : slot.Stream ??= accelerator.CreateStream();
				RunOnStream(slot, stream, allocations, work =>
				{
					action(work);
					return true;
				}, () =>
				{
					if (isCpu)
						defaultStream.UnsafeToUse = true;
					else
						slot.Stream = null;
				});
			}).ConfigureAwait(false);
		}
		finally
		{
			slots.Enqueue(slot);
			available.Release();
		}
	}

	private T RunOnStream<T>(Slot slot, AcceleratorStream stream, MemoryBuffer[] allocations,
		Func<StreamWork, T> action, Action retire)
	{
		if (slot.StagingBudget > 0 && accelerator.AcceleratorType == AcceleratorType.Cuda)
			slot.Staging ??= new CudaStagingPool(accelerator, slot.StagingBudget);
		var work = new StreamWork(stream, retained, allocations, slot.Staging);
		try
		{
			T result = default!;
			work.Run(() => result = action(work));
			return result;
		}
		finally
		{
			if (work.Retired)
			{
				retained.Add(stream);
				if (slot.Staging is { } staging)
				{
					retained.Add(staging);
					slot.Staging = null;
					// The retained pool still counts toward the device budget.
					slot.StagingBudget = 0;
				}
				retire();
			}
		}
	}

	internal TResult ObserveTransfer<T, TResult>(int length, bool upload, Func<TResult> transfer)
		where T : unmanaged
	{
		if (transferDiagnostics is null)
			return transfer();

		long started = Stopwatch.GetTimestamp();
		Exception? error = null;
		try
		{
			return transfer();
		}
		catch (Exception failure)
		{
			error = failure;
			throw;
		}
		finally
		{
			try
			{
				transferDiagnostics(new BufferTransferInfo(Backend, DeviceName, upload,
					(long)length * Unsafe.SizeOf<T>(), Stopwatch.GetElapsedTime(started), error));
			}
			catch (Exception)
			{
				// Diagnostic observers cannot change the result of a transfer.
			}
		}
	}

	internal T UseAccelerator<T>(Func<T> action)
	{
		using var reservation = OperationScheduler.Reserve(GetClaims(useDefaultStream: false));
		reservation.Predecessors.GetAwaiter().GetResult();
		reservation.CheckResources();
		using var binding = accelerator.BindScoped();
		return action();
	}

	internal void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(
		OperationScheduler.IsClosed(Lifetime) || accelerator.IsDisposed, nameof(GPU));

	internal void Dispose(Action tearDown)
	{
		OperationScheduler.Close(Lifetime, () =>
		{
			bool hasRetainedWork = !retained.IsEmpty;
			try
			{
				DrainThenRelease(
					drain: () =>
					{
						if (!accelerator.IsDisposed)
							accelerator.Synchronize();
						else if (hasRetainedWork)
							throw new InvalidOperationException("The accelerator was disposed before retained work could be drained.");
					},
					release: () =>
					{
						// ILGPU disposes its child streams and buffers with the accelerator.
						tearDown();
						defaultSlot.Staging = null;
						retained.Clear();
						slots.Clear();
					},
					quarantine: () => undrainedDevices.Add(this),
					hasRetainedWork);
			}
			finally
			{
				available.Dispose();
			}
		});
	}

	internal static void DrainThenRelease(Action drain, Action release, Action quarantine, bool hasRetainedWork)
	{
		try
		{
			drain();
		}
		catch (Exception drainError)
		{
			if (hasRetainedWork)
			{
				quarantine();
				throw;
			}

			try
			{
				release();
			}
			catch (Exception releaseError)
			{
				throw new AggregateException("The accelerator drain and teardown both failed.", drainError, releaseError);
			}

			throw;
		}

		release();
	}
}
