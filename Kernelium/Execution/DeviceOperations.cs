using System.Collections.Concurrent;
using ILGPU.Runtime;

namespace Kernelium.Execution;

internal sealed class DeviceOperations
{
	// A driver may still hold native pointers after a failed drain. Keep the
	// accelerator and its retained resources rooted until process exit.
	private static readonly ConcurrentBag<DeviceOperations> undrainedDevices = new();

	private sealed class Slot
	{
		internal AcceleratorStream? Stream;
		internal CudaStagingPool? Staging;
	}

	private readonly Accelerator accelerator;
	private readonly bool isCpu;
	private readonly OperationScheduler.Resource defaultStream = new();
	private readonly ConcurrentQueue<Slot> slots = new();
	private readonly SemaphoreSlim available;
	private readonly ConcurrentBag<object> retained = new();
	private readonly Slot defaultSlot = new();

	internal OperationScheduler.Resource Lifetime { get; } = new();

	internal DeviceOperations(Accelerator accelerator)
	{
		this.accelerator = accelerator;
		isCpu = accelerator.AcceleratorType == AcceleratorType.CPU;
		int count = isCpu ? 1 : 2;
		available = new(count, count);
		for (int i = 0; i < count; i++)
			slots.Enqueue(new Slot());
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
		if (accelerator.AcceleratorType == AcceleratorType.Cuda)
			slot.Staging ??= new CudaStagingPool(accelerator);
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
				}
				retire();
			}
		}
	}

	internal T UseAccelerator<T>(Func<T> action)
	{
		using var reservation = OperationScheduler.Reserve(GetClaims(useDefaultStream: false));
		return action();
	}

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
