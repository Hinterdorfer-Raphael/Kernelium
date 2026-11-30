using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;

namespace Kernelium.Execution;

internal static class OperationScheduler
{
	private static readonly object admission = new();
	private static readonly ConditionalWeakTable<object, Resource> resources = new();

	internal sealed class Resource
	{
		internal Task? Writer;
		internal readonly HashSet<Task> Readers = new();
		// Store the outcome so a failed close can be replayed without an unobserved task fault.
		internal TaskCompletionSource<ExceptionDispatchInfo?>? CloseCompletion;
		internal volatile bool UnsafeToUse;

		internal void ThrowIfUnsafe()
		{
			if (UnsafeToUse)
				throw new InvalidOperationException("A previous operation could not establish stream completion.");
		}
	}

	internal static Resource For(object key) => resources.GetValue(key, static _ => new());

	internal sealed class Claims
	{
		private Dictionary<Resource, bool>? access = new();

		internal void Add(Resource resource, bool write)
		{
			var pending = GetPendingAccess();
			pending[resource] = write || pending.GetValueOrDefault(resource);
		}

		internal Dictionary<Resource, bool> TakeAccess()
		{
			var pending = GetPendingAccess();
			access = null;
			return pending;
		}

		private Dictionary<Resource, bool> GetPendingAccess() =>
			access ?? throw new InvalidOperationException("Resource claims have already been reserved.");
	}

	internal sealed class Reservation(
		Dictionary<Resource, bool> access,
		Task predecessors,
		TaskCompletionSource completion) : IDisposable
	{
		internal Task Predecessors => predecessors;

		internal void CheckResources()
		{
			foreach (var resource in access.Keys)
				resource.ThrowIfUnsafe();
		}

		public void Dispose()
		{
			lock (admission)
			{
				if (completion.Task.IsCompleted)
					return;

				foreach (var (resource, write) in access)
				{
					if (!write)
						resource.Readers.Remove(completion.Task);
					else if (resource.Writer == completion.Task)
						resource.Writer = null;
				}
				completion.SetResult();
			}
		}
	}

	internal static Reservation Reserve(Claims claims)
	{
		lock (admission)
		{
			var access = claims.TakeAccess();
			foreach (var resource in access.Keys)
				ObjectDisposedException.ThrowIf(resource.CloseCompletion is not null, resource);

			return ReserveLocked(access);
		}
	}

	private static Reservation ReserveLocked(Dictionary<Resource, bool> access)
	{
		var completion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
		HashSet<Task>? predecessors = null;
		foreach (var (resource, write) in access)
		{
			if (resource.Writer is { } writer)
				(predecessors ??= new()).Add(writer);
			if (write)
			{
				if (resource.Readers.Count > 0)
				{
					(predecessors ??= new()).UnionWith(resource.Readers);
					resource.Readers.Clear();
				}
				resource.Writer = completion.Task;
			}
			else
			{
				resource.Readers.Add(completion.Task);
			}
		}
		var ready = predecessors is null ? Task.CompletedTask : Task.WhenAll(predecessors);
		return new Reservation(access, ready, completion);
	}

	internal static bool IsClosed(Resource resource)
	{
		lock (admission)
			return resource.CloseCompletion is not null;
	}

	internal static void Close(Resource resource, Action release, Resource? owner = null)
	{
		Task wait = Task.CompletedTask;
		TaskCompletionSource<ExceptionDispatchInfo?>? closeCompletion = null;
		Task<ExceptionDispatchInfo?>? priorClose = null;
		Reservation? ownerUse = null;
		Action? releaseAfterWait = null;
		lock (admission)
		{
			if (resource.CloseCompletion is { } existing)
			{
				priorClose = existing.Task;
			}
			else
			{
				closeCompletion = resource.CloseCompletion = new(TaskCreationOptions.RunContinuationsAsynchronously);
				releaseAfterWait = release;
				wait = Task.WhenAll(resource.Readers.Append(resource.Writer ?? Task.CompletedTask));
				if (owner?.CloseCompletion is { } ownerClosed)
				{
					priorClose = ownerClosed.Task;
					releaseAfterWait = null;
				}
				else if (owner is not null)
				{
					ownerUse = ReserveLocked(new() { [owner] = false });
				}
			}
		}

		ExceptionDispatchInfo? failure = null;
		try
		{
			wait.GetAwaiter().GetResult();
			priorClose?.GetAwaiter().GetResult()?.Throw();
			releaseAfterWait?.Invoke();
		}
		catch (Exception error) when (closeCompletion is not null)
		{
			failure = ExceptionDispatchInfo.Capture(error);
			throw;
		}
		finally
		{
			ownerUse?.Dispose();
			closeCompletion?.SetResult(failure);
		}
	}
}
