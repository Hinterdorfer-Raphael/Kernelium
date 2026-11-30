using Kernelium.Execution;
using static Kernelium.Execution.OperationScheduler;

namespace Kernelium.Test;

[TestFixture]
internal static class OperationSchedulerTests
{
	[Test]
	public static async Task IndependentOperationsAndReadersPassAWaitingWriterOnOtherResources()
	{
		var shared = new Resource();
		var unrelated = new Resource();
		using var firstReader = Claim((shared, false));
		using var secondReader = Claim((shared, false));
		using var writer = Claim((shared, true));
		using var laterReader = Claim((shared, false));
		using var independent = Claim((unrelated, true));

		Assert.That(firstReader.Predecessors.IsCompletedSuccessfully, Is.True);
		Assert.That(secondReader.Predecessors.IsCompletedSuccessfully, Is.True);
		Assert.That(independent.Predecessors.IsCompletedSuccessfully, Is.True);
		Assert.That(writer.Predecessors.IsCompleted, Is.False);
		Assert.That(laterReader.Predecessors.IsCompleted, Is.False);

		// Hold the second reader after releasing the first.
		firstReader.Dispose();
		Assert.That(writer.Predecessors.IsCompleted, Is.False);
		secondReader.Dispose();
		await writer.Predecessors.WaitAsync(TimeSpan.FromSeconds(10));
		Assert.That(laterReader.Predecessors.IsCompleted, Is.False);
		writer.Dispose();
		await laterReader.Predecessors.WaitAsync(TimeSpan.FromSeconds(10));
	}

	[Test]
	public static async Task MultiResourceClaimsReserveTogetherAndMergeDuplicateAccess()
	{
		var a = new Resource();
		var b = new Resource();
		using var first = Claim((a, true));
		using var second = Claim((b, true));
		using var combined = Claim((a, false), (b, true), (a, true));
		using var later = Claim((a, false), (b, false));

		first.Dispose();
		Assert.That(combined.Predecessors.IsCompleted, Is.False);
		Assert.That(later.Predecessors.IsCompleted, Is.False);
		second.Dispose();
		await combined.Predecessors.WaitAsync(TimeSpan.FromSeconds(10));
		Assert.That(later.Predecessors.IsCompleted, Is.False);
		combined.Dispose();
		await later.Predecessors.WaitAsync(TimeSpan.FromSeconds(10));
	}

	[Test]
	public static async Task FailedWorkReleasesItsReservationWithoutFaultingSuccessors()
	{
		var resource = new Resource();
		var fail = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
		var failed = FailAfterGate();
		using var successor = Claim((resource, true));
		Assert.That(successor.Predecessors.IsCompleted, Is.False);

		fail.SetResult();
		Assert.ThrowsAsync<InvalidOperationException>(async () => await failed);
		await successor.Predecessors.WaitAsync(TimeSpan.FromSeconds(10));

		async Task FailAfterGate()
		{
			using var operation = Claim((resource, true));
			await fail.Task;
			throw new InvalidOperationException();
		}
	}

	[Test]
	public static async Task CloseRejectsNewWorkAndDrainsQueuedUsesBeforeReleasing()
	{
		var resource = new Resource();
		var independent = new Resource();
		using var active = Claim((resource, true));
		using var queued = Claim((resource, true));
		var released = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
		var dispose = Task.Run(() => Close(resource, () => released.SetResult()));

		await WaitUntilClosed(resource);
		Assert.Throws<ObjectDisposedException>(() => Claim((independent, true), (resource, true)));
		using var unrelated = Claim((independent, true));
		Assert.That(unrelated.Predecessors.IsCompletedSuccessfully, Is.True);
		var concurrentDispose = Task.Run(() => Close(resource, () => Assert.Fail("Released twice.")));
		Assert.That(released.Task.IsCompleted, Is.False);

		active.Dispose();
		await queued.Predecessors.WaitAsync(TimeSpan.FromSeconds(10));
		Assert.That(released.Task.IsCompleted, Is.False);
		queued.Dispose();
		await Task.WhenAll(dispose, concurrentDispose).WaitAsync(TimeSpan.FromSeconds(10));
		Assert.That(released.Task.IsCompletedSuccessfully, Is.True);
	}

	[Test]
	public static async Task BufferCloseKeepsOwnerAliveUntilNativeReleaseCompletes()
	{
		var owner = new Resource();
		var buffer = new Resource();
		using var use = Claim((owner, false), (buffer, true));
		var bufferReleased = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
		var bufferDispose = Task.Run(() => Close(buffer, () => bufferReleased.SetResult(), owner));
		await WaitUntilClosed(buffer);
		var ownerDispose = Task.Run(() => Close(owner, () =>
			Assert.That(bufferReleased.Task.IsCompletedSuccessfully, Is.True)));
		await WaitUntilClosed(owner);

		use.Dispose();
		await Task.WhenAll(bufferDispose, ownerDispose).WaitAsync(TimeSpan.FromSeconds(10));
	}

	[Test]
	public static async Task FailedOwnerCloseIsReportedToOtherDisposalCallers()
	{
		var owner = new Resource();
		var buffer = new Resource();
		using var use = Claim((owner, false));
		var failure = new InvalidOperationException("Cleanup failed.");
		var ownerClose = Task.Run(() => Close(owner, () => throw failure));
		await WaitUntilClosed(owner);
		var otherClose = Task.Run(() => Close(owner, () => Assert.Fail("Owner released twice.")));
		var bufferClose = Task.Run(() => Close(buffer, () => Assert.Fail("Owner is closing."), owner));
		await WaitUntilClosed(buffer);
		use.Dispose();

		foreach (var close in new[] { ownerClose, otherClose, bufferClose })
		{
			var error = Assert.ThrowsAsync<InvalidOperationException>(async () =>
				await close.WaitAsync(TimeSpan.FromSeconds(10)));
			Assert.That(error, Is.SameAs(failure));
		}
		Assert.That(Assert.Throws<InvalidOperationException>(() => Close(buffer,
			() => Assert.Fail("Buffer released twice."), owner)), Is.SameAs(failure));
	}

	[Test]
	public static void ReservingClaimsPreventsFurtherMutationOrReuse()
	{
		var resource = new Resource();
		var claims = new Claims();
		claims.Add(resource, write: true);

		using var reservation = Reserve(claims);

		Assert.Throws<InvalidOperationException>(() => claims.Add(new Resource(), write: false));
		Assert.Throws<InvalidOperationException>(() => Reserve(claims));
	}

	private static Reservation Claim(params (Resource Resource, bool Write)[] access)
	{
		var claims = new Claims();
		foreach (var (resource, write) in access)
			claims.Add(resource, write);
		return Reserve(claims);
	}

	private static async Task WaitUntilClosed(Resource resource)
	{
		using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(10));
		while (!IsClosed(resource))
		{
			timeout.Token.ThrowIfCancellationRequested();
			await Task.Yield();
		}
	}
}
