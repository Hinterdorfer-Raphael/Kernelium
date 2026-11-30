using System.Collections.Concurrent;
using ILGPU.Runtime;
using Kernelium.Enums;
using Kernelium.Execution;

namespace Kernelium.Test;

[TestFixture]
internal static class StreamWorkTests
{
	[Test]
	public static void FailedStreamDrainRetainsResourcesAndPreventsReuse()
	{
		using var gpu = new GPU(new() { ComputeBackend = ComputeBackend.Cpu });
		using var stream = new FailingStream(gpu.Accelerator);
		using var buffer = gpu.Allocate<int>(1);
		var viewBeforeFailure = buffer.View;
		var retained = new ConcurrentBag<object>();
		var temporary = new TrackingResource();
		var work = new StreamWork(stream, retained, [buffer.Allocation]);
		work.Own(temporary);

		Assert.Throws<InvalidOperationException>(() => work.Run(() => { }));

		Assert.That(work.Retired, Is.True);
		Assert.That(temporary.Disposed, Is.False);
		Assert.That(retained, Does.Contain(temporary));
		Assert.That(retained, Does.Contain(buffer.Allocation));
		Assert.Throws<InvalidOperationException>(() => buffer.Download());
		Assert.Throws<InvalidOperationException>(() => _ = buffer.View);
		Assert.Throws<InvalidOperationException>(() => gpu.ConvertParameters([], [], buffer));
		Assert.Throws<InvalidOperationException>(() => gpu.ConvertParameters([], [], viewBeforeFailure));
	}

	[Test]
	public static void ReportsOperationFailureAlongsideDrainFailure()
	{
		using var gpu = new GPU(new() { ComputeBackend = ComputeBackend.Cpu });
		using var stream = new FailingStream(gpu.Accelerator);
		var work = new StreamWork(stream, new ConcurrentBag<object>(), []);
		var operationError = new ArgumentException("Launch failed.");

		var error = Assert.Throws<AggregateException>(() => work.Run(() => throw operationError));

		Assert.That(error!.InnerExceptions[0], Is.SameAs(operationError));
		Assert.That(error.InnerExceptions[1].Message, Is.EqualTo("Stream completion is unknown."));
		Assert.That(work.Retired, Is.True);
	}

	[Test]
	public static void ReportsOperationFailureAlongsideCleanupFailure()
	{
		using var gpu = new GPU(new() { ComputeBackend = ComputeBackend.Cpu });
		var work = new StreamWork(gpu.Accelerator.DefaultStream, new ConcurrentBag<object>(), []);
		var operationError = new ArgumentException("Launch failed.");
		var cleanupError = new InvalidOperationException("Cleanup failed.");
		work.Own(new FailingResource(cleanupError));

		var error = Assert.Throws<AggregateException>(() => work.Run(() => throw operationError));

		Assert.That(error!.Flatten().InnerExceptions, Is.EqualTo(new Exception[] { operationError, cleanupError }));
		Assert.That(work.Retired, Is.False);
	}

	private sealed class FailingResource(Exception error) : IDisposable
	{
		public void Dispose() => throw error;
	}

	private sealed class TrackingResource : IDisposable
	{
		internal bool Disposed { get; private set; }

		public void Dispose() => Disposed = true;
	}

	private sealed class FailingStream(Accelerator accelerator) : AcceleratorStream(accelerator)
	{
		public override void Synchronize() => throw new InvalidOperationException("Stream completion is unknown.");

		protected override ProfilingMarker AddProfilingMarkerInternal() => throw new NotSupportedException();

		protected override void DisposeAcceleratorObject(bool disposing) { }
	}
}
