using Kernelium.Enums;
using Kernelium.Execution;

namespace Kernelium.Test;

[TestFixture]
internal static class DeviceOperationsTests
{
	[Test]
	public static void AsyncCpuWorkRejectsAnUnsafeDefaultStream()
	{
		using var gpu = new GPU(new() { ComputeBackend = ComputeBackend.Cpu });
		var operations = new DeviceOperations(gpu.Accelerator);
		var defaultStream = operations.GetClaims(useDefaultStream: true).TakeAccess()
			.Single(claim => claim.Value).Key;
		defaultStream.UnsafeToUse = true;

		var error = Assert.ThrowsAsync<InvalidOperationException>(() =>
			operations.RunAsync(operations.GetClaims(useDefaultStream: false), [],
				_ => Assert.Fail("Work reached an unsafe stream.")));

		Assert.That(error!.Message, Does.Contain("could not establish stream completion"));
		Assert.Throws<InvalidOperationException>(() => operations.UseAccelerator<int>(() =>
			throw new AssertionException("Compilation reached an unsafe stream.")));
	}

	[TestCase(true)]
	[TestCase(false)]
	public static void FailedFinalDrainPreservesRetainedWork(bool hasRetainedWork)
	{
		bool released = false;
		bool quarantined = false;
		var failure = new InvalidOperationException("Final drain failed.");

		var error = Assert.Throws<InvalidOperationException>(() => DeviceOperations.DrainThenRelease(
			drain: () => throw failure,
			release: () => released = true,
			quarantine: () => quarantined = true,
			hasRetainedWork));

		Assert.That(error, Is.SameAs(failure));
		Assert.That(released, Is.EqualTo(!hasRetainedWork));
		Assert.That(quarantined, Is.EqualTo(hasRetainedWork));
	}

	[Test]
	public static void SuccessfulFinalDrainReleasesRetainedWork()
	{
		var calls = new List<string>();
		DeviceOperations.DrainThenRelease(
			drain: () => calls.Add("drain"),
			release: () => calls.Add("release"),
			quarantine: () => Assert.Fail("Completed work does not need quarantine."),
			hasRetainedWork: true);

		Assert.That(calls, Is.EqualTo(new[] { "drain", "release" }));
	}
}
