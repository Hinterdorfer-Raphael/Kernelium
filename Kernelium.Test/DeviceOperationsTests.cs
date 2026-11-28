using Kernelium.Execution;

namespace Kernelium.Test;

[TestFixture]
internal static class DeviceOperationsTests
{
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
