using ILGPU;
using ILGPU.Runtime;

namespace Kernelium.Test
{
	[TestFixture]
	internal static class GPUInit
	{
		[Test]
		public static void TryInit()
		{
			Assert.DoesNotThrow(() =>
			{
				using var gpu = new GPU(new()
				{
					DeviceIndex = 0,
					ComputeBackend = Enums.ComputeBackend.Auto
				});
			});
		}
		[Test]
		public static void UseSelectedAcceleratorWithKernelium()
		{
			using var gpu = new GPU(new() { ComputeBackend = Enums.ComputeBackend.Cpu });
			var accelerator = gpu.Accelerator;

			Assert.That(gpu.Device, Is.SameAs(accelerator.Device));
			Assert.That(gpu.Device.AcceleratorType, Is.EqualTo(AcceleratorType.CPU));
			Assert.That(gpu.Device.Name, Is.Not.Empty);
			Assert.That(gpu.Device.MaxNumThreadsPerGroup, Is.Positive);

			using var buffer = accelerator.Allocate1D<int>(4);
			var kernel = gpu.CreateKernel(TestHelper.Fill<int>);
			kernel.Execute(4, (ArrayView<int>)buffer.View, 42);

			Assert.That(buffer.GetAsArray1D(), Is.All.EqualTo(42));
		}

		[Test]
		public static void TryInitKernel()
		{
			Assert.DoesNotThrow(() =>
			{
				using var gpu = new GPU(new()
				{
					DeviceIndex = 0,
					ComputeBackend = Enums.ComputeBackend.Auto
				});

				var kernel = gpu.CreateKernel(TestHelper.TestKernel);
				kernel.Compile();
			});
		}
	}
}
