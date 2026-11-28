using ILGPU;
using System;
using System.Collections.Generic;
using System.Text;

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
					HardwareType = Enums.HardwareType.Auto
				});
			});
		}
		[Test]
		public static void TryInitKernel()
		{
			Assert.DoesNotThrow(() =>
			{
				using var gpu = new GPU(new()
				{
					DeviceIndex = 0,
					HardwareType = Enums.HardwareType.Auto
				});

				var kernel = gpu.GenerateKernel(TestHelper.TestKernel);
				kernel.Compile();
			});
		}
	}
}
