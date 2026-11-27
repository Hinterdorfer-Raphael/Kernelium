using ILGPU;
using System;
using System.Collections.Generic;
using System.Text;

namespace Kernelium.Test
{
	[TestFixture]
	internal static class GPUInit
	{
		[TestCase]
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
		[TestCase]
		public static void TryInitKernel()
		{
			Assert.DoesNotThrow(() =>
			{
				using var gpu = new GPU(new()
				{
					DeviceIndex = 0,
					HardwareType = Enums.HardwareType.Auto
				});

				var kernel = gpu.GenerateKernel(TestKernel);
				kernel.Compile();
			});
		}
		private static void TestKernel(ArrayView<int> data)
		{
			int i = Grid.GlobalIndex.X;

			if (i < data.Length)
				data[i] = 2 * 2;
		}
	}
}
