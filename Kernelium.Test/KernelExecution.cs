using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using Kernelium.Enums;

namespace Kernelium.Test
{
	[TestFixture]
	internal static class KernelExecution
	{
		[Test]
		public static void ExecuteKernel()
		{
			using var gpu = new GPU();

			var kernel = gpu.CreateKernel(
				TestHelper.TestKernelWithPrimitiveValue);

			Assert.DoesNotThrow(() =>
				kernel.Execute(new KernelConfig(1, 1), 42));
		}

		[Test]
		public static void BothKernelEntryPointsRejectMulticastDelegates()
		{
			using var gpu = new GPU(new() { ComputeBackend = Enums.ComputeBackend.Cpu });
			Action<ArrayView<int>> kernel = TestHelper.Increment;
			kernel += TestHelper.Square;

			Assert.Throws<ArgumentException>(() => new Kernel(gpu, kernel));
			Assert.Throws<ArgumentException>(() => gpu.CreateKernel(kernel));
		}

		[Test]
		public static void ExecuteKernelWithoutParameters()
		{
			using var gpu = new GPU(new() { ComputeBackend = Enums.ComputeBackend.Cpu });

			var kernel = gpu.CreateKernel(
				TestHelper.NoParameters);

			Assert.DoesNotThrow(() =>
				kernel.Execute(new KernelConfig(1, 1)));
		}

		[TestCase(Enums.ComputeBackend.Cuda, AcceleratorType.Cuda)]
		[TestCase(Enums.ComputeBackend.OpenCL, AcceleratorType.OpenCL)]
		public static void ExecuteParameterlessKernelOnGpu(
			Enums.ComputeBackend hardwareType,
			AcceleratorType acceleratorType)
		{
			using var context = GPU.CreateContext(hardwareType);
			if (!context.Devices.Any(device => device.AcceleratorType == acceleratorType))
				Assert.Ignore($"{acceleratorType} accelerator unavailable.");

			using var gpu = new GPU(new() { ComputeBackend = hardwareType });
			var kernel = gpu.CreateKernel(TestHelper.NoParameters);
			Assert.DoesNotThrow(() => kernel.Execute(1));

			gpu.ClearKernelCache();
			Assert.DoesNotThrow(() => kernel.Execute(1));

			if (acceleratorType == AcceleratorType.OpenCL)
			{
				var lambda = gpu.CreateKernel((Action)(static () => { }));
				Assert.DoesNotThrow(() => lambda.Execute(1));
			}
		}

		[Test]
		public static void ExecuteParameterlessLambda()
		{
			using var gpu = new GPU(new() { ComputeBackend = Enums.ComputeBackend.Cpu });
			var kernel = gpu.CreateKernel((Action)(static () => { }));

			Assert.DoesNotThrow(() => kernel.Execute(1));
		}

		[Test]
		public static void ExecuteRejectsNullArgumentList()
		{
			using var gpu = new GPU(new() { ComputeBackend = Enums.ComputeBackend.Cpu });
			var kernel = gpu.CreateKernel(TestHelper.NoParameters);

			var error = Assert.Throws<ArgumentNullException>(() => kernel.Execute(1, null!));

			Assert.That(error!.ParamName, Is.EqualTo("parameters"));
		}

		[Test]
		public static void ExecuteKernelWithArrayView()
		{
			using var gpu = new GPU();

			var kernel = gpu.CreateKernel(TestHelper.TestKernel);

			int[] data = new int[10];

			Assert.DoesNotThrow(() =>
				kernel.Execute(new KernelConfig(1, 10), data));

			Assert.That(data, Is.All.EqualTo(4));
		}

		[Test]
		public static void ExecuteWithInputAndOutputArrays()
		{
			using var gpu = new GPU(new() { ComputeBackend = Enums.ComputeBackend.Cpu });
			var kernel = gpu.CreateKernel(CopyThenClearInput);
			int[] input = [3, -4, 9];
			int[] output = [-1, -1, -1];

			kernel.Execute(input.Length, ArrayArgument.Input(input), ArrayArgument.Output(output));

			Assert.That(output, Is.EqualTo(new[] { 3, -4, 9 }));
			Assert.That(input, Is.EqualTo(new[] { 3, -4, 9 }));
		}

		private static void CopyThenClearInput(ArrayView<int> input, ArrayView<int> output)
		{
			int index = Grid.GlobalIndex.X;
			if (index < input.Length)
			{
				output[index] = input[index];
				input[index] = 0;
			}
		}

		[TestCase(19, 23)]
		[TestCase(1, 17)]
		[TestCase(17, 1)]
		public static void Execute2DCoversEveryCoordinate(int width, int height)
		{
			using var gpu = new GPU(new() { ComputeBackend = Enums.ComputeBackend.Cpu });
			var kernel = gpu.CreateKernel(DoublePixel);
			int[] input = Enumerable.Range(1, width * height).ToArray();
			int[] output = new int[input.Length];

			kernel.Execute2D(width, height, width, height,
				ArrayArgument.Input(input), ArrayArgument.Output(output));

			Assert.That(output, Is.EqualTo(input.Select(value => value * 2)));
		}

		[Test]
		public static void CpuRejectsLaunchesWithTooManyPaddedThreads()
		{
			using var gpu = new GPU(new() { ComputeBackend = Enums.ComputeBackend.Cpu });
			var kernel = gpu.CreateKernel(TestHelper.NoParameters);

			Assert.Throws<ArgumentOutOfRangeException>(() => kernel.Execute2D(131_072, 32_768));

			var config = new KernelConfig(new Index3D(1_024, 1_024, 4_096), new Index3D(1, 1, 1));
			Assert.Throws<ArgumentOutOfRangeException>(() => kernel.Execute(config));
		}

		[TestCase(0, 8, "width")]
		[TestCase(8, -1, "height")]
		public static void Execute2DRejectsNonPositiveDimensions(int width, int height, string parameter)
		{
			using var gpu = new GPU(new() { ComputeBackend = Enums.ComputeBackend.Cpu });
			var kernel = gpu.CreateKernel(DoublePixel, CompilationStrategy.Lazy);

			var error = Assert.Throws<ArgumentOutOfRangeException>(() => kernel.Execute2D(width, height));

			Assert.That(error!.ParamName, Is.EqualTo(parameter));
		}

		private static void DoublePixel(int width, int height, ArrayView<int> input, ArrayView<int> output)
		{
			int x = Grid.GlobalIndex.X;
			int y = Grid.GlobalIndex.Y;
			if (x < width && y < height)
			{
				int offset = y * width + x;
				output[offset] = input[offset] * 2;
			}
		}

		[TestCase(1)]
		[TestCase(10)]
		[TestCase(32)]
		[TestCase(128)]
		[TestCase(1024)]
		[TestCase(100_000)]
		public static void ExecuteWithDifferentArraySizes(int size)
		{
			using var gpu = new GPU();

			var kernel = gpu.CreateKernel(
				TestHelper.Fill<int>);

			int[] data = new int[size];

			kernel.Execute(size, data, 42);

			Assert.That(data, Is.All.EqualTo(42));
		}

		[TestCase(0)]
		[TestCase(1)]
		[TestCase(-1)]
		[TestCase(int.MaxValue)]
		[TestCase(int.MinValue)]
		public static void ExecuteWithDifferentIntegerValues(int value)
		{
			using var gpu = new GPU();

			var kernel = gpu.CreateKernel(
				TestHelper.Fill<int>);

			int[] data = new int[32];

			kernel.Execute(32, data, value);

			Assert.That(data, Is.All.EqualTo(value));
		}

		[Test]
		public static void ExecuteWithFloatArray()
		{
			using var gpu = new GPU();

			var kernel = gpu.CreateKernel(
				TestHelper.Fill<float>);

			float[] data = new float[32];

			kernel.Execute(32, data, 3.5f);

			Assert.That(data, Is.All.EqualTo(3.5f));
		}

		[Test]
		public static void ExecuteWithDoubleArray()
		{
			using var gpu = new GPU();

			var kernel = gpu.CreateKernel(
				TestHelper.Fill<double>);

			double[] data = new double[32];

			kernel.Execute(32, data, 3.5d);

			Assert.That(data, Is.All.EqualTo(3.5d));
		}

		[Test]
		public static void ExecuteWithLongArray()
		{
			using var gpu = new GPU();

			var kernel = gpu.CreateKernel(
				TestHelper.Fill<long>);

			long[] data = new long[32];

			kernel.Execute(32, data, long.MaxValue);

			Assert.That(data, Is.All.EqualTo(long.MaxValue));
		}

		[Test]
		public static void ExecuteWithByteArray()
		{
			using var gpu = new GPU();

			var kernel = gpu.CreateKernel(
				TestHelper.Fill<byte>);

			byte[] data = new byte[32];

			kernel.Execute(32, data, (byte)255);

			Assert.That(data, Is.All.EqualTo((byte)255));
		}

		[Test]
		public static void ExecuteSquareKernel()
		{
			using var gpu = new GPU();

			var kernel = gpu.CreateKernel(TestHelper.Square);

			int[] data = { 1, 2, 3, 4, 5 };

			kernel.Execute(data.Length, data);

			Assert.That(data, Is.EqualTo(new[]
			{
				1, 4, 9, 16, 25
			}));
		}

		[Test]
		public static void ExecuteWithScalarAndArray()
		{
			using var gpu = new GPU();

			var kernel = gpu.CreateKernel(TestHelper.Multiply);

			float[] data = { 1, 2, 3, 4, 5 };

			kernel.Execute(data.Length, data, 2f);

			Assert.That(data, Is.EqualTo(new[]
			{
				2f, 4f, 6f, 8f, 10f
			}));
		}

		[Test]
		public static void ExecuteWithMultipleArrays()
		{
			using var gpu = new GPU();

			var kernel = gpu.CreateKernel(TestHelper.Add);

			int[] a = { 1, 2, 3, 4 };
			int[] b = { 10, 20, 30, 40 };
			int[] result = new int[4];

			kernel.Execute(result.Length, a, b, result);

			Assert.Multiple(() =>
			{
				Assert.That(result, Is.EqualTo(new[]
				{
					11, 22, 33, 44
				}));

				Assert.That(a, Is.EqualTo(new[]
				{
					1, 2, 3, 4
				}));

				Assert.That(b, Is.EqualTo(new[]
				{
					10, 20, 30, 40
				}));
			});
		}

		[Test]
		public static void ExecuteCopyKernel()
		{
			using var gpu = new GPU();

			var kernel = gpu.CreateKernel(
				TestHelper.Copy<int>);

			int[] source = { 10, 20, 30, 40 };
			int[] destination = new int[source.Length];

			kernel.Execute(
				source.Length,
				source,
				destination);

			Assert.That(destination, Is.EqualTo(source));
		}

		[Test]
		public static void ExecuteWithMixedParameters()
		{
			using var gpu = new GPU();

			var kernel = gpu.CreateKernel(
				TestHelper.MixedParameters);

			float[] data = { 1, 2, 3, 4 };

			kernel.Execute(
				data.Length,
				data,
				2,
				3f,
				data.Length);

			Assert.That(data, Is.EqualTo(new[]
			{
				9f, 12f, 15f, 18f
			}));
		}

		[Test]
		public static void ExecuteKernelMultipleTimes()
		{
			using var gpu = new GPU();

			var kernel = gpu.CreateKernel(
				TestHelper.Increment);

			int[] data = new int[32];

			for (int i = 0; i < 10; i++)
				kernel.Execute(data.Length, data);

			Assert.That(data, Is.All.EqualTo(10));
		}

		[Test]
		public static void ExecuteKernelWithDifferentArrays()
		{
			using var gpu = new GPU();

			var kernel = gpu.CreateKernel(
				TestHelper.Fill<int>);

			int[] a = new int[10];
			int[] b = new int[100];
			int[] c = new int[1000];

			kernel.Execute(a.Length, a, 1);
			kernel.Execute(b.Length, b, 2);
			kernel.Execute(c.Length, c, 3);

			Assert.Multiple(() =>
			{
				Assert.That(a, Is.All.EqualTo(1));
				Assert.That(b, Is.All.EqualTo(2));
				Assert.That(c, Is.All.EqualTo(3));
			});
		}

		[Test]
		public static void ExecuteMultipleKernels()
		{
			using var gpu = new GPU();

			var fill = gpu.CreateKernel(TestHelper.Fill<int>);
			var square = gpu.CreateKernel(TestHelper.Square);
			var increment = gpu.CreateKernel(TestHelper.Increment);

			int[] data = new int[32];

			fill.Execute(data.Length, data, 3);
			square.Execute(data.Length, data);
			increment.Execute(data.Length, data);

			Assert.That(data, Is.All.EqualTo(10));
		}

		[TestCase(32, 1)]
		[TestCase(16, 4)]
		[TestCase(32, 8)]
		[TestCase(128, 16)]
		public static void ExecuteWithExplicitKernelConfig(
			int blocks,
			int threads)
		{
			using var gpu = new GPU();

			var kernel = gpu.CreateKernel(
				TestHelper.WriteIndex);

			int size = blocks * threads;
			int[] data = new int[size];

			kernel.Execute(
				new KernelConfig(blocks, threads),
				data);

			Assert.That(data, Is.EqualTo(
				Enumerable.Range(0, size).ToArray()));
		}

		[TestCase(31)]
		[TestCase(33)]
		[TestCase(127)]
		[TestCase(129)]
		[TestCase(1023)]
		[TestCase(1025)]
		public static void ExecuteWithUnevenWorkItemCount(int size)
		{
			using var gpu = new GPU();

			var kernel = gpu.CreateKernel(
				TestHelper.WriteIndex);

			int[] data = new int[size];

			kernel.Execute(size, data);

			Assert.That(data, Is.EqualTo(
				Enumerable.Range(0, size).ToArray()));
		}

		[TestCase(0)]
		[TestCase(-1)]
		[TestCase(-100)]
		public static void ExecuteWithInvalidWorkItemCount(int size)
		{
			using var gpu = new GPU();

			var kernel = gpu.CreateKernel(
				TestHelper.Fill<int>);

			int[] data = new int[10];

			Assert.Throws<ArgumentOutOfRangeException>(() =>
				kernel.Execute(size, data, 42));
		}

		[Test]
		public static void ExecuteWithoutPrecompilation()
		{
			using var gpu = new GPU();

			var kernel = gpu.CreateKernel(
				TestHelper.Fill<int>,
				CompilationStrategy.Lazy);

			int[] data = new int[32];

			kernel.Execute(data.Length, data, 42);

			Assert.That(data, Is.All.EqualTo(42));
		}

		[Test]
		public static void ExecuteLargeArray()
		{
			using var gpu = new GPU();

			var kernel = gpu.CreateKernel(
				TestHelper.WriteIndex);

			const int size = 1_000_000;

			int[] data = new int[size];

			kernel.Execute(size, data);

			Assert.That(data, Is.EqualTo(
				Enumerable.Range(0, size).ToArray()));
		}
	}
}
