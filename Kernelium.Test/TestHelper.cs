using ILGPU;

namespace Kernelium.Test
{
	internal static class TestHelper
	{
		public static void TestKernelWithPrimitiveValue(int value)
		{
		}

		public static void TestKernel(ArrayView<int> data)
		{
			int index = Grid.GlobalIndex.X;

			if (index < data.Length)
				data[index] = 4;
		}

		public static void Fill<T>(ArrayView<T> data, T value)
			where T : unmanaged
		{
			int index = Grid.GlobalIndex.X;

			if (index < data.Length)
				data[index] = value;
		}

		public static void Square(ArrayView<int> data)
		{
			int index = Grid.GlobalIndex.X;

			if (index < data.Length)
				data[index] *= data[index];
		}

		public static void Multiply(
			ArrayView<float> data,
			float multiplier)
		{
			int index = Grid.GlobalIndex.X;

			if (index < data.Length)
				data[index] *= multiplier;
		}

		public static void Add(
			ArrayView<int> a,
			ArrayView<int> b,
			ArrayView<int> result)
		{
			int index = Grid.GlobalIndex.X;

			if (index < a.Length &&
				index < b.Length &&
				index < result.Length)
			{
				result[index] = a[index] + b[index];
			}
		}

		public static void Copy<T>(
			ArrayView<T> source,
			ArrayView<T> destination)
			where T : unmanaged
		{
			int index = Grid.GlobalIndex.X;

			if (index < source.Length &&
				index < destination.Length)
			{
				destination[index] = source[index];
			}
		}

		public static void Increment(ArrayView<int> data)
		{
			int index = Grid.GlobalIndex.X;

			if (index < data.Length)
				data[index]++;
		}

		public static void WriteIndex(ArrayView<int> data)
		{
			int index = Grid.GlobalIndex.X;

			if (index < data.Length)
				data[index] = index;
		}

		public static void MixedParameters(
			ArrayView<float> data,
			int offset,
			float multiplier,
			int length)
		{
			int index = Grid.GlobalIndex.X;

			if (index < length && index < data.Length)
				data[index] = (data[index] + offset) * multiplier;
		}

		public static void NoParameters()
		{
		}
	}
}