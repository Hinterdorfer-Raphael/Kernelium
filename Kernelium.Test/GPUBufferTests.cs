using ILGPU;
using Kernelium.Enums;

namespace Kernelium.Test
{
	[TestFixture]
	public static class GPUBufferTests
	{
		private static GPU CreateGpu() => new(new() { HardwareType = HardwareType.Cpu });

		[Test]
		public static void AllocateReturnsZeroedBufferOfRequestedLength()
		{
			using var gpu = CreateGpu();
			using var buffer = gpu.Allocate<long>(5);

			Assert.That(buffer.Length, Is.EqualTo(5));
			Assert.That(buffer.View.Length, Is.EqualTo(5));
			Assert.That(buffer.Download(), Is.EqualTo(new long[5]));
		}

		[Test]
		public static void UploadCopiesDataAndSupportsReplacingIt()
		{
			using var gpu = CreateGpu();
			float[] source = { 1.25f, -2.5f, 3.75f };
			using var buffer = gpu.Upload(source);
			source[0] = 42f;

			Assert.That(buffer.Download(), Is.EqualTo(new[] { 1.25f, -2.5f, 3.75f }));

			buffer.Upload(source);
			var destination = new float[source.Length];
			buffer.Download(destination);
			Assert.That(destination, Is.EqualTo(source));
		}

		[TestCase(0)]
		[TestCase(-1)]
		public static void AllocateRejectsNonPositiveLength(int length)
		{
			using var gpu = CreateGpu();
			Assert.Throws<ArgumentOutOfRangeException>(() => gpu.Allocate<int>(length));
		}

		[Test]
		public static void UploadRejectsNullAndEmptyArrays()
		{
			using var gpu = CreateGpu();
			Assert.Throws<ArgumentNullException>(() => gpu.Upload<int>(null!));
			Assert.Throws<ArgumentOutOfRangeException>(() => gpu.Upload(Array.Empty<int>()));
		}

		[TestCase(1)]
		[TestCase(3)]
		public static void TransfersRejectMismatchedLengths(int length)
		{
			using var gpu = CreateGpu();
			using var buffer = gpu.Upload(new[] { 1, 2 });
			var data = new int[length];

			Assert.Throws<ArgumentException>(() => buffer.Upload(data));
			Assert.Throws<ArgumentException>(() => buffer.Download(data));
			Assert.That(buffer.Download(), Is.EqualTo(new[] { 1, 2 }));
		}

		[Test]
		public static void TransfersRejectNullArrays()
		{
			using var gpu = CreateGpu();
			using var buffer = gpu.Allocate<int>(2);

			Assert.Throws<ArgumentNullException>(() => buffer.Upload(null!));
			Assert.Throws<ArgumentNullException>(() => buffer.Download(null!));
		}

		[Test]
		public static void BufferPersistsAcrossKernelExecutions()
		{
			using var gpu = CreateGpu();
			var increment = gpu.GenerateKernel(TestHelper.Increment);
			var copy = gpu.GenerateKernel(TestHelper.Copy<int>);
			int[] source = { 1, 2, 3 };
			using var buffer = gpu.Upload(source);
			var destination = new int[source.Length];

			increment.Execute(new KernelConfig(1, 1), buffer);
			increment.Execute(source.Length, buffer.View);
			copy.Execute(source.Length, buffer, destination);

			Assert.That(destination, Is.EqualTo(new[] { 3, 3, 4 }));
			Assert.That(buffer.Download(), Is.EqualTo(destination));
			Assert.That(source, Is.EqualTo(new[] { 1, 2, 3 }));
		}

		[Test]
		public static void DisposedBufferRejectsTransfersAndViewAccess()
		{
			using var gpu = CreateGpu();
			using var buffer = gpu.Allocate<int>(1);
			buffer.Dispose();

			Assert.Throws<ObjectDisposedException>(() => buffer.Upload(new[] { 1 }));
			Assert.Throws<ObjectDisposedException>(() => buffer.Download());
			Assert.Throws<ObjectDisposedException>(() => buffer.Download(new int[1]));
			Assert.Throws<ObjectDisposedException>(() => _ = buffer.View);
			Assert.DoesNotThrow(buffer.Dispose);
		}

		[Test]
		public static void BufferBecomesUnavailableWhenAcceleratorIsDisposed()
		{
			using var gpu = CreateGpu();
			using var buffer = gpu.Allocate<int>(1);
			gpu.Dispose();

			Assert.Throws<ObjectDisposedException>(() => buffer.Download());
		}

		[Test]
		public static void KernelRejectsDisposedBufferAndPreviouslyObtainedView()
		{
			using var gpu = CreateGpu();
			using var buffer = gpu.Allocate<int>(1);
			var view = buffer.View;
			var kernel = gpu.GenerateKernel(TestHelper.Increment);
			buffer.Dispose();

			Assert.That(((IArrayView)buffer.NativeView).Buffer, Is.SameAs(((IArrayView)view).Buffer));

			Assert.Throws<ObjectDisposedException>(() =>
				kernel.Execute(new KernelConfig(1, 1), buffer));
			Assert.Throws<ObjectDisposedException>(() =>
				kernel.Execute(new KernelConfig(1, 1), view));
		}

		[TestCase(false)]
		[TestCase(true)]
		public static void KernelRejectsBufferFromDifferentAccelerator(bool useView)
		{
			using var gpu = CreateGpu();
			using var otherGpu = CreateGpu();
			using var buffer = otherGpu.Upload(new[] { 1 });
			var kernel = gpu.GenerateKernel(TestHelper.Increment);

			Assert.Throws<ArgumentException>(() =>
				kernel.Execute(new KernelConfig(1, 1), useView ? (object)buffer.View : buffer));
			Assert.That(buffer.Download(), Is.EqualTo(new[] { 1 }));
		}

		[Test]
		public static void KernelValidatesNestedViewOwnership()
		{
			using var gpu = CreateGpu();
			using var otherGpu = CreateGpu();
			using var local = gpu.Upload(new[] { 3 });
			using var foreign = otherGpu.Upload(new[] { 7 });
			var kernel = gpu.GenerateKernel(IncrementNestedView);
			var argument = new NestedView(new BufferView(local.View));

			kernel.Execute(1, argument);
			Assert.That(local.Download(), Is.EqualTo(new[] { 4 }));

			Assert.Throws<ArgumentException>(() =>
				kernel.Execute(1, new NestedView(new BufferView(foreign.View))));
			Assert.That(foreign.Download(), Is.EqualTo(new[] { 7 }));

			local.Dispose();
			Assert.Throws<ObjectDisposedException>(() => kernel.Execute(1, argument));
		}

		private static void IncrementNestedView(NestedView argument)
		{
			int index = Grid.GlobalIndex.X;
			if (index < argument.Buffer.View.Length)
				argument.Buffer.View[index]++;
		}

		public readonly struct NestedView(BufferView buffer)
		{
			public readonly BufferView Buffer = buffer;
		}

		public readonly struct BufferView(ArrayView<int> view)
		{
			public readonly ArrayView<int> View = view;
		}
	}
}
