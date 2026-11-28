using ILGPU;
using ILGPU.Runtime;
using System.Reflection;

namespace Kernelium.Memory
{
	internal sealed class ParameterMarshaller
	{
		private readonly Accelerator accelerator;

		private static readonly MethodInfo uploadMethod =
			typeof(ParameterMarshaller).GetMethod(
				nameof(Upload),
				BindingFlags.NonPublic |
				BindingFlags.Instance
			)!;

		public ParameterMarshaller(Accelerator accelerator)
		{
			this.accelerator = accelerator;
		}

		public object[] ConvertParameters(
			List<IDisposable> buffers,
			List<Action> copyBack,
			params object[] parameters)
		{
			object[] result = new object[parameters.Length];

			for (int i = 0; i < parameters.Length; i++)
			{
				object parameter = parameters[i];

				ArgumentNullException.ThrowIfNull(parameter);
				if (parameter is IGPUBuffer gpuBuffer)
					parameter = gpuBuffer.GetView();

				if (parameter is IArrayView { Buffer: { } backingBuffer })
				{
					ObjectDisposedException.ThrowIf(backingBuffer.IsDisposed, backingBuffer);
					if (!ReferenceEquals(backingBuffer.Accelerator, accelerator))
						throw new ArgumentException(
							$"Kernel parameter {i} belongs to a different accelerator.",
							nameof(parameters));
				}
				if (parameter is Array array)
				{
					Type type = array.GetType().GetElementType()!;

					if (array.GetType() != type.MakeArrayType())
						throw new NotSupportedException(
							"Only one-dimensional arrays are supported."
						);

					result[i] = uploadMethod
						.MakeGenericMethod(type)
						.Invoke(this, new object[]
						{
							buffers,
							copyBack,
							array
						})!;
				}
				else
				{
					result[i] = parameter;
				}
			}

			return result;
		}

		private ArrayView<T> Upload<T>(
			List<IDisposable> buffers,
			List<Action> copyBack,
			T[] data) where T : unmanaged
		{
			var buffer = accelerator.Allocate1D<T>(data.Length);

			buffers.Add(buffer);

			buffer.CopyFromCPU(data);

			copyBack.Add(() => buffer.CopyToCPU(data));

			return buffer.View;
		}
	}
}
