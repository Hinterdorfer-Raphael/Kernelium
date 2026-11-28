using ILGPU;
using ILGPU.Runtime;
using System.Reflection;
using System.Runtime.CompilerServices;

namespace Kernelium.Memory
{
	internal sealed class ParameterMarshaller
	{
		private readonly Accelerator accelerator;
		private static readonly ConditionalWeakTable<Type, FieldInfo[]> viewFields = new();

		private static readonly MethodInfo marshalArrayMethod =
			typeof(ParameterMarshaller).GetMethod(
				nameof(MarshalArray),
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

				var arrayArgument = parameter as ArrayArgument;
				if ((arrayArgument?.Data ?? parameter) is not Array array)
				{
					ValidateViews(parameter, i);
					result[i] = parameter;
					continue;
				}

				Type elementType = array.GetType().GetElementType()!;
				if (array.GetType() != elementType.MakeArrayType())
					throw new NotSupportedException("Only one-dimensional arrays are supported.");

				bool copyIn = arrayArgument is null || arrayArgument.IsInput;
				bool copyOut = arrayArgument is null || !arrayArgument.IsInput;
				result[i] = marshalArrayMethod
					.MakeGenericMethod(elementType)
					.Invoke(this, new object[] { buffers, copyBack, array, copyIn, copyOut })!;
			}

			return result;
		}

		private void ValidateViews(object value, int parameterIndex)
		{
			if (value is IArrayView view)
			{
				if (view.Buffer is not { } buffer)
					return;

				ObjectDisposedException.ThrowIf(buffer.IsDisposed, buffer);
				if (!ReferenceEquals(buffer.Accelerator, accelerator))
					throw new ArgumentException(
						$"Kernel parameter {parameterIndex} contains a view from a different accelerator.",
						"parameters");
				return;
			}

			Type type = value.GetType();
			if (!MayContainView(type))
				return;

			var fields = viewFields.GetValue(type, static type =>
				type.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)
					.Where(field => MayContainView(field.FieldType))
					.ToArray());

			foreach (var field in fields)
			{
				if (field.GetValue(value) is { } fieldValue)
					ValidateViews(fieldValue, parameterIndex);
			}
		}

		private static bool MayContainView(Type type) =>
			typeof(IArrayView).IsAssignableFrom(type) ||
			(type.IsValueType && !type.IsPrimitive && !type.IsEnum);

		private ArrayView<T> MarshalArray<T>(
			List<IDisposable> buffers,
			List<Action> copyBack,
			T[] data,
			bool copyIn,
			bool copyOut) where T : unmanaged
		{
			var buffer = accelerator.Allocate1D<T>(data.Length);

			buffers.Add(buffer);

			if (copyIn)
				buffer.CopyFromCPU(data);

			if (copyOut)
				copyBack.Add(() => buffer.CopyToCPU(data));

			return buffer.View;
		}
	}
}
