using ILGPU;
using ILGPU.Runtime;
using Kernelium.Execution;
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
			ArgumentNullException.ThrowIfNull(buffers);
			ArgumentNullException.ThrowIfNull(copyBack);
			ArgumentNullException.ThrowIfNull(parameters);
			var result = new object[parameters.Length];
			ConvertParameters(parameters, result, new CallerArrayTransfers(buffers, copyBack), validateViews: true);
			return result;
		}

		internal void MarshalForLaunch(StreamWork work, object[] capturedParameters) =>
			ConvertParameters(capturedParameters, capturedParameters, work, validateViews: false);

		private void ConvertParameters(object[] parameters, object[] result, IArrayTransfers transfers, bool validateViews)
		{

			for (int i = 0; i < parameters.Length; i++)
			{
				object parameter = parameters[i];

				ArgumentNullException.ThrowIfNull(parameter);
				if (parameter is IGPUBuffer gpuBuffer)
					parameter = gpuBuffer.GetView();

				var arrayArgument = parameter as ArrayArgument;
				if ((arrayArgument?.Data ?? parameter) is not Array array)
				{
					if (validateViews)
						VisitViews(parameter, i, null);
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
					.Invoke(this, new object[] { transfers, array, copyIn, copyOut })!;
			}
		}

		private void VisitViews(object value, int parameterIndex, Action<MemoryBuffer>? visit)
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
				if (visit is null)
					OperationScheduler.For(buffer).ThrowIfUnsafe();
				else
					visit(buffer);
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
					VisitViews(fieldValue, parameterIndex, visit);
			}
		}

		internal MemoryBuffer[] Capture(object[] parameters, OperationScheduler.Claims claims)
		{
			var allocations = new HashSet<MemoryBuffer>(ReferenceEqualityComparer.Instance);
			for (int i = 0; i < parameters.Length; i++)
			{
				object parameter = parameters[i];
				ArgumentNullException.ThrowIfNull(parameter);
				if (parameter is IGPUBuffer buffer)
					parameter = parameters[i] = buffer.GetView();

				if (parameter is ArrayArgument argument)
					claims.Add(OperationScheduler.For(argument.Data), write: !argument.IsInput);
				else if (parameter is Array array)
					claims.Add(OperationScheduler.For(array), write: true);
				else
					VisitViews(parameter, i, allocation => allocations.Add(allocation));
			}

			foreach (var allocation in allocations)
				claims.Add(OperationScheduler.For(allocation), write: true);
			return allocations.ToArray();
		}

		private static bool MayContainView(Type type) =>
			typeof(IArrayView).IsAssignableFrom(type) ||
			(type.IsValueType && !type.IsPrimitive && !type.IsEnum);

		private ArrayView<T> MarshalArray<T>(
			IArrayTransfers transfers, T[] data, bool copyIn, bool copyOut) where T : unmanaged
		{
			var buffer = accelerator.Allocate1D<T>(data.Length);
			transfers.TransferArray(buffer, data, copyIn, copyOut);
			return buffer.View;
		}

		private sealed class CallerArrayTransfers(List<IDisposable> buffers, List<Action> copyBack) : IArrayTransfers
		{
			public void TransferArray<T>(MemoryBuffer1D<T, Stride1D.Dense> buffer, T[] data,
				bool copyIn, bool copyOut) where T : unmanaged
			{
				buffers.Add(buffer);
				if (copyIn)
					buffer.CopyFromCPU(data);
				if (copyOut)
					copyBack.Add(() => buffer.CopyToCPU(data));
			}
		}
	}
}
