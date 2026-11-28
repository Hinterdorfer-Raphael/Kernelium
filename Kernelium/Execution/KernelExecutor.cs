using ILGPU;
using ILGPU.Runtime;
using Kernelium.Compilation;
using Kernelium.Memory;

namespace Kernelium.Execution
{
	internal sealed class KernelExecutor
	{
		private readonly Accelerator accelerator;
		private readonly KernelCompiler compiler;
		private readonly ParameterMarshaller marshaller;
		public KernelExecutor(
			Accelerator accelerator,
			KernelCompiler compiler,
			ParameterMarshaller marshaller)
		{
			this.accelerator = accelerator;
			this.compiler = compiler;
			this.marshaller = marshaller;
		}
		public void Execute(
			Delegate kernel,
			KernelConfig config,
			params object[] parameters)
		{
			List<IDisposable> buffers = new();
			List<Action> copyBack = new();
			try
			{
				ValidateArguments(kernel, parameters);
				var compiled = compiler.GetOrCompile(kernel);
				object[] gpuParameters =
					marshaller.ConvertParameters(
						buffers,
						copyBack,
						parameters
					);
				compiled.Launch(
					accelerator.DefaultStream,
					config,
					GetLaunchArguments(compiled, gpuParameters)
				);
				accelerator.Synchronize();
				foreach (var copy in copyBack)
					copy();
			}
			finally
			{
				try
				{
					accelerator.Synchronize();
				}
				finally
				{
					foreach (var buffer in buffers)
						buffer.Dispose();
				}
			}
		}
		public void Execute(
			Delegate kernel,
			int workItems,
			params object[] parameters)
		{
			ArgumentOutOfRangeException
				.ThrowIfNegativeOrZero(workItems);
			var compiled = compiler.GetOrCompile(kernel);
			int threads = accelerator.EstimateGroupSize(compiled);
			int blocks = (int)(
				(workItems + (long)threads - 1) / threads
			);
			Execute(
				kernel,
				new KernelConfig(blocks, threads),
				parameters
			);
		}
		public void Execute2D(
			Delegate kernel,
			int width,
			int height,
			params object[] parameters)
		{
			ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
			ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);

			const int tileSize = 16;
			var compiled = compiler.GetOrCompile(kernel);
			int maxGroupSize = accelerator.MaxNumThreadsPerGroup;
			if (compiled.Specialization.MaxNumThreadsPerGroup is int kernelLimit)
				maxGroupSize = Math.Min(maxGroupSize, kernelLimit);
			var maxGroup = accelerator.MaxGroupSize;
			var maxGrid = accelerator.MaxGridSize;

			int minimumColumns = DivideRoundUp(width, maxGrid.X);
			int minimumRows = DivideRoundUp(height, maxGrid.Y);
			if (minimumColumns > Math.Min(maxGroup.X, maxGroupSize))
				throw new ArgumentOutOfRangeException(nameof(width), width, "The workload exceeds the device grid limit.");
			if (minimumRows > Math.Min(maxGroup.Y, maxGroupSize / minimumColumns))
				throw new ArgumentOutOfRangeException(nameof(height), height, "The workload exceeds the device grid limit.");

			int minimumGroupSize = minimumColumns * minimumRows;
			int preferredGroupSize = Math.Min(accelerator.EstimateGroupSize(compiled), maxGroupSize);
			int groupSize = minimumGroupSize > preferredGroupSize ? maxGroupSize : preferredGroupSize;
			int preferredColumns = Math.Min(width, Math.Min(tileSize, maxGroup.X));
			int preferredRows = Math.Min(height, Math.Min(tileSize, maxGroup.Y));
			int columns = Math.Clamp(preferredColumns, minimumColumns, groupSize / minimumRows);
			int rows = Math.Clamp(preferredRows, minimumRows, groupSize / columns);

			var group = new Index2D(columns, rows);
			var grid = new Index2D(
				GetBlockCount(width, columns, maxGrid.X, nameof(width)),
				GetBlockCount(height, rows, maxGrid.Y, nameof(height))
			);
			Execute(kernel, new KernelConfig(grid, group), parameters);
		}

		private static int GetBlockCount(int length, int groupSize, int gridLimit, string parameterName)
		{
			int groups = DivideRoundUp(length, groupSize);
			if (groups > gridLimit || (long)groups * groupSize - 1 > int.MaxValue)
				throw new ArgumentOutOfRangeException(parameterName, length,
					"The workload exceeds the device grid limit with the selected group size.");

			return groups;
		}

		private static int DivideRoundUp(int length, int divisor) =>
			(int)((length + (long)divisor - 1) / divisor);

		private static void ValidateArguments(Delegate kernel, object[] parameters)
		{
			ArgumentNullException.ThrowIfNull(parameters);
			int expected = kernel.Method.GetParameters().Length;
			if (parameters.Length != expected)
				throw new ArgumentException(
					$"Kernel expects {expected} parameters, but {parameters.Length} were provided.",
					nameof(parameters));
		}

		private object[] GetLaunchArguments(ILGPU.Runtime.Kernel compiled, object[] arguments)
		{
			// CUDA's parameterless wrapper has one unused argument.
			if (accelerator.AcceleratorType == AcceleratorType.Cuda &&
				arguments.Length == 0 && compiled.NumParameters == 1)
				return new object[] { 0 };

			return arguments;
		}

		public void ExecuteOnDevice(
			Delegate kernel,
			KernelConfig config)
		{
			object[] parameters = Array.Empty<object>();
			ValidateArguments(kernel, parameters);
			var compiled = compiler.GetOrCompile(kernel);
			compiled.Launch(
				accelerator.DefaultStream,
				config,
				GetLaunchArguments(compiled, parameters)
			);
		}
	}
}