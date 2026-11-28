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
		public void Execute(Delegate kernel, KernelConfig config, params object[] parameters)
		{
			ValidateArguments(kernel, parameters);
			Launch(compiler.GetOrCompile(kernel), config, parameters);
		}

		public void Execute(
			Delegate kernel,
			int workItems,
			params object[] parameters)
		{
			ArgumentOutOfRangeException.ThrowIfNegativeOrZero(workItems);
			ValidateArguments(kernel, parameters);

			var compiled = compiler.GetOrCompile(kernel);
			int threads = accelerator.EstimateGroupSize(compiled);
			int blocks = DivideRoundUp(workItems, threads);
			Launch(compiled, new KernelConfig(blocks, threads), parameters);
		}
		public void Execute2D(
			Delegate kernel,
			int width,
			int height,
			params object[] parameters)
		{
			ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
			ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
			ValidateArguments(kernel, parameters);

			const int tileSize = 16;
			var compiled = compiler.GetOrCompile(kernel);
			int maxGroupSize = accelerator.MaxNumThreadsPerGroup;
			if (compiled.Specialization.MaxNumThreadsPerGroup is int kernelLimit)
				maxGroupSize = Math.Min(maxGroupSize, kernelLimit);
			int preferredGroupSize = Math.Min(accelerator.EstimateGroupSize(compiled), maxGroupSize);
			// On OpenCL this query returns a per-kernel limit.
			if (accelerator.AcceleratorType == AcceleratorType.OpenCL)
				maxGroupSize = preferredGroupSize;

			var maxGroup = accelerator.MaxGroupSize;
			var maxGrid = accelerator.MaxGridSize;

			int minimumColumns = DivideRoundUp(width, maxGrid.X);
			int minimumRows = DivideRoundUp(height, maxGrid.Y);
			if (minimumColumns > Math.Min(maxGroup.X, maxGroupSize))
				throw new ArgumentOutOfRangeException(nameof(width), width, "The workload exceeds the device grid limit.");
			if (minimumRows > Math.Min(maxGroup.Y, maxGroupSize / minimumColumns))
				throw new ArgumentOutOfRangeException(nameof(height), height, "The workload exceeds the device grid limit.");

			int minimumGroupSize = minimumColumns * minimumRows;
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
			Launch(compiled, new KernelConfig(grid, group), parameters);
		}

		private void Launch(
			ILGPU.Runtime.Kernel compiled,
			KernelConfig config,
			object[] parameters)
		{
			ValidateCpuLaunchSize(config);
			List<IDisposable> buffers = new();
			List<Action> copyBack = new();
			try
			{
				object[] gpuParameters =
					marshaller.ConvertParameters(
						buffers,
						copyBack,
						parameters
					);
				// CUDA's parameterless wrapper has one unused argument.
				if (gpuParameters.Length == 0 && accelerator.AcceleratorType == AcceleratorType.Cuda &&
					compiled.NumParameters == 1)
					gpuParameters = new object[] { 0 };

				compiled.Launch(accelerator.DefaultStream, config, gpuParameters);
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

		private void ValidateCpuLaunchSize(KernelConfig config)
		{
			if (accelerator.AcceleratorType != AcceleratorType.CPU || !config.IsValid)
				return;

			long width = (long)config.GridDim.X * config.GroupDim.X;
			long height = (long)config.GridDim.Y * config.GroupDim.Y;
			long depth = (long)config.GridDim.Z * config.GroupDim.Z;

			// ILGPU's CPU launcher flattens the padded extent into a 32-bit index.
			if (width > int.MaxValue / height || width * height > int.MaxValue / depth)
				throw new ArgumentOutOfRangeException(nameof(config),
					"A CPU launch cannot exceed Int32.MaxValue threads after rounding to whole groups.");
		}

		private static void ValidateArguments(Delegate kernel, object[] parameters)
		{
			ArgumentNullException.ThrowIfNull(parameters);
			int expected = kernel.Method.GetParameters().Length;
			if (parameters.Length != expected)
				throw new ArgumentException(
					$"Kernel expects {expected} parameters, but {parameters.Length} were provided.",
					nameof(parameters));
		}
	}
}
