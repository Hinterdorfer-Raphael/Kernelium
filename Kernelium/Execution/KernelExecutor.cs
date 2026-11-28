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
				parameters = KernelWrapper.ConvertArguments(
					kernel.Method,
					parameters
				);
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
					gpuParameters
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
			int groupSize = accelerator.EstimateGroupSize(compiler.GetOrCompile(kernel));
			var maxGroup = accelerator.MaxGroupSize;
			var maxGrid = accelerator.MaxGridSize;

			int columns = Math.Min(width, Math.Min(tileSize, maxGroup.X));
			int rows = Math.Min(height, Math.Min(tileSize, maxGroup.Y));
			columns = Math.Min(columns, groupSize);
			rows = Math.Min(rows, groupSize / columns);

			var group = new Index2D(columns, rows);
			var grid = new Index2D(
				GetBlockCount(width, columns, maxGrid.X, nameof(width)),
				GetBlockCount(height, rows, maxGrid.Y, nameof(height))
			);
			Execute(kernel, new KernelConfig(grid, group), parameters);
		}

		private static int GetBlockCount(int length, int groupSize, int gridLimit, string parameterName)
		{
			int groups = (int)((length + (long)groupSize - 1) / groupSize);
			if (groups > gridLimit || (long)groups * groupSize - 1 > int.MaxValue)
				throw new ArgumentOutOfRangeException(parameterName, length,
					"The workload exceeds the device grid limit with the selected group size.");

			return groups;
		}

		public void ExecuteOnDevice(
			Delegate kernel,
			KernelConfig config)
		{
			object[] parameters = KernelWrapper.ConvertArguments(
				kernel.Method,
				Array.Empty<object>()
			);
			var compiled = compiler.GetOrCompile(kernel);
			compiled.Launch(
				accelerator.DefaultStream,
				config,
				parameters
			);
		}
	}
}