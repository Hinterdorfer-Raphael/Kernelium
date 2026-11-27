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