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
		private readonly DeviceOperations operations;

		internal LaunchSizing Sizing { get; }

		public KernelExecutor(
			Accelerator accelerator,
			KernelCompiler compiler,
			ParameterMarshaller marshaller,
			DeviceOperations operations)
		{
			this.accelerator = accelerator;
			this.compiler = compiler;
			this.marshaller = marshaller;
			this.operations = operations;
			Sizing = new LaunchSizing(accelerator);
		}
		internal void Execute(Delegate kernel, Func<ILGPU.Runtime.Kernel, KernelConfig> getConfig, object[] parameters)
		{
			var (captured, claims, allocations) = Capture(kernel, parameters, useDefaultStream: true);
			operations.Run(claims, allocations, work =>
			{
				Launch(kernel, getConfig, captured, work);
				return true;
			});
		}

		internal async Task ExecuteAsync(Delegate kernel, Func<ILGPU.Runtime.Kernel, KernelConfig> getConfig, object[] parameters)
		{
			var (captured, claims, allocations) = Capture(kernel, parameters, useDefaultStream: false);
			await operations.RunAsync(claims, allocations, work => Launch(kernel, getConfig, captured, work))
				.ConfigureAwait(false);
		}

		private (object[] Parameters, OperationScheduler.Claims Claims, MemoryBuffer[] Allocations) Capture(
			Delegate kernel, object[] parameters, bool useDefaultStream)
		{
			ValidateArguments(kernel, parameters);
			// Always capture into a real object array. A covariant params array
			// can reject the views that replace its original entries.
			var captured = new object[parameters.Length];
			parameters.CopyTo(captured, 0);
			var claims = operations.GetClaims(useDefaultStream);
			return (captured, claims, marshaller.Capture(captured, claims));
		}

		private void Launch(Delegate kernel, Func<ILGPU.Runtime.Kernel, KernelConfig> getConfig,
			object[] parameters, StreamWork work)
		{
			var compiled = compiler.GetOrCompile(kernel);
			var config = getConfig(compiled);
			Sizing.ValidateCpuLaunchSize(config);
			marshaller.MarshalForLaunch(work, parameters);
			// CUDA's parameterless wrapper has one unused argument.
			if (parameters.Length == 0 && accelerator.AcceleratorType == AcceleratorType.Cuda &&
				compiled.NumParameters == 1)
				parameters = new object[] { 0 };

			work.KeepAlive(compiled);
			if (accelerator.AcceleratorType == AcceleratorType.OpenCL)
			{
				// OpenCL keeps mutable argument bindings on the compiled kernel itself.
				lock (compiled)
					compiled.Launch(work.Stream, config, parameters);
			}
			else
			{
				compiled.Launch(work.Stream, config, parameters);
			}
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
