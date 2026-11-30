using System.Diagnostics;
using System.Reflection;
using ILGPU;
using ILGPU.Runtime;
using Kernelium.Compilation;
using Kernelium.DataTypes;
using Kernelium.Enums;
using Kernelium.Memory;

namespace Kernelium.Execution
{
	internal sealed class KernelExecutor
	{
		private readonly Accelerator accelerator;
		private readonly KernelCompiler compiler;
		private readonly ParameterMarshaller marshaller;
		private readonly DeviceOperations operations;
		private readonly Action<KernelExecutionInfo>? diagnostics;

		private sealed class ExecutionMeasurement
		{
			internal long StartedAt { get; } = Stopwatch.GetTimestamp();
			internal KernelConfig? Config;
			internal StreamWork? Work;
		}

		internal LaunchSizing Sizing { get; }

		public KernelExecutor(
			Accelerator accelerator,
			KernelCompiler compiler,
			ParameterMarshaller marshaller,
			DeviceOperations operations,
			Action<KernelExecutionInfo>? diagnostics)
		{
			this.accelerator = accelerator;
			this.compiler = compiler;
			this.marshaller = marshaller;
			this.operations = operations;
			this.diagnostics = diagnostics;
			Sizing = new LaunchSizing(accelerator);
		}
		internal void Execute(Kernel kernel, Func<ILGPU.Runtime.Kernel, KernelConfig> getConfig,
			object[] parameters, Action? validateExtent = null)
		{
			var measurement = diagnostics is null ? null : new ExecutionMeasurement();
			Exception? error = null;
			try
			{
				validateExtent?.Invoke();
				var (captured, claims, allocations) = Capture(kernel.Method, parameters, useDefaultStream: true);
				operations.Run(claims, allocations, work =>
				{
					Launch(kernel, getConfig, captured, work, measurement);
					return true;
				});
			}
			catch (Exception failure)
			{
				error = failure;
				throw;
			}
			finally
			{
				Report(kernel.Method, isAsync: false, measurement, error);
			}
		}

		internal async Task ExecuteAsync(Kernel kernel, Func<ILGPU.Runtime.Kernel, KernelConfig> getConfig,
			object[] parameters, Action? validateExtent = null)
		{
			var measurement = diagnostics is null ? null : new ExecutionMeasurement();
			Exception? error = null;
			try
			{
				validateExtent?.Invoke();
				var (captured, claims, allocations) = Capture(kernel.Method, parameters, useDefaultStream: false);
				await operations.RunAsync(claims, allocations, work => Launch(kernel, getConfig, captured, work, measurement))
					.ConfigureAwait(false);
			}
			catch (Exception failure)
			{
				error = failure;
				throw;
			}
			finally
			{
				Report(kernel.Method, isAsync: true, measurement, error);
			}
		}

		private void Report(Delegate kernel, bool isAsync, ExecutionMeasurement? measurement, Exception? error)
		{
			if (measurement is null)
				return;

			try
			{
				diagnostics!(new KernelExecutionInfo(kernel.Method, operations.Backend, operations.DeviceName, isAsync,
					measurement.Config, Stopwatch.GetElapsedTime(measurement.StartedAt),
					measurement.Work?.UploadBytes ?? 0, measurement.Work?.DownloadBytes ?? 0, error));
			}
			catch (Exception)
			{
				// Diagnostic observers cannot change the result of a launch.
			}
		}

		private (object[] Parameters, OperationScheduler.Claims Claims, MemoryBuffer[] Allocations) Capture(
			Delegate kernel, object[] parameters, bool useDefaultStream)
		{
			ArgumentNullException.ThrowIfNull(parameters);
			var signature = kernel.Method.GetParameters();
			if (parameters.Length != signature.Length)
				throw new ArgumentException(
					$"Kernel expects {signature.Length} parameters, but {parameters.Length} were provided.",
					nameof(parameters));
			// Always capture into a real object array. A covariant params array
			// can reject the views that replace its original entries.
			var captured = new object[parameters.Length];
			parameters.CopyTo(captured, 0);
			var claims = operations.GetClaims(useDefaultStream);
			var allocations = marshaller.Capture(captured, claims);
			ValidateArgumentTypes(signature, captured);
			return (captured, claims, allocations);
		}

		private void Launch(Kernel kernel, Func<ILGPU.Runtime.Kernel, KernelConfig> getConfig,
			object[] parameters, StreamWork work, ExecutionMeasurement? measurement)
		{
			var compiled = kernel.Strategy == CompilationStrategy.Manual
				? compiler.GetCompiled(kernel.Method)
				: compiler.GetOrCompile(kernel.Method);
			var config = getConfig(compiled);
			if (measurement is not null)
			{
				measurement.Config = config;
				measurement.Work = work;
				work.MeasureTransfers = true;
			}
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

		private static void ValidateArgumentTypes(ParameterInfo[] signature, object[] parameters)
		{
			for (int i = 0; i < parameters.Length; i++)
			{
				Type expected = signature[i].ParameterType;
				object argument = parameters[i] is ArrayArgument adapter ? adapter.Data : parameters[i];
				Type actual = argument.GetType();
				if (argument is Array)
				{
					if (!actual.IsSZArray)
						throw new NotSupportedException("Only one-dimensional arrays are supported.");
					if (expected.IsConstructedGenericType && expected.GetGenericTypeDefinition() == typeof(ArrayView<>) &&
						expected.GetGenericArguments()[0] == actual.GetElementType())
						continue;
				}
				else if (expected.IsAssignableFrom(actual))
				{
					continue;
				}

				throw new ArgumentException(
					$"Kernel parameter {i + 1} ('{signature[i].Name}') expects {expected}, but received {actual}.",
					nameof(parameters));
			}
		}
	}
}
