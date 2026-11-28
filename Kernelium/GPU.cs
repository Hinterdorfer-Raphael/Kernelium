using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using ILGPU.Runtime.Cuda;
using ILGPU.Runtime.OpenCL;
using Kernelium.DataTypes;
using Kernelium.Enums;
using Kernelium.Compilation;
using Kernelium.Execution;
using Kernelium.Memory;

namespace Kernelium
{
	public class GPU : IDisposable
	{
		private readonly Context context;
		private readonly Accelerator accelerator;
		private readonly KernelCompiler compiler;
		private readonly KernelExecutor executor;
		private readonly ParameterMarshaller marshaller;
		private readonly DeviceOperations operations;

		/// <summary>Information and capabilities for the selected device.</summary>
		public Device Device => accelerator.Device;

		/// <summary>The ILGPU accelerator owned by this GPU instance.</summary>
		/// <remarks>Dispose this GPU instance to release the accelerator.</remarks>
		public Accelerator Accelerator => accelerator;

		public GPU(GPUConfiguration? config = null)
		{
			context = Context.CreateDefault();
			try
			{
				config ??= new GPUConfiguration();
				accelerator = config.HardwareType switch
				{
					HardwareType.Cuda => context.CreateCudaAccelerator(config.DeviceIndex),
					HardwareType.OpenCL => context.CreateCLAccelerator(config.DeviceIndex),
					HardwareType.Cpu => context.CreateCPUAccelerator(config.DeviceIndex),
					HardwareType.Auto => context.GetPreferredDevice(false).CreateAccelerator(context),
					_ => throw new NotSupportedException()
				};
				operations = new DeviceOperations(accelerator);
				compiler = new KernelCompiler(accelerator);
				marshaller = new ParameterMarshaller(accelerator);
				executor = new KernelExecutor(
					accelerator,
					compiler,
					marshaller,
					operations
				);
			}
			catch
			{
				DisposeAcceleratorAndContext();
				throw;
			}
		}
		public Kernel GenerateKernel(Delegate kernel, bool precompile = true)
		{
			var instance = new Kernel(this, kernel);
			if (precompile)
				instance.Compile();
			return instance;
		}
		internal ILGPU.Runtime.Kernel GetOrCompile(Delegate kernel)
		{
			return operations.UseAccelerator(() => compiler.GetOrCompile(kernel));
		}
		public bool IsCompiled(Delegate kernel)
		{
			return compiler.IsCompiled(kernel);
		}
		public void ClearKernelCache()
		{
			compiler.Clear();
		}
		internal void Execute(Delegate kernel, KernelConfig config, object[] parameters) =>
			executor.Execute(kernel, _ => config, parameters);

		internal void Execute(Delegate kernel, int workItems, object[] parameters)
		{
			ArgumentOutOfRangeException.ThrowIfNegativeOrZero(workItems);
			executor.Execute(kernel, compiled => executor.Sizing.For1D(compiled, workItems), parameters);
		}

		internal void Execute2D(Delegate kernel, int width, int height, object[] parameters)
		{
			ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
			ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
			executor.Execute(kernel, compiled => executor.Sizing.For2D(compiled, width, height), parameters);
		}

		internal Task ExecuteAsync(Delegate kernel, KernelConfig config, object[] parameters) =>
			executor.ExecuteAsync(kernel, _ => config, parameters);

		internal async Task ExecuteAsync(Delegate kernel, int workItems, object[] parameters)
		{
			ArgumentOutOfRangeException.ThrowIfNegativeOrZero(workItems);
			await executor.ExecuteAsync(kernel, compiled => executor.Sizing.For1D(compiled, workItems), parameters)
				.ConfigureAwait(false);
		}

		internal async Task Execute2DAsync(Delegate kernel, int width, int height, object[] parameters)
		{
			ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
			ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
			await executor.ExecuteAsync(kernel, compiled => executor.Sizing.For2D(compiled, width, height), parameters)
				.ConfigureAwait(false);
		}

		public object[] ConvertParameters(
			List<IDisposable> buffers,
			List<Action> copyBack,
			params object[] parameters)
		{
			return marshaller.ConvertParameters(
				buffers,
				copyBack,
				parameters
			);
		}
		/// <summary>Allocates a device buffer initialized to zero.</summary>
		public GPUBuffer<T> Allocate<T>(int length) where T : unmanaged =>
			CreateBuffer<T>(length, null);

		public GPUBuffer<T> Upload<T>(T[] data) where T : unmanaged
		{
			ArgumentNullException.ThrowIfNull(data);
			return CreateBuffer(data.Length, data);
		}

		private GPUBuffer<T> CreateBuffer<T>(int length, T[]? data) where T : unmanaged
		{
			var claims = operations.GetClaims(useDefaultStream: true);
			if (data is not null)
				claims.Add(OperationScheduler.For(data), write: false);

			return operations.Run(claims, [], work =>
			{
				var buffer = new GPUBuffer<T>(accelerator, operations, length);
				// Ownership transfers to the caller only once stream work has completed.
				work.OwnUntilSuccess(buffer.Allocation);
				if (data is null)
					buffer.NativeView.MemSetToZero(work.Stream);
				else
					work.Upload(buffer.NativeView, data);
				return buffer;
			});
		}

		public void Dispose() => operations.Dispose(() =>
		{
			try
			{
				compiler.Clear();
			}
			finally
			{
				DisposeAcceleratorAndContext();
			}
		});

		private void DisposeAcceleratorAndContext()
		{
			try
			{
				accelerator?.Dispose();
			}
			finally
			{
				context.Dispose();
			}
		}
	}
}
