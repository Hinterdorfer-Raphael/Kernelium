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
				compiler = new KernelCompiler(accelerator);
				marshaller = new ParameterMarshaller(accelerator);
				executor = new KernelExecutor(
					accelerator,
					compiler,
					marshaller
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
			return compiler.GetOrCompile(kernel);
		}
		public bool IsCompiled(Delegate kernel)
		{
			return compiler.IsCompiled(kernel);
		}
		public void ClearKernelCache()
		{
			compiler.Clear();
		}
		internal void Execute(
			Delegate kernel,
			KernelConfig config,
			params object[] parameters)
		{
			executor.Execute(kernel, config, parameters);
		}
		internal void Execute(
			Delegate kernel,
			int workItems,
			params object[] parameters)
		{
			executor.Execute(kernel, workItems, parameters);
		}
		internal void Execute2D(
			Delegate kernel,
			int width,
			int height,
			params object[] parameters)
		{
			executor.Execute2D(kernel, width, height, parameters);
		}
		internal void ExecuteOnDevice(
			Delegate kernel,
			KernelConfig config)
		{
			executor.ExecuteOnDevice(kernel, config);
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
		public GPUBuffer<T> Allocate<T>(int length) where T : unmanaged
		{
			var buffer = new GPUBuffer<T>(accelerator, length);
			try
			{
				buffer.View.MemSetToZero();
				accelerator.DefaultStream.Synchronize();
				return buffer;
			}
			catch
			{
				buffer.Dispose();
				throw;
			}
		}
		public GPUBuffer<T> Upload<T>(T[] data) where T : unmanaged
		{
			ArgumentNullException.ThrowIfNull(data);
			var buffer = new GPUBuffer<T>(accelerator, data.Length);
			try
			{
				buffer.Upload(data);
				return buffer;
			}
			catch
			{
				buffer.Dispose();
				throw;
			}
		}
		public void Dispose()
		{
			try
			{
				if (!accelerator.IsDisposed)
					accelerator.Synchronize();
			}
			finally
			{
				try
				{
					compiler.Clear();
				}
				finally
				{
					DisposeAcceleratorAndContext();
				}
			}
		}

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
