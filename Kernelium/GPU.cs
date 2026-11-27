using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using ILGPU.Runtime.Cuda;
using ILGPU.Runtime.OpenCL;
using Kernelium.DataTypes;
using Kernelium.Enums;
using System.Reflection;

namespace Kernelium
{
	public class GPU : IDisposable
	{
		private readonly Dictionary<MethodInfo, ILGPU.Runtime.Kernel> kernelCache = new();
		private readonly object cacheLock = new();

		private readonly Context context;
		private readonly Accelerator accelerator;

		public GPU(GPUConfiguration config)
		{
			context = Context.CreateDefault();

			accelerator = config.HardwareType switch
			{
				HardwareType.Cuda => context.CreateCudaAccelerator(config.DeviceIndex),
				HardwareType.OpenCL => context.CreateCLAccelerator(config.DeviceIndex),
				HardwareType.Cpu => context.CreateCPUAccelerator(config.DeviceIndex),
				HardwareType.Auto => context.GetPreferredDevice(false).CreateAccelerator(context),
				_ => throw new NotSupportedException()
			};
		}

		public Kernel GenerateKernel(Delegate kernel, bool precompile = false)
		{
			ValidateKernel(kernel);
			var instance = new Kernel(this, kernel);

			if (precompile)
				instance.Compile();

			return instance;
		}

		internal ILGPU.Runtime.Kernel GetOrCompile(Delegate kernel)
		{
			lock (cacheLock)
			{
				if (!kernelCache.TryGetValue(kernel.Method, out var compiled))
				{
					compiled = accelerator.LoadKernel(kernel.Method);
					kernelCache.Add(kernel.Method, compiled);
				}

				return compiled;
			}
		}

		public bool IsCompiled(Delegate kernel)
		{
			lock (cacheLock)
				return kernelCache.ContainsKey(kernel.Method);
		}

		public void ClearKernelCache()
		{
			lock (cacheLock)
				kernelCache.Clear();
		}
		private static void ValidateKernel(Delegate kernel)
		{
			if (!kernel.Method.IsStatic || kernel.Target != null)
				throw new ArgumentException("Kernel must be static.");

			if (kernel.Method.ReturnType != typeof(void))
				throw new ArgumentException("Kernel must return void.");

			if (kernel.GetInvocationList().Length != 1)
				throw new ArgumentException("Multicast kernels are unsupported.");
		}

		public void Dispose()
		{
			accelerator.Synchronize();
			ClearKernelCache();
			accelerator.Dispose();
			context.Dispose();
		}
	}
}