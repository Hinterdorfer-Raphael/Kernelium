using ILGPU.Runtime;
using System.Reflection;

namespace Kernelium.Compilation
{
	internal sealed class KernelCompiler
	{
		private readonly Accelerator accelerator;
		private readonly Dictionary<MethodInfo,ILGPU.Runtime.Kernel> kernelCache = new();
		private readonly object cacheLock = new();
		public KernelCompiler(Accelerator accelerator)
		{
			this.accelerator = accelerator;
		}
		public ILGPU.Runtime.Kernel GetOrCompile(Delegate kernel)
		{
			lock (cacheLock)
			{
				if (!kernelCache.TryGetValue(kernel.Method,out var compiled))
				{
					MethodInfo method = KernelWrapper.Wrap(kernel.Method);
					compiled = accelerator.LoadKernel(method);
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
		public void Clear()
		{
			lock (cacheLock)
				kernelCache.Clear();
		}
		public static void ValidateKernel(Delegate kernel)
		{
			ArgumentNullException.ThrowIfNull(kernel);

			if (!kernel.Method.IsStatic || kernel.Target != null)
				throw new ArgumentException("Kernel must be static.");

			if (kernel.Method.ReturnType != typeof(void))
				throw new ArgumentException("Kernel must return void.");

			if (kernel.GetInvocationList().Length != 1)
				throw new ArgumentException("Multicast kernels are unsupported.");
		}
	}
}