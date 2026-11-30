using ILGPU.Runtime;
using System.Reflection;
using System.Runtime.CompilerServices;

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
					MethodInfo method = kernel.Method;
					// ILGPU 1.5.3's CUDA launcher assumes at least one parameter.
					if (accelerator.AcceleratorType == AcceleratorType.Cuda && method.GetParameters().Length == 0)
						method = KernelWrapper.WrapForCuda(method);
					compiled = accelerator.LoadKernel(method);
					kernelCache.Add(kernel.Method, compiled);
				}
				return compiled;
			}
		}
		internal ILGPU.Runtime.Kernel GetCompiled(Delegate kernel)
		{
			lock (cacheLock)
			{
				if (kernelCache.TryGetValue(kernel.Method, out var compiled))
					return compiled;

				throw new InvalidOperationException("This kernel uses manual compilation. Call Compile() before launching it.");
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

			if (kernel.GetInvocationList().Length != 1)
				throw new ArgumentException(
					"Multicast kernels are unsupported.");

			if (kernel.Method.ReturnType != typeof(void))
				throw new ArgumentException(
					"Kernel must return void.");

			if (kernel.Method.IsStatic && kernel.Target == null)
				return;

			if (IsNonCapturingLambda(kernel))
				return;

			throw new ArgumentException(
				"Kernel must be a static method or a non-capturing lambda.");
		}

		private static bool IsNonCapturingLambda(Delegate kernel)
		{
			Type? type = kernel.Method.DeclaringType;

			if (type == null || !type.IsClass || kernel.Method.IsStatic)
				return false;

			if (!type.IsDefined(typeof(CompilerGeneratedAttribute), false))
				return false;

			const BindingFlags flags =
				BindingFlags.Instance |
				BindingFlags.Public |
				BindingFlags.NonPublic;

			return type.GetFields(flags).Length == 0 &&
				   type.GetProperties(flags).Length == 0;
		}
	}
}