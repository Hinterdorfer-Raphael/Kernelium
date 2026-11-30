using ILGPU;
using Kernelium.Compilation;
using Kernelium.Enums;

namespace Kernelium
{
	public class Kernel
	{
		public Delegate Method { get; }
		public GPU GPU { get; }
		public bool IsCompiled => GPU.IsCompiled(Method);
		internal CompilationStrategy Strategy { get; }

		public Kernel(GPU gpu, Delegate method) : this(gpu, method, CompilationStrategy.Lazy)
		{
		}

		internal Kernel(GPU gpu, Delegate method, CompilationStrategy strategy)
		{
			ArgumentNullException.ThrowIfNull(gpu);
			gpu.ThrowIfDisposed();
			if (!Enum.IsDefined(strategy))
				throw new ArgumentOutOfRangeException(nameof(strategy));
			KernelCompiler.ValidateKernel(method);
			Strategy = strategy;
			GPU = gpu;
			Method = method;
		}
		public void Compile() => GPU.GetOrCompile(Method);
		public void Execute(KernelConfig config, params object[] parameters) => GPU.Execute(this, config, parameters);
		public void Execute(int workItems, params object[] parameters) => GPU.Execute(this, workItems, parameters);
		/// <summary>Launches a two-dimensional workload with an automatically sized group.</summary>
		/// <remarks>Guard both global indices against the logical width and height.</remarks>
		public void Execute2D(int width, int height, params object[] parameters) =>
			GPU.Execute2D(this, width, height, parameters);
		/// <summary>Submits a one-dimensional workload and completes after host copy-back.</summary>
		public Task ExecuteAsync(int workItems, params object[] parameters) =>
			GPU.ExecuteAsync(this, workItems, parameters);

		/// <summary>Submits a workload with explicit grid and group dimensions.</summary>
		public Task ExecuteAsync(KernelConfig config, params object[] parameters) =>
			GPU.ExecuteAsync(this, config, parameters);

		/// <summary>Submits a two-dimensional workload with an automatically sized group.</summary>
		/// <remarks>Guard both global indices against the logical width and height.</remarks>
		public Task Execute2DAsync(int width, int height, params object[] parameters) =>
			GPU.Execute2DAsync(this, width, height, parameters);

	}
}
