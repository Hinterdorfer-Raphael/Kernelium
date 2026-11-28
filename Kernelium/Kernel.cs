using ILGPU;
using Kernelium.Compilation;

namespace Kernelium
{
	public class Kernel
	{
		public Delegate Method { get; }
		public GPU GPU { get; }
		public bool IsCompiled => GPU.IsCompiled(Method);
		public Kernel(GPU gpu, Delegate method)
		{
			ArgumentNullException.ThrowIfNull(gpu);
			KernelCompiler.ValidateKernel(method);
			GPU = gpu;
			Method = method;
		}
		public void Compile() => GPU.GetOrCompile(Method);
		public void Execute(KernelConfig config, params object[] parameters) => GPU.Execute(Method, config, parameters);
		public void Execute(int workItems, params object[] parameters) => GPU.Execute(Method, workItems, parameters);
		/// <summary>Launches a two-dimensional workload with an automatically sized group.</summary>
		/// <remarks>Guard both global indices against the logical width and height.</remarks>
		public void Execute2D(int width, int height, params object[] parameters) =>
			GPU.Execute2D(Method, width, height, parameters);
		/// <summary>Submits a one-dimensional workload and completes after host copy-back.</summary>
		public Task ExecuteAsync(int workItems, params object[] parameters) =>
			GPU.ExecuteAsync(Method, workItems, parameters);

		/// <summary>Submits a workload with explicit grid and group dimensions.</summary>
		public Task ExecuteAsync(KernelConfig config, params object[] parameters) =>
			GPU.ExecuteAsync(Method, config, parameters);

		/// <summary>Submits a two-dimensional workload with an automatically sized group.</summary>
		/// <remarks>Guard both global indices against the logical width and height.</remarks>
		public Task Execute2DAsync(int width, int height, params object[] parameters) =>
			GPU.Execute2DAsync(Method, width, height, parameters);

	}
}