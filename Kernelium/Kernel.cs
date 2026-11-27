using ILGPU;

namespace Kernelium
{
	public class Kernel
	{
		public Delegate Method { get; }
		public GPU GPU { get; }
		public bool IsCompiled => GPU.IsCompiled(Method);
		public Kernel(GPU gpu, Delegate method)
		{
			GPU = gpu;
			Method = method;
		}
		public void Compile() => GPU.GetOrCompile(Method);
		public void Execute(KernelConfig config, params object[] parameters) => GPU.Execute(Method, config, parameters);
		public void Execute(int workItems, params object[] parameters) => GPU.Execute(Method, workItems, parameters);
	}
}