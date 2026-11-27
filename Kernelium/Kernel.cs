using System;
using System.Collections.Generic;
using System.Text;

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
		internal ILGPU.Runtime.Kernel GetCompiled() => GPU.GetOrCompile(Method);
	}
}
