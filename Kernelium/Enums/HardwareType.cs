using System;
using System.Collections.Generic;
using System.Text;

namespace Kernelium.Enums
{
	[Obsolete("Use ComputeBackend instead.")]
	public enum HardwareType
	{
		OpenCL,
		Cuda,
		Cpu,
		Auto
	}
}
