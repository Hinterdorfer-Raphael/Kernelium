using System;
using System.Collections.Generic;
using System.Text;

namespace Kernelium.Enums
{
	/// <summary>Compatibility names for <see cref="ComputeBackend"/>.</summary>
	[Obsolete("Use ComputeBackend instead.")]
	public enum HardwareType
	{
		/// <summary>Use an OpenCL device and its compatible runtime.</summary>
		OpenCL,
		/// <summary>Use an NVIDIA device and its CUDA driver.</summary>
		Cuda,
		/// <summary>Use the ILGPU CPU accelerator.</summary>
		Cpu,
		/// <summary>Let ILGPU select the preferred available device.</summary>
		Auto
	}
}
