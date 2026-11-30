namespace Kernelium.Enums;

/// <summary>Selects the execution backend used by a GPU instance.</summary>
public enum ComputeBackend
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
