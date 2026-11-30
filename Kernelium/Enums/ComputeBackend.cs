namespace Kernelium.Enums;

/// <summary>Selects the execution backend used by a GPU instance.</summary>
public enum ComputeBackend
{
	OpenCL,
	Cuda,
	Cpu,
	Auto
}
