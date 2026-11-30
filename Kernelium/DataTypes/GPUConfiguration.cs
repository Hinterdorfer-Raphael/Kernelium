using Kernelium.Enums;

namespace Kernelium.DataTypes;

public class GPUConfiguration
{
	public ComputeBackend ComputeBackend { get; set; } = ComputeBackend.Auto;

	[Obsolete("Use ComputeBackend instead.")]
	public HardwareType HardwareType
	{
		get => (HardwareType)ComputeBackend;
		set => ComputeBackend = (ComputeBackend)value;
	}

	/// <summary>Index within the explicitly selected backend. Auto selects its own device.</summary>
	public int DeviceIndex { get; set; }

	/// <summary>Total CUDA pinned staging cache budget in bytes for this GPU. Zero disables caching.</summary>
	public long CudaPinnedStagingCacheBytes { get; set; } = 128L * 1024 * 1024;

	/// <summary>Optional callback invoked after a kernel execution completes or fails.</summary>
	public Action<KernelExecutionInfo>? ExecutionDiagnostics { get; set; }

	/// <summary>Optional callback for explicit buffer uploads and downloads.</summary>
	public Action<BufferTransferInfo>? BufferTransferDiagnostics { get; set; }
}
