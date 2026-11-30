using Kernelium.Enums;

namespace Kernelium.DataTypes;

/// <summary>Configures device selection, CUDA staging, and diagnostics for a GPU instance.</summary>
public class GPUConfiguration
{
	/// <summary>The backend to use. The default is automatic device selection.</summary>
	public ComputeBackend ComputeBackend { get; set; } = ComputeBackend.Auto;

	/// <summary>Compatibility alias for <see cref="ComputeBackend"/>.</summary>
	[Obsolete("Use ComputeBackend instead.")]
	public HardwareType HardwareType
	{
		get => (HardwareType)ComputeBackend;
		set => ComputeBackend = (ComputeBackend)value;
	}

	/// <summary>Index within the explicitly selected backend. Auto selects its own device.</summary>
	public int DeviceIndex { get; set; }

	/// <summary>Total CUDA pinned staging cache budget in bytes for this GPU. Zero disables caching.</summary>
	/// <remarks>The default is 128 MiB, allocated on demand and shared across streams. Transfers can use temporary pinned memory beyond the cache budget.</remarks>
	public long CudaPinnedStagingCacheBytes { get; set; } = 128L * 1024 * 1024;

	/// <summary>Optional callback invoked after a kernel execution completes or fails.</summary>
	/// <remarks>Calls can overlap when operations are concurrent. Kernelium ignores exceptions thrown by the callback.</remarks>
	public Action<KernelExecutionInfo>? ExecutionDiagnostics { get; set; }

	/// <summary>Optional callback for explicit buffer uploads and downloads.</summary>
	/// <remarks>Calls can overlap when operations are concurrent. Kernelium ignores exceptions thrown by the callback.</remarks>
	public Action<BufferTransferInfo>? BufferTransferDiagnostics { get; set; }
}
