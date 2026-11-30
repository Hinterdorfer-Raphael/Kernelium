using Kernelium.Enums;

namespace Kernelium.DataTypes;

/// <summary>Host-observed information about an explicit buffer transfer.</summary>
/// <param name="Backend">The selected execution backend.</param>
/// <param name="DeviceName">The selected device name.</param>
/// <param name="IsUpload">Whether the transfer uploads host data.</param>
/// <param name="Bytes">The requested byte count.</param>
/// <param name="Elapsed">Host elapsed time, including queueing and cleanup.</param>
/// <param name="Error">The transfer exception, if the operation failed.</param>
public sealed record BufferTransferInfo(
	ComputeBackend Backend, string DeviceName, bool IsUpload, long Bytes, TimeSpan Elapsed, Exception? Error);
