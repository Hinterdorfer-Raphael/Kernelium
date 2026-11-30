using System.Reflection;
using ILGPU;
using Kernelium.Enums;

namespace Kernelium.DataTypes;

/// <summary>Host-observed information about one kernel execution.</summary>
/// <param name="Kernel">The method supplied to Kernelium.</param>
/// <param name="Backend">The backend that executed the operation.</param>
/// <param name="DeviceName">The selected device name.</param>
/// <param name="IsAsync">Whether the operation was submitted asynchronously.</param>
/// <param name="LaunchConfig">The resolved grid and group dimensions, when available.</param>
/// <param name="Elapsed">Host elapsed time including queueing, compilation, transfer, and cleanup.</param>
/// <param name="UploadBytes">Host-array upload bytes requested during marshalling.</param>
/// <param name="DownloadBytes">Host-array download bytes requested during marshalling.</param>
/// <param name="Error">The execution exception, when the operation failed.</param>
public sealed record KernelExecutionInfo(
	MethodInfo Kernel,
	ComputeBackend Backend,
	string DeviceName,
	bool IsAsync,
	KernelConfig? LaunchConfig,
	TimeSpan Elapsed,
	long UploadBytes,
	long DownloadBytes,
	Exception? Error)
{
	/// <summary>The method name, with compiler-generated local function names simplified.</summary>
	public string KernelName
	{
		get
		{
			string name = Kernel.Name;
			int prefix = name.IndexOf(">g__", StringComparison.Ordinal);
			if (name.StartsWith('<') && prefix >= 0)
			{
				int start = prefix + 4;
				int end = name.IndexOf('|', start);
				if (end > start)
					return name[start..end];
			}
			return name;
		}
	}
}
