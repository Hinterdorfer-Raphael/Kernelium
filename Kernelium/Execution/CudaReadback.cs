using System.Runtime.InteropServices;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;

namespace Kernelium.Execution;

internal static partial class CudaReadback
{
	internal static bool IsSupported => OperatingSystem.IsWindows() || OperatingSystem.IsLinux();

	internal static unsafe void Copy<T>(ArrayView<T> view, T[] destination) where T : unmanaged
	{
		// The synchronous driver call completes the copy before returning, so
		// the CLR only needs to pin the destination for the duration of the call.
		fixed (T* host = destination)
		{
			IntPtr device = view.LoadEffectiveAddressAsPtr();
			var bytes = new UIntPtr((ulong)CudaStaging.ByteCount<T>(destination.Length));
			var result = OperatingSystem.IsWindows()
				? CopyWindows((IntPtr)host, device, bytes)
				: CopyLinux((IntPtr)host, device, bytes);
			CudaException.ThrowIfFailed(result);
		}
	}

	[LibraryImport("nvcuda.dll", EntryPoint = "cuMemcpyDtoH_v2")]
	private static partial CudaError CopyWindows(IntPtr destination, IntPtr source, UIntPtr bytes);

	[LibraryImport("libcuda.so.1", EntryPoint = "cuMemcpyDtoH_v2")]
	private static partial CudaError CopyLinux(IntPtr destination, IntPtr source, UIntPtr bytes);
}
