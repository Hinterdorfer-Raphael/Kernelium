using ILGPU;
using ILGPU.Runtime;

namespace Kernelium.Memory;

internal interface IArrayTransfers
{
	// Takes ownership of the allocation before starting any transfers.
	void TransferArray<T>(MemoryBuffer1D<T, Stride1D.Dense> buffer, T[] data,
		bool copyIn, bool copyOut) where T : unmanaged;
}
