namespace Kernelium.Memory
{
	internal interface IGPUBuffer
	{
		ILGPU.IArrayView GetView();
	}
}
