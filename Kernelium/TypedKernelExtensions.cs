using ILGPU;

namespace Kernelium;

/// <summary>Launches typed 2D kernels that receive their logical extent as a first parameter.</summary>
public static class TypedKernelExtensions
{
	public static void Execute2D(this TypedKernel<Index2D> kernel,
		Index2D extent) =>
		kernel.Execute2D(extent.X, extent.Y, extent);

	public static Task Execute2DAsync(this TypedKernel<Index2D> kernel,
		Index2D extent) =>
		kernel.Execute2DAsync(extent.X, extent.Y, extent);

	public static void Execute2D<T1>(this TypedKernel<Index2D, T1> kernel,
		Index2D extent, KernelArgument<T1> argument1) =>
		kernel.Execute2D(extent.X, extent.Y, extent, argument1);

	public static Task Execute2DAsync<T1>(this TypedKernel<Index2D, T1> kernel,
		Index2D extent, KernelArgument<T1> argument1) =>
		kernel.Execute2DAsync(extent.X, extent.Y, extent, argument1);

	public static void Execute2D<T1, T2>(this TypedKernel<Index2D, T1, T2> kernel,
		Index2D extent, KernelArgument<T1> argument1, KernelArgument<T2> argument2) =>
		kernel.Execute2D(extent.X, extent.Y, extent, argument1, argument2);

	public static Task Execute2DAsync<T1, T2>(this TypedKernel<Index2D, T1, T2> kernel,
		Index2D extent, KernelArgument<T1> argument1, KernelArgument<T2> argument2) =>
		kernel.Execute2DAsync(extent.X, extent.Y, extent, argument1, argument2);

	public static void Execute2D<T1, T2, T3>(this TypedKernel<Index2D, T1, T2, T3> kernel,
		Index2D extent, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3) =>
		kernel.Execute2D(extent.X, extent.Y, extent, argument1, argument2, argument3);

	public static Task Execute2DAsync<T1, T2, T3>(this TypedKernel<Index2D, T1, T2, T3> kernel,
		Index2D extent, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3) =>
		kernel.Execute2DAsync(extent.X, extent.Y, extent, argument1, argument2, argument3);

	public static void Execute2D<T1, T2, T3, T4>(this TypedKernel<Index2D, T1, T2, T3, T4> kernel,
		Index2D extent, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4) =>
		kernel.Execute2D(extent.X, extent.Y, extent, argument1, argument2, argument3, argument4);

	public static Task Execute2DAsync<T1, T2, T3, T4>(this TypedKernel<Index2D, T1, T2, T3, T4> kernel,
		Index2D extent, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4) =>
		kernel.Execute2DAsync(extent.X, extent.Y, extent, argument1, argument2, argument3, argument4);

	public static void Execute2D<T1, T2, T3, T4, T5>(this TypedKernel<Index2D, T1, T2, T3, T4, T5> kernel,
		Index2D extent, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5) =>
		kernel.Execute2D(extent.X, extent.Y, extent, argument1, argument2, argument3, argument4, argument5);

	public static Task Execute2DAsync<T1, T2, T3, T4, T5>(this TypedKernel<Index2D, T1, T2, T3, T4, T5> kernel,
		Index2D extent, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5) =>
		kernel.Execute2DAsync(extent.X, extent.Y, extent, argument1, argument2, argument3, argument4, argument5);
}
