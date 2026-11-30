using ILGPU;

namespace Kernelium;

/// <summary>Launches typed 2D kernels that receive their logical extent as a first parameter.</summary>
public static class TypedKernelExtensions
{
	/// <summary>Runs a 2D launch and passes the logical extent as the first kernel argument.</summary>
	/// <param name="kernel">The typed kernel to launch.</param>
	/// <param name="extent">The positive logical dimensions. Guard both global indices against this extent.</param>
	/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public static void Execute2D(this TypedKernel<Index2D> kernel,
		Index2D extent)
	{
		ArgumentNullException.ThrowIfNull(kernel);
		kernel.Execute2D(extent.X, extent.Y, extent);
	}

	/// <summary>Submits a 2D launch and passes the logical extent as the first kernel argument.</summary>
	/// <param name="kernel">The typed kernel to launch.</param>
	/// <param name="extent">The positive logical dimensions. Guard both global indices against this extent.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public static Task Execute2DAsync(this TypedKernel<Index2D> kernel,
		Index2D extent)
	{
		ArgumentNullException.ThrowIfNull(kernel);
		return kernel.Execute2DAsync(extent.X, extent.Y, extent);
	}

	/// <summary>Runs a 2D launch and passes the logical extent as the first kernel argument.</summary>
	/// <typeparam name="T1">Type of kernel parameter 2.</typeparam>
	/// <param name="kernel">The typed kernel to launch.</param>
	/// <param name="extent">The positive logical dimensions. Guard both global indices against this extent.</param>
	/// <param name="argument1">Argument for kernel parameter 2.</param>
	/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public static void Execute2D<T1>(this TypedKernel<Index2D, T1> kernel,
		Index2D extent, KernelArgument<T1> argument1)
	{
		ArgumentNullException.ThrowIfNull(kernel);
		kernel.Execute2D(extent.X, extent.Y, extent, argument1);
	}

	/// <summary>Submits a 2D launch and passes the logical extent as the first kernel argument.</summary>
	/// <typeparam name="T1">Type of kernel parameter 2.</typeparam>
	/// <param name="kernel">The typed kernel to launch.</param>
	/// <param name="extent">The positive logical dimensions. Guard both global indices against this extent.</param>
	/// <param name="argument1">Argument for kernel parameter 2.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public static Task Execute2DAsync<T1>(this TypedKernel<Index2D, T1> kernel,
		Index2D extent, KernelArgument<T1> argument1)
	{
		ArgumentNullException.ThrowIfNull(kernel);
		return kernel.Execute2DAsync(extent.X, extent.Y, extent, argument1);
	}

	/// <summary>Runs a 2D launch and passes the logical extent as the first kernel argument.</summary>
	/// <typeparam name="T1">Type of kernel parameter 2.</typeparam>
	/// <typeparam name="T2">Type of kernel parameter 3.</typeparam>
	/// <param name="kernel">The typed kernel to launch.</param>
	/// <param name="extent">The positive logical dimensions. Guard both global indices against this extent.</param>
	/// <param name="argument1">Argument for kernel parameter 2.</param>
	/// <param name="argument2">Argument for kernel parameter 3.</param>
	/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public static void Execute2D<T1, T2>(this TypedKernel<Index2D, T1, T2> kernel,
		Index2D extent, KernelArgument<T1> argument1, KernelArgument<T2> argument2)
	{
		ArgumentNullException.ThrowIfNull(kernel);
		kernel.Execute2D(extent.X, extent.Y, extent, argument1, argument2);
	}

	/// <summary>Submits a 2D launch and passes the logical extent as the first kernel argument.</summary>
	/// <typeparam name="T1">Type of kernel parameter 2.</typeparam>
	/// <typeparam name="T2">Type of kernel parameter 3.</typeparam>
	/// <param name="kernel">The typed kernel to launch.</param>
	/// <param name="extent">The positive logical dimensions. Guard both global indices against this extent.</param>
	/// <param name="argument1">Argument for kernel parameter 2.</param>
	/// <param name="argument2">Argument for kernel parameter 3.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public static Task Execute2DAsync<T1, T2>(this TypedKernel<Index2D, T1, T2> kernel,
		Index2D extent, KernelArgument<T1> argument1, KernelArgument<T2> argument2)
	{
		ArgumentNullException.ThrowIfNull(kernel);
		return kernel.Execute2DAsync(extent.X, extent.Y, extent, argument1, argument2);
	}

	/// <summary>Runs a 2D launch and passes the logical extent as the first kernel argument.</summary>
	/// <typeparam name="T1">Type of kernel parameter 2.</typeparam>
	/// <typeparam name="T2">Type of kernel parameter 3.</typeparam>
	/// <typeparam name="T3">Type of kernel parameter 4.</typeparam>
	/// <param name="kernel">The typed kernel to launch.</param>
	/// <param name="extent">The positive logical dimensions. Guard both global indices against this extent.</param>
	/// <param name="argument1">Argument for kernel parameter 2.</param>
	/// <param name="argument2">Argument for kernel parameter 3.</param>
	/// <param name="argument3">Argument for kernel parameter 4.</param>
	/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public static void Execute2D<T1, T2, T3>(this TypedKernel<Index2D, T1, T2, T3> kernel,
		Index2D extent, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3)
	{
		ArgumentNullException.ThrowIfNull(kernel);
		kernel.Execute2D(extent.X, extent.Y, extent, argument1, argument2, argument3);
	}

	/// <summary>Submits a 2D launch and passes the logical extent as the first kernel argument.</summary>
	/// <typeparam name="T1">Type of kernel parameter 2.</typeparam>
	/// <typeparam name="T2">Type of kernel parameter 3.</typeparam>
	/// <typeparam name="T3">Type of kernel parameter 4.</typeparam>
	/// <param name="kernel">The typed kernel to launch.</param>
	/// <param name="extent">The positive logical dimensions. Guard both global indices against this extent.</param>
	/// <param name="argument1">Argument for kernel parameter 2.</param>
	/// <param name="argument2">Argument for kernel parameter 3.</param>
	/// <param name="argument3">Argument for kernel parameter 4.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public static Task Execute2DAsync<T1, T2, T3>(this TypedKernel<Index2D, T1, T2, T3> kernel,
		Index2D extent, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3)
	{
		ArgumentNullException.ThrowIfNull(kernel);
		return kernel.Execute2DAsync(extent.X, extent.Y, extent, argument1, argument2, argument3);
	}

	/// <summary>Runs a 2D launch and passes the logical extent as the first kernel argument.</summary>
	/// <typeparam name="T1">Type of kernel parameter 2.</typeparam>
	/// <typeparam name="T2">Type of kernel parameter 3.</typeparam>
	/// <typeparam name="T3">Type of kernel parameter 4.</typeparam>
	/// <typeparam name="T4">Type of kernel parameter 5.</typeparam>
	/// <param name="kernel">The typed kernel to launch.</param>
	/// <param name="extent">The positive logical dimensions. Guard both global indices against this extent.</param>
	/// <param name="argument1">Argument for kernel parameter 2.</param>
	/// <param name="argument2">Argument for kernel parameter 3.</param>
	/// <param name="argument3">Argument for kernel parameter 4.</param>
	/// <param name="argument4">Argument for kernel parameter 5.</param>
	/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public static void Execute2D<T1, T2, T3, T4>(this TypedKernel<Index2D, T1, T2, T3, T4> kernel,
		Index2D extent, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4)
	{
		ArgumentNullException.ThrowIfNull(kernel);
		kernel.Execute2D(extent.X, extent.Y, extent, argument1, argument2, argument3, argument4);
	}

	/// <summary>Submits a 2D launch and passes the logical extent as the first kernel argument.</summary>
	/// <typeparam name="T1">Type of kernel parameter 2.</typeparam>
	/// <typeparam name="T2">Type of kernel parameter 3.</typeparam>
	/// <typeparam name="T3">Type of kernel parameter 4.</typeparam>
	/// <typeparam name="T4">Type of kernel parameter 5.</typeparam>
	/// <param name="kernel">The typed kernel to launch.</param>
	/// <param name="extent">The positive logical dimensions. Guard both global indices against this extent.</param>
	/// <param name="argument1">Argument for kernel parameter 2.</param>
	/// <param name="argument2">Argument for kernel parameter 3.</param>
	/// <param name="argument3">Argument for kernel parameter 4.</param>
	/// <param name="argument4">Argument for kernel parameter 5.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public static Task Execute2DAsync<T1, T2, T3, T4>(this TypedKernel<Index2D, T1, T2, T3, T4> kernel,
		Index2D extent, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4)
	{
		ArgumentNullException.ThrowIfNull(kernel);
		return kernel.Execute2DAsync(extent.X, extent.Y, extent, argument1, argument2, argument3, argument4);
	}

	/// <summary>Runs a 2D launch and passes the logical extent as the first kernel argument.</summary>
	/// <typeparam name="T1">Type of kernel parameter 2.</typeparam>
	/// <typeparam name="T2">Type of kernel parameter 3.</typeparam>
	/// <typeparam name="T3">Type of kernel parameter 4.</typeparam>
	/// <typeparam name="T4">Type of kernel parameter 5.</typeparam>
	/// <typeparam name="T5">Type of kernel parameter 6.</typeparam>
	/// <param name="kernel">The typed kernel to launch.</param>
	/// <param name="extent">The positive logical dimensions. Guard both global indices against this extent.</param>
	/// <param name="argument1">Argument for kernel parameter 2.</param>
	/// <param name="argument2">Argument for kernel parameter 3.</param>
	/// <param name="argument3">Argument for kernel parameter 4.</param>
	/// <param name="argument4">Argument for kernel parameter 5.</param>
	/// <param name="argument5">Argument for kernel parameter 6.</param>
	/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public static void Execute2D<T1, T2, T3, T4, T5>(this TypedKernel<Index2D, T1, T2, T3, T4, T5> kernel,
		Index2D extent, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5)
	{
		ArgumentNullException.ThrowIfNull(kernel);
		kernel.Execute2D(extent.X, extent.Y, extent, argument1, argument2, argument3, argument4, argument5);
	}

	/// <summary>Submits a 2D launch and passes the logical extent as the first kernel argument.</summary>
	/// <typeparam name="T1">Type of kernel parameter 2.</typeparam>
	/// <typeparam name="T2">Type of kernel parameter 3.</typeparam>
	/// <typeparam name="T3">Type of kernel parameter 4.</typeparam>
	/// <typeparam name="T4">Type of kernel parameter 5.</typeparam>
	/// <typeparam name="T5">Type of kernel parameter 6.</typeparam>
	/// <param name="kernel">The typed kernel to launch.</param>
	/// <param name="extent">The positive logical dimensions. Guard both global indices against this extent.</param>
	/// <param name="argument1">Argument for kernel parameter 2.</param>
	/// <param name="argument2">Argument for kernel parameter 3.</param>
	/// <param name="argument3">Argument for kernel parameter 4.</param>
	/// <param name="argument4">Argument for kernel parameter 5.</param>
	/// <param name="argument5">Argument for kernel parameter 6.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public static Task Execute2DAsync<T1, T2, T3, T4, T5>(this TypedKernel<Index2D, T1, T2, T3, T4, T5> kernel,
		Index2D extent, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5)
	{
		ArgumentNullException.ThrowIfNull(kernel);
		return kernel.Execute2DAsync(extent.X, extent.Y, extent, argument1, argument2, argument3, argument4, argument5);
	}
}
