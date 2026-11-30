using ILGPU;

namespace Kernelium;

/// <summary>A kernel with no launch arguments.</summary>
/// <summary>A reusable typed kernel with no parameters.</summary>
/// <remarks>See <see cref="Kernel"/> for launch and resource lifetime rules.</remarks>
public sealed class TypedKernel
{
	private readonly Kernel kernel;

	internal TypedKernel(Kernel kernel) => this.kernel = kernel;

	/// <inheritdoc cref="Kernel.IsCompiled"/>
	public bool IsCompiled => kernel.IsCompiled;

	/// <inheritdoc cref="Kernel.Compile"/>
	public void Compile() => kernel.Compile();

	/// <summary>Runs the kernel over a one-dimensional workload.</summary>
	/// <param name="workItems">The positive logical item count. Guard indices against this count after rounding.</param>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public void Execute(int workItems) =>
		kernel.Execute(workItems);

	/// <summary>Runs the kernel with explicit grid and group dimensions.</summary>
	/// <param name="config">The grid and thread group dimensions.</param>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public void Execute(KernelConfig config) =>
		kernel.Execute(config);

	/// <summary>Runs the kernel over a two-dimensional workload.</summary>
	/// <param name="width">The positive logical width.</param>
	/// <param name="height">The positive logical height. Guard both indices against the logical extent.</param>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public void Execute2D(int width, int height) =>
		kernel.Execute2D(width, height);

	/// <summary>Submits the kernel over a one-dimensional workload.</summary>
	/// <param name="workItems">The positive logical item count. Guard indices against this count after rounding.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public Task ExecuteAsync(int workItems) =>
		kernel.ExecuteAsync(workItems);

	/// <summary>Submits the kernel with explicit grid and group dimensions.</summary>
	/// <param name="config">The grid and thread group dimensions.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public Task ExecuteAsync(KernelConfig config) =>
		kernel.ExecuteAsync(config);

	/// <summary>Submits the kernel over a two-dimensional workload.</summary>
	/// <param name="width">The positive logical width.</param>
	/// <param name="height">The positive logical height. Guard both indices against the logical extent.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public Task Execute2DAsync(int width, int height) =>
		kernel.Execute2DAsync(width, height);
}

/// <summary>A kernel with 1 statically typed launch argument.</summary>
/// <summary>A reusable typed kernel with 1 parameter.</summary>
/// <typeparam name="T1">Type of kernel parameter 1.</typeparam>
/// <remarks>See <see cref="Kernel"/> for launch and resource lifetime rules.</remarks>
public sealed class TypedKernel<T1>
{
	private readonly Kernel kernel;

	internal TypedKernel(Kernel kernel) => this.kernel = kernel;

	/// <inheritdoc cref="Kernel.IsCompiled"/>
	public bool IsCompiled => kernel.IsCompiled;

	/// <inheritdoc cref="Kernel.Compile"/>
	public void Compile() => kernel.Compile();

	/// <summary>Runs the kernel over a one-dimensional workload.</summary>
	/// <param name="workItems">The positive logical item count. Guard indices against this count after rounding.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public void Execute(int workItems, KernelArgument<T1> argument1) =>
		kernel.Execute(workItems, argument1.Value);

	/// <summary>Runs the kernel with explicit grid and group dimensions.</summary>
	/// <param name="config">The grid and thread group dimensions.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public void Execute(KernelConfig config, KernelArgument<T1> argument1) =>
		kernel.Execute(config, argument1.Value);

	/// <summary>Runs the kernel over a two-dimensional workload.</summary>
	/// <param name="width">The positive logical width.</param>
	/// <param name="height">The positive logical height. Guard both indices against the logical extent.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public void Execute2D(int width, int height, KernelArgument<T1> argument1) =>
		kernel.Execute2D(width, height, argument1.Value);

	/// <summary>Submits the kernel over a one-dimensional workload.</summary>
	/// <param name="workItems">The positive logical item count. Guard indices against this count after rounding.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public Task ExecuteAsync(int workItems, KernelArgument<T1> argument1) =>
		kernel.ExecuteAsync(workItems, argument1.Value);

	/// <summary>Submits the kernel with explicit grid and group dimensions.</summary>
	/// <param name="config">The grid and thread group dimensions.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public Task ExecuteAsync(KernelConfig config, KernelArgument<T1> argument1) =>
		kernel.ExecuteAsync(config, argument1.Value);

	/// <summary>Submits the kernel over a two-dimensional workload.</summary>
	/// <param name="width">The positive logical width.</param>
	/// <param name="height">The positive logical height. Guard both indices against the logical extent.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public Task Execute2DAsync(int width, int height, KernelArgument<T1> argument1) =>
		kernel.Execute2DAsync(width, height, argument1.Value);
}

/// <summary>A kernel with 2 statically typed launch arguments.</summary>
/// <summary>A reusable typed kernel with 2 parameters.</summary>
/// <typeparam name="T1">Type of kernel parameter 1.</typeparam>
/// <typeparam name="T2">Type of kernel parameter 2.</typeparam>
/// <remarks>See <see cref="Kernel"/> for launch and resource lifetime rules.</remarks>
public sealed class TypedKernel<T1, T2>
{
	private readonly Kernel kernel;

	internal TypedKernel(Kernel kernel) => this.kernel = kernel;

	/// <inheritdoc cref="Kernel.IsCompiled"/>
	public bool IsCompiled => kernel.IsCompiled;

	/// <inheritdoc cref="Kernel.Compile"/>
	public void Compile() => kernel.Compile();

	/// <summary>Runs the kernel over a one-dimensional workload.</summary>
	/// <param name="workItems">The positive logical item count. Guard indices against this count after rounding.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public void Execute(int workItems, KernelArgument<T1> argument1, KernelArgument<T2> argument2) =>
		kernel.Execute(workItems, argument1.Value, argument2.Value);

	/// <summary>Runs the kernel with explicit grid and group dimensions.</summary>
	/// <param name="config">The grid and thread group dimensions.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public void Execute(KernelConfig config, KernelArgument<T1> argument1, KernelArgument<T2> argument2) =>
		kernel.Execute(config, argument1.Value, argument2.Value);

	/// <summary>Runs the kernel over a two-dimensional workload.</summary>
	/// <param name="width">The positive logical width.</param>
	/// <param name="height">The positive logical height. Guard both indices against the logical extent.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public void Execute2D(int width, int height, KernelArgument<T1> argument1, KernelArgument<T2> argument2) =>
		kernel.Execute2D(width, height, argument1.Value, argument2.Value);

	/// <summary>Submits the kernel over a one-dimensional workload.</summary>
	/// <param name="workItems">The positive logical item count. Guard indices against this count after rounding.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public Task ExecuteAsync(int workItems, KernelArgument<T1> argument1, KernelArgument<T2> argument2) =>
		kernel.ExecuteAsync(workItems, argument1.Value, argument2.Value);

	/// <summary>Submits the kernel with explicit grid and group dimensions.</summary>
	/// <param name="config">The grid and thread group dimensions.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public Task ExecuteAsync(KernelConfig config, KernelArgument<T1> argument1, KernelArgument<T2> argument2) =>
		kernel.ExecuteAsync(config, argument1.Value, argument2.Value);

	/// <summary>Submits the kernel over a two-dimensional workload.</summary>
	/// <param name="width">The positive logical width.</param>
	/// <param name="height">The positive logical height. Guard both indices against the logical extent.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public Task Execute2DAsync(int width, int height, KernelArgument<T1> argument1, KernelArgument<T2> argument2) =>
		kernel.Execute2DAsync(width, height, argument1.Value, argument2.Value);
}

/// <summary>A kernel with 3 statically typed launch arguments.</summary>
/// <summary>A reusable typed kernel with 3 parameters.</summary>
/// <typeparam name="T1">Type of kernel parameter 1.</typeparam>
/// <typeparam name="T2">Type of kernel parameter 2.</typeparam>
/// <typeparam name="T3">Type of kernel parameter 3.</typeparam>
/// <remarks>See <see cref="Kernel"/> for launch and resource lifetime rules.</remarks>
public sealed class TypedKernel<T1, T2, T3>
{
	private readonly Kernel kernel;

	internal TypedKernel(Kernel kernel) => this.kernel = kernel;

	/// <inheritdoc cref="Kernel.IsCompiled"/>
	public bool IsCompiled => kernel.IsCompiled;

	/// <inheritdoc cref="Kernel.Compile"/>
	public void Compile() => kernel.Compile();

	/// <summary>Runs the kernel over a one-dimensional workload.</summary>
	/// <param name="workItems">The positive logical item count. Guard indices against this count after rounding.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public void Execute(int workItems, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3) =>
		kernel.Execute(workItems, argument1.Value, argument2.Value, argument3.Value);

	/// <summary>Runs the kernel with explicit grid and group dimensions.</summary>
	/// <param name="config">The grid and thread group dimensions.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public void Execute(KernelConfig config, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3) =>
		kernel.Execute(config, argument1.Value, argument2.Value, argument3.Value);

	/// <summary>Runs the kernel over a two-dimensional workload.</summary>
	/// <param name="width">The positive logical width.</param>
	/// <param name="height">The positive logical height. Guard both indices against the logical extent.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public void Execute2D(int width, int height, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3) =>
		kernel.Execute2D(width, height, argument1.Value, argument2.Value, argument3.Value);

	/// <summary>Submits the kernel over a one-dimensional workload.</summary>
	/// <param name="workItems">The positive logical item count. Guard indices against this count after rounding.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public Task ExecuteAsync(int workItems, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3) =>
		kernel.ExecuteAsync(workItems, argument1.Value, argument2.Value, argument3.Value);

	/// <summary>Submits the kernel with explicit grid and group dimensions.</summary>
	/// <param name="config">The grid and thread group dimensions.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public Task ExecuteAsync(KernelConfig config, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3) =>
		kernel.ExecuteAsync(config, argument1.Value, argument2.Value, argument3.Value);

	/// <summary>Submits the kernel over a two-dimensional workload.</summary>
	/// <param name="width">The positive logical width.</param>
	/// <param name="height">The positive logical height. Guard both indices against the logical extent.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public Task Execute2DAsync(int width, int height, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3) =>
		kernel.Execute2DAsync(width, height, argument1.Value, argument2.Value, argument3.Value);
}

/// <summary>A kernel with 4 statically typed launch arguments.</summary>
/// <summary>A reusable typed kernel with 4 parameters.</summary>
/// <typeparam name="T1">Type of kernel parameter 1.</typeparam>
/// <typeparam name="T2">Type of kernel parameter 2.</typeparam>
/// <typeparam name="T3">Type of kernel parameter 3.</typeparam>
/// <typeparam name="T4">Type of kernel parameter 4.</typeparam>
/// <remarks>See <see cref="Kernel"/> for launch and resource lifetime rules.</remarks>
public sealed class TypedKernel<T1, T2, T3, T4>
{
	private readonly Kernel kernel;

	internal TypedKernel(Kernel kernel) => this.kernel = kernel;

	/// <inheritdoc cref="Kernel.IsCompiled"/>
	public bool IsCompiled => kernel.IsCompiled;

	/// <inheritdoc cref="Kernel.Compile"/>
	public void Compile() => kernel.Compile();

	/// <summary>Runs the kernel over a one-dimensional workload.</summary>
	/// <param name="workItems">The positive logical item count. Guard indices against this count after rounding.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <param name="argument4">Argument for kernel parameter 4.</param>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public void Execute(int workItems, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4) =>
		kernel.Execute(workItems, argument1.Value, argument2.Value, argument3.Value, argument4.Value);

	/// <summary>Runs the kernel with explicit grid and group dimensions.</summary>
	/// <param name="config">The grid and thread group dimensions.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <param name="argument4">Argument for kernel parameter 4.</param>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public void Execute(KernelConfig config, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4) =>
		kernel.Execute(config, argument1.Value, argument2.Value, argument3.Value, argument4.Value);

	/// <summary>Runs the kernel over a two-dimensional workload.</summary>
	/// <param name="width">The positive logical width.</param>
	/// <param name="height">The positive logical height. Guard both indices against the logical extent.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <param name="argument4">Argument for kernel parameter 4.</param>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public void Execute2D(int width, int height, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4) =>
		kernel.Execute2D(width, height, argument1.Value, argument2.Value, argument3.Value, argument4.Value);

	/// <summary>Submits the kernel over a one-dimensional workload.</summary>
	/// <param name="workItems">The positive logical item count. Guard indices against this count after rounding.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <param name="argument4">Argument for kernel parameter 4.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public Task ExecuteAsync(int workItems, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4) =>
		kernel.ExecuteAsync(workItems, argument1.Value, argument2.Value, argument3.Value, argument4.Value);

	/// <summary>Submits the kernel with explicit grid and group dimensions.</summary>
	/// <param name="config">The grid and thread group dimensions.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <param name="argument4">Argument for kernel parameter 4.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public Task ExecuteAsync(KernelConfig config, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4) =>
		kernel.ExecuteAsync(config, argument1.Value, argument2.Value, argument3.Value, argument4.Value);

	/// <summary>Submits the kernel over a two-dimensional workload.</summary>
	/// <param name="width">The positive logical width.</param>
	/// <param name="height">The positive logical height. Guard both indices against the logical extent.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <param name="argument4">Argument for kernel parameter 4.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public Task Execute2DAsync(int width, int height, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4) =>
		kernel.Execute2DAsync(width, height, argument1.Value, argument2.Value, argument3.Value, argument4.Value);
}

/// <summary>A kernel with 5 statically typed launch arguments.</summary>
/// <summary>A reusable typed kernel with 5 parameters.</summary>
/// <typeparam name="T1">Type of kernel parameter 1.</typeparam>
/// <typeparam name="T2">Type of kernel parameter 2.</typeparam>
/// <typeparam name="T3">Type of kernel parameter 3.</typeparam>
/// <typeparam name="T4">Type of kernel parameter 4.</typeparam>
/// <typeparam name="T5">Type of kernel parameter 5.</typeparam>
/// <remarks>See <see cref="Kernel"/> for launch and resource lifetime rules.</remarks>
public sealed class TypedKernel<T1, T2, T3, T4, T5>
{
	private readonly Kernel kernel;

	internal TypedKernel(Kernel kernel) => this.kernel = kernel;

	/// <inheritdoc cref="Kernel.IsCompiled"/>
	public bool IsCompiled => kernel.IsCompiled;

	/// <inheritdoc cref="Kernel.Compile"/>
	public void Compile() => kernel.Compile();

	/// <summary>Runs the kernel over a one-dimensional workload.</summary>
	/// <param name="workItems">The positive logical item count. Guard indices against this count after rounding.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <param name="argument4">Argument for kernel parameter 4.</param>
	/// <param name="argument5">Argument for kernel parameter 5.</param>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public void Execute(int workItems, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5) =>
		kernel.Execute(workItems, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value);

	/// <summary>Runs the kernel with explicit grid and group dimensions.</summary>
	/// <param name="config">The grid and thread group dimensions.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <param name="argument4">Argument for kernel parameter 4.</param>
	/// <param name="argument5">Argument for kernel parameter 5.</param>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public void Execute(KernelConfig config, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5) =>
		kernel.Execute(config, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value);

	/// <summary>Runs the kernel over a two-dimensional workload.</summary>
	/// <param name="width">The positive logical width.</param>
	/// <param name="height">The positive logical height. Guard both indices against the logical extent.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <param name="argument4">Argument for kernel parameter 4.</param>
	/// <param name="argument5">Argument for kernel parameter 5.</param>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public void Execute2D(int width, int height, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5) =>
		kernel.Execute2D(width, height, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value);

	/// <summary>Submits the kernel over a one-dimensional workload.</summary>
	/// <param name="workItems">The positive logical item count. Guard indices against this count after rounding.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <param name="argument4">Argument for kernel parameter 4.</param>
	/// <param name="argument5">Argument for kernel parameter 5.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public Task ExecuteAsync(int workItems, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5) =>
		kernel.ExecuteAsync(workItems, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value);

	/// <summary>Submits the kernel with explicit grid and group dimensions.</summary>
	/// <param name="config">The grid and thread group dimensions.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <param name="argument4">Argument for kernel parameter 4.</param>
	/// <param name="argument5">Argument for kernel parameter 5.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public Task ExecuteAsync(KernelConfig config, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5) =>
		kernel.ExecuteAsync(config, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value);

	/// <summary>Submits the kernel over a two-dimensional workload.</summary>
	/// <param name="width">The positive logical width.</param>
	/// <param name="height">The positive logical height. Guard both indices against the logical extent.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <param name="argument4">Argument for kernel parameter 4.</param>
	/// <param name="argument5">Argument for kernel parameter 5.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public Task Execute2DAsync(int width, int height, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5) =>
		kernel.Execute2DAsync(width, height, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value);
}

/// <summary>A kernel with 6 statically typed launch arguments.</summary>
/// <summary>A reusable typed kernel with 6 parameters.</summary>
/// <typeparam name="T1">Type of kernel parameter 1.</typeparam>
/// <typeparam name="T2">Type of kernel parameter 2.</typeparam>
/// <typeparam name="T3">Type of kernel parameter 3.</typeparam>
/// <typeparam name="T4">Type of kernel parameter 4.</typeparam>
/// <typeparam name="T5">Type of kernel parameter 5.</typeparam>
/// <typeparam name="T6">Type of kernel parameter 6.</typeparam>
/// <remarks>See <see cref="Kernel"/> for launch and resource lifetime rules.</remarks>
public sealed class TypedKernel<T1, T2, T3, T4, T5, T6>
{
	private readonly Kernel kernel;

	internal TypedKernel(Kernel kernel) => this.kernel = kernel;

	/// <inheritdoc cref="Kernel.IsCompiled"/>
	public bool IsCompiled => kernel.IsCompiled;

	/// <inheritdoc cref="Kernel.Compile"/>
	public void Compile() => kernel.Compile();

	/// <summary>Runs the kernel over a one-dimensional workload.</summary>
	/// <param name="workItems">The positive logical item count. Guard indices against this count after rounding.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <param name="argument4">Argument for kernel parameter 4.</param>
	/// <param name="argument5">Argument for kernel parameter 5.</param>
	/// <param name="argument6">Argument for kernel parameter 6.</param>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public void Execute(int workItems, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5, KernelArgument<T6> argument6) =>
		kernel.Execute(workItems, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value, argument6.Value);

	/// <summary>Runs the kernel with explicit grid and group dimensions.</summary>
	/// <param name="config">The grid and thread group dimensions.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <param name="argument4">Argument for kernel parameter 4.</param>
	/// <param name="argument5">Argument for kernel parameter 5.</param>
	/// <param name="argument6">Argument for kernel parameter 6.</param>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public void Execute(KernelConfig config, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5, KernelArgument<T6> argument6) =>
		kernel.Execute(config, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value, argument6.Value);

	/// <summary>Runs the kernel over a two-dimensional workload.</summary>
	/// <param name="width">The positive logical width.</param>
	/// <param name="height">The positive logical height. Guard both indices against the logical extent.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <param name="argument4">Argument for kernel parameter 4.</param>
	/// <param name="argument5">Argument for kernel parameter 5.</param>
	/// <param name="argument6">Argument for kernel parameter 6.</param>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public void Execute2D(int width, int height, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5, KernelArgument<T6> argument6) =>
		kernel.Execute2D(width, height, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value, argument6.Value);

	/// <summary>Submits the kernel over a one-dimensional workload.</summary>
	/// <param name="workItems">The positive logical item count. Guard indices against this count after rounding.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <param name="argument4">Argument for kernel parameter 4.</param>
	/// <param name="argument5">Argument for kernel parameter 5.</param>
	/// <param name="argument6">Argument for kernel parameter 6.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public Task ExecuteAsync(int workItems, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5, KernelArgument<T6> argument6) =>
		kernel.ExecuteAsync(workItems, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value, argument6.Value);

	/// <summary>Submits the kernel with explicit grid and group dimensions.</summary>
	/// <param name="config">The grid and thread group dimensions.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <param name="argument4">Argument for kernel parameter 4.</param>
	/// <param name="argument5">Argument for kernel parameter 5.</param>
	/// <param name="argument6">Argument for kernel parameter 6.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public Task ExecuteAsync(KernelConfig config, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5, KernelArgument<T6> argument6) =>
		kernel.ExecuteAsync(config, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value, argument6.Value);

	/// <summary>Submits the kernel over a two-dimensional workload.</summary>
	/// <param name="width">The positive logical width.</param>
	/// <param name="height">The positive logical height. Guard both indices against the logical extent.</param>
	/// <param name="argument1">Argument for kernel parameter 1.</param>
	/// <param name="argument2">Argument for kernel parameter 2.</param>
	/// <param name="argument3">Argument for kernel parameter 3.</param>
	/// <param name="argument4">Argument for kernel parameter 4.</param>
	/// <param name="argument5">Argument for kernel parameter 5.</param>
	/// <param name="argument6">Argument for kernel parameter 6.</param>
	/// <returns>A task that completes after execution and any requested host copy-back.</returns>
	/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
	/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
	public Task Execute2DAsync(int width, int height, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5, KernelArgument<T6> argument6) =>
		kernel.Execute2DAsync(width, height, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value, argument6.Value);
}
