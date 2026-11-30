using ILGPU;

namespace Kernelium;

/// <summary>A kernel with no launch arguments.</summary>
public sealed class TypedKernel
{
	private readonly Kernel kernel;

	internal TypedKernel(Kernel kernel) => this.kernel = kernel;

	public bool IsCompiled => kernel.IsCompiled;

	public void Compile() => kernel.Compile();

	public void Execute(int workItems) =>
		kernel.Execute(workItems);

	public void Execute(KernelConfig config) =>
		kernel.Execute(config);

	public void Execute2D(int width, int height) =>
		kernel.Execute2D(width, height);

	public Task ExecuteAsync(int workItems) =>
		kernel.ExecuteAsync(workItems);

	public Task ExecuteAsync(KernelConfig config) =>
		kernel.ExecuteAsync(config);

	public Task Execute2DAsync(int width, int height) =>
		kernel.Execute2DAsync(width, height);
}

/// <summary>A kernel with 1 statically typed launch argument.</summary>
public sealed class TypedKernel<T1>
{
	private readonly Kernel kernel;

	internal TypedKernel(Kernel kernel) => this.kernel = kernel;

	public bool IsCompiled => kernel.IsCompiled;

	public void Compile() => kernel.Compile();

	public void Execute(int workItems, KernelArgument<T1> argument1) =>
		kernel.Execute(workItems, argument1.Value);

	public void Execute(KernelConfig config, KernelArgument<T1> argument1) =>
		kernel.Execute(config, argument1.Value);

	public void Execute2D(int width, int height, KernelArgument<T1> argument1) =>
		kernel.Execute2D(width, height, argument1.Value);

	public Task ExecuteAsync(int workItems, KernelArgument<T1> argument1) =>
		kernel.ExecuteAsync(workItems, argument1.Value);

	public Task ExecuteAsync(KernelConfig config, KernelArgument<T1> argument1) =>
		kernel.ExecuteAsync(config, argument1.Value);

	public Task Execute2DAsync(int width, int height, KernelArgument<T1> argument1) =>
		kernel.Execute2DAsync(width, height, argument1.Value);
}

/// <summary>A kernel with 2 statically typed launch arguments.</summary>
public sealed class TypedKernel<T1, T2>
{
	private readonly Kernel kernel;

	internal TypedKernel(Kernel kernel) => this.kernel = kernel;

	public bool IsCompiled => kernel.IsCompiled;

	public void Compile() => kernel.Compile();

	public void Execute(int workItems, KernelArgument<T1> argument1, KernelArgument<T2> argument2) =>
		kernel.Execute(workItems, argument1.Value, argument2.Value);

	public void Execute(KernelConfig config, KernelArgument<T1> argument1, KernelArgument<T2> argument2) =>
		kernel.Execute(config, argument1.Value, argument2.Value);

	public void Execute2D(int width, int height, KernelArgument<T1> argument1, KernelArgument<T2> argument2) =>
		kernel.Execute2D(width, height, argument1.Value, argument2.Value);

	public Task ExecuteAsync(int workItems, KernelArgument<T1> argument1, KernelArgument<T2> argument2) =>
		kernel.ExecuteAsync(workItems, argument1.Value, argument2.Value);

	public Task ExecuteAsync(KernelConfig config, KernelArgument<T1> argument1, KernelArgument<T2> argument2) =>
		kernel.ExecuteAsync(config, argument1.Value, argument2.Value);

	public Task Execute2DAsync(int width, int height, KernelArgument<T1> argument1, KernelArgument<T2> argument2) =>
		kernel.Execute2DAsync(width, height, argument1.Value, argument2.Value);
}

/// <summary>A kernel with 3 statically typed launch arguments.</summary>
public sealed class TypedKernel<T1, T2, T3>
{
	private readonly Kernel kernel;

	internal TypedKernel(Kernel kernel) => this.kernel = kernel;

	public bool IsCompiled => kernel.IsCompiled;

	public void Compile() => kernel.Compile();

	public void Execute(int workItems, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3) =>
		kernel.Execute(workItems, argument1.Value, argument2.Value, argument3.Value);

	public void Execute(KernelConfig config, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3) =>
		kernel.Execute(config, argument1.Value, argument2.Value, argument3.Value);

	public void Execute2D(int width, int height, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3) =>
		kernel.Execute2D(width, height, argument1.Value, argument2.Value, argument3.Value);

	public Task ExecuteAsync(int workItems, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3) =>
		kernel.ExecuteAsync(workItems, argument1.Value, argument2.Value, argument3.Value);

	public Task ExecuteAsync(KernelConfig config, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3) =>
		kernel.ExecuteAsync(config, argument1.Value, argument2.Value, argument3.Value);

	public Task Execute2DAsync(int width, int height, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3) =>
		kernel.Execute2DAsync(width, height, argument1.Value, argument2.Value, argument3.Value);
}

/// <summary>A kernel with 4 statically typed launch arguments.</summary>
public sealed class TypedKernel<T1, T2, T3, T4>
{
	private readonly Kernel kernel;

	internal TypedKernel(Kernel kernel) => this.kernel = kernel;

	public bool IsCompiled => kernel.IsCompiled;

	public void Compile() => kernel.Compile();

	public void Execute(int workItems, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4) =>
		kernel.Execute(workItems, argument1.Value, argument2.Value, argument3.Value, argument4.Value);

	public void Execute(KernelConfig config, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4) =>
		kernel.Execute(config, argument1.Value, argument2.Value, argument3.Value, argument4.Value);

	public void Execute2D(int width, int height, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4) =>
		kernel.Execute2D(width, height, argument1.Value, argument2.Value, argument3.Value, argument4.Value);

	public Task ExecuteAsync(int workItems, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4) =>
		kernel.ExecuteAsync(workItems, argument1.Value, argument2.Value, argument3.Value, argument4.Value);

	public Task ExecuteAsync(KernelConfig config, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4) =>
		kernel.ExecuteAsync(config, argument1.Value, argument2.Value, argument3.Value, argument4.Value);

	public Task Execute2DAsync(int width, int height, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4) =>
		kernel.Execute2DAsync(width, height, argument1.Value, argument2.Value, argument3.Value, argument4.Value);
}

/// <summary>A kernel with 5 statically typed launch arguments.</summary>
public sealed class TypedKernel<T1, T2, T3, T4, T5>
{
	private readonly Kernel kernel;

	internal TypedKernel(Kernel kernel) => this.kernel = kernel;

	public bool IsCompiled => kernel.IsCompiled;

	public void Compile() => kernel.Compile();

	public void Execute(int workItems, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5) =>
		kernel.Execute(workItems, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value);

	public void Execute(KernelConfig config, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5) =>
		kernel.Execute(config, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value);

	public void Execute2D(int width, int height, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5) =>
		kernel.Execute2D(width, height, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value);

	public Task ExecuteAsync(int workItems, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5) =>
		kernel.ExecuteAsync(workItems, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value);

	public Task ExecuteAsync(KernelConfig config, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5) =>
		kernel.ExecuteAsync(config, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value);

	public Task Execute2DAsync(int width, int height, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5) =>
		kernel.Execute2DAsync(width, height, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value);
}

/// <summary>A kernel with 6 statically typed launch arguments.</summary>
public sealed class TypedKernel<T1, T2, T3, T4, T5, T6>
{
	private readonly Kernel kernel;

	internal TypedKernel(Kernel kernel) => this.kernel = kernel;

	public bool IsCompiled => kernel.IsCompiled;

	public void Compile() => kernel.Compile();

	public void Execute(int workItems, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5, KernelArgument<T6> argument6) =>
		kernel.Execute(workItems, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value, argument6.Value);

	public void Execute(KernelConfig config, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5, KernelArgument<T6> argument6) =>
		kernel.Execute(config, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value, argument6.Value);

	public void Execute2D(int width, int height, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5, KernelArgument<T6> argument6) =>
		kernel.Execute2D(width, height, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value, argument6.Value);

	public Task ExecuteAsync(int workItems, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5, KernelArgument<T6> argument6) =>
		kernel.ExecuteAsync(workItems, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value, argument6.Value);

	public Task ExecuteAsync(KernelConfig config, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5, KernelArgument<T6> argument6) =>
		kernel.ExecuteAsync(config, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value, argument6.Value);

	public Task Execute2DAsync(int width, int height, KernelArgument<T1> argument1, KernelArgument<T2> argument2, KernelArgument<T3> argument3, KernelArgument<T4> argument4, KernelArgument<T5> argument5, KernelArgument<T6> argument6) =>
		kernel.Execute2DAsync(width, height, argument1.Value, argument2.Value, argument3.Value, argument4.Value, argument5.Value, argument6.Value);
}
