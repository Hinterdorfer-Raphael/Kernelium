using ILGPU;
using Kernelium.Compilation;
using Kernelium.Enums;

namespace Kernelium
{
	/// <summary>A reusable kernel associated with a single GPU.</summary>
	/// <remarks>
	/// Match argument types to the kernel signature. Pass a one-dimensional host array, an
	/// <see cref="ArrayArgument"/> adapter, or a device buffer for an <see cref="ArrayView{T}"/> parameter.
	/// Plain host arrays are uploaded and copied back. Keep arrays and buffers available until the
	/// launch completes, and coordinate direct ILGPU work separately from Kernelium scheduling.
	/// Automatic sizing can pad the workload. Guard accesses against the logical dimensions.
	/// </remarks>
	public class Kernel
	{
		/// <summary>The delegate identifying the kernel method.</summary>
		public Delegate Method { get; }
		/// <summary>The GPU that owns this kernel's accelerator and compiled cache.</summary>
		public GPU GPU { get; }
		/// <summary>Gets whether this method currently has a compiled entry in the owning GPU's cache.</summary>
		/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
		public bool IsCompiled => GPU.IsCompiled(Method);
		internal CompilationStrategy Strategy { get; }

		/// <summary>Creates a kernel that compiles on first launch or on an explicit compile call.</summary>
		/// <param name="gpu">The GPU that will compile and execute this kernel.</param>
		/// <param name="method">A static method or a noncapturing lambda supported by ILGPU.</param>
		/// <exception cref="ArgumentNullException"><paramref name="gpu"/> or <paramref name="method"/> is null.</exception>
		/// <exception cref="ArgumentException">The delegate is multicast, captures state, or returns a value.</exception>
		/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
		public Kernel(GPU gpu, Delegate method) : this(gpu, method, CompilationStrategy.Lazy)
		{
		}

		internal Kernel(GPU gpu, Delegate method, CompilationStrategy strategy)
		{
			ArgumentNullException.ThrowIfNull(gpu);
			gpu.ThrowIfDisposed();
			if (!Enum.IsDefined(strategy))
				throw new ArgumentOutOfRangeException(nameof(strategy));
			KernelCompiler.ValidateKernel(method);
			Strategy = strategy;
			GPU = gpu;
			Method = method;
		}
		/// <summary>Compiles the kernel for its GPU or reuses an existing compiled entry.</summary>
		/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
		public void Compile() => GPU.GetOrCompile(Method);

		/// <summary>Runs the kernel with explicit grid and group dimensions.</summary>
		/// <param name="config">The grid and thread group dimensions.</param>
		/// <param name="parameters">The arguments in kernel signature order.</param>
		/// <exception cref="ArgumentNullException">The argument array or one of its entries is null.</exception>
		/// <exception cref="ArgumentException">An argument has the wrong type, belongs to a different accelerator, or the argument count is incorrect.</exception>
		/// <exception cref="InvalidOperationException">The kernel uses manual compilation and has no cached entry, or a resource is unsafe after an earlier failure.</exception>
		/// <exception cref="ObjectDisposedException">The owning GPU or a supplied buffer has been disposed.</exception>
		public void Execute(KernelConfig config, params object[] parameters) => GPU.Execute(this, config, parameters);
		/// <summary>Runs the kernel over a one-dimensional workload.</summary>
		/// <param name="workItems">The positive logical item count.</param>
		/// <param name="parameters">The arguments in kernel signature order.</param>
		/// <exception cref="ArgumentNullException">The argument array or one of its entries is null.</exception>
		/// <exception cref="ArgumentException">An argument has the wrong type, belongs to a different accelerator, or the argument count is incorrect.</exception>
		/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
		/// <exception cref="InvalidOperationException">The kernel uses manual compilation and has no cached entry, or a resource is unsafe after an earlier failure.</exception>
		/// <exception cref="ObjectDisposedException">The owning GPU or a supplied buffer has been disposed.</exception>
		public void Execute(int workItems, params object[] parameters) => GPU.Execute(this, workItems, parameters);
		/// <summary>Runs the kernel over a two-dimensional workload.</summary>
		/// <param name="width">The positive logical width.</param>
		/// <param name="height">The positive logical height.</param>
		/// <param name="parameters">The arguments in kernel signature order.</param>
		/// <exception cref="ArgumentNullException">The argument array or one of its entries is null.</exception>
		/// <exception cref="ArgumentException">An argument has the wrong type, belongs to a different accelerator, or the argument count is incorrect.</exception>
		/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
		/// <exception cref="InvalidOperationException">The kernel uses manual compilation and has no cached entry, or a resource is unsafe after an earlier failure.</exception>
		/// <exception cref="ObjectDisposedException">The owning GPU or a supplied buffer has been disposed.</exception>
		public void Execute2D(int width, int height, params object[] parameters) =>
			GPU.Execute2D(this, width, height, parameters);
		/// <summary>Submits the kernel over a one-dimensional workload.</summary>
		/// <param name="workItems">The positive logical item count.</param>
		/// <param name="parameters">The arguments in kernel signature order.</param>
		/// <returns>A task that completes after execution and any requested host copy-back. Launch failures fault the task.</returns>
		/// <exception cref="ArgumentNullException">The argument array or one of its entries is null.</exception>
		/// <exception cref="ArgumentException">An argument has the wrong type, belongs to a different accelerator, or the argument count is incorrect.</exception>
		/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
		/// <exception cref="InvalidOperationException">The kernel uses manual compilation and has no cached entry, or a resource is unsafe after an earlier failure.</exception>
		/// <exception cref="ObjectDisposedException">The owning GPU or a supplied buffer has been disposed.</exception>
		public Task ExecuteAsync(int workItems, params object[] parameters) =>
			GPU.ExecuteAsync(this, workItems, parameters);

		/// <summary>Submits the kernel with explicit grid and group dimensions.</summary>
		/// <param name="config">The grid and thread group dimensions.</param>
		/// <param name="parameters">The arguments in kernel signature order.</param>
		/// <returns>A task that completes after execution and any requested host copy-back. Launch failures fault the task.</returns>
		/// <exception cref="ArgumentNullException">The argument array or one of its entries is null.</exception>
		/// <exception cref="ArgumentException">An argument has the wrong type, belongs to a different accelerator, or the argument count is incorrect.</exception>
		/// <exception cref="InvalidOperationException">The kernel uses manual compilation and has no cached entry, or a resource is unsafe after an earlier failure.</exception>
		/// <exception cref="ObjectDisposedException">The owning GPU or a supplied buffer has been disposed.</exception>
		public Task ExecuteAsync(KernelConfig config, params object[] parameters) =>
			GPU.ExecuteAsync(this, config, parameters);

		/// <summary>Submits the kernel over a two-dimensional workload.</summary>
		/// <param name="width">The positive logical width.</param>
		/// <param name="height">The positive logical height.</param>
		/// <param name="parameters">The arguments in kernel signature order.</param>
		/// <returns>A task that completes after execution and any requested host copy-back. Launch failures fault the task.</returns>
		/// <exception cref="ArgumentNullException">The argument array or one of its entries is null.</exception>
		/// <exception cref="ArgumentException">An argument has the wrong type, belongs to a different accelerator, or the argument count is incorrect.</exception>
		/// <exception cref="ArgumentOutOfRangeException">A logical dimension is nonpositive or exceeds supported launch limits.</exception>
		/// <exception cref="InvalidOperationException">The kernel uses manual compilation and has no cached entry, or a resource is unsafe after an earlier failure.</exception>
		/// <exception cref="ObjectDisposedException">The owning GPU or a supplied buffer has been disposed.</exception>
		public Task Execute2DAsync(int width, int height, params object[] parameters) =>
			GPU.Execute2DAsync(this, width, height, parameters);

	}
}
