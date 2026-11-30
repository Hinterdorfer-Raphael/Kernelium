using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using ILGPU.Runtime.Cuda;
using ILGPU.Runtime.OpenCL;
using Kernelium.DataTypes;
using Kernelium.Enums;
using Kernelium.Compilation;
using Kernelium.Execution;
using Kernelium.Memory;

namespace Kernelium
{
	/// <summary>Owns an ILGPU accelerator and schedules Kernelium work on it.</summary>
	/// <remarks>
	/// Kernelium coordinates concurrent launches and transfers that share tracked resources.
	/// Callers must coordinate direct ILGPU commands and host-side access to arrays in use by a launch.
	/// Dispose this instance when its kernels and buffers are no longer needed.
	/// </remarks>
	public class GPU : IDisposable
	{
		private readonly Context context;
		private readonly Accelerator accelerator;
		private readonly KernelCompiler compiler;
		private readonly KernelExecutor executor;
		private readonly DeviceOperations operations;

		/// <summary>Information and capabilities for the selected device.</summary>
		public Device Device => accelerator.Device;

		/// <summary>The ILGPU accelerator owned by this GPU instance.</summary>
		/// <remarks>Keep this GPU alive while issuing direct ILGPU commands. The GPU owns disposal of the accelerator.</remarks>
		public Accelerator Accelerator => accelerator;

		/// <summary>Creates a GPU instance with its own ILGPU context and accelerator.</summary>
		/// <param name="config">Device and execution settings. Null uses the default configuration.</param>
		/// <exception cref="ArgumentOutOfRangeException">The CUDA staging cache budget is negative.</exception>
		/// <exception cref="NotSupportedException">The configured backend value is undefined.</exception>
		public GPU(GPUConfiguration? config = null)
		{
			config ??= new GPUConfiguration();
			long stagingBudget = config.CudaPinnedStagingCacheBytes;
			ArgumentOutOfRangeException.ThrowIfNegative(stagingBudget, nameof(config.CudaPinnedStagingCacheBytes));

			context = Context.CreateDefault();
			try
			{
				accelerator = config.ComputeBackend switch
				{
					ComputeBackend.Cuda => context.CreateCudaAccelerator(config.DeviceIndex),
					ComputeBackend.OpenCL => context.CreateCLAccelerator(config.DeviceIndex),
					ComputeBackend.Cpu => context.CreateCPUAccelerator(config.DeviceIndex),
					ComputeBackend.Auto => context.GetPreferredDevice(false).CreateAccelerator(context),
					_ => throw new NotSupportedException()
				};
				operations = new DeviceOperations(accelerator, stagingBudget, config.BufferTransferDiagnostics);
				compiler = new KernelCompiler(accelerator);
				var marshaller = new ParameterMarshaller(accelerator);
				executor = new KernelExecutor(
					accelerator,
					compiler,
					marshaller,
					operations,
					config.ExecutionDiagnostics
				);
			}
			catch
			{
				DisposeAcceleratorAndContext();
				throw;
			}
		}
		/// <inheritdoc cref="CreateKernel(Delegate, bool)"/>
		[Obsolete("Use CreateKernel instead.")]
		public Kernel GenerateKernel(Delegate kernel, bool precompile = true) =>
			CreateKernel(kernel, precompile);

		/// <summary>Creates a reusable kernel whose arguments are checked at launch.</summary>
		/// <param name="kernel">A static method or a noncapturing lambda supported by ILGPU.</param>
		/// <param name="strategy">When to compile the kernel. The default is eager compilation.</param>
		/// <returns>A kernel associated with this GPU.</returns>
		/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
		/// <exception cref="ArgumentException">The delegate is multicast, captures state, or returns a value.</exception>
		/// <exception cref="ArgumentOutOfRangeException"><paramref name="strategy"/> is undefined.</exception>
		/// <exception cref="ObjectDisposedException">This GPU has been disposed.</exception>
		public Kernel CreateKernel(Delegate kernel, CompilationStrategy strategy = CompilationStrategy.Eager)
		{
			var instance = new Kernel(this, kernel, strategy);
			if (strategy == CompilationStrategy.Eager)
				instance.Compile();
			return instance;
		}

		/// <summary>Creates a reusable kernel whose arguments are checked at launch.</summary>
		/// <param name="kernel">A static method or a noncapturing lambda supported by ILGPU.</param>
		/// <param name="precompile">True to compile during creation. False to compile on first launch.</param>
		/// <returns>A kernel associated with this GPU.</returns>
		/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
		/// <exception cref="ArgumentException">The delegate is multicast, captures state, or returns a value.</exception>
		/// <exception cref="ObjectDisposedException">This GPU has been disposed.</exception>
		public Kernel CreateKernel(Delegate kernel, bool precompile) =>
			CreateKernel(kernel, precompile ? CompilationStrategy.Eager : CompilationStrategy.Lazy);

		/// <summary>Creates a reusable kernel with typed arguments.</summary>
		/// <param name="kernel">A static method or a noncapturing lambda supported by ILGPU.</param>
		/// <param name="strategy">When to compile the kernel. The default is eager compilation.</param>
		/// <returns>A kernel associated with this GPU.</returns>
		/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
		/// <exception cref="ArgumentException">The delegate is multicast or captures state.</exception>
		/// <exception cref="ArgumentOutOfRangeException"><paramref name="strategy"/> is undefined.</exception>
		/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
		public TypedKernel CreateTypedKernel(Action kernel, CompilationStrategy strategy = CompilationStrategy.Eager) =>
			new(CreateKernel(kernel, strategy));

		/// <summary>Creates a reusable kernel with typed arguments.</summary>
		/// <param name="kernel">A static method or a noncapturing lambda supported by ILGPU.</param>
		/// <param name="precompile">True to compile during creation. False to compile on first launch.</param>
		/// <returns>A kernel associated with this GPU.</returns>
		/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
		/// <exception cref="ArgumentException">The delegate is multicast or captures state.</exception>
		/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
		public TypedKernel CreateTypedKernel(Action kernel, bool precompile) =>
			new(CreateKernel(kernel, precompile));

		/// <summary>Creates a reusable kernel with typed arguments.</summary>
		/// <typeparam name="T1">Type of kernel parameter 1.</typeparam>
		/// <param name="kernel">A static method or a noncapturing lambda supported by ILGPU.</param>
		/// <param name="strategy">When to compile the kernel. The default is eager compilation.</param>
		/// <returns>A kernel associated with this GPU.</returns>
		/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
		/// <exception cref="ArgumentException">The delegate is multicast or captures state.</exception>
		/// <exception cref="ArgumentOutOfRangeException"><paramref name="strategy"/> is undefined.</exception>
		/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
		public TypedKernel<T1> CreateTypedKernel<T1>(Action<T1> kernel, CompilationStrategy strategy = CompilationStrategy.Eager) =>
			new(CreateKernel(kernel, strategy));

		/// <summary>Creates a reusable kernel with typed arguments.</summary>
		/// <typeparam name="T1">Type of kernel parameter 1.</typeparam>
		/// <param name="kernel">A static method or a noncapturing lambda supported by ILGPU.</param>
		/// <param name="precompile">True to compile during creation. False to compile on first launch.</param>
		/// <returns>A kernel associated with this GPU.</returns>
		/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
		/// <exception cref="ArgumentException">The delegate is multicast or captures state.</exception>
		/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
		public TypedKernel<T1> CreateTypedKernel<T1>(Action<T1> kernel, bool precompile) =>
			new(CreateKernel(kernel, precompile));

		/// <summary>Creates a reusable kernel with typed arguments.</summary>
		/// <typeparam name="T1">Type of kernel parameter 1.</typeparam>
		/// <typeparam name="T2">Type of kernel parameter 2.</typeparam>
		/// <param name="kernel">A static method or a noncapturing lambda supported by ILGPU.</param>
		/// <param name="strategy">When to compile the kernel. The default is eager compilation.</param>
		/// <returns>A kernel associated with this GPU.</returns>
		/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
		/// <exception cref="ArgumentException">The delegate is multicast or captures state.</exception>
		/// <exception cref="ArgumentOutOfRangeException"><paramref name="strategy"/> is undefined.</exception>
		/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
		public TypedKernel<T1, T2> CreateTypedKernel<T1, T2>(Action<T1, T2> kernel, CompilationStrategy strategy = CompilationStrategy.Eager) =>
			new(CreateKernel(kernel, strategy));

		/// <summary>Creates a reusable kernel with typed arguments.</summary>
		/// <typeparam name="T1">Type of kernel parameter 1.</typeparam>
		/// <typeparam name="T2">Type of kernel parameter 2.</typeparam>
		/// <param name="kernel">A static method or a noncapturing lambda supported by ILGPU.</param>
		/// <param name="precompile">True to compile during creation. False to compile on first launch.</param>
		/// <returns>A kernel associated with this GPU.</returns>
		/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
		/// <exception cref="ArgumentException">The delegate is multicast or captures state.</exception>
		/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
		public TypedKernel<T1, T2> CreateTypedKernel<T1, T2>(Action<T1, T2> kernel, bool precompile) =>
			new(CreateKernel(kernel, precompile));

		/// <summary>Creates a reusable kernel with typed arguments.</summary>
		/// <typeparam name="T1">Type of kernel parameter 1.</typeparam>
		/// <typeparam name="T2">Type of kernel parameter 2.</typeparam>
		/// <typeparam name="T3">Type of kernel parameter 3.</typeparam>
		/// <param name="kernel">A static method or a noncapturing lambda supported by ILGPU.</param>
		/// <param name="strategy">When to compile the kernel. The default is eager compilation.</param>
		/// <returns>A kernel associated with this GPU.</returns>
		/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
		/// <exception cref="ArgumentException">The delegate is multicast or captures state.</exception>
		/// <exception cref="ArgumentOutOfRangeException"><paramref name="strategy"/> is undefined.</exception>
		/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
		public TypedKernel<T1, T2, T3> CreateTypedKernel<T1, T2, T3>(Action<T1, T2, T3> kernel, CompilationStrategy strategy = CompilationStrategy.Eager) =>
			new(CreateKernel(kernel, strategy));

		/// <summary>Creates a reusable kernel with typed arguments.</summary>
		/// <typeparam name="T1">Type of kernel parameter 1.</typeparam>
		/// <typeparam name="T2">Type of kernel parameter 2.</typeparam>
		/// <typeparam name="T3">Type of kernel parameter 3.</typeparam>
		/// <param name="kernel">A static method or a noncapturing lambda supported by ILGPU.</param>
		/// <param name="precompile">True to compile during creation. False to compile on first launch.</param>
		/// <returns>A kernel associated with this GPU.</returns>
		/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
		/// <exception cref="ArgumentException">The delegate is multicast or captures state.</exception>
		/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
		public TypedKernel<T1, T2, T3> CreateTypedKernel<T1, T2, T3>(Action<T1, T2, T3> kernel, bool precompile) =>
			new(CreateKernel(kernel, precompile));

		/// <summary>Creates a reusable kernel with typed arguments.</summary>
		/// <typeparam name="T1">Type of kernel parameter 1.</typeparam>
		/// <typeparam name="T2">Type of kernel parameter 2.</typeparam>
		/// <typeparam name="T3">Type of kernel parameter 3.</typeparam>
		/// <typeparam name="T4">Type of kernel parameter 4.</typeparam>
		/// <param name="kernel">A static method or a noncapturing lambda supported by ILGPU.</param>
		/// <param name="strategy">When to compile the kernel. The default is eager compilation.</param>
		/// <returns>A kernel associated with this GPU.</returns>
		/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
		/// <exception cref="ArgumentException">The delegate is multicast or captures state.</exception>
		/// <exception cref="ArgumentOutOfRangeException"><paramref name="strategy"/> is undefined.</exception>
		/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
		public TypedKernel<T1, T2, T3, T4> CreateTypedKernel<T1, T2, T3, T4>(Action<T1, T2, T3, T4> kernel, CompilationStrategy strategy = CompilationStrategy.Eager) =>
			new(CreateKernel(kernel, strategy));

		/// <summary>Creates a reusable kernel with typed arguments.</summary>
		/// <typeparam name="T1">Type of kernel parameter 1.</typeparam>
		/// <typeparam name="T2">Type of kernel parameter 2.</typeparam>
		/// <typeparam name="T3">Type of kernel parameter 3.</typeparam>
		/// <typeparam name="T4">Type of kernel parameter 4.</typeparam>
		/// <param name="kernel">A static method or a noncapturing lambda supported by ILGPU.</param>
		/// <param name="precompile">True to compile during creation. False to compile on first launch.</param>
		/// <returns>A kernel associated with this GPU.</returns>
		/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
		/// <exception cref="ArgumentException">The delegate is multicast or captures state.</exception>
		/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
		public TypedKernel<T1, T2, T3, T4> CreateTypedKernel<T1, T2, T3, T4>(Action<T1, T2, T3, T4> kernel, bool precompile) =>
			new(CreateKernel(kernel, precompile));

		/// <summary>Creates a reusable kernel with typed arguments.</summary>
		/// <typeparam name="T1">Type of kernel parameter 1.</typeparam>
		/// <typeparam name="T2">Type of kernel parameter 2.</typeparam>
		/// <typeparam name="T3">Type of kernel parameter 3.</typeparam>
		/// <typeparam name="T4">Type of kernel parameter 4.</typeparam>
		/// <typeparam name="T5">Type of kernel parameter 5.</typeparam>
		/// <param name="kernel">A static method or a noncapturing lambda supported by ILGPU.</param>
		/// <param name="strategy">When to compile the kernel. The default is eager compilation.</param>
		/// <returns>A kernel associated with this GPU.</returns>
		/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
		/// <exception cref="ArgumentException">The delegate is multicast or captures state.</exception>
		/// <exception cref="ArgumentOutOfRangeException"><paramref name="strategy"/> is undefined.</exception>
		/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
		public TypedKernel<T1, T2, T3, T4, T5> CreateTypedKernel<T1, T2, T3, T4, T5>(Action<T1, T2, T3, T4, T5> kernel, CompilationStrategy strategy = CompilationStrategy.Eager) =>
			new(CreateKernel(kernel, strategy));

		/// <summary>Creates a reusable kernel with typed arguments.</summary>
		/// <typeparam name="T1">Type of kernel parameter 1.</typeparam>
		/// <typeparam name="T2">Type of kernel parameter 2.</typeparam>
		/// <typeparam name="T3">Type of kernel parameter 3.</typeparam>
		/// <typeparam name="T4">Type of kernel parameter 4.</typeparam>
		/// <typeparam name="T5">Type of kernel parameter 5.</typeparam>
		/// <param name="kernel">A static method or a noncapturing lambda supported by ILGPU.</param>
		/// <param name="precompile">True to compile during creation. False to compile on first launch.</param>
		/// <returns>A kernel associated with this GPU.</returns>
		/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
		/// <exception cref="ArgumentException">The delegate is multicast or captures state.</exception>
		/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
		public TypedKernel<T1, T2, T3, T4, T5> CreateTypedKernel<T1, T2, T3, T4, T5>(Action<T1, T2, T3, T4, T5> kernel, bool precompile) =>
			new(CreateKernel(kernel, precompile));

		/// <summary>Creates a reusable kernel with typed arguments.</summary>
		/// <typeparam name="T1">Type of kernel parameter 1.</typeparam>
		/// <typeparam name="T2">Type of kernel parameter 2.</typeparam>
		/// <typeparam name="T3">Type of kernel parameter 3.</typeparam>
		/// <typeparam name="T4">Type of kernel parameter 4.</typeparam>
		/// <typeparam name="T5">Type of kernel parameter 5.</typeparam>
		/// <typeparam name="T6">Type of kernel parameter 6.</typeparam>
		/// <param name="kernel">A static method or a noncapturing lambda supported by ILGPU.</param>
		/// <param name="strategy">When to compile the kernel. The default is eager compilation.</param>
		/// <returns>A kernel associated with this GPU.</returns>
		/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
		/// <exception cref="ArgumentException">The delegate is multicast or captures state.</exception>
		/// <exception cref="ArgumentOutOfRangeException"><paramref name="strategy"/> is undefined.</exception>
		/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
		public TypedKernel<T1, T2, T3, T4, T5, T6> CreateTypedKernel<T1, T2, T3, T4, T5, T6>(Action<T1, T2, T3, T4, T5, T6> kernel, CompilationStrategy strategy = CompilationStrategy.Eager) =>
			new(CreateKernel(kernel, strategy));

		/// <summary>Creates a reusable kernel with typed arguments.</summary>
		/// <typeparam name="T1">Type of kernel parameter 1.</typeparam>
		/// <typeparam name="T2">Type of kernel parameter 2.</typeparam>
		/// <typeparam name="T3">Type of kernel parameter 3.</typeparam>
		/// <typeparam name="T4">Type of kernel parameter 4.</typeparam>
		/// <typeparam name="T5">Type of kernel parameter 5.</typeparam>
		/// <typeparam name="T6">Type of kernel parameter 6.</typeparam>
		/// <param name="kernel">A static method or a noncapturing lambda supported by ILGPU.</param>
		/// <param name="precompile">True to compile during creation. False to compile on first launch.</param>
		/// <returns>A kernel associated with this GPU.</returns>
		/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
		/// <exception cref="ArgumentException">The delegate is multicast or captures state.</exception>
		/// <exception cref="ObjectDisposedException">The owning GPU has been disposed.</exception>
		public TypedKernel<T1, T2, T3, T4, T5, T6> CreateTypedKernel<T1, T2, T3, T4, T5, T6>(Action<T1, T2, T3, T4, T5, T6> kernel, bool precompile) =>
			new(CreateKernel(kernel, precompile));

		internal ILGPU.Runtime.Kernel GetOrCompile(Delegate kernel)
		{
			return operations.UseAccelerator(() => compiler.GetOrCompile(kernel));
		}
		/// <summary>Checks whether the compiled kernel method is currently cached on this GPU.</summary>
		/// <param name="kernel">The delegate identifying the kernel method.</param>
		/// <returns>True if the method has a compiled cache entry.</returns>
		/// <exception cref="ArgumentNullException"><paramref name="kernel"/> is null.</exception>
		/// <exception cref="ObjectDisposedException">This GPU has been disposed.</exception>
		public bool IsCompiled(Delegate kernel)
		{
			ThrowIfDisposed();
			ArgumentNullException.ThrowIfNull(kernel);
			return compiler.IsCompiled(kernel);
		}
		/// <summary>Removes compiled kernel entries from this GPU's cache.</summary>
		/// <remarks>In-flight launches retain their compiled kernels. Manual kernels need an explicit compile before a later launch unless their method is already cached.</remarks>
		/// <exception cref="ObjectDisposedException">This GPU has been disposed.</exception>
		public void ClearKernelCache()
		{
			ThrowIfDisposed();
			compiler.Clear();
		}
		internal void ThrowIfDisposed() => operations.ThrowIfDisposed();
		internal void Execute(Kernel kernel, KernelConfig config, object[] parameters) =>
			executor.Execute(kernel, _ => config, parameters);

		internal void Execute(Kernel kernel, int workItems, object[] parameters) =>
			executor.Execute(kernel, compiled => executor.Sizing.For1D(compiled, workItems), parameters,
				() => ArgumentOutOfRangeException.ThrowIfNegativeOrZero(workItems));

		internal void Execute2D(Kernel kernel, int width, int height, object[] parameters) =>
			executor.Execute(kernel, compiled => executor.Sizing.For2D(compiled, width, height), parameters,
				() => Validate2DExtent(width, height));

		internal Task ExecuteAsync(Kernel kernel, KernelConfig config, object[] parameters) =>
			executor.ExecuteAsync(kernel, _ => config, parameters);

		internal Task ExecuteAsync(Kernel kernel, int workItems, object[] parameters) =>
			executor.ExecuteAsync(kernel, compiled => executor.Sizing.For1D(compiled, workItems), parameters,
				() => ArgumentOutOfRangeException.ThrowIfNegativeOrZero(workItems));

		internal Task Execute2DAsync(Kernel kernel, int width, int height, object[] parameters) =>
			executor.ExecuteAsync(kernel, compiled => executor.Sizing.For2D(compiled, width, height), parameters,
				() => Validate2DExtent(width, height));

		private static void Validate2DExtent(int width, int height)
		{
			ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
			ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
		}

		/// <summary>Allocates a device buffer initialized to zero.</summary>
		/// <typeparam name="T">The unmanaged element type.</typeparam>
		/// <param name="length">The positive number of elements.</param>
		/// <returns>A buffer the caller should dispose. It belongs to this GPU.</returns>
		/// <exception cref="ArgumentOutOfRangeException"><paramref name="length"/> is nonpositive.</exception>
		/// <exception cref="ObjectDisposedException">This GPU has been disposed.</exception>
		public GPUBuffer<T> Allocate<T>(int length) where T : unmanaged =>
			CreateBuffer<T>(length, null);

		/// <summary>Allocates a device buffer and copies a host array into it before returning.</summary>
		/// <typeparam name="T">The unmanaged element type.</typeparam>
		/// <param name="data">The nonempty source array.</param>
		/// <returns>A buffer the caller should dispose. It belongs to this GPU.</returns>
		/// <exception cref="ArgumentNullException"><paramref name="data"/> is null.</exception>
		/// <exception cref="ArgumentOutOfRangeException"><paramref name="data"/> is empty.</exception>
		/// <exception cref="ObjectDisposedException">This GPU has been disposed.</exception>
		public GPUBuffer<T> Upload<T>(T[] data) where T : unmanaged
		{
			ArgumentNullException.ThrowIfNull(data);
			return operations.ObserveTransfer<T, GPUBuffer<T>>(data.Length, upload: true,
				() => CreateBuffer(data.Length, data));
		}

		private GPUBuffer<T> CreateBuffer<T>(int length, T[]? data) where T : unmanaged
		{
			var claims = operations.GetClaims(useDefaultStream: true);
			if (data is not null)
				claims.Add(OperationScheduler.For(data), write: false);

			return operations.Run(claims, [], work =>
			{
				var buffer = new GPUBuffer<T>(accelerator, operations, length);
				// Ownership transfers to the caller only once stream work has completed.
				work.OwnUntilSuccess(buffer.Allocation);
				if (data is null)
					buffer.NativeView.MemSetToZero(work.Stream);
				else
					work.Upload(buffer.NativeView, data);
				return buffer;
			});
		}

		/// <summary>Stops accepting new work, waits for accepted work, and releases accelerator resources.</summary>
		/// <remarks>Concurrent and repeated calls report the same cleanup outcome. Driver failures can prevent release when native work cannot safely be confirmed complete.</remarks>
		public void Dispose() => operations.Dispose(() =>
		{
			try
			{
				compiler.Clear();
			}
			finally
			{
				DisposeAcceleratorAndContext();
			}
		});

		private void DisposeAcceleratorAndContext()
		{
			try
			{
				accelerator?.Dispose();
			}
			finally
			{
				context.Dispose();
			}
		}
	}
}
