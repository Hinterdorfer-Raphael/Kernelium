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
	public class GPU : IDisposable
	{
		private readonly Context context;
		private readonly Accelerator accelerator;
		private readonly KernelCompiler compiler;
		private readonly KernelExecutor executor;
		private readonly ParameterMarshaller marshaller;
		private readonly DeviceOperations operations;

		/// <summary>Information and capabilities for the selected device.</summary>
		public Device Device => accelerator.Device;

		/// <summary>The ILGPU accelerator owned by this GPU instance.</summary>
		/// <remarks>Dispose this GPU instance to release the accelerator.</remarks>
		public Accelerator Accelerator => accelerator;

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
				marshaller = new ParameterMarshaller(accelerator);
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
		[Obsolete("Use CreateKernel instead.")]
		public Kernel GenerateKernel(Delegate kernel, bool precompile = true) =>
			CreateKernel(kernel, precompile);

		public Kernel CreateKernel(Delegate kernel, CompilationStrategy strategy = CompilationStrategy.Eager)
		{
			var instance = new Kernel(this, kernel, strategy);
			if (strategy == CompilationStrategy.Eager)
				instance.Compile();
			return instance;
		}

		public Kernel CreateKernel(Delegate kernel, bool precompile) =>
			CreateKernel(kernel, precompile ? CompilationStrategy.Eager : CompilationStrategy.Lazy);

		public TypedKernel CreateTypedKernel(Action kernel, CompilationStrategy strategy = CompilationStrategy.Eager) =>
			new(CreateKernel(kernel, strategy));

		public TypedKernel CreateTypedKernel(Action kernel, bool precompile) =>
			new(CreateKernel(kernel, precompile));

		public TypedKernel<T1> CreateTypedKernel<T1>(Action<T1> kernel, CompilationStrategy strategy = CompilationStrategy.Eager) =>
			new(CreateKernel(kernel, strategy));

		public TypedKernel<T1> CreateTypedKernel<T1>(Action<T1> kernel, bool precompile) =>
			new(CreateKernel(kernel, precompile));

		public TypedKernel<T1, T2> CreateTypedKernel<T1, T2>(Action<T1, T2> kernel, CompilationStrategy strategy = CompilationStrategy.Eager) =>
			new(CreateKernel(kernel, strategy));

		public TypedKernel<T1, T2> CreateTypedKernel<T1, T2>(Action<T1, T2> kernel, bool precompile) =>
			new(CreateKernel(kernel, precompile));

		public TypedKernel<T1, T2, T3> CreateTypedKernel<T1, T2, T3>(Action<T1, T2, T3> kernel, CompilationStrategy strategy = CompilationStrategy.Eager) =>
			new(CreateKernel(kernel, strategy));

		public TypedKernel<T1, T2, T3> CreateTypedKernel<T1, T2, T3>(Action<T1, T2, T3> kernel, bool precompile) =>
			new(CreateKernel(kernel, precompile));

		public TypedKernel<T1, T2, T3, T4> CreateTypedKernel<T1, T2, T3, T4>(Action<T1, T2, T3, T4> kernel, CompilationStrategy strategy = CompilationStrategy.Eager) =>
			new(CreateKernel(kernel, strategy));

		public TypedKernel<T1, T2, T3, T4> CreateTypedKernel<T1, T2, T3, T4>(Action<T1, T2, T3, T4> kernel, bool precompile) =>
			new(CreateKernel(kernel, precompile));

		public TypedKernel<T1, T2, T3, T4, T5> CreateTypedKernel<T1, T2, T3, T4, T5>(Action<T1, T2, T3, T4, T5> kernel, CompilationStrategy strategy = CompilationStrategy.Eager) =>
			new(CreateKernel(kernel, strategy));

		public TypedKernel<T1, T2, T3, T4, T5> CreateTypedKernel<T1, T2, T3, T4, T5>(Action<T1, T2, T3, T4, T5> kernel, bool precompile) =>
			new(CreateKernel(kernel, precompile));

		public TypedKernel<T1, T2, T3, T4, T5, T6> CreateTypedKernel<T1, T2, T3, T4, T5, T6>(Action<T1, T2, T3, T4, T5, T6> kernel, CompilationStrategy strategy = CompilationStrategy.Eager) =>
			new(CreateKernel(kernel, strategy));

		public TypedKernel<T1, T2, T3, T4, T5, T6> CreateTypedKernel<T1, T2, T3, T4, T5, T6>(Action<T1, T2, T3, T4, T5, T6> kernel, bool precompile) =>
			new(CreateKernel(kernel, precompile));

		internal ILGPU.Runtime.Kernel GetOrCompile(Delegate kernel)
		{
			return operations.UseAccelerator(() => compiler.GetOrCompile(kernel));
		}
		public bool IsCompiled(Delegate kernel)
		{
			return compiler.IsCompiled(kernel);
		}
		public void ClearKernelCache()
		{
			compiler.Clear();
		}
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

		public object[] ConvertParameters(
			List<IDisposable> buffers,
			List<Action> copyBack,
			params object[] parameters)
		{
			return marshaller.ConvertParameters(
				buffers,
				copyBack,
				parameters
			);
		}
		/// <summary>Allocates a device buffer initialized to zero.</summary>
		public GPUBuffer<T> Allocate<T>(int length) where T : unmanaged =>
			CreateBuffer<T>(length, null);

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
