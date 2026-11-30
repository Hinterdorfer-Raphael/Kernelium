using ILGPU;
using ILGPU.Runtime;
using System.Runtime.CompilerServices;
using CompiledKernel = ILGPU.Runtime.Kernel;

namespace Kernelium.Execution;

internal sealed class LaunchSizing
{
	private readonly Accelerator accelerator;
	private readonly ConditionalWeakTable<CompiledKernel, PreferredGroupSize> groupSizes = new();
	private readonly ConditionalWeakTable<CompiledKernel, PreferredGroupSize>.CreateValueCallback estimateGroupSize;

	private sealed record PreferredGroupSize(int Threads);

	internal LaunchSizing(Accelerator accelerator)
	{
		this.accelerator = accelerator;
		estimateGroupSize = compiled => new PreferredGroupSize(accelerator.EstimateGroupSize(compiled));
	}

	internal KernelConfig For1D(CompiledKernel compiled, int workItems)
	{
		int threads = groupSizes.GetValue(compiled, estimateGroupSize).Threads;
		int blocks = GetBlockCount(workItems, threads, accelerator.MaxGridSize.X, nameof(workItems));
		return new KernelConfig(blocks, threads);
	}

	internal KernelConfig For2D(CompiledKernel compiled, int width, int height)
	{
		const int tileSize = 16;
		int maxGroupSize = accelerator.MaxNumThreadsPerGroup;
		if (compiled.Specialization.MaxNumThreadsPerGroup is int kernelLimit)
			maxGroupSize = Math.Min(maxGroupSize, kernelLimit);
		int preferredGroupSize = Math.Min(groupSizes.GetValue(compiled, estimateGroupSize).Threads, maxGroupSize);
		// On OpenCL this query returns a per-kernel limit.
		if (accelerator.AcceleratorType == AcceleratorType.OpenCL)
			maxGroupSize = preferredGroupSize;

		var maxGroup = accelerator.MaxGroupSize;
		var maxGrid = accelerator.MaxGridSize;

		int minimumColumns = DivideRoundUp(width, maxGrid.X);
		int minimumRows = DivideRoundUp(height, maxGrid.Y);
		if (minimumColumns > Math.Min(maxGroup.X, maxGroupSize))
			throw new ArgumentOutOfRangeException(nameof(width), width, "The workload exceeds the device grid limit.");
		if (minimumRows > Math.Min(maxGroup.Y, maxGroupSize / minimumColumns))
			throw new ArgumentOutOfRangeException(nameof(height), height, "The workload exceeds the device grid limit.");

		int minimumGroupSize = minimumColumns * minimumRows;
		int groupSize = minimumGroupSize > preferredGroupSize ? maxGroupSize : preferredGroupSize;
		int preferredColumns = Math.Min(width, Math.Min(tileSize, maxGroup.X));
		int preferredRows = Math.Min(height, Math.Min(tileSize, maxGroup.Y));
		int columns = Math.Clamp(preferredColumns, minimumColumns, groupSize / minimumRows);
		int rows = Math.Clamp(preferredRows, minimumRows, groupSize / columns);

		var group = new Index2D(columns, rows);
		var grid = new Index2D(
			GetBlockCount(width, columns, maxGrid.X, nameof(width)),
			GetBlockCount(height, rows, maxGrid.Y, nameof(height))
		);
		return new KernelConfig(grid, group);
	}

	internal static int GetBlockCount(int length, int groupSize, int gridLimit, string parameterName)
	{
		int groups = DivideRoundUp(length, groupSize);
		if (groups > gridLimit || (long)groups * groupSize - 1 > int.MaxValue)
			throw new ArgumentOutOfRangeException(parameterName, length,
				"The workload exceeds the device grid limit with the selected group size.");

		return groups;
	}

	private static int DivideRoundUp(int length, int divisor) =>
		(int)((length + (long)divisor - 1) / divisor);

	internal void ValidateCpuLaunchSize(KernelConfig config)
	{
		if (accelerator.AcceleratorType != AcceleratorType.CPU || !config.IsValid)
			return;

		long width = (long)config.GridDim.X * config.GroupDim.X;
		long height = (long)config.GridDim.Y * config.GroupDim.Y;
		long depth = (long)config.GridDim.Z * config.GroupDim.Z;

		// ILGPU's CPU launcher flattens the padded extent into a 32-bit index.
		if (width > int.MaxValue / height || width * height > int.MaxValue / depth)
			throw new ArgumentOutOfRangeException(nameof(config),
				"A CPU launch cannot exceed Int32.MaxValue threads after rounding to whole groups.");
	}
}
