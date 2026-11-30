using ILGPU;
using Kernelium.Memory;

namespace Kernelium;

/// <summary>An argument for a kernel parameter of type <typeparamref name="T"/>.</summary>
public readonly struct KernelArgument<T>
{
	private readonly object? value;

	internal KernelArgument(object? value) => this.value = value;

	// The default wrapper represents default(T). A null reference is
	// validated by the same launch pipeline as an untyped null argument.
	internal object Value => value ?? (object)default(T)!;

	public static implicit operator KernelArgument<T>(T value) => new(value);
}

/// <summary>Adapts host arrays and device buffers to typed array-view parameters.</summary>
public static class KernelArgument
{
	/// <summary>Uploads the array and copies it back after a successful launch.</summary>
	public static KernelArgument<ArrayView<T>> ReadWrite<T>(T[] array) where T : unmanaged
	{
		ArgumentNullException.ThrowIfNull(array);
		return new(array);
	}

	/// <summary>Uploads the array before launch.</summary>
	public static KernelArgument<ArrayView<T>> Input<T>(T[] array) where T : unmanaged =>
		new(ArrayArgument.Input(array));

	/// <summary>Copies the array back after a successful launch.</summary>
	public static KernelArgument<ArrayView<T>> Output<T>(T[] array) where T : unmanaged =>
		new(ArrayArgument.Output(array));

	/// <summary>Passes an existing device allocation to the kernel.</summary>
	public static KernelArgument<ArrayView<T>> Buffer<T>(GPUBuffer<T> buffer) where T : unmanaged
	{
		ArgumentNullException.ThrowIfNull(buffer);
		return new(buffer);
	}
}
