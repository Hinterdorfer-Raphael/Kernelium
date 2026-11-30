using ILGPU;
using Kernelium.Memory;

namespace Kernelium;

/// <summary>An argument for a kernel parameter of type <typeparamref name="T"/>.</summary>
/// <typeparam name="T">A parameter type supported by ILGPU on the selected accelerator, such as a supported scalar, unmanaged value type, or array view.</typeparam>
public readonly struct KernelArgument<T>
{
	private readonly object? value;

	internal KernelArgument(object? value) => this.value = value;

	// The default wrapper represents default(T). A null reference is
	// validated by the same launch pipeline as an untyped null argument.
	internal object Value => value ?? (object)default(T)!;

	/// <summary>Wraps a scalar, value type, or device view for a typed launch.</summary>
	/// <param name="value">The value to pass to the kernel.</param>
	/// <returns>The corresponding typed argument.</returns>
	public static implicit operator KernelArgument<T>(T value) => new(value);
}

/// <summary>Adapts host arrays and device buffers to typed array-view parameters.</summary>
public static class KernelArgument
{
	/// <summary>Uploads the array and copies it back after a successful launch.</summary>
	/// <typeparam name="T">The unmanaged element type.</typeparam>
	/// <param name="array">The host array to upload and update.</param>
	/// <returns>An argument for an array-view parameter.</returns>
	/// <exception cref="ArgumentNullException"><paramref name="array"/> is null.</exception>
	public static KernelArgument<ArrayView<T>> ReadWrite<T>(T[] array) where T : unmanaged
	{
		ArgumentNullException.ThrowIfNull(array);
		return new(array);
	}

	/// <summary>Uploads the array before launch and leaves the host copy unchanged.</summary>
	/// <typeparam name="T">The unmanaged element type.</typeparam>
	/// <param name="array">The host input array.</param>
	/// <returns>An argument for an array-view parameter.</returns>
	/// <exception cref="ArgumentNullException"><paramref name="array"/> is null.</exception>
	public static KernelArgument<ArrayView<T>> Input<T>(T[] array) where T : unmanaged =>
		new(ArrayArgument.Input(array));

	/// <summary>Copies the array back after a successful launch.</summary>
	/// <remarks>The host data is not uploaded. The kernel must initialize every element to be read back.</remarks>
	/// <typeparam name="T">The unmanaged element type.</typeparam>
	/// <param name="array">The host destination array.</param>
	/// <returns>An argument for an array-view parameter.</returns>
	/// <exception cref="ArgumentNullException"><paramref name="array"/> is null.</exception>
	public static KernelArgument<ArrayView<T>> Output<T>(T[] array) where T : unmanaged =>
		new(ArrayArgument.Output(array));

	/// <summary>Passes an existing device allocation to the kernel.</summary>
	/// <typeparam name="T">The unmanaged element type.</typeparam>
	/// <param name="buffer">The buffer owned by the kernel's GPU. Keep it alive through completion.</param>
	/// <returns>An argument that borrows the device allocation.</returns>
	/// <exception cref="ArgumentNullException"><paramref name="buffer"/> is null.</exception>
	public static KernelArgument<ArrayView<T>> Buffer<T>(GPUBuffer<T> buffer) where T : unmanaged
	{
		ArgumentNullException.ThrowIfNull(buffer);
		return new(buffer);
	}
}
