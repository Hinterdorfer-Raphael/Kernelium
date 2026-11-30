namespace Kernelium
{
	/// <summary>Controls transfers for a host array passed to a kernel.</summary>
	public sealed class ArrayArgument
	{
		internal Array Data { get; }
		internal bool IsInput { get; }

		private ArrayArgument(Array data, bool isInput)
		{
			ArgumentNullException.ThrowIfNull(data);
			Data = data;
			IsInput = isInput;
		}

		/// <summary>Uploads the array and leaves its host contents unchanged after execution.</summary>
		/// <typeparam name="T">The unmanaged element type.</typeparam>
		/// <param name="array">The host source array. Keep it available until execution completes.</param>
		/// <returns>An argument for an array-view parameter.</returns>
		/// <exception cref="ArgumentNullException"><paramref name="array"/> is null.</exception>
		public static ArrayArgument Input<T>(T[] array) where T : unmanaged =>
			new(array, isInput: true);

		/// <summary>
		/// Downloads the result into the array after execution. The kernel must
		/// initialize every element because the original contents are not uploaded.
		/// </summary>
		/// <typeparam name="T">The unmanaged element type.</typeparam>
		/// <param name="array">The host destination array. Keep it available until execution completes.</param>
		/// <returns>An argument for an array-view parameter.</returns>
		/// <exception cref="ArgumentNullException"><paramref name="array"/> is null.</exception>
		public static ArrayArgument Output<T>(T[] array) where T : unmanaged =>
			new(array, isInput: false);
	}
}
