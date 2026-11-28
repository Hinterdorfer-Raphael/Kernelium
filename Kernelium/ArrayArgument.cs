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
		public static ArrayArgument Input<T>(T[] array) where T : unmanaged =>
			new(array, isInput: true);

		/// <summary>
		/// Downloads the result into the array after execution. The kernel must
		/// initialize every element because the original contents are not uploaded.
		/// </summary>
		public static ArrayArgument Output<T>(T[] array) where T : unmanaged =>
			new(array, isInput: false);
	}
}
