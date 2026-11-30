namespace Kernelium.Enums;

/// <summary>Controls when a kernel is compiled on its accelerator.</summary>
public enum CompilationStrategy
{
	/// <summary>Compile during kernel creation.</summary>
	Eager,

	/// <summary>Compile on the first launch or an explicit call to Compile.</summary>
	Lazy,

	/// <summary>Launch only when a compiled kernel is already in the GPU cache.</summary>
	Manual
}
