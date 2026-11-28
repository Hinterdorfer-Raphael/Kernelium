namespace System.Runtime.CompilerServices
{
	// The runtime recognizes this attribute by its fully qualified name.
	[AttributeUsage(AttributeTargets.Assembly, AllowMultiple = true)]
	internal sealed class IgnoresAccessChecksToAttribute(string assemblyName) : Attribute
	{
		public string AssemblyName { get; } = assemblyName;
	}
}
