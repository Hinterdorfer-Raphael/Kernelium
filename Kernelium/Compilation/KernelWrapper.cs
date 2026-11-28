using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;

namespace Kernelium.Compilation
{
	internal static class KernelWrapper
	{
		private static readonly ConditionalWeakTable<MethodInfo, MethodInfo> wrappers = new();

		public static MethodInfo WrapForCuda(MethodInfo kernel)
		{
			if (!kernel.IsStatic)
				throw new NotSupportedException(
					"CUDA requires a static method for a parameterless kernel. Use a named static method or add a kernel parameter.");

			return wrappers.GetValue(kernel, CreateWrapper);
		}

		private static MethodInfo CreateWrapper(MethodInfo kernel)
		{
			var assembly = AssemblyBuilder.DefineDynamicAssembly(
				new AssemblyName($"Kernelium_{Guid.NewGuid():N}"),
				AssemblyBuilderAccess.RunAndCollect
			);
			var accessAttribute = typeof(IgnoresAccessChecksToAttribute)
				.GetConstructor(new[] { typeof(string) })!;
			assembly.SetCustomAttribute(new CustomAttributeBuilder(
				accessAttribute,
				new object[] { kernel.Module.Assembly.GetName().Name! }
			));
			var module = assembly.DefineDynamicModule("Kernels");
			var type = module.DefineType(
				"GeneratedKernel",
				TypeAttributes.Public |
				TypeAttributes.Abstract |
				TypeAttributes.Sealed
			);
			var method = type.DefineMethod(
				"Execute",
				MethodAttributes.Public |
				MethodAttributes.Static,
				typeof(void),
				new[] { typeof(int) }
			);
			method.DefineParameter(
				1,
				ParameterAttributes.None,
				"unused"
			);
			ILGenerator il = method.GetILGenerator();

			il.Emit(OpCodes.Call, kernel);
			il.Emit(OpCodes.Ret);

			return type.CreateType()!.GetMethod("Execute")!;
		}
	}
}
