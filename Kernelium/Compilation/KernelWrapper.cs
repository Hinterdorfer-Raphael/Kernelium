using System.Reflection;
using System.Reflection.Emit;

namespace Kernelium.Compilation
{
	internal static class KernelWrapper
	{
		public static MethodInfo Wrap(MethodInfo kernel)
		{
			if (kernel.GetParameters().Length != 0)
				return kernel;

			var assembly = AssemblyBuilder.DefineDynamicAssembly(
				new AssemblyName($"Kernelium_{Guid.NewGuid():N}"),
				AssemblyBuilderAccess.Run
			);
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

		public static object[] ConvertArguments(MethodInfo kernel, object[] parameters)
		{
			int expected = kernel.GetParameters().Length;

			if (parameters.Length != expected)
				throw new ArgumentException(
					$"Kernel expects {expected} parameters, " +
					$"but {parameters.Length} were provided."
				);

			if (expected == 0)
				return new object[] { 0 };
			return parameters;
		}
	}
}