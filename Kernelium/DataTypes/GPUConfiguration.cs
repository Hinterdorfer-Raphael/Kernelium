using Kernelium.Enums;
using System;
using System.Collections.Generic;
using System.Text;

namespace Kernelium.DataTypes
{
	public class GPUConfiguration
	{
		public HardwareType HardwareType { get; set; } = HardwareType.Auto;
		public int DeviceIndex { get; set; } = 0;
	}
}
