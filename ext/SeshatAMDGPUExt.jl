# AMDGPU.jl as the backend of `device = :rocm`: the name and memory of the AMD GPU a model is held on.
module SeshatAMDGPUExt

import Seshat
using AMDGPU: AMDGPU
using MLDataDevices: AMDGPUDevice

gpu(device::AMDGPUDevice) = device.device === nothing ? AMDGPU.device() : device.device

Seshat.device_name(device::AMDGPUDevice) = AMDGPU.HIP.name(gpu(device))
Seshat.device_memory(device::AMDGPUDevice) = Int(AMDGPU.HIP.properties(gpu(device)).totalGlobalMem)

end
