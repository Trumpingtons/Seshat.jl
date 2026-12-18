# CUDA.jl as the backend of `device = :cuda`: the name and memory of the NVIDIA GPU a model is held on.
module SeshatCUDAExt

import Seshat
using CUDA: CUDA
using MLDataDevices: CUDADevice

gpu(device::CUDADevice) = device.device === nothing ? CUDA.device() : device.device

Seshat.device_name(device::CUDADevice) = CUDA.name(gpu(device))
Seshat.device_memory(device::CUDADevice) = Int(CUDA.totalmem(gpu(device)))

end
