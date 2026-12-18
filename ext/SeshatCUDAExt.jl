# CUDA.jl as the backend of `device = :cuda`: the name and memory of the NVIDIA GPU a model is held on, and its
# arithmetic without TensorFloat-32 for the checks against the CPU.
module SeshatCUDAExt

import Seshat
using CUDA: CUDA
using MLDataDevices: CUDADevice

gpu(device::CUDADevice) = device.device === nothing ? CUDA.device() : device.device

Seshat.device_name(device::CUDADevice) = CUDA.name(gpu(device))
Seshat.device_memory(device::CUDADevice) = Int(CUDA.totalmem(gpu(device)))
Seshat.device_memory_used(::CUDADevice) = Int(CUDA.used_memory())

# CUDA.jl's default math mode, which uses TensorFloat-32 in no product, for the time of `f`
function Seshat.with_exact_arithmetic(f, ::CUDADevice)
	mode = CUDA.math_mode()
	CUDA.math_mode!(CUDA.DEFAULT_MATH)
	try
		f()
	finally
		CUDA.math_mode!(mode)
	end
end

end
