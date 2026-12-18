# OpenCL.jl as the backend of `device = :opencl`: the name and memory of the OpenCL device a model is held on, a GPU
# or, through pocl, the CPU.
module SeshatOpenCLExt

import Seshat
using OpenCL: cl
using MLDataDevices: OpenCLDevice

Seshat.device_name(::OpenCLDevice) = String(cl.device().name)
Seshat.device_memory(::OpenCLDevice) = Int(cl.device().global_mem_size)

end
