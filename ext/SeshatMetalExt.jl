# Metal.jl as the backend of `device = :metal`: the name of the Apple GPU a model is held on, and the memory it can
# use without slowing the computer (Metal's recommended working set), a share of the memory it has with the CPU.
module SeshatMetalExt

import Seshat
using Metal: Metal
using MLDataDevices: MetalDevice

Seshat.device_name(::MetalDevice) = String(Metal.device().name)
Seshat.device_memory(::MetalDevice) = Int(Metal.device().recommendedMaxWorkingSetSize)
Seshat.device_memory_used(::MetalDevice) = Int(Metal.device().currentAllocatedSize)

end
