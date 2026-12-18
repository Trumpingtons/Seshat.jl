# oneAPI.jl as the backend of `device = :oneapi`: the name and memory of the Intel GPU a model is held on.
module SeshatoneAPIExt

import Seshat
using oneAPI: oneAPI
using MLDataDevices: oneAPIDevice

Seshat.device_name(::oneAPIDevice) = oneAPI.oneL0.properties(oneAPI.device()).name
Seshat.device_memory(::oneAPIDevice) = sum(memory.totalSize for memory in oneAPI.oneL0.memory_properties(oneAPI.device()))

end
