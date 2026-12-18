# Reactant.jl as the backend of `device = :reactant`: the kind of device XLA compiles a model for (a CPU, an NVIDIA or
# AMD GPU, a TPU), Reactant's own default. Its memory is not given.
module SeshatReactantExt

import Seshat
using Reactant: Reactant
using MLDataDevices: ReactantDevice

xla_device(device::ReactantDevice) =
	device.device isa Reactant.XLA.AbstractDevice ? device.device : Reactant.XLA.default_device(Reactant.XLA.default_backend())

Seshat.device_name(device::ReactantDevice) = string(Reactant.XLA.device_kind(xla_device(device)))

end
