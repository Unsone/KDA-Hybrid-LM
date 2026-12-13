"""Optional Triton forward kernels. Importing this module needs no Triton install."""
from .delta_net import delta_net
from .gated_delta_net import gated_delta_net
from .kda import kda

__all__ = ["delta_net", "gated_delta_net", "kda"]
