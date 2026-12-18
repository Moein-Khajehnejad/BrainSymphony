"""BrainSymphony: modular representations for brain signals and graphs."""

from .checkpoint import load_checkpoint, save_checkpoint
from .config import default_config
from .model import AdaptiveFusion, BrainSymphony
from .positions import functional_gradients
from .structural import StructuralEncoder

__version__ = "0.1.0"
__all__ = [
    "BrainSymphony",
    "AdaptiveFusion",
    "StructuralEncoder",
    "default_config",
    "functional_gradients",
    "load_checkpoint",
    "save_checkpoint",
]
