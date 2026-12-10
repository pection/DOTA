"""DOTA: Deformable Optimized Transformer Architecture for text recognition.

Nithisopa and Panboonyuen, IEEE KST 2025, pp. 301-306.
"""

from .model import DOTA, DOTAConfig, load_checkpoint, save_checkpoint
from .tokenizer import Tokenizer

__all__ = ["DOTA", "DOTAConfig", "Tokenizer", "load_checkpoint", "save_checkpoint"]
__version__ = "1.0.0"
