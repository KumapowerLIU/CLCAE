"""Objectives for contrastive pretraining and inversion."""

from .contrastive import ClipLoss
from .inversion import InversionLoss

__all__ = ["ClipLoss", "InversionLoss"]
