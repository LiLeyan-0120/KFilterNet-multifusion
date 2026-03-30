"""
Models package for Kalman Filter Networks
"""

from .KFilterNet_multifusion import KFilterNet_multifusion, ModuleType
from .KFilterNet_multifusion_stepInput import KFilterNet_multifusion_stepInput

__all__ = [
    'KFilterNet_multifusion',
    'KFilterNet_multifusion_stepInput',
    'ModuleType'
]
