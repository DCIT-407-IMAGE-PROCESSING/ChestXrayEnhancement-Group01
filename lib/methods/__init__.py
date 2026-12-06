"""Image enhancement methods.

Importing this package registers every implemented method in
``lib.registry.METHODS``.
"""

from . import clahe

__all__ = ["clahe"]
