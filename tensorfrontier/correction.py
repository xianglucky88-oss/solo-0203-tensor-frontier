"""Compatibility alias for :mod:`tensorfrontier.corrections`.

The correction-delivery subsystem is implemented in
:mod:`tensorfrontier.corrections`; this module re-exports its public API under
the singular module name for discoverability.
"""

from .corrections import *  # noqa: F401,F403
from .corrections import __all__ as _corrections_all

__all__ = list(_corrections_all)
