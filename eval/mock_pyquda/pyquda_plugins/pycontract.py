"""Reproduces the real PyQUDA circular-import bug in pyquda_plugins.pycontract."""

raise ImportError(
    "cannot import name 'contract' from partially initialized module "
    "'pyquda_plugins.pycontract' (most likely due to a circular import)"
)
