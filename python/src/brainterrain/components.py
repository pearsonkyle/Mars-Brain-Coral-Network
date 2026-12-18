"""The component repositories this hub builds on, pinned by commit.

Each is its own package with its own tests and validation. Install them with
``pip install "brainterrain[all] @ git+https://github.com/pearsonkyle/Mars-Brain-Coral-Network#subdirectory=python"``
or one at a time from the URLs below.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from types import ModuleType


@dataclass(frozen=True)
class Component:
    name: str
    module: str
    repo: str
    commit: str
    does: str

    @property
    def pip(self) -> str:
        return f"git+{self.repo}@{self.commit}"


COMPONENTS = {
    "climate": Component(
        "Mars-Liquid-Water-Climatology",
        "marsclimate",
        "https://github.com/pearsonkyle/Mars-Liquid-Water-Climatology",
        "5e650be142e2ba895e767bc40adc44741bde9a4b",
        "ground-ice and freeze-thaw model over the Laskar obliquity history; surface melting",
    ),
    "craters": Component(
        "Mars-Crater-Classifier",
        "marscrater",
        "https://github.com/pearsonkyle/Mars-Crater-Classifier",
        "68194cc97b989447738cc7b246c17937f4d10ae7",
        "crater detection, crater size-frequency distributions and Poisson model ages",
    ),
}


def require(key: str, submodule: str = "") -> ModuleType:
    """Import a component's package (or one of its modules), or say exactly how to install it."""
    if key not in COMPONENTS:
        raise KeyError(f"unknown component {key!r}; one of {', '.join(COMPONENTS)}")
    c = COMPONENTS[key]
    try:
        return importlib.import_module(
            f"{c.module}.{submodule}" if submodule else c.module
        )
    except ImportError as e:
        raise ImportError(
            f'{c.name} ({c.does}) is not installed: pip install "{c.pip}"'
        ) from e
