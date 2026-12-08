"""Allow `python3 -m lqcd_tools ...` invocation."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
