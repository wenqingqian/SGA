#!/usr/bin/env python3
"""Print the arbitrary-precision sum of local IB port data counters."""
from pathlib import Path

paths = sorted(Path("/sys/class/infiniband").glob(
    "*/ports/*/counters/port_*_data"))
if not paths:
    raise SystemExit("no InfiniBand port data counters found")
print(sum(int(path.read_text().strip()) for path in paths))
