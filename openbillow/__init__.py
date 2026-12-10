# SPDX-License-Identifier: GPL-3.0-or-later
"""OpenBillow: a GPU smoke solver that follows Blender's Mantaflow gas algorithm.

Runs on Blender's bundled Python without bpy. Third-party packages (Warp) live
in a `deps` folder next to this package (dev checkout) or, when installed as an
extension, in the site-packages folder the add-on passes in OPENBILLOW_DEPS
(`python -I` ignores PYTHONPATH). Both are put on sys.path here.
"""
import os
import sys

__version__ = "0.7.0-early-access"

# One BLAS thread (CODE-LIQ-023). The only BLAS work is the small coarsest-level inverse of the pressure
# solve, which one thread does as fast. In a container with a CPU quota (cloud pods) OpenBLAS starts a
# thread per host CPU (48-128), the quota throttles the whole process for most of each 100 ms period, and
# liquid bakes on an RTX 4090 pod ran 5-70x slower. Only takes effect before numpy is imported (the solver
# process, the CLI); a value the user sets is kept.
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

_DEPS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "deps")
for _d in (_DEPS, os.environ.get("OPENBILLOW_DEPS", "")):
    if _d and os.path.isdir(_d) and _d not in sys.path:
        sys.path.append(_d)  # after the stdlib and Blender's bundled packages: never shadow them
