"""Handler registry for advanced.py (order matters: the most specific wording first)."""

import solvers_algebra as ALG
import solvers_linalg as LA

FIRST = []
HANDLERS = []

try:
    import solvers_vector as VEC
    FIRST += VEC.HANDLERS
except ImportError:
    pass
try:
    import solvers_de as DE
    FIRST += DE.HANDLERS
except ImportError:
    pass
try:
    import solvers_graphs as GR
    FIRST += GR.HANDLERS
except ImportError:
    pass

FIRST += LA.HANDLERS
HANDLERS += ALG.HANDLERS
