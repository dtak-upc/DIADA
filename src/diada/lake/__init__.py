"""
DIADA for data lakes (the resubmission's method): target-agnostic, information-based relatedness.

  offline, once per lake (no target)
    step 1  relate data      discover.py     every table is a base: score its columns against the other tables,
                                             keep the best pair per table, cut at the elbow
    step 2  information      information.py  each base's wide table (built in memory, never stored): G-test of
                                             MI <= delta on its column pairs; one merged dependency graph, with the
                                             base each link was found in
  online, per target
    step 3  serve            serve.py        the target's links; its wide table rebuilt on the target's rows for just
                                             those columns
            options          select.py       everything (default), elbow, top-k, unique information

    from diada.lake import Settings, build, Graph, choose
    build("lake/", "out/")                                  # steps 1 and 2
    g = Graph("out/")
    frame, mi, info = g.serve("t012", "target column")       # step 3
    chosen, seconds, tests = choose(frame, mi, y, ["everything", "unique"])

Command line: python -m diada.lake build|serve|info (see cli.py).
"""

from .build import build
from .params import Settings
from .select import OPTIONS, choose
from .serve import Graph

__all__ = ["Settings", "build", "Graph", "choose", "OPTIONS"]
