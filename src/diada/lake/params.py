"""Every setting of the three steps, in one place. `Settings` holds what an experiment may vary; the module constants
are fixed parts of the method (changing them changes the method, not a knob)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

# step 1: which columns may be join columns
UNIQUE = 0.95      # a key column: distinct values / rows >= UNIQUE ...
NULLS = 0.05       # ... and at most this share of missing values
MAX_WORDS = 5      # a candidate column holds no long text (mean words per value) ...
#                    ... no decimals, booleans or arrays (values starting with "[" or "{")
MIN_SCORE = {"containment": 0.5, "freyja": 0.002, "warpgate": 0.7}  # a join's score must reach this

# step 2: how values become codes, and how the test reads rows
TOP = 20           # codes 1..TOP (0 = missing): a category keeps its TOP - 1 most frequent values, the rest share one
FEW = 30           # a whole-number column with at most FEW values is a category
KURT = 2.0         # |kurtosis| > KURT: quantile buckets, else equal width
FIRST = 1000       # rows of the first look; then doubling
MIN_CELL = 5       # no early decision before MIN_CELL rows per cell


@dataclass
class Settings:
    # step 1, relate data
    scorer: str = "containment"     # containment | freyja | warpgate
    traversal: str = "key"          # key: pairs with a key column on at least one side | all: every pair of columns
    min_score: float | None = None  # None: MIN_SCORE[scorer]
    scorer_data: str | None = None  # FREYJA's profiles or WarpGate's embeddings (directory), for those scorers
    # step 2, compute information
    pairs: str = "base"             # base: pairs with a column of the base table | all: every pair of the wide table
    delta: float = 0.005            # minimum information (MI, nats) a link must have
    alpha: float = 0.01             # family-wise error of "linked", per wide table (Bonferroni over pairs and looks)
    beta: float = 0.05              # error of "not linked", per pair
    buckets: int = 10               # numeric columns are cut into this many buckets
    max_rows: int | None = 128_000  # at most this many rows of a wide table are read (a random sample); None = all
    sample: float | int | None = None  # rows read: None = all (up to max_rows); int = that many; float = that share
    sequential: bool = True         # read in growing batches until decided (FIRST, doubling) | one look at every row
    decision: str = "test"          # test: G-test of MI <= delta | threshold: estimated MI >= delta, no test
    seed: int = 0                   # the row order
    cache_tables: int = 400         # lake tables kept in memory while building

    def score_min(self) -> float:
        return MIN_SCORE[self.scorer] if self.min_score is None else self.min_score

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
