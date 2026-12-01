"""
Stand-in for the Matryoshka paper's harness module experiments.base_tables.base_table_preprocessing (not in its
repository), which Kitana's adapter imports. The query tables of this benchmark are already prepared as the
paper's experiments prepare them (matryoshka.evaluation.prepare_query_table_paper), so this only reads the
table and the query column / target of splits.json[idx].
"""
import json

import polars as pl


class PreProcessor:
    def __init__(self, query_table_path: str, splits_path: str, idx: int = 0):
        self.path, self.split = query_table_path, json.load(open(splits_path))[idx]

    def run(self):
        df = pl.read_csv(self.path, infer_schema_length=None)
        return df, self.split["query_col"], self.split["target"], None
