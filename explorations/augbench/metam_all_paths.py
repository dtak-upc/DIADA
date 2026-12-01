"""
METAM (Galhotra et al., ICDE 2023) on one lake: the steps of Matryoshka's adapter (baselines/augmenters/metam.py)
with one change: METAM considers every join path it is given (its own driver, metam_utils/backend/
process_data.py, does), where the adapter keeps only the first (`[:1]`). Join paths: the LSH Ensemble discovery
of the other baselines (top 20 by containment), written in METAM's tbl1,col1,tbl2,col2 format.
Parameters: METAM's driver defaults, epsilon 0.05, theta 0.90, uninfo 0; orig_metric = METAM's own oracle
(random forest F-score) on the query table. METAM's oracle names the target `class`, so the target is renamed.
"""

from __future__ import annotations

import copy
import time
import warnings

import pandas as pd

EPSILON, THETA, UNINFO = 0.05, 0.90, 0


def _identify_group_query(new_col_lst, clusters, grp_size, likelihood_num, likelihood_den, queried_cand):
    """METAM's group_helper.identify_group_query, iterative: it resamples until it draws a group not queried
    yet, recursing forever once every group of the current size has been queried (small candidate pools).
    After 1,000 draws it returns the last group (a repeated query), so METAM stops at its own query budget."""
    import random
    likelihood = [n * 1.0 / d for n, d in zip(likelihood_num, likelihood_den)]
    tot = sum(likelihood)
    normalized = [x / tot for x in likelihood]
    for _ in range(1000):
        group, rep = [], ""
        while len(group) < grp_size:
            toss, l_iter = random.random(), 0
            while toss > normalized[l_iter]:
                toss -= normalized[l_iter]
                l_iter += 1
            lst = clusters[l_iter]
            if len(lst) == 0:
                continue
            elem = lst[random.randint(0, len(lst) - 1)]
            group.append(elem)
            rep += str(elem.loc) + "|"
        if rep not in queried_cand:
            break
    return group, rep


class _MetamStop(Exception):
    pass


class _Tracking:
    """METAM's oracle, remembering the best-scoring table it was asked to score"""
    def __init__(self, oracle, budget):
        self.oracle, self.best, self.deadline = oracle, (float("-inf"), None), time.perf_counter() + budget

    def train_classifier(self, data, target_col):
        if time.perf_counter() > self.deadline:  # the benchmark's per-system budget: stop with the best so far
            raise _MetamStop
        s = self.oracle.train_classifier(data, target_col)
        if s > self.best[0]:
            self.best = (s, copy.deepcopy(data))
        return s


class R2Oracle:
    """METAM's regression oracle (the same random forest, split and preprocessing), utility = R2 on the test split"""
    def __init__(self, name):
        self.name = name

    def train_classifier(self, data, target_col):
        import numpy as np
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.metrics import r2_score
        from sklearn.model_selection import train_test_split
        dataset = copy.deepcopy(data)
        columns = [c for c in dataset.columns if c != target_col]
        for col in columns:
            dataset[col] = dataset[col].fillna(0)
            if dataset.dtypes[col] == "object":
                dataset[col] = dataset[col].astype("category").cat.codes
        X_train, X_test, y_train, y_test = train_test_split(dataset[columns], dataset[target_col], test_size=0.2,
                                                            random_state=4)
        model = RandomForestRegressor(random_state=0).fit(X_train, y_train)
        return float(r2_score(y_test, model.predict(X_test)))


class MacroF1Oracle:
    """METAM's classifier oracle (the same preprocessing, variance filter, random forest and split) for more than two
    classes: its F-score unpacks a 2x2 confusion matrix, so it fails on 3+ classes; utility = macro F1 instead"""
    def __init__(self, name):
        self.name = name

    def train_classifier(self, data, target_col):
        import numpy as np
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.feature_selection import VarianceThreshold
        from sklearn.metrics import f1_score
        from sklearn.model_selection import train_test_split
        dataset = copy.deepcopy(data)
        columns = [c for c in dataset.columns if c != target_col]
        for col in columns:
            dataset[col] = dataset[col].fillna(0)
            if dataset.dtypes[col] == "object":
                dataset[col] = dataset[col].astype("category").cat.codes
        dataset[target_col] = dataset[target_col].astype(int)
        X_train, X_test, y_train, y_test = train_test_split(dataset[columns], dataset[target_col], test_size=0.33,
                                                            random_state=1)
        keep = VarianceThreshold(threshold=0.1).fit(X_train).get_support()
        X_train, X_test = X_train.loc[:, keep], X_test.loc[:, keep]
        if X_train.shape[1] == 0:  # nothing passes the variance filter (only the key, say): the majority class
            pred = np.full(len(y_test), y_train.mode()[0])
        else:
            pred = RandomForestClassifier(random_state=2).fit(X_train, y_train).predict(X_test)
        return float(f1_score(y_test, pred, average="macro"))


class _InclusiveFix:
    """random for METAM's join_path module: randint(a, b) over [a, b) (its call means an index below b)"""
    def seed(self, s):
        import random
        random.seed(s)

    def randint(self, a, b):
        import random
        return random.randint(a, b - 1)


def run_metam_lake(lake: str, spec: dict, budget: float = 3600):
    if spec.get("task") == "regression":  # METAM's regression oracle scores (100 - MAE) / 100, which depends on the
        Oracle = R2Oracle                 # target's units (log price: 0.995 with no features, above theta 0.9, so
                                          # METAM stops at once); its random forest, scored by R2 instead
    elif pd.read_csv(f"/q/{lake}/{spec['query_table']}")[spec["target"]].nunique() > 2:
        Oracle = MacroF1Oracle  # METAM's oracle assumes two classes (students, dry_beans, ...)
    else:
        from baselines.augmenters.metam_utils.backend.classifier_oracle import Oracle
    from baselines.augmenters.metam_utils.backend.join_column import JoinColumn
    from baselines.augmenters.metam_utils.backend import join_path as jp_mod
    from baselines.augmenters.metam_utils.backend import querying as q_mod
    from baselines.augmenters.metam_utils.backend.join_path import cluster_join_paths, get_join_paths_from_file
    from baselines.augmenters.metam_utils.backend.profile_weights import initialize_weights
    from baselines.augmenters.metam_utils.backend.querying import run_metam
    from baselines.discovery.aurum_join_discovery import AurumJoinDiscovery
    from matryoshka.utils.common import process_key

    key, target, qname = spec["key"], spec["target"], spec["query_table"]
    lake_dir = f"/lakes/{lake}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = time.perf_counter()
        jp = AurumJoinDiscovery(f"/augmentation/Aurum/graphs/{lake}", separator=",").find_joinable_tables(
            query_table_path=f"/q/{lake}/{qname}", query_col=key, features=[key]).to_pandas()
        metam_q = f"metam_{qname}"
        jpf = pd.DataFrame({"tbl1": metam_q, "col1": jp.from_column, "tbl2": jp.to_id, "col2": jp.to_column})
        jp_path = f"/q/{lake}/jp_metam.csv"
        jpf.to_csv(jp_path, index=False)
        base_df = pd.read_csv(f"/q/{lake}/{qname}").rename(columns={target: "class"})
        base_df[key] = base_df[key].apply(process_key)
        options = get_join_paths_from_file(metam_q, jp_path)  # every path (the adapter: [:1])
        oracle = _Tracking(Oracle("random forest"), budget)
        orig_metric = oracle.train_classifier(copy.deepcopy(base_df), "class")
        oracle.best = (orig_metric, base_df)
        data_dic, new_col_lst = {}, []
        for jpath in options:
            r = jpath.join_path[1]
            if r.tbl not in data_dic:
                df_r = pd.read_csv(f"{lake_dir}/{r.tbl}", low_memory=False, on_bad_lines="skip")
                if r.col in df_r.columns:
                    df_r[r.col] = df_r[r.col].apply(process_key)
                data_dic[r.tbl] = df_r
            df_r = data_dic[r.tbl]
            if r.col not in df_r.columns or jpath.join_path[0].col not in base_df.columns:
                continue
            for col in df_r.columns:
                if col == r.col:  # the join key itself (JoinColumn fails on it when both sides share the name)
                    continue
                new_col_lst.append(JoinColumn(jpath, df_r, col, base_df, "class", len(new_col_lst), UNINFO))
        if not new_col_lst:
            return base_df.rename(columns={"class": target}), time.perf_counter() - t0, [], {}
        q_mod.identify_group_query = _identify_group_query
        fit_weights = q_mod.get_weights

        def get_weights(new_col_lst, base_df, queried_cand, weights, uninfo):
            if not queried_cand:  # METAM queried nothing (every candidate scored 0): it adds nothing
                raise _MetamStop
            return fit_weights(new_col_lst, base_df, queried_cand, weights, uninfo)

        q_mod.get_weights = get_weights
        jp_mod.random = _InclusiveFix()  # METAM's first center: random.randint(0, len) can pick len (out of range)
        centers, assignment, clusters = cluster_join_paths(new_col_lst, 10, EPSILON)
        tau = len(centers)
        weights = initialize_weights(new_col_lst[0], {})
        candidates = centers if tau != 1 else list(range(len(new_col_lst)))
        try:
            out = run_metam(tau, oracle, candidates, THETA, orig_metric, copy.deepcopy(base_df), new_col_lst,
                            weights, "class", clusters, assignment, UNINFO, EPSILON)
        except _MetamStop:  # nothing left to query, or the budget: METAM's state: its best-scoring table (its metric is the max seen)
            out = oracle.best[1]
        online = time.perf_counter() - t0
    out = out.rename(columns={"class": target})
    plan = [c for c in out.columns if c not in base_df.columns and c != target]
    params = dict(epsilon=EPSILON, theta=THETA, uninfo=UNINFO, orig_metric=orig_metric, join_paths=len(options))
    return out, online, plan, params
