"""
The external route for "new region, rule not checked", on the no-overlap examples of step2b_apart.py: fit Q's rule
(price from size) with a model, predict T's prices from T's sizes, and count the share of T's flats whose price falls
within Q's usual error (+-2 standard deviations of Q's residuals). With the same rule, about 95% should.

Models: a straight line; a proportional rule (straight line on log price and log size, i.e. price = c * size^k);
gradient boosting (flexible, no form assumed inside Q's range).

Run with:  python step2b_fit.py
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

import step2b_apart as A


def band_share(q, t, kind):
    xq, yq, xt, yt = q["size"].values, q["price"].values, t["size"].values, t["price"].values
    if kind == "line":
        b, a = np.polyfit(xq, yq, 1)
        pred_q, pred_t = a + b * xq, a + b * xt
    elif kind == "proportional":
        ok = yq > 0
        k, c = np.polyfit(np.log(xq[ok]), np.log(yq[ok]), 1)
        pred_q, pred_t = np.exp(c) * xq ** k, np.exp(c) * xt ** k
    else:
        m = GradientBoostingRegressor(random_state=0).fit(xq.reshape(-1, 1), yq)
        pred_q, pred_t = m.predict(xq.reshape(-1, 1)), m.predict(xt.reshape(-1, 1))
    sd = np.std(yq - pred_q)
    return round(float((np.abs(yt - pred_t) <= 2 * sd).mean()), 2)


if __name__ == "__main__":
    rows = [dict(case=name, T=what, **{k: band_share(q, t, k) for k in ("line", "proportional", "boosting")})
            for name, (q, t, what) in A.CASES.items()]
    pd.set_option("display.width", 200)
    print("\nShare of T's flats within Q's usual error, per model of Q's rule (about 0.95 = consistent)\n")
    print(pd.DataFrame(rows).to_string(index=False))
