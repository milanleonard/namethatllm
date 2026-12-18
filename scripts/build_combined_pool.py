"""Combined training pool: pool_full_clean_t1t2[_noval] + extra_dec09 (without alisheryusufov, a poor match to host;
without rows on Panel-Val topics in the _noval version). sample_weight is recomputed as in build_full_clean_pool.py:
every class gets the same total weight, mean 1.

Writes processed/pool_combined_noval.parquet (Panel-Val stays clean for evaluation) and processed/pool_combined.parquet.
"""
import pandas as pd

P = "/data/namethatllm/processed/"
cols = ["text", "model", "label", "source", "words", "sample_weight"]
new = pd.read_parquet(P + "extra_dec09.parquet")
new = new[new.source != "dec09:alisheryusufov"].copy()
new["sample_weight"] = 1.0
for base, out, drop_pv in [("pool_full_clean_t1t2_noval", "pool_combined_noval", True), ("pool_full_clean_t1t2", "pool_combined", False)]:
    b = pd.read_parquet(P + base + ".parquet")
    print(base, len(b), "sample_weight:", b.sample_weight.describe().round(3).to_dict())
    n = new[~new.pv_topic] if drop_pv else new
    df = pd.concat([b[cols], n[cols]], ignore_index=True)
    assert df.label.between(0, 17).all() and df.text.notna().all()
    df = df.sample(frac=1.0, random_state=0).reset_index(drop=True)
    cnt = df.label.map(df.label.value_counts())
    df["sample_weight"] = (len(df) / (18 * cnt)).astype("float32")
    print("class total weight range:", df.groupby("label").sample_weight.sum().agg(["min", "max"]).round(1).to_dict())
    df.to_parquet(P + out + ".parquet", index=False)
    print(out, len(df), "(new", len(n), ")")
    print(df.model.value_counts().to_string())
