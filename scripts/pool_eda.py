import sys, pandas as pd
d = sys.argv[1]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 60)
p = pd.read_parquet(f"{d}/ntl_open_pool.parquet")
print(p.shape); print(p.dtypes)
print(p.iloc[0])
print(p.model.value_counts())
for c in ["source", "gen_reasoning", "gen_route"]:
    if c in p: print(p[c].value_counts().head(15))
w = p.text.str.split().str.len()
print("words", w.describe().round(0).to_dict())
print("has newline", p.text.str.contains("\n").mean(), "has **", p.text.str.contains(r"\*\*").mean())
flags = [c for c in p.columns if c.startswith("flag") or c.startswith("is_")]
for c in flags: print(c, p[c].value_counts(dropna=False).to_dict())
pr = pd.read_parquet(f"{d}/prompts.parquet"); print("prompts.parquet", pr.shape, list(pr.columns)); print(pr.head(3))
