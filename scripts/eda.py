import sys, re, pandas as pd
d = sys.argv[1]
tr = pd.read_csv(f"{d}/train.csv"); te = pd.read_csv(f"{d}/test.csv")
print(tr.shape, te.shape); print(te)
print(pd.read_parquet(f"{d}/sample_submission.parquet"))
print("prompts", tr.prompt_id.nunique())
print(tr.groupby("prompt_id").size().value_counts())
tr["words"] = tr.text.str.split().str.len()
tr["chars"] = tr.text.str.len()
feats = {
 "emdash": "—", "endash": "–", "curly_q": "[“”’‘]", "straight_dq": '"', "semicolon": ";", "colon": ":",
 "paren": r"\(", "newline": "\n", "bold": r"\*\*", "ellipsis": "…", "excl": "!", "question": r"\?",
}
for k, p in feats.items(): tr[k] = tr.text.str.count(p) / tr.words * 100
tr["sents"] = tr.text.str.count(r"[.!?](\s|$)")
tr["wps"] = tr.words / tr.sents.clip(lower=1)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
g = tr.groupby("model")
print(g.agg(n=("id","size"), words_med=("words","median"), words_mean=("words","mean"), wps=("wps","median")).round(1))
print("per-100-word rates of marks (mean):")
print(g[list(feats)].mean().round(2))
print("share of passages containing mark:")
print(g[list(feats)].apply(lambda x: (x > 0).mean()).round(2))
print(tr.words.describe())
for m in sorted(tr.model.unique()):
    s = tr[tr.model == m].sample(1, random_state=1).iloc[0]
    print(f"\n### {m} ({s.words}w, prompt {s.prompt_id})\n{s.text}")
