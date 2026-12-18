"""Build the Dec 9 new-data parquet and measure each source's marginal value with a hashed TF-IDF + SGD model.

Test sets: all 2,699 host rows and 5,400 Panel-Val rows (neither is trained on).
  pt-q -t 18 -m 60 -n ntl-dec09 -- /data/namethatllm/venv/bin/python -u scripts/build_and_test_dec09.py
"""
import json, re, time, unicodedata
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix, hstack, vstack
from scipy.special import softmax
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import normalize
from ntl.config import MODELS, MODEL_TO_IDX, PROCESSED_DIR
from ntl.eval_pa import load_panel_val, paired_prompt_bootstrap
from ntl.folds import load_folds

B = "/data/namethatllm/raw/extra_dec09/"
SRC = {
    "adisak": "adisak__name-that-llm-generated-passages-18-models/name_that_llm_generated_passages.parquet",
    "kaanefekeles": "kaanefekeles__ntl-claude-api-generations/claude_generations.parquet",
    "kiffaz210": "kiffaz210__ntl-glm53-nebius-gens/ntl_glm53_nebius_v1.csv",
    "alisheryusufov": "alisheryusufov__name-that-llm-13k-api-responses-with-provenance/train.csv",
    "markbarney": "markbarney__ntl-matched-passages-five-models-1k/passages.csv",
    "c0nn1e_qwen": "c0nn1e__ntl-qwen38-max-thinking-passages/generations.csv",
    "c0nn1e_gemini": "c0nn1e__ntl-gemini-37-38-flash-matched-pairs/generations.csv",
    "nischaydnk": "nischaydnk__ntl-topic-synthetic-18llms/train_usable.parquet",
}
TR = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "—": "-", "–": "-"})
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKC", str(s)).translate(TR).lower()).strip()

host, pv = load_folds(), load_panel_val()
pool = pd.read_parquet(PROCESSED_DIR / "pool_full_clean_t1t2_noval.parquet", columns=["text", "label", "source"])
full = pd.read_parquet(PROCESSED_DIR / "pool_full_clean_t1t2.parquet", columns=["text"])
openp = pd.read_parquet("/data/namethatllm/raw/openpool/ntl_open_pool.parquet", columns=["text"])
seen = set(map(norm, full.text)) | set(map(norm, openp.text)) | set(map(norm, host.text)) | set(map(norm, pv.text)); del full, openp

parts = []
for name, f in SRC.items():
    d = pd.read_parquet(B + f) if f.endswith("parquet") else pd.read_csv(B + f, low_memory=False)
    if "text" not in d: d["text"] = d[[c for c in ("response", "passage", "output") if c in d][0]]
    if name == "adisak": d = d[~d.possible_reroute_to_gemini_3_8.astype(bool)]
    if name == "kaanefekeles": d = d[d.prompt_type.ne("train_prompt_replay")]
    d = d[d.text.notna()].copy(); d["text"] = d.text.astype(str).str.strip()
    d["model"] = d.model.astype(str).str.lower().str.split("/").str[-1].str.replace("opus-4.", "opus-4-", regex=False)
    w = d.text.str.split().str.len(); n = d.text.map(norm)
    d = d[d.model.isin(MODELS) & w.between(36, 275) & ~d.text.str.contains(r"\n|\*\*|^#|```", regex=True) & ~n.isin(seen) & ~n.duplicated()]
    seen |= set(n[d.index]); d["source"] = "dec09:" + name; d["words"] = w[d.index]
    d["reasoning"] = d[next((c for c in ("reasoning_setting", "reasoning", "requested_effort", "thinking") if c in d), "source")].astype(str)
    d["prompt_key"] = name + ":" + (d.prompt_id.astype(str) if "prompt_id" in d else d.index.astype(str))
    parts.append(d[["text", "model", "source", "words", "reasoning", "prompt_key"]])
new = pd.concat(parts, ignore_index=True); new["label"] = new.model.map(MODEL_TO_IDX).astype("int64")

# drop anything on a train or Panel-Val topic (same centroid check as the pool leak audit)
v = TfidfVectorizer(stop_words="english", min_df=2, sublinear_tf=True, max_features=150000).fit(pd.concat([host.text, pv.text, new.text.sample(40000, random_state=0)]))
cents = []
for df in (host, pv):
    g = df.prompt_id.astype("category").cat.codes.values
    cents.append(normalize(csr_matrix((np.ones(len(g), "float32"), (g, np.arange(len(g))))) @ v.transform(df.text)))
X = v.transform(new.text).tocsr()
sim = [np.concatenate([(X[i:i + 4000] @ c.T).toarray().max(1) for i in range(0, X.shape[0], 4000)]) for c in cents]
print("on train topic:", (sim[0] > .33).sum(), " on Panel-Val topic:", (sim[1] > .33).sum())
new["pv_topic"] = sim[1] > .33
new = new[sim[0] <= .33].reset_index(drop=True)
new.to_parquet(PROCESSED_DIR / "extra_dec09.parquet", index=False)
print(len(new), "new rows"); print(pd.crosstab(new.model, new.source.str[6:]).to_string(), flush=True)
new = new[~new.pv_topic].reset_index(drop=True)

hv = [HashingVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=False, n_features=2**21, alternate_sign=False, norm=None, dtype=np.float32),
      HashingVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=False, n_features=2**20, alternate_sign=False, norm=None, dtype=np.float32, token_pattern=r"(?u)\b\w+\b|[^\w\s]")]
from joblib import Parallel, delayed
def vec(h, t):
    return vstack(Parallel(12)(delayed(h.transform)(t[i:i + 10000]) for i in range(0, len(t), 10000))).tocsr()
sets = {"pool": pool.text.tolist(), "new": new.text.tolist(), "host": host.text.tolist(), "pv": pv.text.tolist()}
M = {k: [] for k in sets}
for h in hv:
    t = {k: vec(h, x) for k, x in sets.items()}; tf = TfidfTransformer(sublinear_tf=True).fit(t["pool"])
    for k in sets: M[k].append(tf.transform(t[k], copy=False).astype(np.float32))
M = {k: hstack(x, format="csr") for k, x in M.items()}
print("features", {k: (x.shape[0], x.nnz) for k, x in M.items()}, flush=True)

y0, y1, src = pool.label.to_numpy(), new.label.to_numpy(), new.source.str[6:].to_numpy()
def fit(mask):
    X = M["pool"] if not mask.any() else vstack([M["pool"], M["new"][mask]], format="csr"); y = np.r_[y0, y1[mask]]
    return SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=4, tol=None, average=True, class_weight="balanced", n_jobs=18, random_state=0).fit(X, y)
prob = lambda m, X: softmax(m.decision_function(X), 1)
ev = {"host": host, "pv": pv}; out = {}
m0 = fit(np.zeros(len(new), bool)); P0 = {k: prob(m0, M[k]) for k in ev}
new["hit"] = m0.predict(M["new"]) == y1
print("base-model accuracy by source (host = %.3f):" % (P0["host"].argmax(1) == host.label).mean()); print(new.groupby(src).hit.agg(["size", "mean"]).round(3).to_string())
print(new.pivot_table(index="model", columns=src, values="hit").assign(HOST=pd.Series(P0["host"].argmax(1) == host.label.to_numpy()).groupby(host.model.to_numpy()).mean()).round(2).to_string(), flush=True)
for name in ["ALL"] + list(SRC):
    t = time.time(); m = fit(np.ones(len(new), bool) if name == "ALL" else src == name); out[name] = {}
    for k, df in ev.items():
        p = prob(m, M[k]); r = paired_prompt_bootstrap(df.label.to_numpy(), df.prompt_id.to_numpy(), P0[k].argmax(1), p.argmax(1), P0[k], p)
        out[name][k] = {q: r[q] for q in ("bacc_a", "bacc_b", "delta", "ci95_lo", "ci95_hi", "ll_delta", "ll_ci95")}
        print("RESULT", name, k, json.dumps(out[name][k]), f"{time.time()-t:.0f}s", flush=True)
(PROCESSED_DIR / "extra_dec09_test.json").write_text(json.dumps(out, indent=2))
