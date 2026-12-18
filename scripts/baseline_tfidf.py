"""Char+word TF-IDF + LR, 5-fold StratifiedGroupKFold by prompt (forum baseline, expected ~0.343)."""
import sys, numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
tr = pd.read_csv(f"{sys.argv[1]}/train.csv")
y, oof = tr.model.values, np.empty(len(tr), dtype=object)
cfgs = [dict(analyzer="char", ngram_range=(1, 5), max_features=300_000),
        dict(analyzer="word", ngram_range=(1, 2), max_features=200_000, token_pattern=r"(?u)\b\w+\b|[^\w\s]")]
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
for trn, val in cv.split(tr, y, groups=tr.prompt_id):
    vs = [TfidfVectorizer(sublinear_tf=True, lowercase=False, min_df=2, **c) for c in cfgs]
    Xtr = hstack([v.fit_transform(tr.text.iloc[trn]) for v in vs]).tocsr()
    Xva = hstack([v.transform(tr.text.iloc[val]) for v in vs]).tocsr()
    oof[val] = LogisticRegression(C=10, max_iter=3000).fit(Xtr, y[trn]).predict(Xva)
print("grouped CV balanced acc:", round(balanced_accuracy_score(y, oof), 4))
fam = lambda s: pd.Series(s).str.extract(r"^(gpt|gemini|claude|qwen|glm|kimi)")[0].values
print("family-level balanced acc:", round(balanced_accuracy_score(fam(y), fam(oof)), 4))
labs = sorted(set(y)); cm = pd.DataFrame(confusion_matrix(y, oof, labels=labs), labs, labs)
print("per-class recall:"); print((np.diag(cm) / cm.sum(1)).round(2).sort_values().to_string())
off = cm.where(~np.eye(len(labs), dtype=bool)).stack().sort_values(ascending=False).head(12)
print("top confusions (true -> pred):"); print(off.to_string())
w = tr.text.str.split().str.len()
print((pd.Series(oof == y).groupby(pd.cut(w, [0, 60, 120, 180, 1000]), observed=True).mean()).round(3).to_string())
