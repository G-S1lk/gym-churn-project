"""
Αλγόριθμοι εξόρυξης δεδομένων (ερώτημα 4).

Είσοδος: features_churn.csv, features_occupancy.csv (από το preprocess_features.py),
         members_synthetic_details.csv και visits.csv (για το clustering).
Έξοδος : αποτελέσματα στην οθόνη + 4 εικόνες (fig_*.png)

  Α. Ταξινόμηση (Decision Tree, Random Forest, Logistic Regression): ποιος κινδυνεύει να φύγει;
  Β. Clustering (K-Means): ποιοι τύποι πελατών υπάρχουν;
  Γ. Παλινδρόμηση (Linear, Random Forest, Gradient Boosting): πόσο γεμάτο θα είναι το γυμναστήριο;
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (HistGradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (adjusted_rand_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score, silhouette_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

SEED = 42
DIR = "."
CUTOFF = pd.Timestamp("2025-11-01")
K_CHOSEN = None            # None = επιλογή με silhouette στο διάστημα 3..6
plt.rcParams["font.size"] = 10

# =======================================================================
# Α. ΤΑΞΙΝΟΜΗΣΗ: ΠΡΟΒΛΕΨΗ CHURN
# =======================================================================
df = pd.read_csv(f"{DIR}/features_churn.csv")
X_COLS = [c for c in df.columns if c not in ("member_id", "source", "churn", "split")]
tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
Xtr, ytr, Xte, yte = tr[X_COLS], tr["churn"], te[X_COLS], te["churn"]
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
imp = SimpleImputer(strategy="median")

models = {
    "Βάση (πάντα 'μένει')": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": make_pipeline(imp, StandardScaler(),
                                         LogisticRegression(class_weight="balanced", max_iter=2000)),
    "Decision Tree": GridSearchCV(
        make_pipeline(imp, DecisionTreeClassifier(class_weight="balanced", random_state=SEED)),
        {"decisiontreeclassifier__max_depth": [3, 4, 5, 6],
         "decisiontreeclassifier__min_samples_leaf": [10, 30, 60]},
        scoring="roc_auc", cv=cv),
    "Random Forest": GridSearchCV(
        make_pipeline(imp, RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                  random_state=SEED, n_jobs=-1)),
        {"randomforestclassifier__max_depth": [6, 10, None],
         "randomforestclassifier__min_samples_leaf": [5, 20]},
        scoring="roc_auc", cv=cv),
}

print("=== Α. ΤΑΞΙΝΟΜΗΣΗ CHURN (test set: %d μέλη, churn %.1f%%) ===" % (len(te), 100 * yte.mean()))
rows, proba = [], {}
for name, model in models.items():
    model.fit(Xtr, ytr)
    p = model.predict_proba(Xte)[:, 1] if name != "Βάση (πάντα 'μένει')" else np.zeros(len(Xte))
    pred = (p >= 0.5).astype(int)
    top = np.argsort(-p)[: int(0.1 * len(p))]                 # το 10% με τον μεγαλύτερο κίνδυνο
    rows.append({"μοντέλο": name,
                 "precision": precision_score(yte, pred, zero_division=0),
                 "recall": recall_score(yte, pred),
                 "F1": f1_score(yte, pred),
                 "ROC-AUC": roc_auc_score(yte, p) if p.std() > 0 else 0.5,
                 "churn στο top 10%": yte.to_numpy()[top].mean() if p.std() > 0 else np.nan})
    proba[name] = p
    if hasattr(model, "best_params_"):
        print(f"  {name}: καλύτερες παράμετροι {model.best_params_}")
res = pd.DataFrame(rows).set_index("μοντέλο").round(3)
print(res.to_string())
print(f"(βάση churn στο test: {yte.mean():.3f})")

best_name = "Random Forest"
cm = confusion_matrix(yte, (proba[best_name] >= 0.5).astype(int))
print(f"\nΠίνακας σύγχυσης {best_name} [[σωστά 'μένει', λάθος 'φεύγει'], [χαμένα churn, σωστά churn]]:\n{cm}")

print("\nΑποτέλεσμα ανά πηγή δεδομένων (Random Forest):")
for src, g in te.assign(p=proba[best_name]).groupby("source"):
    pr = (g["p"] >= 0.5).astype(int)
    auc = roc_auc_score(g["churn"], g["p"]) if g["churn"].nunique() > 1 else np.nan
    print(f"  {src:9s} n={len(g):4d} churn={g['churn'].mean():.3f} recall={recall_score(g['churn'], pr):.3f} "
          f"precision={precision_score(g['churn'], pr, zero_division=0):.3f} AUC={auc:.3f}")

# Ερμηνεία: δέντρο μικρού βάθους (για τους κανόνες) και σημασία χαρακτηριστικών
Xtr_i = pd.DataFrame(imp.fit_transform(Xtr), columns=X_COLS)
small = DecisionTreeClassifier(max_depth=3, min_samples_leaf=30, class_weight="balanced",
                               random_state=SEED).fit(Xtr_i, ytr)
print("\nΚανόνες δέντρου (βάθος 3):\n" + export_text(small, feature_names=X_COLS))
rf_best = models["Random Forest"].best_estimator_.named_steps["randomforestclassifier"]
imp_s = pd.Series(rf_best.feature_importances_, index=X_COLS).sort_values(ascending=False)
print("Σημασία χαρακτηριστικών (Random Forest), top 8:\n" + imp_s.head(8).round(3).to_string())

fig, ax = plt.subplots(figsize=(16, 7))
plot_tree(small, feature_names=X_COLS, class_names=["Μένει", "Φεύγει"], filled=True,
          rounded=True, impurity=False, proportion=True, ax=ax, fontsize=9)
ax.set_title("Δέντρο απόφασης (βάθος 3) για την πρόβλεψη αποχώρησης")
fig.tight_layout(); fig.savefig(f"{DIR}/fig_tree.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.5))
imp_s.head(10)[::-1].plot.barh(ax=ax, color="#3b82a0")
ax.set_title("Σημασία χαρακτηριστικών στην πρόβλεψη churn (Random Forest)")
ax.set_xlabel("σημασία")
fig.tight_layout(); fig.savefig(f"{DIR}/fig_importance.png", dpi=130); plt.close(fig)

# =======================================================================
# Β. CLUSTERING: ΤΜΗΜΑΤΟΠΟΙΗΣΗ ΜΕΛΩΝ
# =======================================================================
vis = pd.read_csv(f"{DIR}/visits.csv", parse_dates=["check_in"])
vb = vis[vis["check_in"] < CUTOFF]
hour_mean = (vb["check_in"].dt.hour + vb["check_in"].dt.minute / 60).groupby(vb["member_id"]).mean()
CL = ["hour_mean", "hour_std", "visits_per_week_overall", "avg_duration_min", "share_weekend"]
cdf = df.set_index("member_id").join(hour_mean.rename("hour_mean"))
Xc = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(cdf[CL]))

print("\n=== Β. CLUSTERING (K-Means, %d μέλη, %d χαρακτηριστικά) ===" % (len(cdf), len(CL)))
sel = []
for k in range(2, 9):
    km = KMeans(k, n_init=10, random_state=SEED).fit(Xc)
    sel.append((k, km.inertia_, silhouette_score(Xc, km.labels_, sample_size=3000, random_state=SEED)))
sel = pd.DataFrame(sel, columns=["k", "inertia", "silhouette"]).set_index("k")
print(sel.round(3).to_string())
k_best = K_CHOSEN or int(sel.loc[3:6, "silhouette"].idxmax())
km = KMeans(k_best, n_init=10, random_state=SEED).fit(Xc)
cdf["cluster"] = km.labels_
truth = pd.read_csv(f"{DIR}/members_synthetic_details.csv").set_index("member_id")["true_profile"]
cdf = cdf.join(truth)
print(f"\nΕπιλεγμένο k = {k_best} | Adjusted Rand Index έναντι true_profile = "
      f"{adjusted_rand_score(cdf['true_profile'], cdf['cluster']):.2f}")
prof = cdf.groupby("cluster").agg(μέλη=("churn", "size"), churn=("churn", "mean"),
                                  ώρα_μέση=("hour_mean", "mean"), ώρα_std=("hour_std", "mean"),
                                  επισκ_εβδ=("visits_per_week_overall", "mean"),
                                  διάρκεια=("avg_duration_min", "mean"),
                                  σαββατοκ=("share_weekend", "mean"),
                                  ηλικία=("age", "mean"), συμβόλαιο=("contract_period", "mean"))
print(prof.round(2).to_string())
print("\nΜείγμα true_profile ανά cluster (%):")
print((pd.crosstab(cdf["cluster"], cdf["true_profile"], normalize="index") * 100).round(0).to_string())

fig, ax = plt.subplots(figsize=(8, 4.5))
z = (prof[["ώρα_μέση", "επισκ_εβδ", "διάρκεια", "σαββατοκ", "ώρα_std"]]
     - prof[["ώρα_μέση", "επισκ_εβδ", "διάρκεια", "σαββατοκ", "ώρα_std"]].mean())
z = z / z.std(ddof=0).replace(0, 1)
im = ax.imshow(z.to_numpy(), cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
ax.set_xticks(range(z.shape[1]))
ax.set_xticklabels(["μέση ώρα", "επισκέψεις/εβδ.", "διάρκεια (λεπτά)", "ποσοστό Σαβ/κου", "διακύμανση ώρας"], rotation=20)
ax.set_yticks(range(len(z)))
ax.set_yticklabels([f"Ομάδα {i} (n={int(prof.loc[i, 'μέλη'])}, churn {prof.loc[i, 'churn']:.0%})" for i in z.index])
for i in range(z.shape[0]):
    for j in range(z.shape[1]):
        ax.text(j, i, f"{prof[z.columns[j]].iloc[i]:.1f}", ha="center", va="center", fontsize=9,
                color="white" if abs(z.iloc[i, j]) > 1.2 else "black")
ax.set_title("Προφίλ ομάδων μελών (χρώμα: σχετική τιμή, αριθμός: πραγματική τιμή)")
fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout(); fig.savefig(f"{DIR}/fig_clusters.png", dpi=130); plt.close(fig)

# =======================================================================
# Γ. ΠΑΛΙΝΔΡΟΜΗΣΗ: ΠΡΟΒΛΕΨΗ ΠΛΗΡΟΤΗΤΑΣ ΑΝΑ ΩΡΑ
# =======================================================================
occ = pd.read_csv(f"{DIR}/features_occupancy.csv", parse_dates=["date"])
F = ["hour", "weekday", "is_weekend", "weekday_sin", "weekday_cos", "month_sin", "month_cos",
     "lag_1d", "lag_7d"]
otr, ote = occ[occ["split"] == "train"], occ[occ["split"] == "test"]
Hd = lambda d: pd.get_dummies(d["hour"], prefix="h", dtype=int).reindex(
    columns=[f"h_{h}" for h in range(6, 23)], fill_value=0)
lin_X = lambda d: pd.concat([d[F[1:]].reset_index(drop=True), Hd(d).reset_index(drop=True)], axis=1)

preds = {"Βάση: ίδια ώρα πριν 7 ημέρες": ote["lag_7d"].to_numpy()}
preds["Linear Regression"] = LinearRegression().fit(lin_X(otr), otr["occupancy_pct"]).predict(lin_X(ote))
preds["Random Forest"] = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=SEED,
                                               n_jobs=-1).fit(otr[F], otr["occupancy_pct"]).predict(ote[F])
preds["Gradient Boosting"] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                           random_state=SEED).fit(otr[F], otr["occupancy_pct"]).predict(ote[F])
y = ote["occupancy_pct"].to_numpy()
peak = ote["hour"].between(18, 21).to_numpy()
print("\n=== Γ. ΠΡΟΒΛΕΨΗ ΠΛΗΡΟΤΗΤΑΣ (test: %d ώρες, %s έως %s) ===" %
      (len(ote), ote["date"].min().date(), ote["date"].max().date()))
rows = []
for name, p in preds.items():
    people_pred = p / 100 * ote["active_members"].to_numpy()
    rows.append({"μοντέλο": name,
                 "MAE (μονάδες %)": mean_absolute_error(y, p),
                 "RMSE (μονάδες %)": np.sqrt(mean_squared_error(y, p)),
                 "R²": r2_score(y, p),
                 "MAE ώρες αιχμής 18-21": mean_absolute_error(y[peak], p[peak]),
                 "MAE σε άτομα": mean_absolute_error(ote["occupancy"], people_pred)})
print(pd.DataFrame(rows).set_index("μοντέλο").round(2).to_string())
print(f"(μέση πληρότητα στο test: {y.mean():.2f}% | μέσος αριθμός ατόμων: {ote['occupancy'].mean():.0f})")

best_r = min(rows[1:], key=lambda r: r["MAE (μονάδες %)"])["μοντέλο"]
wk = ote["date"].between("2025-12-08", "2025-12-14").to_numpy()
fig, ax = plt.subplots(figsize=(11, 4))
xs = np.arange(wk.sum())
ax.plot(xs, y[wk], label="Πραγματική", color="#222")
ax.plot(xs, preds[best_r][wk], label=f"Πρόβλεψη ({best_r})", color="#d9534f")
days = ote.loc[wk, "date"].dt.strftime("%a %d/%m").to_numpy()
ticks = [i for i in range(len(xs)) if ote.loc[wk, "hour"].to_numpy()[i] == 6]
ax.set_xticks(ticks); ax.set_xticklabels([days[i] for i in ticks])
ax.set_ylabel("% ενεργών μελών μέσα"); ax.legend()
ax.set_title("Πρόβλεψη πληρότητας ανά ώρα, εβδομάδα 8-14 Δεκεμβρίου (test set)")
fig.tight_layout(); fig.savefig(f"{DIR}/fig_occupancy.png", dpi=130); plt.close(fig)
print(f"\nΚαλύτερο μοντέλο πληρότητας: {best_r}")
